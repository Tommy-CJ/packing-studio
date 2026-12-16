from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
from secrets import token_urlsafe
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
from urllib.parse import urlsplit

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .frames import Frame


def phone_address(address):
    address = address.strip()
    url = urlsplit(address if '://' in address else 'http://' + address)
    if url.scheme != 'http' or not url.hostname or url.username or url.password or url.path not in ('', '/'):
        raise ValueError('输入 Record3D 显示的局域网 IP 或 .local 地址。')
    if url.query or url.fragment:
        raise ValueError('地址只能包含主机名和端口。')
    return url.hostname, url.port or 80


def send_signal(host, port, path, body=None):
    connection = HTTPConnection(host, port, timeout=4)
    try:
        headers = {'Content-Type': 'application/json'} if body is not None else {}
        connection.request('POST' if body is not None else 'GET', path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, response.read(256 * 1024)
    finally:
        connection.close()


def browser_executable():
    for browser in ('msedge.exe', 'chrome.exe'):
        executable = shutil.which(browser)
        if executable:
            return executable
    for parent in ('ProgramFiles(x86)', 'ProgramFiles', 'LOCALAPPDATA'):
        folder = os.environ.get(parent)
        if not folder:
            continue
        for relative in ('Microsoft/Edge/Application/msedge.exe', 'Google/Chrome/Application/chrome.exe'):
            path = Path(folder) / relative
            if path.is_file():
                return str(path)
    raise ValueError('Wi-Fi 接收需要 Microsoft Edge 或 Google Chrome。')


def video_intrinsics(note, metadata, size):
    matrix = np.asarray(note.get('intrinsicMatrixRgb', metadata.get('K')), dtype=float)
    if matrix.shape != (9,) or not np.isfinite(matrix).all():
        raise ValueError('Wi-Fi 帧缺少相机内参。')
    matrix = matrix.reshape(3, 3).T
    width, height = metadata.get('originalSize', size)
    width, height = note.get('originalRgbWidth', width), note.get('originalRgbHeight', height)
    if min(width, height, matrix[0, 0], matrix[1, 1]) <= 0:
        raise ValueError('Wi-Fi 视频内参尺寸无效。')
    scale_x, scale_y = size[0] / width, size[1] / height
    return np.array([
        matrix[0, 0] * scale_x, matrix[1, 1] * scale_y,
        (matrix[0, 2] + .5) * scale_x - .5, (matrix[1, 2] + .5) * scale_y - .5,
    ])


def camera_pose(note):
    values = np.asarray(note.get('pose'), dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all() or np.linalg.norm(values[:4]) < .5:
        raise ValueError('Wi-Fi 帧未提供可用的同步位姿。')
    rotation = Rotation.from_quat(values[:4]).as_matrix()
    position = values[4:]
    arkit_to_z_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    transform = np.eye(4)
    transform[:3, :3] = arkit_to_z_up @ rotation @ np.diag([1, -1, -1])
    transform[:3, 3] = arkit_to_z_up @ position
    return transform


def decode_frame(header, payload, metadata):
    width, height = int(header['width']), int(header['height'])
    if not 2 <= width <= 1280 or width % 2 or not 1 <= height <= 640 or len(payload) != width * height * 4:
        raise ValueError('无线 RGB-D 视频尺寸无效。')
    note = header['note']
    rgba = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 4)
    half = width // 2
    camera_rgb = np.ascontiguousarray(rgba[:, half:, :3])
    depth_rgb = rgba[:, :half, :3]
    native_width = max(1, int(note.get('originalDepthWidth', 320)))
    native_height = max(1, int(note.get('originalDepthHeight', 320)))
    scale = min(1., native_width / half, native_height / height)
    size = max(1, round(half * scale)), max(1, round(height * scale))
    depth_rgb = cv2.resize(depth_rgb, size, interpolation=cv2.INTER_NEAREST_EXACT)
    hsv = cv2.cvtColor(depth_rgb.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
    depth = hsv[:, :, 0] / 120
    depth[(hsv[:, :, 1] < .25) | (depth < .10) | (depth > 2.8)] = np.nan
    rgb = cv2.resize(camera_rgb, size, interpolation=cv2.INTER_NEAREST_EXACT)
    return Frame(
        rgb, depth, video_intrinsics(note, metadata, size), camera_pose(note),
        camera_rgb, float(header['fps']),
    )


@contextmanager
def wifi_bridge(address, stop, ready, scratch=None):
    host, port = phone_address(address)
    try:
        status, raw = send_signal(host, port, '/metadata')
        if status != 200:
            raise ValueError('请在 Record3D 选择 Wi-Fi 并点按录制。')
        metadata = json.loads(raw)
    except (OSError, HTTPException) as error:
        raise ValueError('无法访问手机。请检查局域网地址、Record3D 无线录制和本地网络权限。') from error

    receiver_script = Path(__file__).with_name('wifi_receiver.js').read_bytes()
    worker_script = Path(__file__).with_name('wifi_metadata_worker.js').read_bytes()
    inbox = Queue(maxsize=1)
    state = ['']
    closing = Event()
    released = Event()
    prefix = '/' + token_urlsafe(18) + '/'
    page = b'<!doctype html><meta charset=utf-8><body><script src="receiver.js"></script></body>'

    class Bridge(BaseHTTPRequestHandler):
        def handle(self):
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError):
                pass

        def log_message(self, format, *args):
            pass

        def reply(self, status, body=b'', content_type='text/plain; charset=utf-8'):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def signal(self, path, body=None):
            try:
                status, data = send_signal(host, port, path, body)
                if status == 403:
                    self.reply(403, '手机已有其他观看端。请断开后，重新开启 Wi-Fi 录制。'.encode())
                else:
                    self.reply(status, data, 'application/json')
            except (OSError, HTTPException):
                self.reply(502, '手机信令无响应。'.encode())

        def do_GET(self):
            if self.path == prefix:
                self.reply(200, page, 'text/html; charset=utf-8')
            elif self.path == prefix + 'receiver.js':
                self.reply(200, receiver_script, 'text/javascript')
            elif self.path == prefix + 'metadata-worker.js':
                self.reply(200, worker_script, 'text/javascript')
            elif self.path == prefix + 'offer':
                self.signal('/getOffer')
            elif self.path == prefix + 'active':
                self.reply(410 if stop.is_set() or closing.is_set() else 200)
            else:
                self.reply(404)

        def do_POST(self):
            if self.path not in (prefix + 'answer', prefix + 'state', prefix + 'frame'):
                self.reply(404)
                return
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4 * 1024 * 1024:
                self.reply(413)
                return
            body = self.rfile.read(length)
            if self.path.endswith('/answer'):
                self.signal('/answer', body)
            elif self.path.endswith('/state'):
                message = body.decode('utf-8', errors='replace')
                if message == 'released':
                    released.set()
                elif not state[0].startswith('error:'):
                    state[0] = message
                self.reply(200)
            else:
                try:
                    inbox.put_nowait(body)
                except Full:
                    try:
                        inbox.get_nowait()
                    except Empty:
                        pass
                    inbox.put_nowait(body)
                self.reply(200)

    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
    with ThreadingHTTPServer(('127.0.0.1', 0), Bridge) as server, TemporaryDirectory(
        prefix='packing-wifi-', dir=scratch, ignore_cleanup_errors=True,
    ) as profile:
        local = f'http://127.0.0.1:{server.server_port}{prefix}'
        executable = browser_executable()
        with subprocess.Popen(
            [executable, '--headless=new', '--disable-gpu', '--no-first-run',
             '--autoplay-policy=no-user-gesture-required', f'--user-data-dir={profile}', local],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={**os.environ, 'TEMP': profile, 'TMP': profile},
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        ) as browser:
            thread = Thread(target=server.serve_forever, kwargs={'poll_interval': .10}, daemon=True)
            thread.start()
            try:
                ready('正在协商 Record3D Wi-Fi 视频…')
                yield metadata, inbox, state, browser
            finally:
                closing.set()
                released.wait(.7)
                try:
                    browser.terminate()
                    browser.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    browser.kill()
                    browser.wait()
                server.shutdown()
                thread.join()


def wifi_frames(address, stop, ready, scratch=None):
    with wifi_bridge(address, stop, ready, scratch) as (metadata, inbox, state, browser):
        deadline = monotonic() + 18
        received = False
        while not stop.is_set():
            try:
                packet = inbox.get(timeout=.15)
            except Empty:
                if state[0].startswith('error:'):
                    raise RuntimeError(state[0][6:])
                if state[0] in ('failed', 'closed') or browser.poll() is not None:
                    if received:
                        return
                    raise RuntimeError('Record3D Wi-Fi 视频通道已断开。')
                if monotonic() > deadline:
                    if received:
                        ready('无线视频已中断，正在整理已采集的视角。')
                        return
                    if state[0] == 'connected':
                        raise RuntimeError('Wi-Fi 已连接，但未收到带同步位姿的视频。请使用 Record3D 1.11 或更新版本。')
                    raise RuntimeError('Wi-Fi 视频通道连接超时。请确认两台设备可在同一局域网通信。')
                continue
            header, separator, payload = packet.partition(b'\n')
            if not separator:
                continue
            frame = decode_frame(json.loads(header), payload, metadata)
            if not received:
                ready('Record3D Wi-Fi 已连接。')
                received = True
            deadline = monotonic() + 8
            yield frame
