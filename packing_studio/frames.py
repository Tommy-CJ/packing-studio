from collections import deque
from dataclasses import dataclass
from math import cos, pi, sin
import multiprocessing as mp
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event
from time import monotonic

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    camera_to_world: np.ndarray
    camera_rgb: np.ndarray | None = None
    camera_fps: float = 0.
    texture_jpeg: bytes | None = None

    def save(self, path: Path):
        data = dict(rgb=self.rgb, depth=self.depth, intrinsics=self.intrinsics, camera_to_world=self.camera_to_world)
        if self.texture_jpeg is not None:
            data['texture_jpeg'] = np.frombuffer(self.texture_jpeg, dtype=np.uint8)
        elif self.camera_rgb is not None:
            success, encoded = cv2.imencode('.jpg', cv2.cvtColor(self.camera_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
            if success:
                data['texture_jpeg'] = encoded
        np.savez_compressed(path, **data)

    @classmethod
    def load(cls, path: Path, *, read_texture=True):
        with np.load(path, allow_pickle=False) as archive:
            values = [archive[key] for key in ('rgb', 'depth', 'intrinsics', 'camera_to_world')]
            texture = archive['texture_jpeg'].tobytes() if read_texture and 'texture_jpeg' in archive else None
            return cls(*values, texture_jpeg=texture)

    def texture_rgb(self):
        if self.texture_jpeg is not None:
            image = cv2.imdecode(np.frombuffer(self.texture_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.camera_rgb if self.camera_rgb is not None else self.rgb


def depth_rays(shape, intrinsics):
    rows, cols = np.indices(shape)
    fx, fy, cx, cy = intrinsics
    return np.stack(((cols - cx) / fx, (rows - cy) / fy, np.ones(shape)), axis=-1)


def record3d_frame(stream, true_depth, camera_fps=0.):
    depth = np.array(stream.get_depth_frame(), dtype=np.float32, copy=True)
    rgb = np.asarray(stream.get_rgb_frame(), dtype=np.uint8)
    pose = stream.get_camera_pose()
    intr = stream.get_intrinsic_mat()
    if depth.ndim != 2 or rgb.ndim != 3 or not depth.size or not rgb.size:
        return None
    quat = np.array([pose.qx, pose.qy, pose.qz, pose.qw])
    position = np.array([pose.tx, pose.ty, pose.tz])
    fx, fy, cx, cy = intr.fx, intr.fy, intr.tx, intr.ty
    if not np.isfinite(np.r_[quat, position, fx, fy, cx, cy]).all():
        return None
    if np.linalg.norm(quat) < 0.5 or min(fx, fy) <= 0 or min(cx, cy) <= 0:
        return None
    height, width = depth.shape
    rgb_height, rgb_width = rgb.shape[:2]
    scaling_x = width / rgb_width
    scaling_y = height / rgb_height
    intrinsics = np.array([
        fx * scaling_x, fy * scaling_y,
        (cx + 0.5) * scaling_x - 0.5, (cy + 0.5) * scaling_y - 0.5,
    ])
    rgb = rgb[:, :, :3]
    texture_rgb = rgb[:, ::-1] if true_depth else rgb
    success, encoded = cv2.imencode('.jpg', cv2.cvtColor(texture_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    scale = min(1., 640 / max(rgb_height, rgb_width))
    camera_rgb = cv2.resize(
        rgb, (max(1, round(rgb_width * scale)), max(1, round(rgb_height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    if true_depth:
        rgb = rgb[:, ::-1].copy()
        camera_rgb = camera_rgb[:, ::-1].copy()
        depth = depth[:, ::-1].copy()
        intrinsics[2] = width - 1 - intrinsics[2]
    arkit_to_z_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    optical_to_arkit = np.diag([1, -1, -1])
    camera_to_world = np.eye(4)
    camera_to_world[:3, :3] = arkit_to_z_up @ Rotation.from_quat(quat).as_matrix() @ optical_to_arkit
    camera_to_world[:3, 3] = arkit_to_z_up @ position
    return Frame(rgb, depth, intrinsics, camera_to_world, camera_rgb, camera_fps, encoded.tobytes() if success else None)


def usb_process(connection):
    from record3d import Record3DStream

    stream = Record3DStream()
    messages = Queue(maxsize=1)
    disconnected = Event()
    arrivals = deque()

    def capture():
        now = monotonic()
        arrivals.append(now)
        while len(arrivals) > 2 and now - arrivals[0] > 1.:
            arrivals.popleft()
        elapsed = now - arrivals[0]
        camera_fps = (len(arrivals) - 1) / elapsed if elapsed >= .25 else 0.
        try:
            frame = record3d_frame(stream, stream.get_device_type() == 0, camera_fps)
            if frame is not None:
                if messages.full():
                    try:
                        messages.get_nowait()
                    except Empty:
                        pass
                messages.put_nowait(('frame', frame))
        except Full:
            return
        except Exception as error:
            messages.put_nowait(('error', str(error)))

    stream.on_new_frame = capture
    stream.on_stream_stopped = disconnected.set
    try:
        devices = Record3DStream.get_connected_devices()
        if not devices:
            raise ValueError('未发现 iPhone。请用数据线连接、信任电脑，并开启 Record3D USB Streaming。')
        if not stream.connect(devices[0]):
            raise ValueError('iPhone 已识别。请在手机上打开 Record3D、开启 USB Streaming 后重试。')
        connection.send(('status', '手机已连接，请在 Record3D 点按录制'))
        while not disconnected.is_set() or not messages.empty():
            try:
                message = messages.get(timeout=.2)
            except Empty:
                continue
            connection.send(message)
            if message[0] == 'error':
                break
        connection.send(('done', None))
    except (ValueError, RuntimeError, OSError) as error:
        connection.send(('error', str(error)))
    finally:
        connection.close()


def phone_frames(stop: Event, ready):
    context = mp.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=usb_process, args=(sender,), daemon=True)
    try:
        process.start()
        sender.close()
        while not stop.is_set():
            if receiver.poll(.2):
                try:
                    kind, value = receiver.recv()
                except EOFError as error:
                    raise RuntimeError('Record3D USB 接收进程意外停止。') from error
                if kind == 'status':
                    ready(value)
                elif kind == 'frame':
                    yield value
                elif kind == 'error':
                    raise RuntimeError(value)
                elif kind == 'done':
                    break
            elif not process.is_alive():
                raise RuntimeError('Record3D USB 接收进程意外停止。')
    finally:
        receiver.close()
        sender.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join()
        process.close()


def replay_frames(directory: Path, stop: Event):
    for path in sorted(directory.glob('*.npz')):
        if stop.is_set():
            break
        yield Frame.load(path)
        stop.wait(0.13)


def demo_frames(kind: str, stop: Event, delay=0.11):
    if kind == 'L':
        parts = [
            ((-.12, -.10, 0), (.12, -.031, .076), (50, 181, 201)),
            ((-.12, -.031, 0), (-.051, .104, .076), (58, 142, 222)),
        ]
        target = np.array([-.074, -.065, .045])
    else:
        parts = [
            ((-.056, -.043, 0), (.056, .043, .055), (247, 145, 63)),
            ((-.035, -.03, .055), (.04, .03, .085), (248, 189, 86)),
        ]
        target = np.array([0, 0, .035])
    shape = (120, 160)
    intrinsics = np.array([139.0, 139.0, 79.5, 59.5])
    rays = depth_rays(shape, intrinsics)
    for index in range(36):
        if stop.is_set():
            break
        angle = 2 * pi * index / 24 - pi / 2
        elevation = .36 if index < 24 else .92
        eye = target + .52 * np.array([
            cos(angle) * cos(elevation), sin(angle) * cos(elevation), sin(elevation),
        ])
        forward = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        orientation = np.column_stack((right, np.cross(forward, right), forward))
        directions = rays @ orientation.T
        with np.errstate(divide='ignore', invalid='ignore'):
            table_distance = -eye[2] / directions[:, :, 2]
            depth = np.where(table_distance > 0, table_distance, np.inf)
            colors = np.full((*shape, 3), [96, 105, 116], dtype=np.uint8)
            for low, high, color in parts:
                distances_low = (np.array(low) - eye) / directions
                distances_high = (np.array(high) - eye) / directions
                near = np.minimum(distances_low, distances_high)
                far = np.maximum(distances_low, distances_high)
                near_limit = near.max(axis=-1)
                far_limit = far.min(axis=-1)
                visible = (near_limit > 0) & (near_limit <= far_limit) & (near_limit < depth)
                face = near.argmax(axis=-1)
                shaded = np.round(np.array(color) * np.array([.77, .88, 1.0])[:, None])
                colors[visible] = shaded[face[visible]].astype(np.uint8)
                depth[visible] = near_limit[visible]
        world = np.eye(4)
        world[:3, :3], world[:3, 3] = orientation, eye
        yield Frame(colors, depth.astype(np.float32), intrinsics, world)
        if delay:
            stop.wait(delay)
