from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Condition, Event, Thread
from time import monotonic

import numpy as np
from PySide6.QtCore import QThread, Signal

from .foreground import Foreground
from .container_plan import solve_container
from .cutie_preview import CutiePreview
from .frame_feed import FrameFeed
from .frames import Frame, demo_frames, phone_frames, replay_frames
from .keyframes import select_keyframes
from .live_preview import LivePreview, MaskedPreview
from .models import write_item
from .planner import solve
from .reconstruction import Reconstruction, TargetSelection
from .support_plane import SupportPlane
from .surface_completion import complete_surface, observed_mesh
from .textured_mesh import write_textured_mesh
from .wifi_link import wifi_frames


LIVE_SOURCES = ('phone', 'wifi')


class ScanWorker(QThread):
    status = Signal(str)
    preview = Signal(object, object, str)
    overlay_preview = Signal(object, int)
    target_preview = Signal(int, object, bool, str)
    target_confirmed = Signal()
    offline_started = Signal()
    saved = Signal(object)
    failed = Signal(str)
    progress = Signal(int, str)

    def __init__(
        self, source, data, name, width, recording=None, original_source='phone', parent=None,
        *, voxel_mm=4.5, consistency=2, wifi_address='', frame_limit=80,
    ):
        super().__init__(parent)
        self.source = source
        self.data = data
        self.name = name
        self.width = width
        self.recording = recording
        self.original_source = original_source
        self.stop = Event()
        self.cancel = Event()
        self.feed = FrameFeed(self.stop)
        self.target_actions = Queue()
        self.voxel_mm = voxel_mm
        self.consistency = consistency
        self.wifi_address = wifi_address
        self.frame_limit = frame_limit

    def choose_target(self, request, sequence, frame, position, edit=None):
        self.target_actions.put((request, (sequence, frame, position, edit)))

    def warm_target(self, frame):
        self.target_actions.put((None, frame))

    def confirm_target(self, request):
        self.target_actions.put((request, None))

    def wait_for_target(self, recording):
        selection = None
        prepared_request = None
        while not self.stop.is_set():
            try:
                request, pick = self.target_actions.get(timeout=.15)
            except Empty:
                with self.feed.condition:
                    if self.feed.error is not None:
                        raise self.feed.error
                    if self.feed.closed:
                        raise ValueError('采集已结束。请重新连接手机并选定目标。')
                continue
            if request is None:
                recording.foreground.encode(pick)
            elif pick is not None:
                next_sequence, next_frame, position, edit = pick
                if edit:
                    if selection is not None and next_sequence == sequence:
                        change_mask = recording.reduce_selection if edit == 'remove' else recording.extend_selection
                        updated = change_mask(frame, selection, position)
                        if updated is not None:
                            selection = updated
                            mask, message = selection.mask, '检查调整后的完整轮廓，再确认目标。'
                        else:
                            mask, message = selection.mask, '未能调整该处。Ctrl 拖框可以精确移除选区。'
                    else:
                        selection, mask, message = None, None, '请先点选或框选目标。'
                else:
                    selection, mask, message = recording.prepare_selection(next_frame, position)
                sequence, frame = next_sequence, next_frame
                prepared_request = request
                image = frame.rgb if mask is None else np.where(mask[:, :, None], frame.rgb, frame.rgb // 4)
                self.target_preview.emit(request, image, selection is not None, message)
            elif request == prepared_request and selection is not None:
                preview = MaskedPreview(selection, self.width)
                image_with_mesh, triangles = preview.draw(frame, selection.mask)
                if triangles:
                    self.feed.discard_through(sequence)
                    self.target_confirmed.emit()
                    self.overlay_preview.emit(image_with_mesh, triangles)
                    return sequence, frame, selection, preview
                self.target_preview.emit(request, image, False, '选区的有效深度太少，请重新选取。')
                selection = None
        return None

    def run(self):
        try:
            self.data.mkdir(exist_ok=True, parents=True)
            with TemporaryDirectory(prefix='.scan_', dir=self.data, ignore_cleanup_errors=True) as temporary:
                staged = Path(temporary)
                (staged / 'frames').mkdir()
                self.capture(staged)
        except (RuntimeError, ValueError, OSError) as error:
            if not self.cancel.is_set():
                self.failed.emit(str(error))
        except Exception as error:
            self.failed.emit(f'扫描失败（{type(error).__name__}）\n{error}')

    def capture(self, staged):
        if self.source == 'phone':
            frames = phone_frames(self.stop, self.status.emit)
        elif self.source == 'wifi':
            frames = wifi_frames(self.wifi_address, self.stop, self.status.emit, self.data / '.runtime')
        elif self.source == 'replay':
            frames = replay_frames(self.recording, self.stop)
        else:
            frames = demo_frames(self.source, self.stop)
        live = self.source in LIVE_SOURCES
        is_real = live or (self.source == 'replay' and self.original_source == 'phone')
        receiver = Thread(target=self.feed.produce, args=(frames,), kwargs={'live': live}, daemon=True)
        receiver.start()
        last_preview = 0.
        last_overlay = 0.
        last_archive_time = 0.
        last_archive_pose = None
        archived = []
        online = []
        capture_sequences = {}
        corrections = deque(maxlen=1)
        archive_changed = Condition()
        capture_done = Event()
        capture_failed = Event()
        modeling_stop = Event()
        selection = None
        preview = None
        tracker = None
        last_online_time = 0.
        replay_online = None
        online_limit = max(1, self.frame_limit * 2 // 3) if self.frame_limit else float('inf')

        def archive(sequence, frame, now):
            nonlocal last_online_time
            path = staged / 'frames' / f'{len(archived) + 1:06d}.npz'
            frame.save(path)
            with archive_changed:
                archived.append(path)
                capture_sequences[path] = sequence
                if replay_online is not None:
                    process_online = sequence in replay_online
                elif live and self.frame_limit:
                    spacing = .50 if len(online) < online_limit else 1.50
                    process_online = len(online) < max(1, self.frame_limit - 1) and (
                        len(online) < 6 or now - last_online_time >= spacing
                    )
                else:
                    process_online = len(online) < online_limit
                if process_online:
                    online.append((len(archived), path))
                    last_online_time = now
                archive_changed.notify()

        def correct_preview(path, frame, mask, used_depth):
            corrections.append((capture_sequences[path], frame, mask, used_depth))

        executor = ThreadPoolExecutor(max_workers=1)
        modeling = None
        try:
            if is_real:
                self.status.emit('正在加载目标分割模型…')
            foreground = Foreground() if is_real else None
            if foreground is not None:
                self.status.emit(f'MobileSAM · {foreground.device_name}\n请在左侧画面拖框选取或点选物体。')
                confirmed = self.wait_for_target(Reconstruction(self.width, foreground))
                if confirmed is None:
                    return
                sequence, first, selection, preview = confirmed
                if self.source == 'replay' and self.frame_limit:
                    last = sum(1 for _ in self.recording.glob('*.npz'))
                    count = min(self.frame_limit, max(1, last - sequence + 1))
                    replay_online = set(np.linspace(sequence, max(sequence, last), count, dtype=int))
                last_archive_time = monotonic()
                archive(sequence, first, last_archive_time)
                last_archive_pose = first.camera_to_world
                tracker = Thread(
                    target=self.track_preview, args=(preview, sequence, first, selection.mask, corrections),
                    name='Cutie preview',
                )
                tracker.start()
            recording = Reconstruction(
                self.width, foreground, voxel_size=self.voxel_mm / 1000,
                minimum_views=self.consistency, refine_pose=is_real, depth_filter=is_real, loop_closure=is_real,
            )
            # Spread online corrections over the scan and reserve views for
            # the end of live captures, whose duration is unknown.
            def modeling_paths():
                index = last_archived = 0
                while True:
                    with archive_changed:
                        archive_changed.wait_for(
                            lambda: index < len(online) or capture_done.is_set() or modeling_stop.is_set(),
                        )
                        if self.cancel.is_set() or modeling_stop.is_set() or capture_failed.is_set():
                            return
                        if index == len(online):
                            break
                        last_archived, path = online[index]
                    yield path
                    index += 1
                if index < self.frame_limit:
                    anchor = selection.anchor if selection is not None else None
                    yield from select_keyframes(archived[last_archived:], self.frame_limit - index, anchor)

            modeling = executor.submit(
                self.reconstruct, recording, modeling_paths(), archived, selection, staged,
                is_real, capture_done, capture_failed, modeling_stop, archive_changed, correct_preview if is_real else None,
            )
            modeling.add_done_callback(lambda future: self.stop.set() if future.exception() is not None else None)
            for sequence, frame in self.feed.frames_to_fuse():
                if self.stop.is_set():
                    break
                if modeling.done():
                    modeling.result()
                    break
                now = monotonic()
                pose = frame.camera_to_world
                if not live or self.is_keyframe(pose, last_archive_pose, now - last_archive_time):
                    archive(sequence, frame, now)
                    last_archive_pose, last_archive_time = pose, now
                if is_real or now - last_preview < .083:
                    continue
                last_preview = now
                if preview is None:
                    seed_recording = Reconstruction(self.width)
                    if not seed_recording.add(frame):
                        continue
                    seed = TargetSelection(seed_recording.target, seed_recording.last_mask,
                                           SupportPlane(seed_recording.floor, .012))
                    preview = LivePreview(seed, self.width)
                    accepted = preview.add(frame, seed.mask)
                else:
                    accepted = preview.add(frame)
                if accepted:
                    self.feed.mark_fused()
                    if now - last_overlay >= .1:
                        last_overlay = now
                        self.overlay_preview.emit(preview.overlay, preview.triangles)
        except BaseException:
            capture_failed.set()
            raise
        finally:
            self.stop.set()
            with archive_changed:
                if modeling is not None and not capture_failed.is_set() and not self.cancel.is_set():
                    self.offline_started.emit()
                capture_done.set()
                archive_changed.notify_all()
            try:
                if modeling is not None and not capture_failed.is_set():
                    modeling.result()
            finally:
                if tracker is not None:
                    tracker.join()
                executor.shutdown()
                receiver.join()

    def track_preview(self, preview, sequence, first, seed, corrections):
        tracker = None
        try:
            tracker = CutiePreview()
            if self.stop.is_set():
                return
            tracker.segment(first, seed)
        except Exception as error:
            self.status.emit(f'Cutie 预览不可用，将使用已校验的 MobileSAM 关键帧。\n{error}')
            tracker = None
        last_seed = sequence
        seed_area = preview.apparent_area(first, seed)
        last_area = seed_area
        lost = False
        correction = None
        while not self.stop.is_set():
            latest = self.feed.latest_after(sequence)
            if latest is None:
                if self.feed.closed:
                    return
                continue
            sequence, frame = latest
            if corrections:
                correction = corrections.popleft()
            if correction is not None and correction[0] > sequence:
                continue
            try:
                reseeded = correction is not None and correction[0] > last_seed
                if reseeded:
                    key_sequence, keyframe, foreground, fused = correction
                    candidate = preview.correction_mask(foreground, fused)
                    area = preview.apparent_area(keyframe, candidate)
                    reseeded = .20 * seed_area <= area <= 3. * seed_area and np.count_nonzero(candidate) >= 25
                    if reseeded:
                        last_seed, seed, last_area = key_sequence, candidate, area
                        lost = False
                        if tracker is not None:
                            tracker.segment(keyframe, seed)
                correction = None
                if tracker is None:
                    if not reseeded:
                        continue
                    frame, mask = keyframe, seed
                elif last_seed == sequence:
                    mask = seed
                elif lost:
                    mask = None
                else:
                    mask = tracker.segment(frame)
                    area = preview.apparent_area(frame, mask)
                    if area < .20 * last_area or area > min(3. * last_area, 3. * seed_area):
                        lost, mask = True, None
            except Exception as error:
                self.status.emit(f'Cutie 跟踪已停止，将使用已校验的 MobileSAM 关键帧。\n{error}')
                tracker = None
                mask = None
            if mask is None:
                if not self.stop.is_set():
                    rgb = frame.camera_rgb if frame.camera_rgb is not None else frame.rgb
                    self.overlay_preview.emit(rgb, 0)
                continue
            rgb, triangles = preview.draw(frame, mask)
            if not self.stop.is_set():
                if triangles:
                    self.feed.mark_fused()
                self.overlay_preview.emit(rgb, triangles)

    @staticmethod
    def is_keyframe(pose, previous, elapsed):
        if previous is None:
            return True
        distance = np.linalg.norm(pose[:3, 3] - previous[:3, 3])
        direction = pose[:3, 2] @ previous[:3, 2]
        return elapsed >= .10 and (distance >= .007 or direction < .998)

    def reconstruct(self, recording, paths, archived, selection, staged, is_real, capture_done, capture_failed,
                    modeling_stop, archive_changed, correct_preview=None):
        last_mesh = 0.
        load = partial(Frame.load, read_texture=False)
        views = []
        started = 0
        self.progress.emit(-1, '等待关键帧')

        def add_view(path, frame, predictor=None):
            nonlocal started, last_mesh
            initial_selection = selection if started == 0 else None
            if predictor is not None:
                recording.foreground.predictor = predictor
                recording.foreground.encoded_frame = frame
            if recording.add(frame, initial_selection):
                views.append((path, recording.last_mask, recording.last_fused_pose))
                now = monotonic()
                if correct_preview is not None and not capture_done.is_set() and not initial_selection:
                    correct_preview(path, frame, recording.last_foreground_mask, recording.last_mask)
                if not capture_done.is_set() and now - last_mesh >= .33:
                    mesh = recording.preview_mesh()
                    if mesh is not None:
                        self.preview.emit(*mesh, f'{len(views)} 帧已进入模型')
                    last_mesh = now
            started += 1
            if capture_done.is_set():
                total = min(self.frame_limit or len(archived), len(archived))
                percent = 45 * started // max(total, 1)
                self.progress.emit(percent, f'精细分割、配准与融合 · 已处理 {started} 帧')
            else:
                self.progress.emit(-1, f'边扫边建模 · 已处理 {started} 帧 · 已存档 {len(archived)} 帧')

        def prepare(path):
            frame = load(path)
            return frame, recording.foreground.prepare_frame(frame)

        if recording.foreground is None:
            for path in paths:
                if self.cancel.is_set() or capture_failed.is_set():
                    return
                add_view(path, load(path))
        else:
            first = next(paths, None)
            if first is None:
                return
            add_view(first, load(first))
            # A separate producer lets the image encoder overlap registration.
            # A bounded queue keeps GPU embeddings and full frames from accumulating.
            prepared = Queue(maxsize=2)

            def encode():
                try:
                    for path in paths:
                        if modeling_stop.is_set() or self.cancel.is_set() or capture_failed.is_set():
                            break
                        prepared.put((path, prepare(path)))
                except Exception as error:
                    prepared.put((None, error))
                finally:
                    prepared.put((None, None))

            encoder = Thread(target=encode)
            encoder.start()
            try:
                while True:
                    path, value = prepared.get()
                    if path is None:
                        if value is not None:
                            raise value
                        break
                    if self.cancel.is_set() or capture_failed.is_set():
                        break
                    add_view(path, *value)
            finally:
                with archive_changed:
                    modeling_stop.set()
                    archive_changed.notify_all()
                # Drain the bounded queue so the producer can finish any pending put.
                while encoder.is_alive():
                    try:
                        prepared.get(timeout=.1)
                    except Empty:
                        continue
                encoder.join()
        if self.cancel.is_set() or capture_failed.is_set():
            return
        self.progress.emit(45, '校验回环视角')
        if is_real:
            registered_paths = [path for path, _, _ in views]
            views = []
            fused_views = recording.fuse_prepared(
                self.cancel, loop_progress=lambda ratio: self.progress.emit(45 + int(8 * ratio), '校验回环视角'),
            )
            for index, (fused, path) in enumerate(zip(fused_views, registered_paths), 1):
                if fused is not None:
                    views.append((path, *fused))
                stage = '按回环校正的位姿重新融合' if recording.loop_updates else '汇集已融合的视角'
                self.progress.emit(53 + 9 * index // len(registered_paths), stage)
        if self.cancel.is_set():
            return
        self.progress.emit(63, '提取并清理实测曲面')
        cloud, heights = recording.finish()
        if not recording.observations:
            for path, mask, pose in views:
                frame = load(path)
                recording.observations.append((pose, frame.intrinsics, frame.depth, mask))
        material = None
        observed = observed_mesh(recording, cloud)
        with ThreadPoolExecutor(max_workers=1) as textures:
            observed_texture = None
            if observed.has_triangles():
                observed_texture = textures.submit(
                    write_textured_mesh, staged, observed, recording.last_transform, cloud, views,
                    self.cancel.is_set, stem='observed',
                )
            try:
                completed = complete_surface(recording, observed, self.cancel.is_set, progress=self.progress.emit)
            except ValueError as error:
                self.status.emit(str(error))
            else:
                if completed is None:
                    return
                mesh, material = completed
                write_textured_mesh(
                    staged, mesh, recording.last_transform, cloud, views, self.cancel.is_set,
                    progress=lambda done, total: self.progress.emit(88 + 8 * done // total, '生成闭合网格贴图'),
                )
            if observed_texture is not None:
                self.progress.emit(97, '写入实测贴图')
                observed_texture.result()
        if not self.cancel.is_set():
            self.progress.emit(98, '保存货物与录像')
            item = write_item(
                self.data, self.name, staged, cloud, heights, self.width,
                source='phone' if is_real else 'demo', material=material,
                needs_rebuild=material is None,
            )
            self.progress.emit(100, '建模完成')
            self.saved.emit(item)


class PlanningWorker(QThread):
    result = Signal(object)
    failed = Signal(str)
    progress = Signal(int, str)

    def __init__(self, items, box_mm=None, parent=None, *, collision_percent=0., collision_overrides=None):
        super().__init__(parent)
        self.items = tuple(items)
        self.box_mm = box_mm
        self.collision_percent = collision_percent
        self.collision_overrides = dict(collision_overrides or {})

    def run(self):
        try:
            self.result.emit(solve(self.items, self.box_mm, progress=self.progress.emit,
                                   collision_percent=self.collision_percent,
                                   collision_overrides=self.collision_overrides))
        except Exception as error:
            self.failed.emit(f'计算装箱方案失败\n{error}')


class ContainerWorker(QThread):
    result = Signal(object)
    failed = Signal(str)
    progress = Signal(int, str)

    def __init__(self, model, lots, parent=None):
        super().__init__(parent)
        self.model, self.lots = model, tuple(lots)

    def run(self):
        try:
            self.result.emit(solve_container(self.model, self.lots, progress=self.progress.emit))
        except Exception as error:
            self.failed.emit(f'计算装柜方案失败\n{error}')
