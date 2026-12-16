from collections import deque
from threading import Condition
from time import monotonic


class FrameFeed:
    def __init__(self, stop):
        self.stop = stop
        self.condition = Condition()
        self.frame = None
        self.sequence = 0
        self.consumed = 0
        self.closed = False
        self.error = None
        self.fused = deque()
        self.last_arrival = 0.
        self.fallback_fps = 0.

    def produce(self, frames, *, live):
        try:
            for frame in frames:
                with self.condition:
                    while not live and self.consumed != self.sequence and not self.stop.is_set():
                        self.condition.wait(.15)
                    if self.stop.is_set():
                        break
                    now = monotonic()
                    if self.last_arrival:
                        instantaneous = 1 / max(now - self.last_arrival, .001)
                        self.fallback_fps = .8 * self.fallback_fps + .2 * instantaneous
                    self.last_arrival = now
                    self.frame = frame
                    self.sequence += 1
                    self.condition.notify_all()
        except Exception as error:
            self.error = error
        finally:
            try:
                frames.close()
            finally:
                with self.condition:
                    self.closed = True
                    self.condition.notify_all()

    def frames_to_fuse(self):
        while not self.stop.is_set():
            with self.condition:
                while self.consumed == self.sequence and not self.closed and not self.stop.is_set():
                    self.condition.wait(.15)
                if self.stop.is_set():
                    return
                if self.consumed == self.sequence:
                    if self.error is not None:
                        raise self.error
                    return
                frame = self.frame
                self.consumed = self.sequence
                sequence = self.sequence
                self.condition.notify_all()
            yield sequence, frame

    def latest_after(self, sequence):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence > sequence or self.closed or self.stop.is_set(), timeout=.15,
            )
            if self.sequence > sequence and not self.stop.is_set():
                return self.sequence, self.frame

    def mark_fused(self):
        with self.condition:
            self.fused.append(monotonic())

    def discard_through(self, sequence):
        with self.condition:
            self.consumed = max(self.consumed, min(sequence, self.sequence))
            self.condition.notify_all()

    def snapshot(self, *, live):
        with self.condition:
            now = monotonic()
            while self.fused and now - self.fused[0] > 3.:
                self.fused.popleft()
            fusion_fps = len(self.fused) / 3.
            source_fps = 0.
            if self.frame is not None and now - self.last_arrival <= 1.5:
                source_fps = self.frame.camera_fps if live else self.fallback_fps
            return self.sequence, self.frame, source_fps, fusion_fps
