"""独立近场推理最新槽：先发布原图/观测，再由可选 GUI 消费。"""
from __future__ import annotations

from threading import Event, Lock, Thread
from typing import Callable

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception.near_camera import NearCameraDetector, NearCameraObservation


def near_detection_allowed(speeds_m_s: tuple[float | None, float | None],
                           max_wheel_speed_m_s: float) -> bool:
    """Both measured wheel speeds must be below the detection limit."""
    return all(speed is not None and abs(speed) < max_wheel_speed_m_s for speed in speeds_m_s)


class NearDetectionGate:
    """Shared capture boundary for control and asynchronous near inference."""

    def __init__(self) -> None:
        self._lock = Lock()
        # Pure/offline consumers may omit motion feedback. Hardware explicitly
        # disables detection until its first valid wheel feedback.
        self._capture_floor_ns: int | None = 0
        self._generation = 0

    def observe_speed(self, timestamp_ns: int,
                      speeds_m_s: tuple[float | None, float | None],
                      max_wheel_speed_m_s: float) -> None:
        allowed = near_detection_allowed(speeds_m_s, max_wheel_speed_m_s)
        with self._lock:
            if allowed != (self._capture_floor_ns is not None):
                self._capture_floor_ns = timestamp_ns if allowed else None
                self._generation += 1

    def snapshot(self) -> tuple[int | None, int]:
        with self._lock:
            return self._capture_floor_ns, self._generation

    def accepts_capture(self, captured_timestamp_ns: int) -> bool:
        floor, _ = self.snapshot()
        return floor is not None and captured_timestamp_ns >= floor


class NearCameraWorker:
    def __init__(self, latest_frame: Callable[[], CameraFrame | None], detector: NearCameraDetector,
                 gate: NearDetectionGate | None = None) -> None:
        self._latest_frame = latest_frame
        self._detector = detector
        self._gate = gate or NearDetectionGate()
        self._lock = Lock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._latest: tuple[CameraFrame, NearCameraObservation] | None = None
        self.worker_error: str | None = None

    def start(self) -> None:
        self._thread = Thread(target=self._run, name="match-near-detection", daemon=True)
        self._thread.start()

    def latest(self) -> tuple[CameraFrame, NearCameraObservation] | None:
        with self._lock:
            sample = self._latest
            return sample if sample is not None and self._gate.accepts_capture(sample[0].timestamp_ns) else None

    def replace_detector(self, detector: NearCameraDetector) -> None:
        """Switch prepared geometry at publication, dropping old observations."""
        with self._lock:
            self._detector = detector
            self._latest = None

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                self.worker_error = "near detection worker did not stop within 2 s"
        with self._lock:
            self._latest = None

    def _run(self) -> None:
        previous_key = None
        try:
            while not self._stop.is_set():
                frame = self._latest_frame()
                key = None if frame is None else (frame.sequence, frame.timestamp_ns)
                if frame is None or key == previous_key:
                    self._stop.wait(0.01)
                    continue
                previous_key = key
                floor, generation = self._gate.snapshot()
                if floor is None or frame.timestamp_ns < floor:
                    continue
                with self._lock:
                    detector = self._detector
                try:
                    observation = detector.detect(frame)
                except Exception as exc:
                    # A bad contour belongs to this frame, not the rest of
                    # the match. Report it and process the next latest frame;
                    # previous_key prevents retrying the same failed input.
                    self.worker_error = (f"frame_sequence={frame.sequence},"
                                         f"captured_timestamp_ns={frame.timestamp_ns},error={exc!r}")
                    continue
                with self._lock:
                    # An inference already running at acceleration cannot be
                    # cancelled; discard it even if speed fell again meanwhile.
                    if self._detector is detector and self._gate.snapshot() == (floor, generation):
                        self._latest = (frame, observation)
        except Exception as exc:
            self.worker_error = repr(exc)
