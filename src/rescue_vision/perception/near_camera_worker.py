"""独立近场推理最新槽：先发布原图/观测，再由可选 GUI 消费。"""
from __future__ import annotations

from threading import Event, Lock, Thread
from typing import Callable

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception.near_camera import NearCameraDetector, NearCameraObservation


class NearCameraWorker:
    def __init__(self, latest_frame: Callable[[], CameraFrame | None], detector: NearCameraDetector) -> None:
        self._latest_frame = latest_frame
        self._detector = detector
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
            return self._latest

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
                observation = self._detector.detect(frame)
                with self._lock:
                    self._latest = (frame, observation)
                previous_key = key
        except Exception as exc:
            self.worker_error = repr(exc)
