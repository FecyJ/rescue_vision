"""match 近场原图采集：相机读取与控制循环隔离，只保留最新帧。"""
from __future__ import annotations

from threading import Event, Lock, Thread

from rescue_vision.camera.frame import CameraFrame, FrameSource
from rescue_vision.data.match_capture import MatchDatasetCapture


class NearCameraCapture:
    """注入帧源和写盘器；控制线程负责遥测和 poll，工作线程拥有相机。

    start 非阻塞启动相机；poll 只提交 Enter 放行后采集的原图引用。
    相机或写盘故障通过 worker_error 报告，不修改任务和运动状态。
    """

    def __init__(self, source: FrameSource, dataset: MatchDatasetCapture) -> None:
        self.source = source
        self.dataset = dataset
        self._lock = Lock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._latest: CameraFrame | None = None
        self._camera_error: str | None = None

    @property
    def worker_error(self) -> str | None:
        with self._lock:
            return self._camera_error or self.dataset.worker_error

    def start(self) -> None:
        self.dataset.start()
        self._thread = Thread(target=self._run, name="match-near-camera-capture", daemon=True)
        try:
            self._thread.start()
        except Exception as exc:
            with self._lock:
                self._camera_error = repr(exc)
            self._thread = None

    def poll(self, *, started_timestamp_ns: int) -> None:
        with self._lock:
            frame = self._latest
            error = self._camera_error
        if error is None and frame is not None and frame.timestamp_ns >= started_timestamp_ns:
            self.dataset.submit(frame)

    def stop(self) -> None:
        self._stop.set()
        try:
            if self._thread is not None:
                self._thread.join(timeout=6.0)
                if self._thread.is_alive():
                    with self._lock:
                        self._camera_error = "near camera worker did not stop within 6 s"
        finally:
            self.dataset.stop()
            with self._lock:
                self._latest = None

    def _run(self) -> None:
        try:
            self.source.start()
            while not self._stop.is_set():
                try:
                    frame = self.source.read(timeout=0.05)
                except TimeoutError:
                    continue
                with self._lock:
                    self._latest = frame
        except Exception as exc:
            with self._lock:
                self._camera_error = repr(exc)
        finally:
            try:
                self.source.stop()
            except Exception as exc:
                with self._lock:
                    self._camera_error = f"{self._camera_error or ''} source_stop={exc!r}"
