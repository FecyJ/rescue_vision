"""match 近场原图采集：相机读取与控制循环隔离，只保留最新帧。"""
from __future__ import annotations

from dataclasses import replace
from threading import Event, Lock, Thread

from rescue_vision.camera.frame import CameraFrame, FrameSource
from rescue_vision.data.match_capture import MatchDatasetCapture


class NearCameraCapture:
    """注入帧源和可选写盘器；控制线程负责遥测和 poll，工作线程拥有相机。

    start 非阻塞启动相机；poll 只提交 PA11 放行后采集的原图引用。
    不提供写盘器时仅采集最新帧供检测/预览。运行中断流时由采集线程释放并重开帧源，
    故障通过 worker_error 报告，重新收到首帧后清除相机故障。
    """

    def __init__(self, source: FrameSource, dataset: MatchDatasetCapture | None = None) -> None:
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
            return self._camera_error or (None if self.dataset is None else self.dataset.worker_error)

    def latest_frame(self) -> CameraFrame | None:
        """返回同一路最新只读原图，供检测/预览复用；不等待新帧。"""
        with self._lock:
            return self._latest

    def start(self) -> None:
        if self.dataset is not None:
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
        if self.dataset is not None and error is None and frame is not None and frame.timestamp_ns >= started_timestamp_ns:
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
            if self.dataset is not None:
                self.dataset.stop()
            with self._lock:
                self._latest = None

    def _run(self) -> None:
        sequence_offset = 0
        next_sequence = 0
        while not self._stop.is_set():
            received_frame = False
            try:
                self.source.start()
                while not self._stop.is_set():
                    try:
                        frame = self.source.read(timeout=0.05)
                    except TimeoutError:
                        continue
                    if sequence_offset:
                        frame = replace(frame, sequence=frame.sequence + sequence_offset)
                    next_sequence = frame.sequence + 1
                    received_frame = True
                    with self._lock:
                        self._latest = frame
                        self._camera_error = None
            except Exception as exc:
                with self._lock:
                    self._latest = None
                    self._camera_error = repr(exc)
                    if exc.__cause__ is not None:
                        self._camera_error += f" cause={exc.__cause__!r}"
            finally:
                try:
                    self.source.stop()
                except Exception as exc:
                    with self._lock:
                        self._camera_error = f"{self._camera_error or ''} source_stop={exc!r}"
                    received_frame = False
            if not received_frame:
                break
            # Jetson restarts at frame zero. Keep near votes, inference and
            # recording in the same increasing sequence across a reopen.
            sequence_offset = next_sequence
