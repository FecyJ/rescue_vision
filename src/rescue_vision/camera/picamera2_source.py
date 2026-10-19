"""带逐帧传感器元数据的 Picamera2 最新帧源。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from rescue_vision.camera.csi import resolve_csi_camera_index
from rescue_vision.camera.frame import CameraFrame, MetadataValue
from rescue_vision.exception_notes import add_exception_note


class Picamera2Source:
    """后台持续获取 request，只向调用方交付最新完整帧。"""

    def __init__(
        self,
        image_size: tuple[int, int] = (2304, 1296),
        fps: int = 20,
        lens_position: float | None = 1.0,
        *,
        exposure_time_us: int | None = None,
        camera_index: int = 0,
        csi_port: int | None = None,
        camera_factory: Callable[[], Any] | None = None,
    ) -> None:
        if len(image_size) != 2 or any(value <= 0 for value in image_size):
            raise ValueError(f"image_size must be positive, got {image_size}.")
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}.")
        if camera_index < 0:
            raise ValueError(f"camera_index must be non-negative, got {camera_index}.")
        if lens_position is not None and (
            not np.isfinite(lens_position) or lens_position < 0
        ):
            raise ValueError(
                f"lens_position must be finite and non-negative, got "
                f"{lens_position}."
            )
        self._image_size = image_size
        self.fps = fps
        if exposure_time_us is not None and exposure_time_us <= 0:
            raise ValueError(f"exposure_time_us must be positive, got {exposure_time_us}.")
        self.exposure_time_us = exposure_time_us
        self.lens_position = lens_position
        if csi_port is not None and (isinstance(csi_port, bool) or not isinstance(csi_port, int) or csi_port not in (0, 1)):
            raise ValueError(f"csi_port must be 0 or 1, got {csi_port!r}.")
        self.csi_port = csi_port
        self.camera_index = camera_index
        self._camera_factory = camera_factory
        self._camera: Any | None = None
        self._thread: threading.Thread | None = None
        self._condition = threading.Condition()
        self._latest_frame: CameraFrame | None = None
        self._delivered_sequence = -1
        self._reader_error: BaseException | None = None
        self._running = False

    @property
    def image_size(self) -> tuple[int, int]:
        return self._image_size

    def start(self) -> None:
        with self._condition:
            if self._running or self._camera is not None:
                raise RuntimeError("Camera source is already started.")
            self._latest_frame = None
            self._delivered_sequence = -1
            self._reader_error = None

        if self.csi_port is not None:
            self.camera_index = resolve_csi_camera_index(self.csi_port)

        camera, manual_focus = self._create_camera()
        try:
            video_controls: dict[str, Any] = {"FrameRate": self.fps}
            if self.exposure_time_us is not None:
                from libcamera import controls

                video_controls.update({
                    "ExposureTimeMode": controls.ExposureTimeModeEnum.Manual,
                    "ExposureTime": self.exposure_time_us,
                })
            configuration = camera.create_video_configuration(
                main={"size": self.image_size, "format": "RGB888"},
                controls=video_controls,
                buffer_count=4,
            )
            camera.configure(configuration)
            if manual_focus:
                camera.set_controls(manual_focus)
            camera.start()
        except BaseException:
            camera.close()
            raise

        self._camera = camera
        self._running = True
        self._thread = threading.Thread(
            target=self._reader_loop,
            name="picamera2-reader",
            daemon=True,
        )
        self._thread.start()
        with self._condition:
            ready = self._condition.wait_for(
                lambda: self._latest_frame is not None
                or self._reader_error is not None,
                timeout=5.0,
            )
        if not ready:
            error = TimeoutError("等待 Picamera2 第一帧超时")
            try:
                self.stop()
            except BaseException as cleanup_error:
                add_exception_note(
                    error,
                    f"Picamera2 cleanup also failed: {cleanup_error!r}",
                )
            raise error
        if self._reader_error is not None:
            error = self._reader_error
            startup_error = RuntimeError("Picamera2 采集启动失败")
            try:
                self.stop()
            except BaseException as cleanup_error:
                add_exception_note(
                    startup_error,
                    f"Picamera2 cleanup also failed: {cleanup_error!r}",
                )
            raise startup_error from error

    def _create_camera(self) -> tuple[Any, dict[str, Any]]:
        if self._camera_factory is not None:
            return self._camera_factory(), (
                {} if self.lens_position is None else {"LensPosition": self.lens_position}
            )

        from libcamera import controls
        from picamera2 import Picamera2

        focus = {}
        if self.lens_position is not None:
            focus = {
                "AfMode": controls.AfModeEnum.Manual,
                "LensPosition": self.lens_position,
            }
        return Picamera2(camera_num=self.camera_index), focus

    def calibration_binding(self) -> dict[str, Any]:
        """Read model, sensor size and active crop while the source is started."""
        from rescue_vision.camera.calibration_binding import camera_binding_metadata

        if not self._running or self._camera is None:
            raise RuntimeError("Camera source is not started.")
        return camera_binding_metadata(self._camera)

    def read(self, timeout: float = 1.0) -> CameraFrame:
        if timeout < 0:
            raise ValueError(f"timeout must be non-negative, got {timeout}.")
        with self._condition:
            if not self._running:
                raise RuntimeError("Camera source is not started.")
            ready = self._condition.wait_for(
                lambda: (
                    self._latest_frame is not None
                    and self._latest_frame.sequence > self._delivered_sequence
                )
                or self._reader_error is not None,
                timeout=timeout,
            )
            if not ready:
                raise TimeoutError("等待 Picamera2 帧超时")
            if self._reader_error is not None:
                raise RuntimeError("Picamera2 采集进程异常退出") from self._reader_error
            frame = self._latest_frame
            assert frame is not None
            self._delivered_sequence = frame.sequence
            return frame

    def stop(self) -> None:
        camera = self._camera
        if camera is None:
            self._running = False
            return
        self._running = False
        stop_error = self._bounded_call(camera.stop, timeout=3.0)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive() and stop_error is None:
                stop_error = TimeoutError("Picamera2 reader thread did not stop.")
        close_error = self._bounded_call(camera.close, timeout=2.0)
        if self._thread is None or not self._thread.is_alive():
            self._thread = None
        self._camera = None
        resource_error = stop_error or close_error
        if resource_error is not None:
            raise RuntimeError("Picamera2 resource shutdown failed.") from resource_error

    @staticmethod
    def _bounded_call(
        action: Callable[[], Any],
        *,
        timeout: float,
    ) -> BaseException | None:
        errors: list[BaseException] = []
        completed = threading.Event()

        def run() -> None:
            try:
                action()
            except BaseException as error:
                errors.append(error)
            finally:
                completed.set()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        if not completed.wait(timeout):
            return TimeoutError(f"Camera operation exceeded {timeout:.1f} seconds.")
        return errors[0] if errors else None

    def _reader_loop(self) -> None:
        assert self._camera is not None
        sequence = 0
        try:
            while self._running:
                request = self._camera.capture_request()
                try:
                    image_bgr = np.asarray(
                        request.make_array("main"),
                        dtype=np.uint8,
                    ).copy()
                    raw_metadata = request.get_metadata()
                    received_timestamp_ns = time.monotonic_ns()
                finally:
                    request.release()
                timestamp_ns, timestamp_source = self._capture_timestamp(
                    raw_metadata,
                    received_timestamp_ns,
                )
                metadata = self._normalize_metadata(raw_metadata)
                metadata["frame_received_timestamp_ns"] = received_timestamp_ns
                metadata["timestamp_source"] = timestamp_source
                frame = CameraFrame(
                    sequence=sequence,
                    timestamp_ns=timestamp_ns,
                    image_bgr=image_bgr,
                    metadata=metadata,
                )
                with self._condition:
                    self._latest_frame = frame
                    self._condition.notify_all()
                sequence += 1
        except BaseException as error:
            with self._condition:
                if self._running:
                    self._reader_error = error
                self._condition.notify_all()

    @staticmethod
    def _capture_timestamp(
        metadata: Mapping[str, Any],
        received_timestamp_ns: int,
    ) -> tuple[int, str]:
        """将 libcamera 的 BOOTTIME 传感器时刻映射到 MONOTONIC。

        不兼容或缺失的传感器时刻显式回退到主机接收时刻，避免将不同
        clock domain 直接相减后产生未来帧。
        """

        sensor_timestamp = metadata.get("SensorTimestamp")
        if isinstance(sensor_timestamp, bool) or not isinstance(sensor_timestamp, int):
            return received_timestamp_ns, "host_frame_received_monotonic"
        if sensor_timestamp <= 0 or not hasattr(time, "CLOCK_BOOTTIME"):
            return received_timestamp_ns, "host_frame_received_monotonic"
        boot_now_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        monotonic_now_ns = time.monotonic_ns()
        offset_ns = boot_now_ns - monotonic_now_ns
        mapped_timestamp_ns = sensor_timestamp - offset_ns
        # 真实请求只能比接收时刻略早；这也拒绝合成测试值和错误时钟域。
        if (
            mapped_timestamp_ns <= received_timestamp_ns - 10_000_000_000
            or mapped_timestamp_ns > received_timestamp_ns
        ):
            return received_timestamp_ns, "host_frame_received_monotonic"
        return mapped_timestamp_ns, "sensor_start_of_frame_monotonic"

    def _normalize_metadata(
        self,
        metadata: Mapping[str, Any],
    ) -> dict[str, MetadataValue]:
        result: dict[str, MetadataValue] = {
            "source": "picamera2",
            "camera_index": self.camera_index,
            "csi_port": self.csi_port,
            "image_coordinate_system": "raw_pixel",
            "configured_fps": self.fps,
            "configured_exposure_time_us": self.exposure_time_us,
            "configured_lens_position": self.lens_position,
        }
        scalar_fields = {
            "SensorTimestamp": "sensor_timestamp_ns",
            "ExposureTime": "exposure_time_us",
            "AnalogueGain": "analogue_gain",
            "DigitalGain": "digital_gain",
            "ColourTemperature": "colour_temperature_k",
            "LensPosition": "lens_position",
            "FrameDuration": "frame_duration_us",
        }
        for source_name, output_name in scalar_fields.items():
            value = metadata.get(source_name)
            if isinstance(value, (str, int, float, bool)) or value is None:
                result[output_name] = value
        colour_gains = metadata.get("ColourGains")
        if (
            isinstance(colour_gains, (tuple, list))
            and len(colour_gains) == 2
        ):
            result["colour_gain_red"] = float(colour_gains[0])
            result["colour_gain_blue"] = float(colour_gains[1])
        return result

    def __enter__(self) -> Picamera2Source:
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            self.stop()
        except BaseException as cleanup_error:
            if isinstance(exc, BaseException):
                add_exception_note(
                    exc,
                    f"Picamera2 cleanup also failed: {cleanup_error!r}",
                )
                return
            raise
