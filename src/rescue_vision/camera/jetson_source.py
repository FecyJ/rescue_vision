"""Bounded Argus/GStreamer BGR capture, isolated in a stoppable process."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import numpy as np

from .frame import CameraFrame
from .jetson_argus import MAX_METADATA_BYTES, METADATA_SIZE
from .jetson_tuning import ArgusControls


class JetsonSource:
    """Drain a leaky GStreamer stream continuously and publish only its latest frame.

    The timestamp is host receipt, not exposure or Argus PTS. No Pi focus/crop
    metadata is fabricated. Process isolation bounds teardown of stalled drivers.
    """

    def __init__(self, image_size: tuple[int, int], fps: int, *, sensor_id: int,
                 sensor_mode: int | None = None, exposure_time_us: int | None = None,
                 focus_device: Path | None = None, focus_position: int | None = None,
                 rotation_deg: int = 0, exposure_compensation_ev: float = 0.0,
                 argus_metadata_plugin: Path | None = None,
                 analogue_gain_range: tuple[float, float] | None = None,
                 isp_digital_gain_range: tuple[float, float] | None = None,
                 nv12_colorimetry: str | None = None,
                 argus_controls: ArgusControls | None = None) -> None:
        if len(image_size) != 2 or any(x <= 0 or x % 2 for x in image_size):
            raise ValueError(f"Jetson NV12 image_size must be positive and even, got {image_size}")
        if fps <= 0 or sensor_id < 0 or (sensor_mode is not None and sensor_mode < 0):
            raise ValueError(f"Invalid Jetson fps/sensor: {fps}, {sensor_id}, {sensor_mode}")
        if exposure_time_us is not None and exposure_time_us <= 0:
            raise ValueError(f"exposure_time_us must be positive, got {exposure_time_us}")
        if rotation_deg not in (0, 180):
            raise ValueError(f"Jetson rotation_deg must be 0 or 180, got {rotation_deg}")
        if not -2.0 <= exposure_compensation_ev <= 2.0:
            raise ValueError(f"Jetson exposure_compensation_ev must be in [-2, 2], got {exposure_compensation_ev}")
        if nv12_colorimetry not in (None, "bt601", "bt709"):
            raise ValueError(f"Unsupported Jetson NV12 colorimetry {nv12_colorimetry!r}")
        self._image_size, self.fps = image_size, fps
        self.sensor_id, self.sensor_mode = sensor_id, sensor_mode
        self.exposure_time_us = exposure_time_us
        self.exposure_compensation_ev = exposure_compensation_ev
        self.argus_metadata_plugin = argus_metadata_plugin
        self.analogue_gain_range = analogue_gain_range
        self.isp_digital_gain_range = isp_digital_gain_range
        self.nv12_colorimetry = nv12_colorimetry
        self.argus_controls = argus_controls or ArgusControls()
        self.rotation_deg = rotation_deg
        if (focus_device is None) != (focus_position is None):
            raise ValueError("Jetson focus_device and focus_position must be supplied together")
        from .jetson_focus import JetsonFocus
        self._focus = None if focus_device is None else JetsonFocus(focus_device, focus_position)
        self._focus_active = False
        self._condition = threading.Condition()
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._output = None
        self._running = False
        self._latest: CameraFrame | None = None
        self._delivered = -1
        self._error: BaseException | None = None

    @property
    def image_size(self) -> tuple[int, int]:
        return self._image_size

    def command(self) -> list[str]:
        width, height = self.image_size
        command = ["gst-launch-1.0", "-q", "-e", "nvarguscamerasrc", f"sensor-id={self.sensor_id}"]
        if self.sensor_mode is not None:
            command.append(f"sensor-mode={self.sensor_mode}")
        if self.exposure_time_us is not None:
            ns = self.exposure_time_us * 1000
            command.append(f"exposuretimerange={ns} {ns}")
        if self.exposure_compensation_ev:
            command.append(f"exposurecompensation={self.exposure_compensation_ev}")
        for prop, limits in (("gainrange", self.analogue_gain_range), ("ispdigitalgainrange", self.isp_digital_gain_range)):
            if limits is not None:
                command.append(f"{prop}={limits[0]} {limits[1]}")
        command.extend(self.argus_controls.properties())
        flip_method = "rotate-180" if self.rotation_deg == 180 else "none"
        caps = f"video/x-raw(memory:NVMM),width={width},height={height},format=NV12,framerate={self.fps}/1"
        if self.nv12_colorimetry is not None:
            caps += f",colorimetry={self.nv12_colorimetry}"
        command += ["!", caps,
                    "!", "nvvidconv", f"flip-method={flip_method}", "!", "video/x-raw,format=BGRx", "!", "videoconvert",
                    "!", f"video/x-raw,format=BGR,width={width},height={height}",
                    "!", "queue", "leaky=downstream", "max-size-buffers=1", "max-size-bytes=0", "max-size-time=0",
                    "!", "fdsink", "fd=1", "sync=false"]
        return command

    def _capture_command(self, write_fd: int) -> list[str]:
        command = self.command()
        if self.argus_metadata_plugin is None:
            command[command.index("fd=1")] = f"fd={write_fd}"
            return command
        elements = command[3:command.index("fdsink")]
        elements[0:1] = ["rescuenvarguscamerasrc", "name=camera"]
        elements.insert(elements.index("nvvidconv") + 1, "name=converter")
        elements += ["appsink", "name=frames", "sync=false", "max-buffers=1", "drop=true"]
        return [sys.executable, "-m", "rescue_vision.camera.jetson_argus",
                str(self.argus_metadata_plugin), str(write_fd), *elements]

    def start(self) -> None:
        if self._process is not None:
            raise RuntimeError("Jetson source is already started")
        with self._condition:
            self._latest, self._error, self._delivered = None, None, -1
            self._running = True
        try:
            read_fd, write_fd = os.pipe()
            self._output = os.fdopen(read_fd, "rb", buffering=0)
            try:
                command = self._capture_command(write_fd)
                # The capture pipeline writes pixels to a pipe. A remote desktop
                # display can make Argus fail to create its EGL FrameConsumer.
                env = os.environ.copy()
                env.pop("DISPLAY", None)
                env.pop("WAYLAND_DISPLAY", None)
                self._process = subprocess.Popen(command, pass_fds=(write_fd,), env=env)
            finally:
                os.close(write_fd)
            self._thread = threading.Thread(target=self._reader, name=f"jetson-camera-{self.sensor_id}", daemon=True)
            self._thread.start()
            with self._condition:
                ready = self._condition.wait_for(lambda: self._latest is not None or self._error is not None, timeout=8)
                if not ready:
                    raise TimeoutError(f"Jetson sensor-id={self.sensor_id}: no first frame in 8 s; check driver/mode/cabling")
                if self._error is not None:
                    raise RuntimeError(f"Jetson sensor-id={self.sensor_id}: capture failed; see GStreamer stderr") from self._error
            # CAM1's sensor reset also supplies the lens. The first frame proves
            # module power is available; opening immediately after Popen races it.
            if self._focus is not None:
                self._focus.start()
                with self._condition:
                    self._focus_active = True
                    self._latest = None
        except BaseException:
            self.stop()
            raise

    def _reader(self) -> None:
        width, height = self.image_size
        # GStreamer's packed BGR video rows have four-byte alignment.
        stride = (width * 3 + 3) // 4 * 4
        frame_bytes = stride * height
        sequence = 0
        def read_exact(size: int) -> bytearray:
            buffer = bytearray(size)
            offset = 0
            while offset < size:
                count = self._output.readinto(memoryview(buffer)[offset:])
                if not count:
                    raise EOFError(f"Jetson sensor {self.sensor_id}: stream ended at {offset}/{size} bytes")
                offset += count
            return buffer

        try:
            assert self._process is not None and self._output is not None
            # Keep draining through EOS after stop; otherwise fdsink can block
            # while GStreamer waits to release its Argus capture session.
            while True:
                metadata = {}
                if self.argus_metadata_plugin is not None:
                    size, = METADATA_SIZE.unpack(read_exact(METADATA_SIZE.size))
                    if not 0 < size <= MAX_METADATA_BYTES:
                        raise ValueError(f"Jetson sensor {self.sensor_id}: invalid metadata length {size}")
                    metadata = json.loads(read_exact(size))
                buffer = read_exact(frame_bytes)
                if not self._running:
                    continue
                received = time.monotonic_ns()
                image = np.frombuffer(buffer, dtype=np.uint8).reshape(height, stride)[:, :width*3].reshape(height, width, 3).copy()
                frame = CameraFrame(sequence, received, image, {
                    "timestamp_source": "host_frame_received_monotonic",
                    "frame_received_timestamp_ns": received, "camera_backend": "jetson",
                    "sensor_id": self.sensor_id, "sensor_mode": self.sensor_mode,
                    "rotation_deg": self.rotation_deg,
                    "focus_position": self._focus.position if self._focus_active else None,
                    "focus_source": "v4l2_control_readback_not_optical_measurement" if self._focus_active else None,
                    "scaler_crop": None, "lens_position": None,
                    "exposure_time_us": metadata["sensor_exposure_ns"] / 1000 if metadata else None,
                    "capture_metadata_source": "argus_same_egl_frame" if metadata else None,
                    "requested_exposure_time_us": self.exposure_time_us,
                    "requested_exposure_compensation_ev": self.exposure_compensation_ev,
                    "requested_nv12_colorimetry": self.nv12_colorimetry,
                    "analogue_gain": None, "color_order": "BGR", "stride_bytes": stride,
                    "requested_analogue_gain_range": str(self.analogue_gain_range) if self.analogue_gain_range else None,
                    "requested_isp_digital_gain_range": str(self.isp_digital_gain_range) if self.isp_digital_gain_range else None,
                    **metadata,
                })
                with self._condition:
                    self._latest = frame
                    self._condition.notify_all()
                sequence += 1
        except BaseException as error:
            with self._condition:
                if self._running:
                    self._error = error
                    self._condition.notify_all()

    def read(self, timeout: float = 1.0) -> CameraFrame:
        if timeout < 0:
            raise ValueError(f"timeout must be non-negative, got {timeout}")
        with self._condition:
            if not self._running:
                raise RuntimeError("Jetson source is not started")
            ready = self._condition.wait_for(lambda: not self._running or self._error is not None
                or (self._latest is not None and self._latest.sequence > self._delivered), timeout=timeout)
            if not self._running:
                raise RuntimeError("Jetson source stopped while waiting for a frame")
            if self._error is not None:
                raise RuntimeError(f"Jetson sensor {self.sensor_id}: stream failed") from self._error
            if not ready:
                raise TimeoutError(f"Jetson sensor {self.sensor_id}: no new frame within {timeout} s")
            assert self._latest is not None
            self._delivered = self._latest.sequence
            return self._latest

    def calibration_binding(self) -> dict:
        raise RuntimeError("Jetson camera model, sensor pixel array, crop and focus need measured Argus metadata; Pi calibration binding cannot be reused automatically")

    def stop(self) -> None:
        # Park the lens while the sensor is still powered, before GStreamer EOS.
        if self._focus is not None:
            self._focus.stop()
            self._focus_active = False
        with self._condition:
            self._running = False
            self._condition.notify_all()
        process = self._process
        if process is not None:
            if process.poll() is None:
                # gst-launch handles SIGINT with EOS (-e), allowing Argus to
                # release sessions; SIGTERM previously abandoned live streams.
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
            if self._thread is not None:
                self._thread.join(timeout=2)
                if self._thread.is_alive():
                    raise RuntimeError(f"Jetson sensor {self.sensor_id}: reader did not stop")
        if self._output is not None:
            self._output.close()
            self._output = None
        self._process = self._thread = None

    def __enter__(self) -> JetsonSource:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()
