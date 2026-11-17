"""Build the selected camera without opening it or importing Pi-only libraries."""
from __future__ import annotations

from typing import TYPE_CHECKING
from .frame import FrameSource

if TYPE_CHECKING:
    from rescue_vision.config import CameraConfig
    from .jetson_tuning import ArgusControls


def build_camera_source(settings: CameraConfig, *, argus_controls: ArgusControls | None = None) -> FrameSource:
    if settings.backend == "jetson":
        from .jetson_source import JetsonSource
        return JetsonSource(image_size=settings.image_size, fps=settings.fps,
            sensor_id=settings.sensor_id, sensor_mode=settings.sensor_mode,
            exposure_time_us=settings.exposure_time_us,
            focus_device=settings.focus_device, focus_position=settings.focus_position,
            rotation_deg=settings.rotation_deg, exposure_compensation_ev=settings.exposure_compensation_ev,
            argus_metadata_plugin=settings.argus_metadata_plugin,
            analogue_gain_range=settings.analogue_gain_range, isp_digital_gain_range=settings.isp_digital_gain_range,
            nv12_colorimetry=settings.nv12_colorimetry, argus_controls=argus_controls)
    if argus_controls is not None:
        raise ValueError(f"Argus controls require Jetson, got {settings.backend!r}")
    if settings.backend == "picamera2":
        from .picamera2_source import Picamera2Source
        source_class = Picamera2Source
    elif settings.backend == "rpicam_vid":
        from .rpicam_source import RpicamSource
        source_class = RpicamSource
    else:
        raise ValueError(f"Unsupported camera backend {settings.backend!r}")
    return source_class(image_size=settings.image_size, fps=settings.fps,
        exposure_time_us=settings.exposure_time_us, lens_position=settings.lens_position,
        csi_port=settings.csi_port)
