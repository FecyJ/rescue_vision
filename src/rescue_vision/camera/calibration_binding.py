"""Read physical camera conditions shared by calibration capture tools."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from rescue_vision.config import CameraConfig
    from .frame import CameraFrame, FrameSource

JETSON_CALIBRATION_FIELDS = ("camera_backend", "sensor_id", "sensor_mode", "rotation_deg", "focus_position")


@dataclass(frozen=True, slots=True)
class JetsonCalibrationBinding:
    """The explicit Argus camera/mode and pixel transform, with DW9817 DAC."""

    sensor_id: int
    sensor_mode: int
    rotation_deg: int
    focus_position: int

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, object]) -> JetsonCalibrationBinding:
        if metadata.get("camera_backend") != "jetson":
            raise ValueError(f"Expected camera_backend='jetson', got {metadata.get('camera_backend')!r}.")
        limits = {"sensor_id": None, "sensor_mode": None, "rotation_deg": (0, 180),
                  "focus_position": range(1024)}
        fields = {}
        for key, allowed in limits.items():
            value = metadata.get(key)
            if type(value) is not int or value < 0 or (allowed is not None and value not in allowed):
                raise ValueError(f"Jetson calibration requires explicit {key}, got {value!r}.")
            fields[key] = value
        return cls(**fields)

    def metadata(self) -> dict[str, str | int]:
        return {"camera_backend": "jetson", "sensor_id": self.sensor_id,
                "sensor_mode": self.sensor_mode, "rotation_deg": self.rotation_deg,
                "focus_position": self.focus_position}


def configured_jetson_binding(settings: CameraConfig) -> dict[str, object]:
    return {"camera_backend": settings.backend, "sensor_id": settings.sensor_id,
            "sensor_mode": settings.sensor_mode, "rotation_deg": settings.rotation_deg,
            "focus_position": settings.focus_position}


def calibration_camera_settings(settings: CameraConfig, lens_position: float | None) -> CameraConfig:
    if settings.backend == "jetson":
        if lens_position is not None:
            raise ValueError(f"Jetson uses camera.focus_position in DAC, got --lens-position={lens_position}.")
        JetsonCalibrationBinding.from_metadata(configured_jetson_binding(settings))
    elif settings.backend == "picamera2":
        if lens_position is not None:
            settings = replace(settings, lens_position=lens_position)
        if settings.lens_position is None:
            raise ValueError("Pi capture requires a fixed camera.lens_position, got None.")
    else:
        raise ValueError(f"Camera calibration requires jetson or picamera2, got {settings.backend!r}.")
    return settings


def capture_binding(source: FrameSource, frame: CameraFrame) -> dict[str, Any]:
    """Record mode and focus from the started frame source."""
    from .picamera2_source import Picamera2Source

    metadata = frame.metadata
    if isinstance(source, Picamera2Source):
        return {"lens_position": metadata.get("lens_position"), **source.calibration_binding()}
    return {**JetsonCalibrationBinding.from_metadata(metadata).metadata(),
            "focus_source": metadata.get("focus_source")}


def focus_label(metadata: Mapping[str, object]) -> str:
    if metadata.get("focus_position") is not None:
        return f"Focus DAC: {metadata['focus_position']}"
    return f"LensPosition: {metadata.get('lens_position')}"


def _integer_camera_sequence(
    value: Any,
    *,
    attributes: tuple[str, ...],
    name: str,
) -> list[int]:
    if all(hasattr(value, attribute) for attribute in attributes):
        values = [getattr(value, attribute) for attribute in attributes]
    else:
        try:
            values = list(value)
        except TypeError as error:
            raise RuntimeError(
                f"Camera {name} must contain {len(attributes)} integers, got {value!r}."
            ) from error
    if len(values) != len(attributes) or any(
        isinstance(item, bool) or not isinstance(item, (int, np.integer))
        for item in values
    ):
        raise RuntimeError(
            f"Camera {name} must contain {len(attributes)} integers, got {value!r}."
        )
    return [int(item) for item in values]


def camera_binding_metadata(camera: Any) -> dict[str, Any]:
    """Read stable camera identity, sensor size and active scaler crop."""

    properties = getattr(camera, "camera_properties", None)
    if not isinstance(properties, dict):
        raise RuntimeError("Picamera2 camera_properties must be available.")
    model = properties.get("Model")
    if not isinstance(model, str) or not model.strip():
        raise RuntimeError(
            f"Camera properties do not provide a non-empty Model: {properties!r}."
        )
    pixel_array_size = _integer_camera_sequence(
        properties.get("PixelArraySize"),
        attributes=("width", "height"),
        name="PixelArraySize",
    )
    metadata = camera.capture_metadata()
    if not isinstance(metadata, dict):
        raise RuntimeError("Picamera2 capture_metadata() must return a mapping.")
    scaler_crop = _integer_camera_sequence(
        metadata.get("ScalerCrop"),
        attributes=("x", "y", "width", "height"),
        name="ScalerCrop",
    )
    return {
        "camera_model": model.strip(),
        "sensor_pixel_array_size": pixel_array_size,
        "scaler_crop": scaler_crop,
    }
