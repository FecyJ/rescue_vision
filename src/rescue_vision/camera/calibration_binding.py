"""Read physical camera conditions shared by calibration capture tools."""
from __future__ import annotations

from typing import Any

import numpy as np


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
