"""Draw frame-level cargo evidence and, when available, the match load."""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from rescue_vision.app.near_gripper import observe_near_cargo
from rescue_vision.perception.near_camera import NearCameraObservation, render_near_camera_observation
from rescue_vision.perception.types import TargetClass


_CLASS_LABELS = {
    TargetClass.GREEN_SUPPLY: "green",
    TargetClass.BLACK_CORE: "black",
    TargetClass.ORANGE_INJURED: "orange",
    TargetClass.BLUE_DANGER: "blue",
}


def _cargo_text(classes: tuple[TargetClass, ...],
                present: frozenset[TargetClass] = frozenset()) -> str:
    counts = Counter(classes)
    items = [
        f"{label}={counts[kind] or '?'}"
        for kind, label in _CLASS_LABELS.items()
        if counts[kind] or kind in present
    ]
    return "  ".join(items) if items else "empty"


def render_near_camera_preview(
    image_bgr: np.ndarray,
    observation: NearCameraObservation | None,
    *,
    match_cargo: tuple[TargetClass, ...] | None = None,
) -> np.ndarray:
    """Render cargo on a copy of the raw image without retaining frame state."""
    if observation is None:
        image = image_bgr.copy()
        frame_line = "FRAME CARGO: unavailable"
    else:
        image = render_near_camera_observation(image_bgr, observation)
        cargo = observe_near_cargo(observation)
        status = "" if cargo.count_resolved else " (uncertain)"
        frame_line = f"FRAME CARGO{status}: {_cargo_text(cargo.classes, cargo.present_classes)}"

    lines = (frame_line,) if match_cargo is None else (
        f"MATCH LOAD: {_cargo_text(match_cargo)}", frame_line,
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 1
    sizes = [cv2.getTextSize(line, font, scale, thickness) for line in lines]
    width = max(size[0][0] for size in sizes)
    step = max(size[0][1] + size[1] for size in sizes) + 8
    x = 12
    top = image.shape[0] - step * len(lines) - 12
    cv2.rectangle(image, (x, top), (x + width + 16, image.shape[0] - 8), (20, 20, 20), cv2.FILLED)
    for i, line in enumerate(lines):
        cv2.putText(image, line, (x + 8, top + (i + 1) * step - 8),
                    font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return image
