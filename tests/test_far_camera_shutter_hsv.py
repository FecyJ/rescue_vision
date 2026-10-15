"""Saved surface and reflected-background colors exercise production ROI masks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rescue_vision.config import load_runtime_config
from rescue_vision.perception.color_segmentation import segment_bgr_roi_colors
from rescue_vision.perception.types import TargetClass, UndistortedBoundingBox


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = json.loads(
    (ROOT / "manual_tests/fixtures/far_camera_hsv_20261015.json").read_text()
)["samples"]


@pytest.mark.parametrize("profile", [
    "runtime.match.yaml", "runtime.match_nb.yaml", "runtime.cc.yaml",
    "runtime.strategy.yaml", "runtime.example.yaml",
])
@pytest.mark.parametrize("target_class", list(TargetClass))
def test_measured_faces_keep_geometry_without_reflected_background(profile, target_class):
    config = load_runtime_config(ROOT / "configs" / profile).perception.color_classifier
    samples = [item for item in SAMPLES if item["target_class"] == target_class.value]
    # Each measured median fills a separate tile. A white border keeps morphology
    # from connecting background samples to neighboring real target surfaces.
    image = np.full((32, len(samples) * 32, 3), 220, dtype=np.uint8)
    for index, sample in enumerate(samples):
        image[8:24, index * 32 + 8:index * 32 + 24] = sample["median_bgr_5x5"]
    result = segment_bgr_roi_colors(
        image, UndistortedBoundingBox(0, 0, image.shape[1], image.shape[0]),
        config, target_class=target_class,
    )
    for index, sample in enumerate(samples):
        center_mask = result.mask[12:20, index * 32 + 12:index * 32 + 20]
        assert np.all(center_mask == (255 if sample["foreground"] else 0)), sample
    assert result.candidate_class is target_class
