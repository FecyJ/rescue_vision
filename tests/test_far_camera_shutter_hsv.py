"""Saved surface and reflected-background colors exercise production ROI masks."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from rescue_vision.config import load_runtime_config
from rescue_vision.perception.color_segmentation import _clean_mask, segment_bgr_roi_colors
from rescue_vision.perception.types import TargetClass, UndistortedBoundingBox


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = json.loads(
    (ROOT / "manual_tests/fixtures/far_camera_hsv_20261015.json").read_text()
)["samples"]


@pytest.mark.parametrize("profile", [
    "runtime.match.yaml", "runtime.strategy.yaml", "runtime.example.yaml",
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


@pytest.mark.parametrize("kernel_size, opens, closes", [(3, 1, 0), (3, 0, 2), (5, 2, 3), (1, 0, 0)])
@pytest.mark.parametrize("border", [False, True])
@pytest.mark.parametrize("minimum_fraction", [0.0, 0.008])
def test_cropped_morphology_matches_full_roi(kernel_size, opens, closes, border, minimum_fraction):
    config = replace(load_runtime_config(ROOT / "configs/runtime.match.yaml").perception.color_classifier,
                     morphology_kernel_size=kernel_size, open_iterations=opens,
                     close_iterations=closes, min_component_area_fraction=minimum_fraction)
    mask = np.zeros((120, 170), dtype=np.uint8)
    y, x = (0, 153) if border else (48, 66)
    mask[y:y + 17, x:x + 17] = 255
    mask[y + 7:y + 9, x + 7:x + 11] = 0
    mask[y + 19:y + 21, x + 4:x + 6] = 255
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    expected = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=opens)
    expected = cv2.morphologyEx(expected, cv2.MORPH_CLOSE, kernel, iterations=closes)
    minimum_area = max(1, math.ceil(minimum_fraction * mask.size))
    if minimum_area > 1:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(expected, connectivity=8)
        keep = np.zeros(count, dtype=np.uint8)
        keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= minimum_area) * 255
        expected = keep[labels]
    assert np.array_equal(_clean_mask(mask, config), expected)
    assert not np.any(_clean_mask(np.zeros_like(mask), config))
