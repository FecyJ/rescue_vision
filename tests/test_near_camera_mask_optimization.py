from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.color_segmentation import _class_mask
from rescue_vision.perception.near_camera import _ellipse_rectangles, _grow_color_mask, _open_mask
from rescue_vision.perception.types import TargetClass


PROFILE = Path(__file__).resolve().parents[1] / "configs/near_camera.white_board.yaml"


@pytest.mark.parametrize("diameter", [1, 3, 9, 15, 17])
@pytest.mark.parametrize("layout", ["empty", "full", "sparse", "noise"])
def test_bounded_rectangular_opening_matches_full_ellipse_at_image_edges(diameter, layout):
    mask = np.zeros((96, 128), np.uint8)
    if layout == "full":
        mask[:] = 255
    elif layout == "sparse":
        # Include components touching every image edge and an interior hole.
        for x, y in ((0, 0), (105, 0), (0, 73), (105, 73), (47, 35)):
            cv2.rectangle(mask, (x, y), (x+22, y+22), 255, -1)
        cv2.circle(mask, (58, 46), 4, 0, -1)
    elif layout == "noise":
        mask = np.random.default_rng(82).integers(0, 2, mask.shape, np.uint8)*255
    original = mask.copy()
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    expected = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse)
    actual = _open_mask(mask, _ellipse_rectangles(diameter))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(mask, original)


@pytest.mark.parametrize("kind,hue", [
    (TargetClass.GREEN_SUPPLY, 55),
    (TargetClass.ORANGE_INJURED, 15),
    (TargetClass.BLUE_DANGER, 105),
])
@pytest.mark.parametrize("position", [None, (0, 0), (110, 0), (0, 78), (110, 78), (53, 35)])
def test_color_growth_halo_preserves_shadow_cleanup_and_roi_edges(kind, hue, position):
    config = load_near_camera_detector_config(PROFILE)
    rng = np.random.default_rng(18)
    hsv = np.empty((96, 128, 3), np.uint8)
    hsv[:, :, 0] = hue
    hsv[:, :, 1] = 230
    # Weak colour extends far outside the core and contains cleanup holes.
    hsv[:, :, 2] = rng.integers(20, 65, hsv.shape[:2], np.uint8)
    if position is not None:
        x, y = position
        hsv[y:y+18, x:x+18, 2] = 240
    roi = np.full(hsv.shape[:2], 255, np.uint8)
    roi[40:45, 30:80] = 0
    core = cv2.bitwise_and(_class_mask(hsv, kind, config.colors), roi)
    growth_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*config.growth_radius_px+1,)*2)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.color_close_diameter_px,)*2)
    weak = _class_mask(hsv, kind, config.colors, shadow_min_value=config.shadow_min_value)
    expected = cv2.bitwise_and(weak, cv2.dilate(core, growth_kernel))
    expected = cv2.bitwise_and(cv2.morphologyEx(expected, cv2.MORPH_CLOSE, close_kernel), roi)
    before = hsv.copy(), core.copy(), roi.copy()
    actual = _grow_color_mask(hsv, kind, core, roi, config, growth_kernel, close_kernel)
    np.testing.assert_array_equal(actual, expected)
    for source, saved in zip((hsv, core, roi), before):
        np.testing.assert_array_equal(source, saved)
