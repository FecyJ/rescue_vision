from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from rescue_vision.app.near_gripper import near_cargo_presence_targets
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception.types import TargetClass


PROFILE = Path(__file__).resolve().parents[1] / "configs/near_camera.white_board.yaml"


@pytest.mark.parametrize(
    "top_left,bottom_right,inside",
    [
        ((287, 258), (349, 303), True),  # Current front interior.
        ((65, 185), (110, 230), False),  # Beyond the current left wall.
        ((700, 220), (735, 250), False),  # Beyond the current right wall.
        ((350, 370), (450, 470), True),  # Rear cargo region remains usable.
    ],
)
def test_retraced_closed_envelope_assigns_cargo_by_visible_walls(top_left, bottom_right, inside):
    config = load_near_camera_detector_config(PROFILE)
    image = np.full((616, 820, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, top_left, bottom_right, (0, 245, 0), -1)
    result = NearCameraDetector(config).detect(CameraFrame(21, 1_000_000, image))
    targets = [t for t in result.targets if t.appearance_class is TargetClass.GREEN_SUPPLY]
    assert len(targets) == 1
    assert targets[0].inside_closed_gripper is inside
    assert result.coordinate_system == "raw_pixel"
    assert result.captured_timestamp_ns == 1_000_000


@pytest.mark.parametrize("mode", ["hsv", "model"])
def test_retraced_envelope_includes_front_interior_and_excludes_right_arm(mode):
    config = load_near_camera_detector_config(PROFILE)
    image = np.full((616, 820, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, (371, 176), (398, 223), (0, 245, 0), -1)
    cv2.rectangle(image, (551, 345), (590, 373), (255, 145, 0), -1)
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    labels[176:224, 371:399] = 1
    labels[345:374, 551:591] = 4
    seam = np.zeros_like(labels, dtype=np.float32)
    segment = (lambda _: (labels, seam)) if mode == "model" else None
    result = NearCameraDetector(config, segment=segment).detect(CameraFrame(21, 1_000_000, image))
    targets = {target.appearance_class: target for target in result.targets}
    green = targets[TargetClass.GREEN_SUPPLY]
    blue = targets[TargetClass.BLUE_DANGER]
    assert green.inside_closed_gripper
    assert blue.closed_overlap_fraction < config.blue_min_closed_overlap_fraction
    assert near_cargo_presence_targets(result) == (green,)


def test_retraced_envelope_retains_closed_geometry_when_tips_are_hidden():
    config = load_near_camera_detector_config(PROFILE)
    result = NearCameraDetector(config).detect(
        CameraFrame(21, 1_000_000, np.full((616, 820, 3), 245, dtype=np.uint8))
    )
    assert result.left_tip is None and result.right_tip is None
    assert result.gripper_polygon == ()
    left_tip, right_tip = result.closure_polygon[0], result.closure_polygon[-1]
    assert (left_tip.u, left_tip.v) == pytest.approx((397, 155), abs=1)
    assert (right_tip.u, right_tip.v) == pytest.approx((407, 160), abs=1)
    assert max(p.v for p in result.closure_polygon) == pytest.approx(615, abs=1)


@pytest.mark.parametrize("bottom,strict", [(184, False), (232, True)])
def test_template_crossing_requires_rear_support_for_initial_adjustment(bottom, strict):
    from rescue_vision.app.near_gripper import recheck_half_clamp, usable_half_clamped_targets

    config = load_near_camera_detector_config(PROFILE)
    image = np.full((616, 820, 3), 245, dtype=np.uint8)
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    seam = np.zeros_like(labels, dtype=np.float32)
    detector = NearCameraDetector(config, segment=lambda _: (labels, seam))
    labels[:233, 290:510] = 4
    reference = detector.detect(CameraFrame(1, 100, image))
    labels[bottom+1:] = 0
    obs = detector.detect(CameraFrame(2, 200, image))
    target, = obs.targets
    assert target.half_clamp_boundary_source == "closed_profile_occluded"
    assert (target.tip_rear_fraction >= .20) is strict
    assert bool(usable_half_clamped_targets(obs)) is strict
    assert target.template_half_clamp_recheck is not strict
    verified, status = recheck_half_clamp(obs, reference, classes=(TargetClass.BLUE_DANGER,))
    assert status == "supported"
    assert usable_half_clamped_targets(verified)
