"""Blue evidence is checked against the current installation and overlap threshold."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rescue_vision.app.match import MatchState
from rescue_vision.app.near_gripper import (
    legal_observed_cargo, near_cargo_violation, observe_near_cargo,
)
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, O, near
from test_near_camera_20261118 import historical_profile


PROFILE = Path(__file__).resolve().parents[1] / 'configs/near_camera.white_board.yaml'
# Simplified RawPixel contours from harmless 2221 manual frames 2 and 4.
# No photos are required by automated tests; these only exercise geometry.
MOUTH_CONTOURS = (
    ((258, 0), (271, 187), (307, 190), (415, 175), (430, 183), (425, 197),
     (398, 211), (378, 210), (371, 219), (452, 211), (463, 160), (446, 0)),
    ((399, 0), (350, 144), (354, 163), (385, 163), (410, 172), (420, 185),
     (439, 182), (439, 200), (422, 198), (403, 208), (466, 228), (473, 220),
     (511, 240), (535, 208), (590, 28), (511, 0)),
)


@pytest.mark.parametrize('contour,shift_v,half', [
    (MOUTH_CONTOURS[0], 0, True), (MOUTH_CONTOURS[1], 0, True),
    (MOUTH_CONTOURS[0], 100, False), (MOUTH_CONTOURS[1], 100, False),
])
def test_historical_mouth_shapes_are_checked_against_retraced_envelope(contour, shift_v, half):
    config = historical_profile()
    image = np.full((616, 820, 3), 245, np.uint8)
    cv2.fillPoly(image, [np.int32(contour) + (0, shift_v)], (245, 90, 0))
    cv2.rectangle(image, (330, 360), (500, 470), (0, 120, 245), -1)
    observation = NearCameraDetector(config).detect(CameraFrame(1, 100, image))
    assert observation.blue_min_closed_overlap_fraction == config.blue_min_closed_overlap_fraction == .05
    assert observation.danger_present and B in observation.present_classes
    blue = next(t for t in observation.targets if t.appearance_class is B)
    # These October 17 pixel silhouettes now cross the higher November 18
    # envelope. Their former "outside" labels do not transfer to this install.
    assert blue.closed_overlap_fraction >= .05
    # Color covering the new closed tips establishes occlusion even when no
    # distal arm candidate survives; straddling silhouettes retain half evidence.
    assert blue.half_clamped is half
    cargo = observe_near_cargo(observation)
    assert B in cargo.present_classes
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) == 'near_cargo_blue_danger'
    assert legal_observed_cargo(observation, first_delivery=False, capacity=3) == ()


@pytest.mark.parametrize('overlap,danger', [(0., False), (.00238, False), (.00848, False),
                                          (.04999, False), (.05, True), (.1, True), (1., True)])
@pytest.mark.parametrize('enabled', [False, True])
def test_blue_occupied_area_boundary_ignores_count_quality_and_load_check_switch(overlap, danger, enabled):
    observation = near(900, (O, B))
    observation = replace(observation, targets=(observation.targets[0], replace(observation.targets[1],
        inside_closed_gripper=overlap >= .60, closed_overlap_fraction=overlap,
        instances_resolved=False, quality=('unresolved_contact', 'partial_shape'))))
    cargo = observe_near_cargo(observation)
    assert (B in cargo.present_classes) is danger
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3,
        load_violation_checks_enabled=enabled) == ('near_cargo_blue_danger' if danger else None)


def test_blue_overlap_threshold_comes_from_observation():
    observation = replace(near(900, (B,)), blue_min_closed_overlap_fraction=.12)
    observation = replace(observation, targets=(replace(observation.targets[0],
        inside_closed_gripper=False, closed_overlap_fraction=.1),))
    assert not observe_near_cargo(observation).present_classes
    assert B in observe_near_cargo(replace(observation, blue_min_closed_overlap_fraction=.05)).present_classes


@pytest.mark.parametrize('value', [0, 1, True, -.1])
def test_profile_rejects_invalid_blue_overlap(value, tmp_path):
    data = yaml.safe_load(PROFILE.read_text())
    data['blue_min_closed_overlap_fraction'] = value
    path = tmp_path / 'near.yaml'
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='blue_min_closed_overlap_fraction'):
        load_near_camera_detector_config(path)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('carried', [G, O])
def test_slow_mouth_blue_frames_keep_transport_moving_until_actual_intrusion(
    poll_ms, delay_ms, period_ms, carried,
):
    flow = closed_transport()
    flow._greedy_active = False
    flow._transport_target_classes = (carried,)
    old = near(600, (carried, B), capture_ms=450)
    flow.step(600_000_000, perception=None, near_observation=old,
        heading_rad=0., cumulative_distance_m=0.)
    assert flow.state is not MatchState.MISGRASP_OPEN
    latest = None
    next_frame_ms = 700 + delay_ms
    frames = 0
    moved = False
    for ms in range(700, 2600, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= next_frame_ms:
            latest = near(ms, (carried, B), capture_ms=ms-delay_ms)
            latest = replace(latest, targets=(latest.targets[0], replace(latest.targets[1],
                inside_closed_gripper=False, closed_overlap_fraction=.00848 if frames % 2 else .00238)))
            if frames % 2:
                outside = near(ms, (G, B), inside=False, enclosed=False, capture_ms=ms-delay_ms)
                latest = replace(latest, targets=latest.targets + outside.targets)
            frames += 1
            next_frame_ms += period_ms
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=0.,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST}
        if latest is not None:
            moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    assert moved and frames >= 3
    intrusion = near(2600, (carried, B), capture_ms=2600-delay_ms)
    intrusion = replace(intrusion, targets=(intrusion.targets[0], replace(intrusion.targets[1],
        inside_closed_gripper=False, closed_overlap_fraction=.1)))
    decision = flow.step(2_600_000_000, perception=None, near_observation=intrusion,
        heading_rad=0., cumulative_distance_m=0.,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert 'near_cargo_blue_danger' in decision.reason
