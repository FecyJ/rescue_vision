"""Compact contact groups and partial post-pickup views must not reopen capacity."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupResult, GripperWidthPickupState
from rescue_vision.app.match import MatchState
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector, _split_touching
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, K, O, near


def test_compact_notched_group_without_a_seam_is_not_one_resolved_cube():
    profile = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    image = np.full((616, 820, 3), 245, np.uint8)
    cv2.rectangle(image, (300, 300), (500, 450), (0, 245, 0), -1)
    cv2.rectangle(image, (300, 300), (450, 500), (0, 245, 0), -1)
    result = NearCameraDetector(profile).detect(CameraFrame(1, 0, image))
    assert len(result.targets) == 1
    assert not result.targets[0].instances_resolved
    assert 'unresolved_contact' in result.targets[0].quality


def test_five_cube_contact_seeds_use_single_cube_scale():
    profile = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    image = np.full((616, 820, 3), 245, np.uint8)
    mask = np.zeros((616, 820), np.uint8)
    for (x, y), value in zip([(300, 100), (300, 250), (300, 400), (150, 250), (450, 250)],
                              [245, 215, 185, 155, 125]):
        cv2.rectangle(image, (x, y), (x+150, y+150), (0, value, 0), -1)
        cv2.rectangle(mask, (x, y), (x+150, y+150), 255, -1)
    contour = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    parts, resolved = _split_touching(image, mask, contour, profile,
        retain_color_area=True, single_area_px=profile.green_single_area_px)
    assert resolved and len(parts) == 5


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('observed', [(), (G,), (G, G)])
def test_completed_two_green_supplement_keeps_black_and_consumed_capacity(
    poll_ms, delay_ms, period_ms, observed,
):
    flow = closed_transport()
    flow._transport_target_classes = (K,)
    flow._supply_cargo_peak.retain((K,))
    flow._greedy_active = True
    pickup = flow._near_field_pickup
    pickup.result = GripperWidthPickupResult((1, 9), (G.value, G.value), 600_000_000,
        pickup.closed_angles, observed_classes=observed, observed_count_resolved=bool(observed))
    pickup.state = GripperWidthPickupState.COMPLETE
    flow._near_field_session_id = 15
    d = flow._near_field_decision(600_000_000, pickup._decision(600_000_000, 'complete', brake=True))
    assert d.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert flow._transport_target_classes == (K, G, G)
    assert flow._near_cargo_count_uncertain
    assert len(flow._supply_cargo_peak.classes) < 3  # Expectation is not a measured load.
    latest = None
    speed = distance = 0.
    moved = False
    for ms in range(700, 3000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,
                count=10000+round(distance*10000)))
        if ms >= 700+delay_ms and (ms-700-delay_ms) % period_ms == 0:
            latest = near(ms, (G,) if ms//period_ms % 2 else (G, G), capture_ms=ms-delay_ms)
            if ms//period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (O, B),
                    inside=False, enclosed=False, capture_ms=ms-delay_ms).targets)
        d = flow.step(ms*1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert flow.carried_target_count == 3
        assert not flow._can_greedy_pickup()
        assert d.state not in {MatchState.MISGRASP_OPEN, MatchState.TRANSPORT_GREEDY_SCAN,
                              MatchState.TRANSPORT_NEAR_FIELD_GRASP}
        moved |= bool(d.linear_velocity_m_s or d.angular_velocity_rad_s)
        speed = d.linear_velocity_m_s
    assert moved
