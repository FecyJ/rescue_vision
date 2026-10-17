"""Black specks, closed injured transport and always-on empty reference."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import (
    EmptyCargoConfirmation, SupplyCargoPeak, closure_ready, half_clamped_adjustment,
    legal_observed_cargo, near_cargo_violation, observe_near_cargo,
)
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_near_camera_detection import blank
from test_near_gripper_control import B, G, K, O, near


def black_area(observation, ratio, *, quality=()):
    return replace(observation, targets=tuple(
        replace(t, visible_area_px=ratio * observation.single_supply_area_px[1],
                instances_resolved=False, quality=quality)
        if t.appearance_class is K else t for t in observation.targets))


@pytest.mark.parametrize("ratio,count", [(0., 0), (.1093333333, 0), (.30, 0), (.60, 0), (.60001, 0), (.30001, 0), (1., 1), (1.26, 1), (.79999, 0), (.8, 1), (1.8, 2)])
def test_black_count_rounds_remainder_up_at_eighty_percent(ratio, count):
    observation = black_area(near(700, (K,)), ratio)
    cargo = observe_near_cargo(observation)
    assert cargo.supply_area_ratios[1] == pytest.approx(ratio)
    assert cargo.classes == (K,) * count
    assert cargo.present_classes == {K}
    assert cargo.count_resolved is bool(count)
    assert near_cargo_violation(cargo, first_delivery=True, capacity=3) == (
        "near_cargo_first_delivery_requires_single_green")


@pytest.mark.parametrize("kind", [G, O])
def test_small_black_preserves_presence_without_confirming_quantity(kind):
    observation = black_area(near(700, (kind, K)), .30, quality=("occluded_or_irregular",))
    assert not observe_near_cargo(observation).count_resolved
    assert not legal_observed_cargo(observation, first_delivery=kind is G, capacity=3)
    assert closure_ready(observation, (kind,)) is (kind is G)
    assert len(observation.targets) == 2  # Original detector evidence stays intact.


@pytest.mark.parametrize("ratio,count", [(.26, 0), (.27, 1)])
def test_black_fragments_are_summed_before_the_first_count_threshold(ratio, count):
    observation = black_area(near(700, (K, K, K)), ratio)
    assert observe_near_cargo(observation).classes == (K,) * count


def test_small_black_half_clamp_is_not_an_object_and_does_not_hide_blue():
    observation = black_area(near(700, (K,)), .30)
    observation = replace(observation, targets=tuple(replace(t, half_clamped=True) for t in observation.targets))
    assert half_clamped_adjustment(observation, first_delivery=False, capacity=3) is None
    dangerous = replace(observation, targets=observation.targets + near(700, (B,)).targets)
    assert near_cargo_violation(observe_near_cargo(dangerous), first_delivery=False, capacity=3) == "near_cargo_blue_danger"


def test_small_black_presence_prevents_false_empty_confirmation():
    confirmation = EmptyCargoConfirmation()
    for index, ms in enumerate((700, 1000, 1300), 1):
        assert confirmation.observe(black_area(near(ms, (K,)), .30), ms * 1_000_000,
            floor_ns=500_000_000, max_age_ns=1_200_000_000) is False


def test_black_threshold_is_read_from_observation():
    observation = replace(black_area(near(700, (K,)), .4), supply_count_round_up_fraction=.5)
    assert observe_near_cargo(observation).classes == ()


def test_single_injured_filter_retains_blue_and_multiple_injured():
    peak = SupplyCargoPeak()
    observation = near(700, (O, K, O, B))
    filtered = peak.filter_unexpected_black(observation, carried_classes=(O,))
    assert filtered is observation
    assert tuple(t.appearance_class for t in filtered.targets) == (O, K, O, B)
    assert peak.filter_unexpected_black(observation, carried_classes=()) is observation


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_single_injured_rejects_delayed_black_presence(poll_ms, delay_ms, period_ms):
    flow = closed_transport()
    flow._greedy_active = False
    flow._transport_target_classes = (O,)
    latest = None
    speed = distance = 0.
    moved = black_seen = False
    next_capture_ms = 700
    for ms in range(700, 3000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 10000)))
        if ms >= next_capture_ms + delay_ms:
            classes = (O, K) if next_capture_ms // period_ms % 2 else (O,)
            latest = near(ms, classes, capture_ms=next_capture_ms)
            outside = near(ms, (B, G), inside=False, enclosed=False, capture_ms=next_capture_ms)
            latest = replace(latest, targets=latest.targets + outside.targets)
            next_capture_ms += period_ms
            black_seen |= K in classes
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if decision.state is MatchState.MISGRASP_OPEN:
            assert black_seen and "injured_mixed" in decision.reason
            break
        assert flow._transport_target_classes == (O,)
        speed = decision.linear_velocity_m_s
    else:
        pytest.fail("Black mixing evidence was discarded during single-injured transport")


@pytest.mark.parametrize("classes,reason", [((O, B), "blue_danger"), ((O, O), "injured"), ((O, G), "injured")])
def test_single_injured_still_rejects_real_conflicts(classes, reason):
    flow = closed_transport()
    flow._greedy_active = False
    flow._transport_target_classes = (O,)
    flow._latest_near_observation = near(700, classes)
    assert reason in flow._near_cargo_conflict(700_000_000)


def test_new_pickup_and_open_gripper_do_not_filter_real_black():
    flow = closed_transport()
    flow._transport_target_classes = (O,)
    flow._latest_near_observation = near(700, (O, K))
    flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert flow._near_cargo_observation() is flow._latest_near_observation
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._decision(700_000_000, 0., 0., "open", posture=GripperPosture.OPEN)
    assert flow._near_cargo_observation() is flow._latest_near_observation


@pytest.mark.parametrize("cover_white", [False, True])
def test_reference_used_without_any_tips_or_visible_white_board(cover_white):
    profile = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    image = blank()
    cv2.rectangle(image, (1240, 1010), (1340, 1110), (70, 70, 70), -1)
    detector = NearCameraDetector(profile, empty_reference=CameraFrame(1, 100, image.copy()))
    cv2.rectangle(image, (1240, 1010), (1340, 1110), (30, 30, 30), -1)
    if cover_white:
        cv2.rectangle(image, (560, 1100), (1080, 1170), (0, 140, 245), -1)
    result = detector.detect(CameraFrame(2, 200, image))
    assert result.left_tip is None and result.right_tip is None
    assert "body_reference_used" in result.quality
    assert not any(t.appearance_class is K for t in result.targets)
    # A new, darker physical triangle survives the reference subtraction.
    image = image.copy()
    cv2.fillPoly(image, [np.array(((1180, 990), (1080, 1150), (1320, 1150)))], (5, 5, 5))
    result = detector.detect(CameraFrame(3, 300, image))
    assert any(t.appearance_class is K for t in result.targets)
