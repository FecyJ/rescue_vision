"""Keep the logged three-green load below the configured capacity boundary."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import (
    half_clamped_adjustment,
    legal_observed_cargo,
    near_cargo_violation,
    observe_near_cargo,
)
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from test_closed_supply_recovery import confirmed_supplies
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, K, O, near


def area_observation(now_ms, kind, ratio, capture_ms=None):
    evidence = near(now_ms, (kind,), capture_ms=capture_ms)
    single = evidence.single_supply_area_px[0 if kind is G else 1]
    return replace(evidence, targets=(replace(evidence.targets[0],
        visible_area_px=single * ratio, instances_resolved=False,
        quality=("roi_clipped", "unresolved_contact")),))


@pytest.mark.parametrize("kind,ratio,count", [
    (kind, ratio, count) for kind in (G, K) for ratio, count in (
        (1.20, 1), (1.2001, 2), (2.20, 2), (3.111325431146232, 3),
        (3.1248172230345643, 3), (3.20, 3))
] + [(G, 2.2001, 2), (K, 2.2001, 3)])
def test_twenty_percent_boundary_and_logged_three_supplies(kind, ratio, count):
    cargo = observe_near_cargo(area_observation(700, kind, ratio))
    assert cargo.classes == (kind,) * count
    assert not cargo.count_resolved
    violation = near_cargo_violation(cargo, first_delivery=False, capacity=3)
    assert (violation is None) == (count <= 3)


def test_production_profile_uses_twenty_percent():
    config = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    assert config.supply_area_rounding_tolerance_ratio == .20


@pytest.mark.parametrize("ratio,green_count", [
    (2.20, 2), (2.2001, 2), (2.3780086903317468, 2),
    (2.4499, 2), (2.45, 2), (2.4501, 3), (3., 3),
])
def test_two_green_one_black_capacity_boundary(ratio, green_count):
    observation = area_observation(900, G, ratio, capture_ms=650)
    black = near(900, (K,), capture_ms=650).targets[0]
    observation = replace(observation, targets=observation.targets + (
        replace(black, visible_area_px=observation.single_supply_area_px[1] * .6698862522063149),))
    cargo = observe_near_cargo(observation)
    assert cargo.classes == (G,) * green_count + (K,)
    assert not cargo.count_resolved
    violation = near_cargo_violation(cargo, first_delivery=False, capacity=3)
    assert violation == (None if green_count == 2 else "near_cargo_capacity_exceeded:4>3")
    flow = confirmed_supplies((G, G, K))
    decision = flow.step(900_000_000, perception=None, near_observation=observation,
        heading_rad=0., cumulative_distance_m=.01)
    assert (decision.state is MatchState.MISGRASP_OPEN) == (green_count == 3)
    assert decision.gripper_posture is (
        GripperPosture.CLOSED if green_count == 2 else GripperPosture.OPEN)


@pytest.mark.parametrize("kind,ratio,count", [
    (G, 3.2001, 3), (G, 3.2388181978450468, 3), (G, 3.4999, 3),
    (G, 3.5, 3), (G, 3.5001, 3), (G, 3.6999, 3),
    (G, 3.7, 4), (G, 3.7001, 4), (G, 4., 4),
    (K, 3.2001, 4), (K, 3.2388181978450468, 4),
])
def test_green_three_to_four_boundary_and_black_tolerance(kind, ratio, count):
    observation = area_observation(700, kind, ratio)
    observation = replace(observation, targets=(replace(observation.targets[0],
        instances_resolved=True, quality=("roi_clipped",), half_clamped=True),))
    cargo = observe_near_cargo(observation)
    assert cargo.classes == (kind,) * count
    assert cargo.count_resolved
    assert legal_observed_cargo(observation, first_delivery=False, capacity=3) == (
        (kind,) * count if count <= 3 else ())
    assert half_clamped_adjustment(observation, first_delivery=False, capacity=3) == (
        .03 if count <= 3 else -.06)
    violation = near_cargo_violation(cargo, first_delivery=False, capacity=3)
    assert violation == (None if count <= 3 else "near_cargo_capacity_exceeded:4>3")


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("classes,ratios", [
    ((G, G, G), (3.2388181978450468, 3.6999)),
    ((G, G, K), (2.3780086903317468, 2.45)),
])
def test_logged_area_jitter_keeps_legal_supply_transport_moving(poll_ms, delay_ms, period_ms, classes, ratios):
    flow = confirmed_supplies(classes)
    flow._greedy_active = False
    latest = flow._latest_near_observation
    distance = speed = 0.
    moved = False
    frames_seen = 0
    for ms in range(700, 2800, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 10000)))
        if ms >= 700 + delay_ms and (ms - 700 - delay_ms) % period_ms == 0:
            ratio = ratios[ms // period_ms % 2]
            latest = area_observation(ms, G, ratio, ms - delay_ms)
            latest = replace(latest, targets=(replace(latest.targets[0],
                instances_resolved=True, quality=("roi_clipped",)),))
            if K in classes:
                latest = replace(latest, targets=latest.targets + near(ms, (K,),
                    capture_ms=ms - delay_ms).targets)
            frames_seen += 1
            if ms // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (O, B),
                    inside=False, enclosed=False, capture_ms=ms - delay_ms).targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert flow._transport_target_classes == classes
        speed = decision.linear_velocity_m_s
        moved |= frames_seen > 0 and bool(speed or decision.angular_velocity_rad_s)
    assert frames_seen >= 3 and moved


@pytest.mark.parametrize("ratio,extra,reason", [
    (3.7, (), "capacity_exceeded"), (4., (), "capacity_exceeded"),
    (3.2388181978450468, (B,), "blue_danger"),
    (3.2388181978450468, (K,), "capacity_exceeded"),
    (3.2388181978450468, (O,), "capacity_exceeded"),
])
def test_green_patch_keeps_transport_rule_violations_active(ratio, extra, reason):
    # Established black cargo is not filtered as a new green-load shadow.
    flow = confirmed_supplies((G, G, K) if K in extra else (G, G, G))
    observation = area_observation(900, G, ratio, capture_ms=650)
    observation = replace(observation,
        targets=observation.targets + near(900, extra, capture_ms=650).targets)
    decision = flow.step(900_000_000, perception=None, near_observation=observation,
        heading_rad=0., cumulative_distance_m=.01)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert decision.gripper_posture is GripperPosture.OPEN
    assert reason in decision.reason
