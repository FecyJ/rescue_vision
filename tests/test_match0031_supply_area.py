"""Keep the logged three-green load below the configured capacity boundary."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.app.near_gripper import near_cargo_violation, observe_near_cargo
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


@pytest.mark.parametrize("kind", [G, K])
@pytest.mark.parametrize("ratio,count", [(1.20, 1), (1.2001, 2), (2.20, 2),
    (2.2001, 3), (3.111325431146232, 3), (3.1248172230345643, 3),
    (3.20, 3), (3.2001, 4)])
def test_twenty_percent_boundary_and_logged_three_supplies(kind, ratio, count):
    cargo = observe_near_cargo(area_observation(700, kind, ratio))
    assert cargo.classes == (kind,) * count
    assert not cargo.count_resolved
    violation = near_cargo_violation(cargo, first_delivery=False, capacity=3)
    assert (violation is None) == (count <= 3)


def test_production_profile_uses_twenty_percent():
    config = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    assert config.supply_area_rounding_tolerance_ratio == .20


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_logged_area_jitter_keeps_three_green_transport_moving(poll_ms, delay_ms, period_ms):
    flow = confirmed_supplies((G, G, G))
    flow._greedy_active = False
    latest = flow._latest_near_observation
    distance = speed = 0.
    moved = False
    for ms in range(700, 2800, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 10000)))
        if ms >= 700 + delay_ms and (ms - 700 - delay_ms) % period_ms == 0:
            ratio = 3.111325431146232 if ms // period_ms % 2 else 3.1248172230345643
            latest = area_observation(ms, G, ratio, ms - delay_ms)
            if ms // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (O, B),
                    inside=False, enclosed=False, capture_ms=ms - delay_ms).targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
        assert flow._transport_target_classes == (G, G, G)
        speed = decision.linear_velocity_m_s
        moved |= bool(speed or decision.angular_velocity_rad_s)
    assert moved
