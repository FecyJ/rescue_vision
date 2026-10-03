from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.match import MatchState
from test_gripper_width_sequence import motion_sample, start
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_touching_actual_supplies_transport_then_resolve_without_release_or_supplement(poll_ms, delay_ms, period_ms):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = True
    flow.near_camera_control = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select((target(1, y=-25), target(2, y=25))).plan
    start(pickup, plan)
    latest = None
    mechanical_ms = pending_ms = None
    for ms in range(poll_ms, 6000, poll_ms):
        distance = min(ms * .0003, plan.forward_distance_mm / 1000)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=round(distance * 10000),
                                                     gyro=300000 if pending_ms is not None else 0))
        if pickup.state is State.VERIFY_CARGO:
            mechanical_ms = mechanical_ms or ms
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture = ms - delay_ms
            if mechanical_ms is not None and capture >= mechanical_ms:
                if capture >= mechanical_ms + 2 * period_ms:
                    latest = near(ms, (G, G, K), capture_ms=capture)
                else:
                    latest = near(ms, (G, K), capture_ms=capture)
                    latest = replace(latest, targets=(replace(latest.targets[0], instances_resolved=False,
                        quality=("unresolved_contact",)), latest.targets[1]))
            else:
                latest = near(ms, (), capture_ms=capture)
            if capture // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (B, O),
                    inside=False, enclosed=False, capture_ms=capture).targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0.0 if pending_ms is None else .1,
                             cumulative_distance_m=distance,
                             left_speed_feedback_m_s=0 if pending_ms is None else -.01,
                             right_speed_feedback_m_s=0 if pending_ms is None else .01)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.SEARCH_CLUSTER}
        if pickup.result is not None and not pickup.result.capture_confirmed:
            pending_ms = pending_ms or ms
            assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
            assert pickup.result.observed_classes == (G, K)
            assert not pickup.result.observed_count_resolved
            assert flow.carried_target_count == 2 and flow._near_cargo_count_uncertain
            assert not flow._can_greedy_pickup()
            assert "cargo_count_uncertain=True" in flow.near_cargo_diagnostic(ms * 1_000_000)
        if pickup.result is not None and pickup.result.capture_confirmed:
            assert pending_ms is not None
            assert pickup.result.observed_count_resolved
            assert flow._transport_target_classes == (G, G, K) and flow.carried_target_count == 3
            assert not flow._near_cargo_count_uncertain and not flow._can_greedy_pickup()
            assert flow._stationary_motion.stationary_since(ms * 1_000_000) is None
            assert flow._cargo_capture_floor_ns == pickup.result.completed_timestamp_ns
            assert ms - pending_ms <= delay_ms + 3 * period_ms
            break
    else:
        pytest.fail("Touching supply load failed to progress and resolve")


def test_measured_near_frame_interval_is_not_clipped_by_observation_age():
    from test_gripper_width_sequence import sequence
    pickup = sequence(near_camera_control=True, max_observation_age_ms=700)
    plan = selector().select((target(1),)).plan
    start(pickup, plan)
    pickup.step(300_000_000, None, cumulative_distance_m=0, near_observation=near(300, (), capture_ms=100))
    pickup.step(700_000_000, None, cumulative_distance_m=0, near_observation=near(700, (), capture_ms=500))
    assert pickup._near_interval_ns == 400_000_000
