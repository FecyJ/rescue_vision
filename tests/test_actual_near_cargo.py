from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.match import MatchState
from test_gripper_width_sequence import motion_sample, start
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


def closed_transport():
    from rescue_vision.app.gripper_width_sequence import GripperWidthPickupResult
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = True
    flow._transport_target_classes = (G,)
    flow._cargo_capture_floor_ns = 500_000_000
    flow._begin_safe_zone_acquisition(0)
    pickup = flow._near_field_pickup
    plan = selector().select((target(1),)).plan
    start(pickup, plan)
    pickup.state = State.VERIFY_CARGO
    pickup._phase_ns = 500_000_000
    pickup.result = GripperWidthPickupResult(plan.member_ids, (G.value,), 500_000_000, pickup.closed_angles)
    flow._greedy_active = True
    return flow


@pytest.mark.parametrize("actual", [(G, G, K), (K,), (O,)])
@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_failed_entry_accepts_legal_actual_load_without_plan_equality(actual, poll_ms, delay_ms, period_ms):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = True
    flow.near_camera_control = True
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select((target(1, y=-25), target(2, y=25))).plan
    start(pickup, plan)
    latest = None
    closed_ms = None
    for ms in range(poll_ms, 5500, poll_ms):
        distance = min(ms * .0003, plan.forward_distance_mm / 1000)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=round(distance * 10000)))
        if pickup.state is State.VERIFY_CARGO:
            closed_ms = closed_ms or ms
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            captured = ms - delay_ms
            latest = near(ms, actual if closed_ms is not None and captured >= closed_ms else (), capture_ms=captured)
            if captured // period_ms % 2:
                outside = near(ms, (B, O), inside=False, enclosed=False, capture_ms=captured)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
                             heading_rad=0.0, cumulative_distance_m=distance)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.SEARCH_CLUSTER}
        if pickup.result is not None and pickup.result.capture_confirmed:
            assert pickup.result.capture_confirmed and pickup.result.observed_classes == actual
            assert flow._transport_target_classes == actual and flow.carried_target_count == len(actual)
            assert pickup.result.member_ids == plan.member_ids  # Extra near objects have no invented main IDs.
            if actual == (O,):
                assert flow._safe_zone_transport_endpoint() == flow.config.safe_zone_injured_target_field
            if actual == (G, G, K):
                assert not flow._can_greedy_pickup()
                assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
            assert ms < 5000
            break
    else:
        pytest.fail("Legal actual load never advances")


@pytest.mark.parametrize("actual", [(G, G, K), (K,), (O,)])
def test_moving_transport_reconciles_actual_count_and_destination(actual):
    flow = closed_transport()
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._safe_zone_phase = "align_d1_line"
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow.observe_grasp_motion(replace(motion_sample(600_000_000), gyro_z_urad_s=300000))
    decision = flow.step(600_000_000, perception=None, near_observation=near(600, actual, capture_ms=550),
                         heading_rad=.1, cumulative_distance_m=.01,
                         left_speed_feedback_m_s=-.01, right_speed_feedback_m_s=.01)
    assert decision.state is not MatchState.MISGRASP_OPEN
    assert flow._transport_target_classes == actual
    assert flow.near_field_result.capture_confirmed
    if actual in {(G, G, K), (O,)}:
        assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        assert not flow._can_greedy_pickup()


@pytest.mark.parametrize("actual", [(G, B), (G, G, G, K), (O, G), (O, O)])
def test_actual_rule_violations_still_release(actual):
    flow = closed_transport()
    decision = flow.step(600_000_000, perception=None, near_observation=near(600, actual),
                         heading_rad=0.0, cumulative_distance_m=.01,
                         left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.MISGRASP_OPEN


def test_pre_close_is_rejected_but_unresolved_supply_area_confirms_actual_load():
    flow = closed_transport()
    old = near(600, (G, G, K), capture_ms=450)
    flow.step(600_000_000, perception=None, near_observation=old, heading_rad=0.0, cumulative_distance_m=.01)
    assert flow._transport_target_classes == (G,)
    unresolved = near(650, (G, K), capture_ms=550)
    unresolved = replace(unresolved, targets=tuple(replace(t, instances_resolved=False,
                        quality=("unresolved_contact",)) for t in unresolved.targets))
    flow.step(650_000_000, perception=None, near_observation=unresolved, heading_rad=0.0, cumulative_distance_m=.01)
    assert flow._transport_target_classes == (G, K)
    assert flow.near_field_result.capture_confirmed


@pytest.mark.parametrize("state", [MatchState.SEARCH_CLUSTER, MatchState.RELOCATE_FORWARD,
                                   MatchState.BREAKUP_SETTLE])
@pytest.mark.parametrize("actual", [(G, K), (O,), (G, B)])
def test_global_closed_cargo_check_in_other_flows(state, actual):
    flow = _sequence(transports=1)
    flow._started = True
    flow.state = state
    flow._return_phase = "idle"
    decision = flow.step(600_000_000, perception=None, near_observation=near(600, actual),
                         heading_rad=0.0, cumulative_distance_m=0.0)
    if B in actual:
        assert decision.state is MatchState.MISGRASP_OPEN
    else:
        assert flow._transport_target_classes == actual
        assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE


def test_global_recheck_does_not_reuse_pre_close_frame_after_release():
    from rescue_vision.app.match import GripperPosture

    flow = _sequence(transports=1)
    flow._started = True
    flow.state = MatchState.SEARCH_CLUSTER
    flow._decision(100_000_000, 0, 0, "open", posture=GripperPosture.OPEN)
    flow._decision(200_000_000, 0, 0, "close", posture=GripperPosture.CLOSED)
    floor = flow._near_gripper_closed_floor_ns
    old = near(floor // 1_000_000 + 100, (B,), capture_ms=250)
    decision = flow.step(old.published_timestamp_ns, perception=None, near_observation=old,
                         heading_rad=0.0, cumulative_distance_m=0.0)
    assert decision.state is not MatchState.MISGRASP_OPEN
