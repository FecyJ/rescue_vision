"""A planned three-object pickup may reopen capacity from post-close evidence."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupResult, GripperWidthPickupState
from rescue_vision.app.match import MatchState
from rescue_vision.app.near_gripper import SupplyConfirmationWindow
from test_gripper_width_sequence import motion_sample, start
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


def full_plan_handoff(*, actual=(), carried=(), classes=(G, G, G)):
    flow = _sequence(transports=1, max_observation_age_ms=2000)
    flow.config = replace(flow.config, green_max_age_ms=2000, near_detection_max_wheel_speed_m_s=.5)
    flow._started = flow.near_camera_control = True
    flow._latest_heading_rad = 0.
    flow._transport_target_classes = carried
    flow._supply_cargo_peak.retain(carried)
    flow._greedy_active = bool(carried)
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select(tuple(target(i+1, x=350, y=(i-1)*40, cls=kind)
                                  for i, kind in enumerate(classes))).plan
    start(pickup, plan)
    pickup.state = GripperWidthPickupState.VERIFY_CARGO
    pickup._phase_ns = 100_000_000
    pickup._near_capture_floor_ns = 200_000_000
    pickup.result = GripperWidthPickupResult(plan.member_ids, tuple(c.value for c in classes),
        100_000_000, pickup.closed_angles, capture_confirmed=bool(actual),
        observed_classes=actual, observed_count_resolved=bool(actual))
    decision = flow._near_field_decision(100_000_000, pickup._decision(100_000_000, 'close', brake=True))
    return flow, decision


@pytest.mark.parametrize('actual', [(G,), (K,), (G, G), (G, K), (K, K)])
def test_resolved_short_group_uses_actual_capacity_and_both_supply_classes(actual):
    flow, decision = full_plan_handoff(actual=actual)
    assert flow.carried_target_classes == actual
    assert not flow._full_supply_load and flow._can_greedy_pickup()
    assert decision.state is MatchState.TRANSPORT_GREEDY_SCAN
    assert flow.near_field_policy.max_targets == 3-len(actual)
    assert flow.near_field_policy.allowed_classes == frozenset((G, K))


def test_plan_alone_does_not_establish_measured_full_load():
    flow, decision = full_plan_handoff()
    assert flow.carried_target_count == 3  # Temporary expectation while driving.
    assert flow._planned_full_supply_load == (G, G, G)
    assert not flow._full_supply_load
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('actual', [(G,), (G, K)])
@pytest.mark.parametrize('stock_sufficient', [True, False])
def test_delayed_short_count_reopens_pickup_without_waiting_for_a_new_main_frame(
    poll_ms, delay_ms, period_ms, actual, stock_sufficient,
):
    flow, _ = full_plan_handoff()
    if not stock_sufficient:
        flow.config = replace(flow.config, green_supply_total=actual.count(G),
                              black_core_total=actual.count(K)+2-len(actual))
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5)
    latest = None
    for ms in range(200, 3000, poll_ms):
        now = ms*1_000_000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now, count=ms))
        if ms >= 200+delay_ms and (ms-200-delay_ms) % period_ms == 0:
            capture = ms-delay_ms
            latest = near(ms, actual, capture_ms=capture)
            if (capture-200)//period_ms % 2:
                outside = near(ms, (B, O), capture_ms=capture, inside=False, enclosed=False)
                latest = replace(latest, targets=latest.targets+outside.targets)
        decision = flow.step(now, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=ms*.0001,
            left_speed_feedback_m_s=.1, right_speed_feedback_m_s=.1)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.SEARCH_CLUSTER}
        if not stock_sufficient and ms >= 200+delay_ms+2*period_ms:
            assert flow.carried_target_classes == actual
            assert decision.state is not MatchState.TRANSPORT_GREEDY_SCAN
            assert not flow._can_greedy_pickup()
            if decision.linear_velocity_m_s or decision.angular_velocity_rad_s:
                return
        if decision.state is MatchState.TRANSPORT_GREEDY_SCAN:
            assert stock_sufficient
            assert flow.carried_target_classes == actual
            assert not flow._full_supply_load
            assert ms <= 200+delay_ms+2*period_ms+poll_ms
            moving = flow._step_greedy_scan(now+poll_ms*1_000_000, 0.)
            assert moving.angular_velocity_rad_s != 0
            return
    pytest.fail('The planned three-object load blocked a confirmed short pickup')


@pytest.mark.parametrize('remaining,can_retry', [(0, False), (1, False), (2, True)])
def test_short_plan_checks_combined_field_stock_against_missing_capacity(remaining, can_retry):
    flow, _ = full_plan_handoff(actual=(G,))
    # All available stock may be black, despite the original all-green plan.
    flow.config = replace(flow.config, green_supply_total=1, black_core_total=remaining)
    assert flow._can_greedy_pickup() is can_retry


@pytest.mark.parametrize('case', ['old', 'before_close', 'future', 'wrong_coordinates', 'fast_wheels'])
def test_unusable_post_close_count_cannot_release_planned_capacity(case):
    flow, _ = full_plan_handoff()
    observation = near(500, (G,), capture_ms=300)
    if case == 'old':
        observation = near(500, (G,), capture_ms=-2000)
    elif case == 'before_close':
        observation = near(500, (G,), capture_ms=50)
    elif case == 'future':
        observation = replace(observation, published_timestamp_ns=600_000_000)
    elif case == 'wrong_coordinates':
        observation = replace(observation, coordinate_system='undistorted_pixel')
    # The task only consumes captures made after mechanical closure.
    flow._near_gripper_closed_floor_ns = 200_000_000
    flow._latest_near_observation = observation
    if case == 'fast_wheels':
        flow.near_detection_gate.observe_speed(500_000_000, (.6, .6), .5)
    assert flow._near_cargo_conflict(500_000_000) is None
    assert flow.carried_target_count == 3 and not flow._can_greedy_pickup()


@pytest.mark.parametrize('poll_ms,delay_ms', [(5, 300), (10, 600)])
def test_short_green_plan_can_pick_black_after_used_scan_and_async_plan_return(poll_ms, delay_ms):
    from test_match import snapshot
    from test_match_near_field import _preparation

    flow, _ = full_plan_handoff(actual=(G, G))
    flow._finish_greedy_pickup(200_000_000, 'supplementary_pickup_complete')
    capture = 400_000_000
    returned = capture+delay_ms*1_000_000
    member = target(9, x=350, cls=K, timestamp=capture, frame=9)
    scene = snapshot(9, capture, member.observation)
    flow._latest_perception = scene
    for now in range(0, returned+1, 10_000_000):
        flow._record_pose_history(now, 0., 0.)
        flow.observe_grasp_motion(motion_sample(now))
    flow._update_tracker(returned, scene)
    flow._latest_near_observation = near(returned//1_000_000, (G, G), capture_ms=400)
    decision = flow._maybe_begin_greedy_opportunity(returned)
    assert decision is not None and decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert flow._greedy_trip_scan_started
    assert flow._greedy_progress_rad == flow.config.spin_angle_rad
    flow._begin_near_field_grasp(returned)
    plan = selector().select((member,), policy=flow.near_field_policy).plan
    prepared = replace(_preparation(plan, session_id=flow.near_field_session_id,
                                    timestamp_ns=capture),
                       prepared_timestamp_ns=returned, result_timestamp_ns=returned)
    opening = flow._step_near_field_grasp(returned, 0., prepared, True)
    assert opening.gripper_angles_deg == plan.opening_servo_angles_deg
    moving = flow._step_near_field_grasp(returned+poll_ms*1_000_000, 0., None, True)
    assert moving.linear_velocity_m_s > 0
    assert flow._latest_perception is scene


def test_observed_full_group_stays_full_through_later_missed_detections():
    flow, _ = full_plan_handoff(actual=(G, G, K))
    assert flow._full_supply_load == (G, G, K)
    assert not flow._planned_full_supply_load
    assert flow._retain_full_supply_load((G,)) == (G, G, K)
    assert not flow._can_greedy_pickup()


def test_completed_supplement_to_three_accepts_its_actual_short_load():
    flow, _ = full_plan_handoff(carried=(K,), classes=(G, G), actual=(K, G))
    assert flow.carried_target_classes == (K, G)
    assert flow._can_greedy_pickup()
    assert not flow._full_supply_load


@pytest.mark.parametrize('actual', [(G, B), (G, O), (G, G, G, K)])
def test_short_plan_does_not_bypass_actual_cargo_rules(actual):
    flow, decision = full_plan_handoff(actual=actual)
    assert decision.state is MatchState.MISGRASP_OPEN
