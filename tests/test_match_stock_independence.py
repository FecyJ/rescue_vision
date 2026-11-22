"""普通补夹不受零估算阻断；三件计划未夹够时按余量决定是否重试。"""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import (
    GripperWidthPickupDecision, GripperWidthPickupResult, GripperWidthPickupState,
)
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import GroundPoint
from test_gripper_width_sequence import motion_sample
from test_match import snapshot
from test_match_near_field import _sequence, _preparation
from test_near_field_grasp import selector, target
from test_near_gripper_control import G, K, O, B, near


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('classes', [(G,), (G, K)])
@pytest.mark.parametrize('scan_used', [False, True])
def test_zero_stock_completion_still_scans_or_grasps_current_target(
    poll_ms, delay_ms, period_ms, classes, scan_used,
):
    flow = _sequence(transports=12, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = True
    flow._latest_heading_rad = 0.0
    flow._transport_target_classes = classes
    flow._delivered_supply_counts.update({G: flow.config.green_supply_total, K: flow.config.black_core_total})
    flow._greedy_scan_attempted = flow._greedy_trip_scan_started = scan_used
    capture = period_ms * 1_000_000
    objects = tuple(replace(target(20+i, timestamp=capture, frame=1).observation,
                            ground_point=GroundPoint(-210+i*60, 1350)) for i in range(8)) + tuple(
        replace(target(40+i, cls=K, timestamp=capture, frame=1).observation,
                ground_point=GroundPoint(-90+i*60, -1350)) for i in range(4))
    scene = snapshot(1, capture, *objects,
                     target(1, x=350, timestamp=capture, frame=1).observation)
    for ms in range(0, period_ms+delay_ms+poll_ms, poll_ms):
        now = ms * 1_000_000
        flow._record_pose_history(now, 0.0, 0.0)
        flow.observe_grasp_motion(motion_sample(now))
        if ms == period_ms+delay_ms:
            flow._latest_perception = replace(scene, result_timestamp_ns=now, timing=None)
            flow._update_tracker(now, flow._latest_perception)
            cargo = near(ms, classes, capture_ms=period_ms)
            outside = near(ms, (O, B), inside=False, enclosed=False, capture_ms=period_ms)
            flow._latest_near_observation = replace(cargo, targets=cargo.targets+outside.targets)
    assert flow.preview_remaining_target_counts[G] == flow.preview_remaining_target_counts[K] == 0
    assert flow.preview_remaining_target_counts[G] == 0
    assert flow._can_greedy_pickup()
    pickup = flow._near_field_pickup
    pickup.result = GripperWidthPickupResult((10,), (classes[0].value,), now,
        pickup.closed_angles, observed_classes=classes, observed_count_resolved=True)
    completed = GripperWidthPickupDecision(now, GripperWidthPickupState.COMPLETE,
        0.0, 0.0, pickup.closed_angles, True, 'completed_pickup')
    decision = flow._near_field_decision(now, completed)
    assert flow.preview_remaining_target_counts[G] == flow.preview_remaining_target_counts[K] == 0
    if flow._planned_full_supply_load:
        assert flow.carried_target_classes == classes
        assert not flow._can_greedy_pickup()
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
        return
    assert flow.near_field_policy.max_targets == 3-len(classes)
    if not scan_used:
        assert decision.state is MatchState.TRANSPORT_GREEDY_SCAN
        scanning = flow._step_greedy_scan(now+poll_ms*1_000_000, 0.0)
        assert scanning.angular_velocity_rad_s != 0
        return
    assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert flow._selected_target().ground_point == GroundPoint(350, 0)

    # Preparation publishes for the same main frame; motion need not await a new one.
    now += poll_ms * 1_000_000
    flow._record_pose_history(now, 0.0, 0.0)
    flow.observe_grasp_motion(motion_sample(now))
    handoff = flow._begin_near_field_grasp(now)
    assert handoff.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP, handoff.reason
    plan = selector().select((target(1, x=350, timestamp=capture, frame=1),),
                             policy=flow.near_field_policy).plan
    assert plan is not None
    ready = _preparation(plan, session_id=flow.near_field_session_id, timestamp_ns=capture)
    ready = replace(ready, prepared_timestamp_ns=now, result_timestamp_ns=now)
    opened = flow._step_near_field_grasp(now, 0.0, ready, True)
    assert opened.gripper_angles_deg == plan.opening_servo_angles_deg, opened.reason
    forward = flow._step_near_field_grasp(now+100_000_001, 0.0, None, True)
    assert forward.linear_velocity_m_s > 0, forward.reason
    assert flow._latest_perception.frame_sequence == 1
    assert flow._transport_target_classes == classes
    assert flow.preview_remaining_target_counts[G] == flow.preview_remaining_target_counts[K] == 0
