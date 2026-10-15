"""Account for the orange captured by closure after an inconclusive entry."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.match import GraspRoute, GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample, prep, sequence, start
from test_match import make_static_map
from test_match_near_field import _sequence
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, O, near


def endpoint_pickup():
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200)
    plan = selector().select((target(1, cls=O, x=300),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000
    for ms in range(10, 101, 10):
        pickup.observe_motion(motion_sample(ms * 1_000_000, count=ms * 10))
    assert pickup.step(100_000_000, None, cumulative_distance_m=distance).state is State.WAIT_ENTRY
    return pickup, distance


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_late_stop_gets_full_fixed_observation_window_before_closing(poll_ms, delay_ms, period_ms):
    pickup, distance = endpoint_pickup()
    pickup._near_processing_ns = delay_ms * 1_000_000
    pickup._near_interval_ns = period_ms * 1_000_000
    deadline = stop_ns = None
    latest = None
    for ms in range(110, 2600, poll_ms):
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000, count=min(ms, 750) * 10))
        since = pickup.motion_evidence.stationary_since(ms * 1_000_000)
        if since is not None and ms >= 750:
            stop_ns = stop_ns or since
        if stop_ns is not None and latest is None and ms * 1_000_000 >= stop_ns + delay_ms * 1_000_000:
            latest = near(ms, (O,), capture_ms=stop_ns // 1_000_000)
        decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
            near_observation=latest)
        if pickup._entry_observation_started_ns is not None and decision.state is State.WAIT_ENTRY:
            deadline = deadline or pickup._near_wait_deadline_ns
            assert pickup._near_wait_deadline_ns == deadline
            assert deadline == pickup._entry_observation_started_ns + (delay_ms + 2 * period_ms) * 1_000_000
        if decision.state is State.STOPPING:
            assert decision.reason.startswith("near_envelope_occupied_brake:")
            assert decision.gripper_angles_deg is None
            assert ms < 2200
            break
        assert decision.state is State.WAIT_ENTRY
        assert decision.gripper_angles_deg is None
    else:
        pytest.fail("Stopped delayed orange never advanced to closure")


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("resolved", [True, False])
def test_inconclusive_orange_entry_closes_then_transports_observed_cargo(poll_ms, delay_ms, period_ms, resolved):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._started = flow.near_camera_control = True
    flow._transport_target_classes = ()
    flow._greedy_active = False
    flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    flow._near_field_route = GraspRoute.DIRECT_NEAR
    flow._breakup_static_map = make_static_map()
    flow._fallback_field_position = FieldPoint(0., 0.)
    flow._latest_heading_rad = 0.
    flow._record_pose_history(0, 0., 0.)
    pickup = flow._near_field_pickup
    pickup.near_camera_control = True
    plan = selector().select((target(1, cls=O, x=300),)).plan
    start(pickup, plan)
    distance = plan.forward_distance_mm / 1000
    pickup._near_processing_ns = delay_ms * 1_000_000
    pickup._near_interval_ns = period_ms * 1_000_000
    for ms in range(10, 100, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=ms * 10))
    latest = None
    closed_ms = None
    for ms in range(100, 6500, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000, count=min(ms, 750) * 10))
        if ms >= 100 + delay_ms and (ms - 100 - delay_ms) % period_ms == 0:
            captured = ms - delay_ms
            post_close = closed_ms is not None and captured >= closed_ms + 100
            latest = near(ms, (O,), inside=post_close, enclosed=post_close, capture_ms=captured)
            if post_close and not resolved:
                latest = replace(latest, targets=(replace(latest.targets[0],
                    instances_resolved=False, quality=("roi_clipped", "unresolved_contact")),))
            if ms // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (G, B, O),
                    inside=False, enclosed=False, capture_ms=captured).targets)
        # No new main image or preparation is required to consume a near result.
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state not in {MatchState.SEARCH_CLUSTER, MatchState.MISGRASP_OPEN}
        if pickup.state is State.VERIFY_CARGO:
            closed_ms = closed_ms or ms
            assert decision.gripper_posture is GripperPosture.CLOSED
            if pickup.result is None:
                assert flow._transport_target_classes == ()
        if flow._transport_target_classes:
            assert flow._transport_target_classes == (O,)
            assert pickup.result.member_ids == plan.member_ids
            assert pickup.result.capture_confirmed == resolved
            assert pickup.result.observed_count_resolved == resolved
            assert flow._safe_zone_transport_endpoint() == flow.config.safe_zone_injured_target_field
            if decision.linear_velocity_m_s or decision.angular_velocity_rad_s:
                assert ms < 6000
                break
    else:
        pytest.fail("Observed closed orange never started actual transport")


def failed_entry_closure():
    pickup, distance = endpoint_pickup()
    for ms in range(110, 401, 10):
        pickup.observe_motion(motion_sample(ms * 1_000_000))
    pickup.step(400_000_000, None, cumulative_distance_m=distance)
    deadline = pickup._near_wait_deadline_ns
    for ns in range(410_000_000, deadline + 1, 10_000_000):
        pickup.observe_motion(motion_sample(ns))
    decision = pickup.step(deadline, None, cumulative_distance_m=distance)
    assert decision.state is State.STOPPING and pickup.result is None
    pickup.observe_motion(motion_sample(deadline + 10_000_000))
    decision = pickup.step(deadline + 10_000_000, None, cumulative_distance_m=distance)
    assert decision.state is State.VERIFY_CARGO and pickup.result is None
    return pickup, distance


@pytest.mark.parametrize("classes", [(O, B), (O, G), (O, O)])
def test_closed_orange_recovery_still_rejects_actual_illegal_load(classes):
    pickup, distance = failed_entry_closure()
    ms = pickup._near_capture_floor_ns // 1_000_000 + 10
    decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
        near_observation=near(ms, classes))
    assert decision.state is State.ABORTED
    assert decision.reason.startswith("near_cargo_") and pickup.result is None


@pytest.mark.parametrize("case", ["old", "empty", "missing"])
def test_failed_entry_does_not_claim_capture_without_post_close_occupancy(case):
    pickup, distance = failed_entry_closure()
    deadline = pickup._near_wait_deadline_ns
    ms = deadline // 1_000_000
    evidence = None if case == "missing" else near(ms, () if case == "empty" else (O,),
        capture_ms=pickup._near_capture_floor_ns // 1_000_000 - 1 if case == "old" else ms)
    decision = pickup.step(deadline, None, cumulative_distance_m=distance, near_observation=evidence)
    assert decision.state is State.ABORTED and pickup.result is None


@pytest.mark.parametrize("case", ["motion", "invalid", "missing"])
def test_endpoint_does_not_close_without_real_stationary_evidence(case):
    pickup, distance = endpoint_pickup()
    for ms in range(110, 1301, 10):
        if case != "missing":
            sample = motion_sample(ms * 1_000_000, count=ms * 10)
            if case == "invalid":
                sample = replace(sample, sensor_flags=SensorFlags(0))
            pickup.observe_motion(sample)
    decision = pickup.step(1_300_000_000, None, cumulative_distance_m=distance)
    assert decision.state is State.ABORTED
    assert decision.reason == "near_cargo_failed_entry_stop_unconfirmed"
    assert decision.gripper_angles_deg is None and pickup.result is None


def test_empty_timeout_cannot_rearm_same_cached_scene_but_new_scene_can_progress():
    pickup, distance = failed_entry_closure()
    old_plan = pickup.active_plan
    deadline = pickup._near_wait_deadline_ns
    pickup.step(deadline, None, cumulative_distance_m=distance,
        near_observation=near(deadline // 1_000_000, ()))
    assert pickup.state is State.ABORTED
    old_prep = replace(prep(old_plan, ready=False), checked_member_ids=None)
    for offset_ms in range(5, 201, 5):
        now = deadline + offset_ms * 1_000_000
        decision = pickup.step(now, old_prep, cumulative_distance_m=distance,
            near_observation=near(now // 1_000_000, (O,)))
        assert decision.state is State.ABORTED and pickup.active_plan is None
    for offset_ms in range(210, 341, 10):
        pickup.observe_motion(motion_sample(deadline + offset_ms * 1_000_000))
    now = deadline + 340_000_000
    # Same member/core, genuinely new geometry after the failed action.
    plan = selector().select((target(1, cls=O, x=320, timestamp=now, frame=10),)).plan
    decision = pickup.step(now, replace(prep(plan, now, ready=False), checked_member_ids=None),
        cumulative_distance_m=distance)
    assert decision.state is State.VERIFYING and pickup.result is None
    assert pickup.locked_ids == old_plan.member_ids
    now += 10_000_000
    pickup.observe_motion(motion_sample(now))
    decision = pickup.step(now, prep(plan, plan.capture_timestamp_ns), cumulative_distance_m=distance)
    assert decision.state is State.OPENING and decision.linear_velocity_m_s > 0
