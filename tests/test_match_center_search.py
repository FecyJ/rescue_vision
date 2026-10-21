"""Center return must advance with fast control and delayed perception."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from noncontact_support import MotionPlant
from test_match import observation, snapshot
from test_match_breakup import sequence
from test_match_near_field import _sequence


@pytest.mark.parametrize("poll_ms,delay_ms,interval_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("position", [FieldPoint(-800, 0), FieldPoint(700, 600)])
@pytest.mark.parametrize("blue_at_center", [False, True])
def test_empty_search_reaches_center_and_keeps_searching(position, poll_ms, delay_ms, interval_ms, blue_at_center):
    seq = sequence(initial_field_position=position)
    seq.config = replace(seq.config, green_max_age_ms=1200)
    seq._breakup_failed_aims = [FieldPoint(450, 0)]
    def scene(frame, now, pose):
        if not blue_at_center or seq.state is not MatchState.RELOCATE_FORWARD:
            return snapshot(frame, now)
        dx, dy = -pose.position.x, -pose.position.y
        c, sine = math.cos(pose.heading_rad), math.sin(pose.heading_rad)
        return snapshot(frame, now, observation(frame, now,
            GroundPoint(c * dx + sine * dy, -sine * dx + c * dy),
            target_class=TargetClass.BLUE_DANGER))

    plant = MotionPlant(seq, heading=0, dt=poll_ms / 1000,
        latency_s=delay_ms / 1000, frame_interval_s=interval_ms / 1000,
        perception=scene)
    plant.until(lambda d: d.reason == "rotation_budget_relocate_center_start", seconds=12)
    plant.until(lambda d: d.reason == "relocate_center_complete_resume_search", seconds=15)
    assert math.hypot(seq.estimated_field_position.x, seq.estimated_field_position.y) <= (
        seq.config.noncontact_distance_tolerance_m * 1000)
    assert any(d.linear_velocity_m_s > 0 for d in plant.records)
    assert seq._breakup_failed_aims == [FieldPoint(450, 0)]
    # Another entire search sweep at the center must keep searching, with no
    # new translation or repeated zero-distance point action.
    records_at_center = len(plant.records)
    plant.until(lambda d: d.reason == "relocate_center_already_at_center_search", seconds=12)
    assert all(d.state is MatchState.SEARCH_CLUSTER and d.linear_velocity_m_s == 0
               and d.angular_velocity_rad_s != 0 for d in plant.records[records_at_center:])


@pytest.mark.parametrize("cls", [TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE, TargetClass.ORANGE_INJURED])
@pytest.mark.parametrize("poll_ms,delay_ms,interval_ms", [(5, 300, 250), (10, 600, 400)])
def test_collectible_interrupts_center_travel_with_peripheral_flicker(cls, poll_ms, delay_ms, interval_ms):
    seq = _sequence(transports=1, max_observation_age_ms=1200)
    seq.config = replace(seq.config, green_max_age_ms=1200, cluster_relocate_speed_m_s=0.5)
    seq._fallback_field_position = FieldPoint(-1200, 0)
    seq._started = True
    seq.state = MatchState.RELOCATE_FORWARD

    seq._latest_perception = snapshot(0, 1_000_000_000)
    seq._record_pose_history(1_000_000_000, 0, 0)

    def scene(frame, now, pose):
        members = []
        if frame >= 3:
            members.append(observation(frame, now, GroundPoint(600, 100), target_class=cls))
        if frame % 2:
            members.append(observation(frame, now, GroundPoint(900, -700),
                target_class=TargetClass.BLUE_DANGER, box_x=80))
        return snapshot(frame, now, *members)

    plant = MotionPlant(seq, dt=poll_ms / 1000, latency_s=delay_ms / 1000,
        frame_interval_s=interval_ms / 1000, perception=scene)
    switched = plant.until(lambda d: d.state is MatchState.TRANSPORT_ALIGN_GREEN, seconds=4)
    assert seq.estimated_field_position.x < -100
    assert any(d.state is MatchState.RELOCATE_FORWARD and d.linear_velocity_m_s > 0
               for d in plant.records)
    assert switched.selected_track_id is not None
    assert seq._noncontact_controller is None


@pytest.mark.parametrize("danger_point", [GroundPoint(650, 0), GroundPoint(650, 180), None])
def test_center_route_ignores_blue_without_selecting_or_grasping_it(danger_point):
    seq = sequence(initial_field_position=FieldPoint(-1000, 0))
    seq._latest_heading_rad = 0
    seq._latest_cumulative_distance_m = 0
    seq._record_pose_history(0, 0, 0)
    scene = snapshot(1, 0, observation(1, 0, danger_point,
        target_class=TargetClass.BLUE_DANGER))
    seq._latest_perception = scene
    decision = seq._start_rotation_budget_relocation(0)
    assert decision.state is MatchState.RELOCATE_FORWARD
    assert decision.reason == "rotation_budget_relocate_center_start"
    for now in (0, 5_000_000):
        seq.observe_grasp_motion(motion_sample(now))
    moving = seq.step(5_000_000, perception=scene, heading_rad=0, cumulative_distance_m=0,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert moving.state is MatchState.RELOCATE_FORWARD
    assert moving.linear_velocity_m_s > 0
    assert moving.gripper_posture.value == "closed"
    assert moving.selected_track_id is None
    assert seq._noncontact_controller.goal == FieldPoint(0, 0)


@pytest.mark.parametrize("missing", ["heading", "position", "odometry", "telemetry", "old_frame"])
def test_center_motion_refuses_unavailable_control_or_old_geometry(missing):
    seq = sequence(initial_field_position=None if missing == "position" else FieldPoint(-800, 0))
    seq.state = MatchState.RELOCATE_FORWARD
    if missing != "telemetry":
        for now in (1_990_000_000, 2_000_000_000):
            seq.observe_grasp_motion(motion_sample(now))
    decision = seq.step(2_000_000_000, perception=snapshot(1, 0 if missing == "old_frame" else 2_000_000_000),
        heading_rad=None if missing == "heading" else 0,
        cumulative_distance_m=None if missing == "odometry" else 0,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0


@pytest.mark.parametrize("poll_ms,delay_ms", [(5, 300), (10, 600)])
def test_async_plan_interrupts_center_travel_without_a_new_camera_frame(poll_ms, delay_ms):
    from test_match_near_field import _preparation
    from test_near_field_grasp import selector, target

    capture = 1_000_000_000
    ready = capture + delay_ms * 1_000_000
    seq = _sequence(transports=1, max_observation_age_ms=1200)
    seq.config = replace(seq.config, green_max_age_ms=1200)
    seq._fallback_field_position = FieldPoint(-800, 0)
    seq._started = True
    seq.state = MatchState.RELOCATE_FORWARD
    plan = selector().select((target(x=250, y=300, timestamp=capture, frame=1),),
        policy=seq.near_field_policy).plan
    assert plan is not None
    member = plan.members[0].observation
    scene = snapshot(1, capture, member)
    tracked = seq._tracker.update(capture, (member,))[0]
    # Normal search has already routed this member to the background planner;
    # no new target discovery may impersonate completion of that request.
    seq._breakup_rejected_grasp_ids.add(tracked.track_id)
    seq._breakup_search_frame = (1, capture)
    for ms in range(0, (ready // 1_000_000) + 1, poll_ms):
        now = ms * 1_000_000
        seq.observe_grasp_motion(motion_sample(now))
        seq._record_pose_history(now, 0, 0)
    pending = seq.step(ready - poll_ms * 1_000_000, perception=scene,
        heading_rad=0, cumulative_distance_m=0,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert pending.state is MatchState.RELOCATE_FORWARD
    prepared = replace(_preparation(plan, session_id=seq.near_field_session_id,
        timestamp_ns=capture), result_timestamp_ns=ready, prepared_timestamp_ns=ready)
    completed = seq.step(ready, perception=scene, heading_rad=0, cumulative_distance_m=0,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0,
        near_field_preparation=prepared)
    assert completed.state is MatchState.TRANSPORT_ALIGN_GREEN
    assert completed.selected_track_id == tracked.track_id
    assert seq._latest_perception is scene
    assert seq._noncontact_controller is None


def test_arrival_requires_real_stationarity_before_center_search():
    seq = sequence()
    seq.state = MatchState.RELOCATE_FORWARD
    seq.observe_grasp_motion(motion_sample(990_000_000, count=10, gyro=200_000))
    seq.observe_grasp_motion(motion_sample(1_000_000_000, count=20, gyro=200_000))
    decision = seq.step(1_000_000_000, perception=None, heading_rad=0,
        cumulative_distance_m=0, left_speed_feedback_m_s=0.1, right_speed_feedback_m_s=0.1)
    assert decision.state is MatchState.RELOCATE_FORWARD
    assert decision.linear_velocity_m_s == 0
    assert "stationary_since_ns=None" in decision.reason


def test_interrupted_center_attempt_reenters_only_toward_center_when_path_changes():
    seq = sequence(initial_field_position=FieldPoint(-1000, 0))
    seq.state = MatchState.RELOCATE_FORWARD
    blocked = snapshot(1, 0, observation(1, 0, GroundPoint(650, 0),
        target_class=TargetClass.GREEN_SUPPLY))
    decision = seq.step(0, perception=blocked, heading_rad=0, cumulative_distance_m=0)
    assert decision.state is MatchState.SEARCH_CLUSTER
    # Repeated old geometry must not start a fresh attempt/deadline.
    repeated = seq.step(5_000_000, perception=blocked, heading_rad=0, cumulative_distance_m=0)
    assert repeated.state is MatchState.SEARCH_CLUSTER
    assert repeated.angular_velocity_rad_s != 0
    assert seq._noncontact_controller is None
    clear = snapshot(2, 10_000_000)
    changed = seq.step(10_000_000, perception=clear, heading_rad=0, cumulative_distance_m=0)
    assert changed.reason == "rotation_budget_relocate_center_start"
    seq.observe_grasp_motion(motion_sample(10_000_000))
    seq.observe_grasp_motion(motion_sample(15_000_000))
    moving = seq.step(15_000_000, perception=clear, heading_rad=0, cumulative_distance_m=0,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert moving.linear_velocity_m_s > 0
    assert seq._noncontact_controller.goal == FieldPoint(0, 0)
