"""Center return must advance with fast control and delayed perception."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app.breakup_planner import relocation_segment_clear
from rescue_vision.app.match import MatchState, configure_match_team_color
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import normalize_angle
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import TargetClass
from rescue_vision.world.static_map import TeamColor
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
    # The first sweep at the center must finish before the own-side move.
    records_at_center = len(plant.records)
    plant.until(lambda d: d.reason == "rotation_budget_search_patrol_own_start", seconds=12)
    assert all(d.state is MatchState.SEARCH_CLUSTER and d.linear_velocity_m_s == 0
               and d.angular_velocity_rad_s != 0 for d in plant.records[records_at_center:-1])


@pytest.mark.parametrize("poll_ms,delay_ms,interval_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("team,own_sign", [(TeamColor.RED, 1), (TeamColor.BLUE, -1)])
def test_center_search_turns_and_drives_timed_legs_after_full_sweeps(
    team, own_sign, poll_ms, delay_ms, interval_ms,
):
    config = configure_match_team_color(load_runtime_config("configs/runtime.match.yaml"), team)
    seq = config.build_match_sequence()
    seq._started = True
    seq.state = MatchState.SEARCH_CLUSTER
    seq._fallback_field_position = FieldPoint(12, -12)

    def scene(frame, now, pose):
        if frame % 2:
            return snapshot(frame, now, observation(
                frame, now, GroundPoint(900, 700), target_class=TargetClass.BLUE_DANGER))
        return snapshot(frame, now)

    plant = MotionPlant(seq, dt=poll_ms / 1000, latency_s=delay_ms / 1000,
                        frame_interval_s=interval_ms / 1000, perception=scene)
    plant.latest = snapshot(0, 0, observation(0, 0, GroundPoint(300, 0)))
    poll_ns = poll_ms * 1_000_000
    for side, sign, duration_ns in (
        ("own", own_sign, 400_000_000),
        ("opponent", -own_sign, 800_000_000),
        ("own", own_sign, 800_000_000),
        ("opponent", -own_sign, 800_000_000),
    ):
        sweep_rad = 0.0
        prev_heading = plant.heading

        def sweep_finished(decision):
            nonlocal sweep_rad, prev_heading
            sweep_rad += abs(normalize_angle(plant.heading - prev_heading))
            prev_heading = plant.heading
            assert decision.linear_velocity_m_s == 0.0
            return decision.state is MatchState.RELOCATE_FORWARD

        start = plant.until(sweep_finished, seconds=6)
        assert start.reason == f"rotation_budget_search_patrol_{side}_start"
        assert sweep_rad >= math.tau - 0.03
        first = plant.until(lambda d: d.linear_velocity_m_s > 0.0, seconds=8)
        assert first.reason.startswith(f"search_patrol_{side}_open_loop_drive")
        assert abs(normalize_angle(plant.heading - sign * math.pi / 2)) < 0.06
        start_y = seq.estimated_field_position.y
        start_record = len(plant.records) - 1
        brake = plant.until(lambda d: d.soft_brake, seconds=2)
        assert brake.state is MatchState.RELOCATE_FORWARD
        assert brake.timestamp_ns - first.timestamp_ns == duration_ns
        assert "waiting_for_fresh_stationary_feedback" in brake.reason
        assert len(plant.records[start_record:-1]) == duration_ns // poll_ns
        assert all(d.linear_velocity_m_s == 1.0 and d.angular_velocity_rad_s == 0.0
                   and d.gripper_posture.value == "closed" for d in plant.records[start_record:-1])
        finished = plant.until(lambda d: d.state is MatchState.SEARCH_CLUSTER, seconds=3)
        assert finished.reason == f"search_patrol_{side}_complete_resume_search"
        assert abs(plant.linear) <= seq._motion_profile.stop_wheel_speed_m_s
        assert sign * (seq.estimated_field_position.y - start_y) > 60
        assert finished.selected_track_id is None


@pytest.mark.parametrize("interruption", ["invalid_telemetry", "motion_synchronization_pending"])
def test_interrupted_search_patrol_brakes_and_resumes_search_without_flipping_side(interruption):
    seq = sequence()
    plant = MotionPlant(seq, heading=math.pi / 2)
    first = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=12)
    assert first.reason.startswith("search_patrol_own_open_loop_drive")
    now = first.timestamp_ns + 10_000_000
    if interruption == "invalid_telemetry":
        seq.observe_grasp_motion(replace(motion_sample(now), sensor_flags=SensorFlags(0)))
    else:
        seq.interrupt_search_patrol_drive(now, interruption)
        seq.observe_grasp_motion(motion_sample(now))
    halted = seq.step(now, perception=None, heading_rad=plant.heading,
        cumulative_distance_m=plant.distance, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert halted.state is MatchState.RELOCATE_FORWARD and halted.soft_brake
    assert halted.linear_velocity_m_s == halted.angular_velocity_rad_s == 0
    plant.time_ns = now
    plant.decision = halted
    resumed = plant.until(lambda d: d.state is MatchState.SEARCH_CLUSTER, seconds=1)
    cause = ("critical_motion_feedback_unavailable" if interruption == "invalid_telemetry" else interruption)
    assert resumed.reason == f"search_patrol_own_resume_search:{cause}"
    assert seq._search_patrol_next_toward_own is None
    assert plant.tick().state is MatchState.SEARCH_CLUSTER
    plant.until(lambda d: d.reason == "rotation_budget_search_patrol_own_start", seconds=6)
    assert plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=8).reason.startswith(
        "search_patrol_own_open_loop_drive")


@pytest.mark.parametrize("cls", [TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE, TargetClass.ORANGE_INJURED])
@pytest.mark.parametrize("poll_ms,delay_ms,interval_ms", [(5, 300, 250), (10, 600, 400)])
def test_center_reaches_goal_before_selecting_collectible_with_peripheral_flicker(cls, poll_ms, delay_ms, interval_ms):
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
    available = plant.until(lambda _: seq._find_approach_seed(plant.time_ns) is not None, seconds=3)
    assert available.state is MatchState.RELOCATE_FORWARD
    assert seq.estimated_field_position.x < -100
    assert any(d.state is MatchState.RELOCATE_FORWARD and d.linear_velocity_m_s > 0
               for d in plant.records)
    center = plant.until(lambda d: d.reason == "relocate_center_complete_resume_search", seconds=6)
    assert center.selected_track_id is None
    assert all(d.state is MatchState.RELOCATE_FORWARD for d in plant.records[:-1])
    assert math.hypot(seq.estimated_field_position.x, seq.estimated_field_position.y) <= (
        seq.config.noncontact_distance_tolerance_m * 1000)
    assert seq._noncontact_controller is None
    selected = plant.until(lambda d: d.state is MatchState.TRANSPORT_ALIGN_GREEN, seconds=2)
    assert selected.selected_track_id is not None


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


@pytest.mark.parametrize("missing", ["heading", "position", "odometry", "telemetry"])
def test_center_motion_refuses_unavailable_control(missing):
    seq = sequence(initial_field_position=None if missing == "position" else FieldPoint(-800, 0))
    seq.state = MatchState.RELOCATE_FORWARD
    if missing != "telemetry":
        for now in (1_990_000_000, 2_000_000_000):
            seq.observe_grasp_motion(motion_sample(now))
    decision = seq.step(2_000_000_000, perception=snapshot(1, 2_000_000_000),
        heading_rad=None if missing == "heading" else 0,
        cumulative_distance_m=None if missing == "odometry" else 0,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0


@pytest.mark.parametrize("poll_ms,delay_ms", [(5, 300), (10, 600)])
@pytest.mark.parametrize("patrol", [False, True])
def test_async_grasp_plan_cannot_interrupt_relocation_without_a_new_frame(poll_ms, delay_ms, patrol):
    from test_match_near_field import _preparation
    from test_near_field_grasp import selector, target

    capture = 1_000_000_000
    ready = capture + delay_ms * 1_000_000
    poll_ns = poll_ms * 1_000_000
    seq = _sequence(transports=1, max_observation_age_ms=1200)
    seq.config = replace(seq.config, green_max_age_ms=1200)
    seq._fallback_field_position = FieldPoint(0, 0) if patrol else FieldPoint(-800, 0)
    seq._started = True
    seq.state = MatchState.SEARCH_CLUSTER if patrol else MatchState.RELOCATE_FORWARD
    heading = math.pi / 2 if patrol else 0.0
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
    first_step_ms = ready // 1_000_000 - (2 if patrol else 1) * poll_ms
    for ms in range(0, first_step_ms + 1, poll_ms):
        now = ms * 1_000_000
        seq.observe_grasp_motion(motion_sample(now))
        seq._record_pose_history(now, heading, 0)
    if patrol:
        seq._cluster_search_progress_rad = seq.config.cluster_search_sweep_angle_rad
        sweep_done = seq.step(ready - 2 * poll_ns, perception=scene,
            heading_rad=heading, cumulative_distance_m=0,
            left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
        assert sweep_done.reason == "rotation_budget_search_patrol_own_start"
        seq.observe_grasp_motion(motion_sample(ready - poll_ns))
    pending = seq.step(ready - poll_ns, perception=scene,
        heading_rad=heading, cumulative_distance_m=0,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert pending.state is MatchState.RELOCATE_FORWARD
    assert pending.linear_velocity_m_s > 0
    if patrol:
        assert pending.linear_velocity_m_s == 1.0
    controller = seq._noncontact_controller
    prepared = replace(_preparation(plan, session_id=seq.near_field_session_id,
        timestamp_ns=capture), result_timestamp_ns=ready, prepared_timestamp_ns=ready)
    seq.observe_grasp_motion(motion_sample(ready))
    completed = seq.step(ready, perception=scene, heading_rad=heading, cumulative_distance_m=0,
        left_speed_feedback_m_s=0, right_speed_feedback_m_s=0,
        near_field_preparation=prepared)
    assert completed.state is MatchState.RELOCATE_FORWARD
    assert completed.linear_velocity_m_s > 0
    assert completed.selected_track_id is None
    assert seq._latest_perception is scene
    assert seq._noncontact_controller is controller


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


@pytest.mark.parametrize("poll_ms,delay_ms,interval_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("old_frame", [False, True])
def test_2302_search_leaves_blue_zone_overlap_without_waiting_for_camera(
    poll_ms, delay_ms, interval_ms, old_frame,
):
    seq = load_runtime_config("configs/runtime.match.yaml").build_match_sequence()
    position = FieldPoint(-376.503, -1309.218)
    center = FieldPoint(0, 0)
    assert not relocation_segment_clear(seq._breakup_static_map, position, center,
        seq._physical_field_bounds(), seq._robot_path_clearance_mm())
    seq._fallback_field_position = position
    seq._started = True
    seq.state = MatchState.SEARCH_CLUSTER
    heading = -0.2357  # Search heading recorded when the 23:02 sweep crossed 360 degrees.
    seq._cluster_search_last_heading = heading + .02
    seq._cluster_search_progress_rad = seq.config.cluster_search_sweep_angle_rad - .01
    plant = MotionPlant(seq, heading=heading, dt=poll_ms / 1000,
        latency_s=delay_ms / 1000, frame_interval_s=interval_ms / 1000)
    if old_frame:
        plant.latest = snapshot(1, 0)
    assert plant.tick().reason == "rotation_budget_relocate_center_start"
    moving = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=3)
    assert moving.state is MatchState.RELOCATE_FORWARD
    assert seq._noncontact_controller.goal == center
    plant.until(lambda d: d.reason == "relocate_center_complete_resume_search", seconds=8)


@pytest.mark.parametrize("poll_ms,delay_ms,interval_ms", [(5, 300, 250), (10, 600, 400)])
def test_center_timeout_resumes_search_before_retrying_from_same_position(poll_ms, delay_ms, interval_ms):
    seq = sequence(initial_field_position=FieldPoint(-800, 0))
    seq.state = MatchState.RELOCATE_FORWARD
    plant = MotionPlant(seq, dt=poll_ms / 1000, latency_s=delay_ms / 1000,
        frame_interval_s=interval_ms / 1000, perception=lambda frame, now, pose: snapshot(frame, now))
    assert plant.tick().linear_velocity_m_s > 0
    deadline_ns = seq._noncontact_started_ns + round(seq._noncontact_budget_s * 1e9)
    while plant.time_ns < deadline_ns:
        plant.decision = None  # Keep the wheels still even when the controller commands motion.
        decision = plant.tick()
    assert decision.state is MatchState.SEARCH_CLUSTER
    assert decision.reason.startswith("relocate_center_timeout_resume_search:")
    assert decision.soft_brake
    assert seq.estimated_field_position == FieldPoint(-800, 0)
    assert seq._noncontact_controller is None
    renewed = plant.tick()
    assert renewed.state is MatchState.SEARCH_CLUSTER
    assert renewed.angular_velocity_rad_s != 0
