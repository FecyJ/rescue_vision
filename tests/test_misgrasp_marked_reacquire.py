"""Misgrasp breakup regrasp keeps released scoring blocks across slow frames."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_near_field import _sequence

GREEN = TargetClass.GREEN_SUPPLY
BLACK = TargetClass.BLACK_CORE
ORANGE = TargetClass.ORANGE_INJURED
BLUE = TargetClass.BLUE_DANGER


def released_flow(*, transports=1):
    flow = _sequence(transports=transports)
    flow.config = replace(flow.config, green_max_age_ms=1800,
                          breakup_confirmation_frames=1,
                          misgrasp_breakup_forward_distance_m=.2,
                          misgrasp_breakup_backward_distance_m=.08,
                          safe_zone_calibration_stop_confirm_time_s=.01)
    flow._started = True
    flow._fallback_field_position = FieldPoint(-150, 0)
    flow._latest_heading_rad = 0
    flow._misgrasp_release_pose = FieldPose2D(FieldPoint(0, 0), 0)
    flow._misgrasp_breakup_active = True
    flow._start_breakup_attempt(0)
    return flow


def test_marks_only_measured_released_scoring_blocks_and_keep_first_trip_rule():
    flow = released_flow(transports=0)
    now = 100_000_000
    flow._record_pose_history(now, 0, 0)
    detections = tuple(observation(1, now, GroundPoint(x, y), target_class=cls, box_x=i*18)
                       for i, (x, y, cls) in enumerate((
                           (270, 0, GREEN), (280, 40, BLACK), (280, -40, ORANGE),
                           (265, 65, BLUE), (500, 300, GREEN))))
    flow._latest_perception = snapshot(1, now, *detections)
    flow._update_tracker(now, flow._latest_perception)
    flow._mark_misgrasp_targets(now)
    task = flow.grasp_task
    assert task.entry_class is GREEN
    assert {mark.target_class for mark in task.marked_targets} == {GREEN, BLACK, ORANGE}
    assert all(mark.field_point.x < 200 for mark in task.marked_targets)
    deadline = task.deadline_ns
    flow._mark_misgrasp_targets(now + 5_000_000)
    assert flow.grasp_task is task
    assert task.deadline_ns == deadline


@pytest.mark.parametrize('poll_ms,period_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize('transports', [0, 1])
def test_short_push_retreat_then_reacquires_released_blocks_before_outside_orange(
        poll_ms, period_ms, delay_ms, transports):
    flow = released_flow(transports=transports)
    queued = []
    latest = last = None
    distance = peak = 0.0
    task = None
    deadline = None
    states = set()
    for ms in range(0, 7000, poll_ms):
        now = ms * 1_000_000
        speed = 0.0 if last is None else last.linear_velocity_m_s
        distance += speed * poll_ms / 1000
        peak = max(peak, distance)
        flow.observe_grasp_motion(motion_sample(now, count=round(distance*10000)))
        if ms % period_ms == 0:
            frame = ms // period_ms + 1
            # Only measured contact moves the released group in the scene.
            green_x = 120 + peak*1000 - (-150 + distance*1000)
            members = [observation(frame, now, GroundPoint(green_x, 0)),
                       observation(frame, now, GroundPoint(400-distance*1000, 300),
                                   target_class=ORANGE, box_x=70)]
            if frame % 2:
                members.append(observation(frame, now, GroundPoint(green_x+10, 50),
                                           target_class=BLACK, box_x=40))
            queued.append((ms+delay_ms, snapshot(frame, now, *members)))
        while queued and queued[0][0] <= ms:
            _, latest = queued.pop(0)
            latest = replace(latest, result_timestamp_ns=now, timing=None)
            # New tracker identities must not replace the physical task.
            flow._tracker.reset()
            flow._tracker._next_track_id = 100 + latest.frame_sequence*10
        last = flow.step(now, perception=latest, heading_rad=0, cumulative_distance_m=distance,
                         left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        states.add(flow.state)
        if flow.grasp_task is not None:
            if task is None:
                task, deadline = flow.grasp_task, flow.grasp_task.deadline_ns
            assert flow.grasp_task is task
            assert task.deadline_ns == deadline
        if last.reason == 'breakup_complete_replan_grasp_task':
            break
    else:
        pytest.fail(f'No released-target regrasp: {last}; {flow.cluster_diagnostic(now)}')
    assert MatchState.BREAKUP_FORWARD in states
    assert MatchState.BREAKUP_BACKWARD in states
    assert flow._breakup_actual_backward_mm == pytest.approx(80, abs=1)
    assert flow.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert flow.near_field_handoff_prior.target_class is GREEN
    assert flow.near_field_handoff_required
    assert not flow._misgrasp_breakup_active
    assert task.entry_field.x == pytest.approx(120 + peak*1000, abs=2)
    assert now - task.scene_floor_ns <= (delay_ms + 2*period_ms)*1_000_000
    assert ms < 7000


def post_retreat_flow():
    from test_match_marked_breakup import marked_flow, update_marks
    flow = marked_flow()
    flow.config = replace(flow.config, breakup_no_plan_reobserve_ms=300,
                          opportunistic_single_green_enabled=True)
    flow._transport_count = 1
    task = flow.grasp_task
    task.scene_floor_ns = 200_000_000
    task.recovery_reobserve_started_ns = 200_000_000
    flow.state = MatchState.CHECK_ISOLATED_GREEN
    flow._breakup_actual_forward_mm = 500
    update_marks(flow, 300_000_000, 100_000_000, 0,
                 (observation(1, 100_000_000, GroundPoint(350, 0)),))
    return flow


@pytest.mark.parametrize('poll_ms,period_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
def test_unseen_released_core_exits_and_new_frame_can_reselect(poll_ms, period_ms, delay_ms):
    flow = post_retreat_flow()
    flow._perception_interval_ns = period_ms*1_000_000
    flow._latest_perception = replace(flow._latest_perception,
        result_timestamp_ns=flow._latest_perception.capture_timestamp_ns+delay_ms*1_000_000, timing=None)
    task = flow.grasp_task
    deadline = task.deadline_ns
    # Old captures cannot stand in for post-retreat geometry; repeated polls
    # must not restart the independent short observation window.
    cutoff = None
    for ms in range(300, 2001, poll_ms):
        now = ms*1_000_000
        flow._record_pose_history(now, 0, 0)
        last = flow._reacquire_breakup_target(now)
        if flow.state is not MatchState.CHECK_ISOLATED_GREEN:
            break
        cutoff = cutoff or task.recovery_reobserve_deadline_ns
        assert task.recovery_reobserve_deadline_ns == cutoff
        assert task.deadline_ns == deadline
    assert flow.state is MatchState.SEARCH_CLUSTER
    assert last.angular_velocity_rad_s != 0
    assert ms <= 200 + delay_ms + 2*period_ms + poll_ms
    assert 'breakup_marked_target_unobserved' in last.reason
    # The same physical block can be reconsidered on a genuinely new frame;
    # it cannot renew the failed reobserve deadline or leave the robot waiting.
    now += period_ms*1_000_000
    frame = flow._latest_perception.frame_sequence + 1
    scene = snapshot(frame, now, observation(frame, now, GroundPoint(350, 0)))
    flow.observe_grasp_motion(motion_sample(now))
    next_decision = flow.step(now, perception=scene, heading_rad=0, cumulative_distance_m=0)
    assert next_decision.state in {MatchState.TRANSPORT_NEAR_FIELD_GRASP,
                                  MatchState.TRANSPORT_ALIGN_GREEN,
                                  MatchState.TRANSPORT_APPROACH_GREEN}
    assert task.recovery_reobserve_deadline_ns == cutoff
    assert task.deadline_ns == deadline


@pytest.mark.parametrize('risk', ['none', 'motion', 'invalid', 'old_capture', 'danger'])
@pytest.mark.parametrize('poll_ms,delay_ms', [(5, 300), (10, 600)])
def test_reacquired_target_consumes_async_plan_without_new_frame_and_rechecks_risk(
        risk, poll_ms, delay_ms):
    from rescue_vision.app.gripper_width_sequence import GraspPreparationSession
    from rescue_vision.app.near_field_grasp import GraspTargetTracker
    from rescue_vision.motion.protocol import SensorFlags
    from rescue_vision.tracking import TrackingConfig
    from test_match_marked_breakup import update_marks
    from test_near_field_grasp import projector, selector

    flow = post_retreat_flow()
    capture = 400_000_000
    published = capture + delay_ms*1_000_000
    for now in range(0, published+1, poll_ms*1_000_000):
        flow.observe_grasp_motion(motion_sample(now))
        flow._record_pose_history(now, 0, 0)
    update_marks(flow, published, capture, 0,
                 (observation(2, capture, GroundPoint(350, 0)),))
    decision = flow._reacquire_breakup_target(published)
    assert decision.reason == 'breakup_complete_replan_grasp_task'
    scene = flow._latest_perception
    planner = selector(confirmation_frames=1)
    session = GraspPreparationSession(
        GraspTargetTracker(TrackingConfig(1,80,.1,500,1,.1).build_tracker(),
                           projector(), planner.config), planner)
    prepared = session.update(scene, locked_ids=None, session_id=flow.near_field_session_id,
                              policy=flow.near_field_policy,
                              handoff_prior=flow.near_field_handoff_prior,
                              require_handoff=flow.near_field_handoff_required)
    assert prepared.selection.plan is not None
    flow.record_grasp_planning_submission(scene, published)
    flow.grasp_planning_pending = True
    # Computation returns later; the main camera never delivers another frame.
    returned = published + 100_000_000
    for now in range(published+poll_ms*1_000_000, returned+1, poll_ms*1_000_000):
        sample = motion_sample(now)
        if risk == 'motion':
            sample = motion_sample(now, count=(now-published)//(poll_ms*1_000_000))
        elif risk == 'invalid':
            sample = replace(sample, sensor_flags=SensorFlags(0))
        flow.observe_grasp_motion(sample)
        flow.step(now, perception=scene, heading_rad=0, cumulative_distance_m=0)
    prepared = replace(prepared, prepared_timestamp_ns=returned)
    if risk == 'old_capture':
        prepared = replace(prepared, capture_timestamp_ns=100_000_000)
    elif risk == 'danger':
        frame = scene.frame_sequence + 1
        scene = snapshot(frame, returned, observation(frame, returned, GroundPoint(350, 0)),
                         observation(frame, returned, GroundPoint(300, 0), target_class=BLUE, box_x=40))
    flow.grasp_planning_pending = False
    decision = flow.step(returned, perception=scene, heading_rad=0, cumulative_distance_m=0,
                         near_field_preparation=prepared, near_field_path_clear=True)
    if risk == 'none':
        assert flow.near_field_active_plan is not None
        assert decision.gripper_angles_deg is not None
    else:
        assert flow.near_field_active_plan is None
        assert decision.gripper_angles_deg is None
