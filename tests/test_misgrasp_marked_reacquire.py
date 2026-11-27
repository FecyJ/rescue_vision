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
    flow.config = replace(flow.config, misgrasp_breakup_forward_extra_mm=50)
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
    assert flow._breakup_actual_forward_mm == pytest.approx(250, abs=1)
    assert flow._breakup_actual_backward_mm == pytest.approx(80, abs=1)
    assert flow.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert flow.near_field_handoff_prior.target_class is GREEN
    assert not flow._misgrasp_breakup_active
    assert flow.near_field_policy.prefer_current_heading
    assert now - task.scene_floor_ns <= (delay_ms + 2*period_ms)*1_000_000
    assert ms < 7000


def post_retreat_flow(poll_ms, period_ms, delay_ms):
    from test_match_marked_breakup import marked_flow

    flow = marked_flow()
    flow.config = replace(flow.config, safe_zone_calibration_stop_confirm_time_s=.05)
    flow._near_field_grasp_config = replace(flow._near_field_grasp_config,
                                            no_plan_wait_ms=300, alignment_timeout_ms=1200)
    flow._near_field_result_timing.extend(
        (ms * 1_000_000, delay_ms * 1_000_000)
        for ms in range(0, 3 * period_ms, period_ms)
    )
    flow._transport_count = 1
    flow.state = MatchState.BREAKUP_BACKWARD
    flow._breakup_backward_base_distance_m = .3
    for ms in range(1500, 1700, poll_ms):
        now = ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        decision = flow.step(now, perception=None, heading_rad=0, cumulative_distance_m=0,
                             left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
        if decision.state is not MatchState.BREAKUP_BACKWARD:
            break
    assert decision.reason == 'breakup_complete_replan_grasp_task'
    assert flow.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    return flow, now


@pytest.mark.parametrize('poll_ms,period_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
def test_missing_new_geometry_exits_once_and_can_reselect_on_a_new_frame(poll_ms, period_ms, delay_ms):
    flow, entered = post_retreat_flow(poll_ms, period_ms, delay_ms)
    task = flow.grasp_task
    deadline = task.deadline_ns
    capture = 1_400_000_000
    old = replace(snapshot(1, capture, observation(1, capture, GroundPoint(350, 0))),
                  result_timestamp_ns=capture + delay_ms * 1_000_000, timing=None)
    for now in range(entered + poll_ms * 1_000_000, entered + 2_000_000_000, poll_ms * 1_000_000):
        flow.observe_grasp_motion(motion_sample(now))
        last = flow.step(now, perception=old if old.result_timestamp_ns <= now else None,
                         heading_rad=0, cumulative_distance_m=0)
        if last.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            break
        assert last.angular_velocity_rad_s == 0
        assert flow.near_field_active_plan is None
    assert last.state is MatchState.SEARCH_CLUSTER
    assert last.angular_velocity_rad_s != 0
    assert 'scene_evidence_unavailable' in last.reason
    assert task.deadline_ns == deadline
    assert now - entered <= (delay_ms + 2 * period_ms + poll_ms) * 1_000_000

    # A fresh capture can be used when the region comes back into view.
    now += period_ms * 1_000_000
    scene = snapshot(2, now, observation(2, now, GroundPoint(350, 0)))
    flow.observe_grasp_motion(motion_sample(now))
    decision = flow.step(now, perception=scene, heading_rad=0, cumulative_distance_m=0)
    assert decision.state in {MatchState.TRANSPORT_NEAR_FIELD_GRASP,
                              MatchState.TRANSPORT_ALIGN_GREEN,
                              MatchState.TRANSPORT_APPROACH_GREEN}
    assert task.deadline_ns == deadline


@pytest.mark.parametrize('risk', ['none', 'motion', 'invalid', 'old_capture', 'danger'])
@pytest.mark.parametrize('poll_ms,period_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
def test_unmarked_target_consumes_async_plan_without_new_frame_and_rechecks_risk(
        risk, poll_ms, period_ms, delay_ms):
    from rescue_vision.app.gripper_width_sequence import GraspPreparationSession
    from rescue_vision.app.near_field_grasp import GraspTargetTracker
    from rescue_vision.motion.protocol import SensorFlags
    from rescue_vision.tracking import TrackingConfig
    from test_near_field_grasp import projector, selector, target

    flow, entered = post_retreat_flow(poll_ms, period_ms, delay_ms)
    capture = (1500 + period_ms) * 1_000_000
    published = capture + delay_ms * 1_000_000
    task = flow.grasp_task
    deadline = task.deadline_ns
    # A black block slides into reach over 100 mm from its old mark. No
    # eligible green is visible, so the original green prior cannot match.
    block = target(x=300, cls=BLACK, timestamp=capture, frame=2).observation
    scene = replace(snapshot(2, capture, block), result_timestamp_ns=published, timing=None)
    for now in range(entered + poll_ms * 1_000_000, published + 1, poll_ms * 1_000_000):
        flow.observe_grasp_motion(motion_sample(now))
        if now < published:
            decision = flow.step(now, perception=None, heading_rad=0, cumulative_distance_m=0)
            assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
            assert decision.angular_velocity_rad_s == 0
    assert flow.grasp_scene_capture_valid(scene, published)
    planner = selector(confirmation_frames=1)
    session = GraspPreparationSession(
        GraspTargetTracker(TrackingConfig(1,80,.1,500,1,.1).build_tracker(),
                           projector(), planner.config), planner)
    prepared = session.update(scene, locked_ids=None, session_id=flow.near_field_session_id,
                              policy=flow.near_field_policy,
                              handoff_prior=flow.near_field_handoff_prior)
    assert prepared.selection.plan is not None
    assert not any(member.handoff_matched for member in prepared.selection.plan.members)
    assert flow.near_field_handoff_prior.target_class is GREEN
    flow.record_grasp_planning_submission(scene, published)
    flow.grasp_planning_pending = True
    flow.step(published, perception=scene, heading_rad=0, cumulative_distance_m=0)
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
        prepared = replace(prepared, capture_timestamp_ns=1_400_000_000)
    elif risk == 'danger':
        frame = scene.frame_sequence + 1
        scene = snapshot(frame, returned,
                         target(x=300, cls=BLACK, timestamp=returned, frame=frame).observation,
                         observation(frame, returned, GroundPoint(225, 0), target_class=BLUE, box_x=40))
    flow.grasp_planning_pending = False
    decision = flow.step(returned, perception=scene, heading_rad=0, cumulative_distance_m=0,
                         near_field_preparation=prepared, near_field_path_clear=True)
    if risk == 'none':
        assert flow.near_field_active_plan is not None
        assert decision.gripper_angles_deg is not None
        assert flow.grasp_task is task
        assert task.deadline_ns == deadline
        for now in range(returned + poll_ms * 1_000_000, returned + 600_000_000, poll_ms * 1_000_000):
            flow.observe_grasp_motion(motion_sample(now))
            decision = flow.step(now, perception=scene, heading_rad=0, cumulative_distance_m=0,
                                 near_field_path_clear=True)
            if decision.linear_velocity_m_s > 0:
                break
        assert decision.linear_velocity_m_s > 0
        assert decision.angular_velocity_rad_s == 0
    else:
        assert flow.near_field_active_plan is None
        assert decision.gripper_angles_deg is None
