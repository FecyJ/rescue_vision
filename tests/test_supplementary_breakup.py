"""Supplementary recovery keeps cargo closed and advances with slow perception."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GraspPreparationSession, GraspSceneAction
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_field_grasp import GraspTargetTracker, NearFieldHandoffPrior
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from rescue_vision.tracking import TrackingConfig
from test_gripper_width_sequence import motion_sample, snapshot_at
from test_match_near_field import _sequence
from test_near_field_grasp import projector, selector, target

G, K, O, B = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE,
              TargetClass.ORANGE_INJURED, TargetClass.BLUE_DANGER)


def loaded_flow(classes=(G,)):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200,
                          breakup_confirmation_frames=1, breakup_forward_distance_m=.2,
                          safe_zone_calibration_stop_confirm_time_s=.01,
                          grasp_task_timeout_ms=12000)
    flow._started = True
    flow._latest_heading_rad = 0.0
    flow._greedy_active = True
    flow._greedy_trip_scan_started = flow._greedy_scan_attempted = True
    flow._greedy_started_ns = 0
    flow._greedy_progress_rad = flow.config.spin_angle_rad
    flow._transport_target_classes = classes
    flow._near_field_pickup.entry_confirmation_enabled = False
    flow._record_pose_history(0, 0, 0)
    flow._adopt_grasp_task(0, track_id=1, target_class=G,
                          point=GroundPoint(250, 0), field=FieldPoint(250, 0))
    flow._begin_near_field_grasp(0)
    return flow


def session_for(flow):
    planner = selector(confirmation_frames=1)
    return GraspPreparationSession(
        GraspTargetTracker(TrackingConfig(1, 80, .1, 1200, 1, .1).build_tracker(),
                           projector(), planner.config), planner)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('classes', [(G,), (G, K)])
def test_closed_push_then_flexible_pickup_finishes_without_new_frame_at_publish(
    poll_ms, delay_ms, period_ms, classes,
):
    flow = loaded_flow(classes)
    task = flow.grasp_task
    deadline = task.deadline_ns
    scan_progress = flow._greedy_progress_rad
    session = session_for(flow)
    session_id = flow.near_field_session_id
    distance = peak_distance = 0.0
    last = latest = prepared = pending = None
    frames = []
    submitted = set()
    pushed = retreated = replanned = opened = False
    for ms in range(0, 12000, poll_ms):
        now = ms * 1_000_000
        if last is not None:
            distance += last.linear_velocity_m_s * poll_ms / 1000
        peak_distance = max(peak_distance, distance)
        flow.observe_grasp_motion(motion_sample(now, count=round(distance * 10000)))
        if ms >= 100 and (ms-100) % period_ms == 0:
            # After pushing, the old green disappears and another black becomes
            # reachable. A flickering peripheral object cannot reset the action.
            shifted = peak_distance > .05
            members = ([target(9, x=330-distance*1000, cls=K, timestamp=now,
                               frame=ms//period_ms+1)] if shifted else
                       [target(1, x=250-distance*1000, timestamp=now, frame=ms//period_ms+1),
                        target(2, x=230-distance*1000, cls=B, timestamp=now, frame=ms//period_ms+1)])
            if ms % (2 * period_ms):
                members.append(target(99, x=600, y=450, cls=O, timestamp=now,
                                      frame=ms//period_ms+1))
            frames.append((ms+delay_ms, snapshot_at(ms//period_ms+1, now, members)))
        while frames and frames[0][0] <= ms:
            _, latest = frames.pop(0)
            latest = replace(latest, result_timestamp_ns=now, timing=None)
        if flow.near_field_session_id != session_id:
            session_id = flow.near_field_session_id
            session = session_for(flow)
            prepared = pending = None
        if pending is not None and pending[0] <= ms:
            _, prepared = pending
            pending = None
            prepared = replace(prepared, prepared_timestamp_ns=now, result_timestamp_ns=now)
            flow.grasp_planning_pending = False
        if (flow.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP and latest is not None
                and flow.near_field_observation_window_open(now)
                and flow.grasp_scene_capture_valid(latest, now)
                and flow.near_field_active_plan is None
                and (session_id, latest.frame_sequence) not in submitted):
            submitted.add((session_id, latest.frame_sequence))
            flow.record_grasp_planning_submission(latest, now)
            flow.grasp_planning_pending = True
            result = session.update(latest, locked_ids=flow.near_field_locked_ids,
                                    session_id=session_id, policy=flow.near_field_policy,
                                    handoff_prior=flow.near_field_handoff_prior,
                                    require_handoff=flow.near_field_handoff_required,
                                    recovery_context=flow.grasp_recovery_context(latest))
            # Result returns on another control tick, with no new camera frame.
            pending = (ms + poll_ms, result)
        clear = (None if prepared is None or prepared.selection.plan is None else
                 flow.near_field_plan_path_clear(prepared.selection.plan, 0))
        last = flow.step(now, perception=latest, heading_rad=0, cumulative_distance_m=distance,
                         left_speed_feedback_m_s=0 if last is None else last.linear_velocity_m_s,
                         right_speed_feedback_m_s=0 if last is None else last.linear_velocity_m_s,
                         near_field_preparation=prepared, near_field_path_clear=clear)
        if flow.state in {MatchState.BREAKUP_SETTLE, MatchState.BREAKUP_FORWARD,
                          MatchState.BREAKUP_BACKWARD}:
            assert last.gripper_posture is GripperPosture.CLOSED
            assert last.gripper_angles_deg is None
            assert flow._transport_target_classes == classes
            pushed |= last.linear_velocity_m_s > 0
            retreated |= last.linear_velocity_m_s < 0
        if last.reason == 'greedy_breakup_complete_replan_supplies':
            replanned = True
            assert flow.near_field_handoff_prior is None
            assert flow.grasp_task.recovery_count == 1
            assert flow._breakup_actual_backward_mm == pytest.approx(
                flow.config.breakup_backward_distance_m * 1000, abs=2)
        if flow.grasp_task is not None:
            assert flow.grasp_task is task
            assert task.deadline_ns == deadline
        assert flow._greedy_progress_rad == scan_progress
        if replanned and last.gripper_angles_deg is not None:
            opened = True
        if last.reason == 'greedy_return:supplementary_pickup_complete':
            break
    assert pushed and retreated and replanned and opened, last.reason
    assert last.reason == 'greedy_return:supplementary_pickup_complete'
    assert flow._transport_target_classes == classes + (K,)
    assert now < deadline


def test_supply_recovery_is_not_forced_to_aim_at_neighboring_orange():
    flow = loaded_flow()
    scene = snapshot_at(1, 100_000_000, (target(1, x=250), target(2, x=250, y=8, cls=O)))
    flow._record_pose_history(scene.capture_timestamp_ns, 0, 0)
    prepared = session_for(flow).update(scene, locked_ids=None, policy=flow.near_field_policy,
                                       recovery_context=flow.grasp_recovery_context(scene))
    assert prepared.action is GraspSceneAction.RECOVERY, prepared
    assert prepared.recovery_plan.aim_id == 1
    assert prepared.recovery_plan.backward_distance_mm == flow.config.breakup_backward_distance_m * 1000


def test_submitted_push_finishes_and_stops_before_expired_attempt_returns():
    from test_match_breakup import frozen_plan
    flow = loaded_flow()
    flow.config = replace(flow.config, grasp_task_timeout_ms=50)
    flow.grasp_task.deadline_ns = 50_000_000
    frozen_plan(flow, forward=200, approach=0)
    flow.state = MatchState.BREAKUP_FORWARD
    distance = 0.0
    last = None
    moved_after_deadline = False
    for ms in range(0, 1500, 10):
        now = ms * 1_000_000
        if last is not None:
            distance += last.linear_velocity_m_s * .01
        flow.observe_grasp_motion(motion_sample(now, count=round(distance*10000)))
        speed = 0 if last is None else last.linear_velocity_m_s
        last = flow.step(now, perception=None, heading_rad=0, cumulative_distance_m=distance,
                         left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        if flow.state is MatchState.BREAKUP_FORWARD:
            assert last.gripper_posture is GripperPosture.CLOSED
            moved_after_deadline |= now > 50_000_000 and last.linear_velocity_m_s > 0
        if last.reason == 'greedy_return:pickup_attempt_timeout':
            break
    assert moved_after_deadline
    assert last.reason == 'greedy_return:pickup_attempt_timeout'
    assert distance == pytest.approx(.2, abs=.001)
    assert flow._transport_target_classes == (G,)
    assert flow._stationary_motion.stationary_since(now) is not None


def test_ready_alternative_outranks_closed_recovery_of_handoff_target():
    flow = loaded_flow((G, K))
    handoff = target(1, x=250)
    flow._near_field_handoff_prior = NearFieldHandoffPrior(G, handoff.observation.ground_point, 1)
    assert not flow.near_field_handoff_required
    scene = snapshot_at(1, 100_000_000, (
        handoff, target(2, x=230, cls=B), target(3, x=250, y=180, cls=K),
    ))
    flow._record_pose_history(scene.capture_timestamp_ns, 0, 0)
    prepared = session_for(flow).update(scene, locked_ids=None, policy=flow.near_field_policy,
        handoff_prior=flow.near_field_handoff_prior, require_handoff=flow.near_field_handoff_required,
        recovery_context=flow.grasp_recovery_context(scene))
    assert prepared.action is GraspSceneAction.MOTION, prepared
    assert prepared.recovery_plan is None
    assert tuple(member.observation.target_class for member in prepared.selection.plan.members) == (K,)
    for ms in range(0, 401, 10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        flow._record_pose_history(ms*1_000_000, 0, 0)
    prepared = replace(prepared, session_id=flow.near_field_session_id,
                       prepared_timestamp_ns=400_000_000, result_timestamp_ns=400_000_000)
    decision = flow.step(400_000_000, perception=scene, heading_rad=0, cumulative_distance_m=0,
                        near_field_preparation=prepared, near_field_path_clear=True)
    assert flow.near_field_locked_ids == prepared.selection.plan.member_ids
    assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    turning = False
    for ms in range(410, 611, 10):
        now = ms*1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        decision = flow.step(now, perception=None, heading_rad=0, cumulative_distance_m=0,
                             near_field_preparation=prepared, near_field_path_clear=True)
        assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
        turning |= bool(decision.angular_velocity_rad_s)
    assert turning


def test_remaining_capacity_obstruction_can_recover_instead_of_abandoning_target():
    flow = loaded_flow((G, K))
    scene = snapshot_at(1, 100_000_000, (target(1, x=250), target(2, x=250, y=10, cls=K)))
    flow._record_pose_history(scene.capture_timestamp_ns, 0, 0)
    prepared = session_for(flow).update(scene, locked_ids=None, policy=flow.near_field_policy,
                                       recovery_context=flow.grasp_recovery_context(scene))
    assert prepared.action is GraspSceneAction.RECOVERY, prepared
    assert prepared.recovery_plan.backward_distance_mm == flow.config.breakup_backward_distance_m * 1000


@pytest.mark.parametrize('poll_ms', [5, 10])
def test_attempt_timeout_does_not_restart_same_region_after_renumbering(poll_ms):
    flow = loaded_flow()
    flow.config = replace(flow.config, grasp_task_timeout_ms=800)
    flow.grasp_task.deadline_ns = 800_000_000
    now = 800_000_000
    for stamp in range(0, now+1, 10_000_000):
        flow.observe_grasp_motion(motion_sample(stamp))
        flow._record_pose_history(stamp, 0, 0)
    decision = flow.step(now, perception=None, heading_rad=0, cumulative_distance_m=0)
    assert decision.reason == 'greedy_return:pickup_attempt_timeout'
    assert flow._near_field_failures[-1].field_point == FieldPoint(250, 0)
    flow._tracker.reset()
    moved = False
    for ms in range(800+poll_ms, 1600, poll_ms):
        now = ms*1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        scene = snapshot_at(ms, now, (target(99, x=250, timestamp=now, frame=ms),))
        decision = flow.step(now, perception=scene, heading_rad=0, cumulative_distance_m=0,
                             left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
        assert not flow._greedy_active
        moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    assert moved
    assert flow._transport_target_classes == (G,)


@pytest.mark.parametrize('risk', ['moving', 'old_frame', 'telemetry_lost', 'missing_heading'])
def test_recovery_needs_actual_stationary_capture_and_control_state(risk):
    flow = loaded_flow()
    scene = snapshot_at(1, 100_000_000, (target(1, x=250), target(2, x=230, cls=B)))
    flow._record_pose_history(scene.capture_timestamp_ns, 0, 0)
    prepared = session_for(flow).update(scene, locked_ids=None, policy=flow.near_field_policy,
                                       recovery_context=flow.grasp_recovery_context(scene))
    assert prepared.action is GraspSceneAction.RECOVERY
    now = 400_000_000
    for stamp in range(0, now+1, 10_000_000):
        if risk == 'telemetry_lost' and stamp > 150_000_000:
            continue
        count = stamp//10_000_000 if risk == 'moving' else 0
        if risk == 'old_frame' and 150_000_000 <= stamp <= 250_000_000:
            count = (stamp-150_000_000)//10_000_000
        elif risk == 'old_frame' and stamp > 250_000_000:
            count = 10
        flow.observe_grasp_motion(motion_sample(stamp, count=count))
    prepared = replace(prepared, session_id=flow.near_field_session_id,
                       prepared_timestamp_ns=now, result_timestamp_ns=now)
    decision = flow.step(now, perception=scene, heading_rad=None if risk == 'missing_heading' else 0,
                         cumulative_distance_m=0, near_field_preparation=prepared)
    assert decision.state is not MatchState.BREAKUP_FORWARD
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert decision.gripper_posture is GripperPosture.CLOSED


@pytest.mark.parametrize('risk', ['field_edge', 'danger_displacement', 'danger_without_k0'])
def test_no_recovery_can_override_unsafe_path_or_missing_danger_geometry(risk):
    flow = loaded_flow()
    if risk in {'field_edge', 'danger_displacement'}:
        flow._fallback_field_position = FieldPoint(1200 if risk == 'field_edge' else 900, 0)
    danger = target(2, x=230 if risk != 'danger_displacement' else 590, cls=B)
    if risk == 'danger_without_k0':
        danger = replace(danger, observation=replace(danger.observation, ground_point=None))
    scene = snapshot_at(1, 100_000_000, (target(1, x=250), danger))
    flow._record_pose_history(scene.capture_timestamp_ns, 0, 0)
    prepared = session_for(flow).update(scene, locked_ids=None, policy=flow.near_field_policy,
                                       recovery_context=flow.grasp_recovery_context(scene))
    assert prepared.recovery_plan is None
