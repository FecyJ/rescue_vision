"""Only positively resolved touching horizontal injured pairs trigger recovery."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from rescue_vision.app.breakup_planner import BreakupSceneContext
from rescue_vision.app.gripper_width_sequence import GraspPreparationSession, GraspSceneAction
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_field_grasp import GraspTargetTracker
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception.gripper_width import touching_horizontal_oranges
from rescue_vision.perception.types import TargetClass
from rescue_vision.tracking import TrackingConfig
from test_gripper_width_sequence import motion_sample, snapshot_at
from test_match_near_field import _sequence
from test_near_field_grasp import projector, selector, target

O, G, K, B = (TargetClass.ORANGE_INJURED, TargetClass.GREEN_SUPPLY,
               TargetClass.BLACK_CORE, TargetClass.BLUE_DANGER)


def orange_shape(kind='pair', *, angle=0, i=1, x=250, y=0, cls=O):
    item = target(i, x=x, y=y, cls=cls, width=180, depth=140)
    mask = np.zeros_like(item.observation.color_segmentation.mask)
    if kind == 'pair':
        mask[25:65, 25:105] = 255
        mask[65:105, 55:135] = 255
    elif kind == 'separated':
        mask[15:55, 25:105] = 255
        mask[75:115, 55:135] = 255
    elif kind == 'side_by_side':
        mask[45:85, 5:85] = 255
        mask[45:85, 90:170] = 255
    elif kind == 'three_bodies':
        mask[5:35, 15:90] = 255
        mask[38:68, 40:115] = 255
        mask[71:101, 65:140] = 255
    elif kind == 'surface_bands':
        mask[25:60, 25:105] = 255
        mask[63:98, 25:105] = 255
    elif kind == 'single':
        mask[45:85, 25:105] = 255
    elif kind == 'small_notches':
        mask[45:85, 25:105] = 255
        mask[62:68, 25:30] = 0
        mask[62:68, 100:105] = 0
    elif kind == 'hole':
        mask[45:85, 25:105] = 255
        mask[60:70, 55:75] = 0
    elif kind == 'slanted_single':
        cv2.fillPoly(mask, [np.asarray(((25, 45), (100, 50), (110, 85), (35, 80)))], 255)
    elif kind == 'partial_shadow':
        cv2.fillPoly(mask, [np.asarray(((25, 45), (105, 45), (100, 85),
                                      (35, 85), (40, 65), (25, 65)))], 255)
    elif kind == 'large_single':
        mask[30:100, 20:160] = 255
    else:
        raise AssertionError(kind)
    if angle:
        mask = cv2.warpAffine(mask, cv2.getRotationMatrix2D((90, 70), angle, 1),
                              (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST)
    segmentation = replace(item.observation.color_segmentation, mask=mask,
                           color_fraction=cv2.countNonZero(mask) / mask.size)
    return replace(item, observation=replace(item.observation, color_segmentation=segmentation))


def session(planner=None):
    planner = selector(confirmation_frames=1) if planner is None else planner
    return GraspPreparationSession(
        GraspTargetTracker(TrackingConfig(1, 80, .1, 1200, 1, .1).build_tracker(),
                           projector(), planner.config), planner)


def context():
    config = load_runtime_config('configs/runtime.match.yaml')
    return BreakupSceneContext(
        replace(config.match, breakup_confirmation_frames=1,
                cluster_min_detections=2, misgrasp_breakup_forward_distance_m=.2),
        FieldPoint(0, 0), 0, config.world.static_map,
        (-1500, 1500, -1500, 1500), 110.15)


@pytest.mark.parametrize('angle', [-15, 0, 15])
def test_offset_touching_pair_in_one_model_box_is_recognized(angle):
    item = orange_shape(angle=angle)
    assert touching_horizontal_oranges(item.observation)
    selection = selector().select((item,))
    assert selection.plan is None
    assert selection.rejections == ('orange_horizontal_contact_track:1',)


@pytest.mark.parametrize('angle', [-15, 0, 15])
@pytest.mark.parametrize('kind', ['single', 'slanted_single', 'large_single', 'small_notches',
                                 'hole', 'partial_shadow', 'surface_bands', 'separated',
                                 'side_by_side', 'three_bodies'])
def test_independent_or_ambiguous_orange_is_not_a_touching_pair(kind, angle):
    assert not touching_horizontal_oranges(orange_shape(kind, angle=angle).observation)


@pytest.mark.parametrize('cls', [G, K, B])
def test_same_colour_geometry_cannot_override_model_class(cls):
    assert not touching_horizontal_oranges(orange_shape(cls=cls).observation)


def test_two_current_orange_boxes_require_front_back_contact():
    first = target(1, x=250, cls=O, width=80, depth=40)
    second = target(2, x=210, y=-30, cls=O, width=80, depth=40)
    assert touching_horizontal_oranges(first.observation, (second.observation,))
    assert touching_horizontal_oranges(second.observation, (first.observation,))
    for peer in (target(2, x=170, y=-30, cls=O, width=80, depth=40),
                 target(2, x=250, y=-90, cls=O, width=80, depth=40)):
        assert not touching_horizontal_oranges(first.observation, (peer.observation,))
    for peer in (first.observation, replace(second.observation, frame_sequence=1),
                 replace(second.observation, capture_timestamp_ns=1, result_timestamp_ns=1)):
        assert not touching_horizontal_oranges(first.observation, (peer,))


@pytest.mark.parametrize('merged', [True, False])
@pytest.mark.parametrize('extra_mm', [0, 50])
def test_pair_uses_its_configured_extra_with_real_k0(merged, extra_mm):
    members = (orange_shape(),) if merged else (
        target(1, x=250, cls=O, width=80, depth=40),
        target(2, x=210, y=-30, cls=O, width=80, depth=40))
    scene = snapshot_at(1, 100_000_000, members)
    recovery = context()
    recovery = replace(recovery, config=replace(recovery.config, breakup_forward_extra_mm=150,
                                               misgrasp_breakup_forward_extra_mm=35,
                                               orange_breakup_forward_extra_mm=extra_mm))
    prepared = session().update(scene, locked_ids=None, recovery_context=recovery)
    assert prepared.selection.plan is None
    assert prepared.action is GraspSceneAction.RECOVERY, prepared.recovery_rejections
    assert prepared.ready
    plan = prepared.recovery_plan
    assert plan.forward_distance_mm == pytest.approx(200 + extra_mm)
    assert plan.backward_distance_mm == pytest.approx(recovery.config.misgrasp_breakup_backward_distance_m * 1000)
    assert plan.aim_field in tuple(FieldPoint(m.observation.ground_point.x,
                                           m.observation.ground_point.y) for m in members)
    assert len(prepared.targets) == len(members)


def test_orange_extra_is_trimmed_by_the_pairs_swept_extent():
    recovery = context()
    recovery = replace(recovery, config=replace(recovery.config, orange_breakup_forward_extra_mm=50),
                       field_bounds=(-1500, 650, -1500, 1500))
    scene = snapshot_at(1, 100_000_000, (orange_shape(),))

    prepared = session().update(scene, locked_ids=None, recovery_context=recovery)

    assert prepared.action is GraspSceneAction.RECOVERY
    assert prepared.recovery_plan.forward_distance_mm == pytest.approx(210)


def test_executable_single_orange_wins_over_pair_recovery():
    planner = selector(confirmation_frames=1)
    members = (orange_shape(x=400, y=-250), target(2, x=250, y=0, cls=O, width=80, depth=40))
    prepared = session(planner).update(snapshot_at(1, 100_000_000, members),
                                      locked_ids=None, recovery_context=context())
    assert prepared.action is GraspSceneAction.GRASP
    assert prepared.selection.plan.member_ids == (2,)
    assert prepared.recovery_plan is None


def test_pair_appearing_in_locked_orange_path_is_rechecked():
    planner = selector()
    single = target(1, x=250, cls=O, width=80, depth=40)
    plan = planner.select((single,)).plan
    assert plan is not None
    assert planner.recheck(plan, (orange_shape(),), progress_mm=0) == 'orange_horizontal_contact_track:1'


@pytest.mark.parametrize('risk', ['missing_k0', 'danger_without_k0', 'field_boundary'])
def test_pair_does_not_bypass_contact_or_complete_push_checks(risk):
    item = orange_shape()
    members = [item]
    ctx = context()
    if risk == 'missing_k0':
        members[0] = replace(item, observation=replace(item.observation, ground_point=None, k0=None))
    elif risk == 'danger_without_k0':
        danger = target(2, x=260, cls=B)
        members.append(replace(danger, observation=replace(danger.observation, ground_point=None)))
    else:
        # Robot fits, but the merged pair's complete physical extent does not.
        ctx = replace(ctx, field_bounds=(-1500, 550, -1500, 1500))
    prepared = session().update(snapshot_at(1, 100_000_000, members),
                                locked_ids=None, recovery_context=ctx)
    assert prepared.recovery_plan is None
    assert not prepared.ready


@pytest.mark.parametrize('poll_ms,period_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
def test_pair_push_reselect_and_single_grasp_advance_with_delayed_frames(
    poll_ms, period_ms, delay_ms,
):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200,
                          breakup_confirmation_frames=1, cluster_min_detections=2,
                          misgrasp_breakup_forward_distance_m=.2,
                          orange_breakup_forward_extra_mm=55,
                          safe_zone_calibration_stop_confirm_time_s=.01,
                          grasp_task_timeout_ms=18000)
    flow._started = True
    flow._latest_heading_rad = 0
    flow._near_field_pickup.entry_confirmation_enabled = False
    flow._record_pose_history(0, 0, 0)
    flow._adopt_grasp_task(0, track_id=1, target_class=O,
                          point=GroundPoint(250, 0), field=FieldPoint(250, 0))
    flow._begin_near_field_grasp(0)
    task = flow.grasp_task
    deadline = task.deadline_ns
    worker = session()
    session_id = flow.near_field_session_id
    distance = peak = 0.0
    frames = []
    latest = prepared = pending = last = None
    submitted = set()
    pushed = retreated = replanned = opened = False
    for ms in range(0, 18000, poll_ms):
        now = ms * 1_000_000
        if last is not None:
            distance += last.linear_velocity_m_s * poll_ms / 1000
        peak = max(peak, distance)
        flow.observe_grasp_motion(motion_sample(now, count=round(distance * 10000)))
        if ms >= 100 and (ms - 100) % period_ms == 0:
            shifted = peak > .05
            members = [target(1, x=250+max(0, peak*1000-100)-distance*1000,
                              cls=O, width=80, depth=40)] if shifted else [orange_shape(x=250-distance*1000)]
            if ms % (2 * period_ms):
                members.append(target(99, x=650, y=400, cls=K))
            frames.append((ms+delay_ms, snapshot_at(ms//period_ms+1, now, members)))
        while frames and frames[0][0] <= ms:
            _, latest = frames.pop(0)
            latest = replace(latest, result_timestamp_ns=now, timing=None)
        if flow.near_field_session_id != session_id:
            session_id = flow.near_field_session_id
            worker = session()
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
            result = worker.update(latest, locked_ids=flow.near_field_locked_ids,
                                   session_id=session_id, policy=flow.near_field_policy,
                                   handoff_prior=flow.near_field_handoff_prior,
                                   recovery_context=flow.grasp_recovery_context(latest))
            # The planning result returns on a tick without a new image.
            pending = (ms+poll_ms, result)
        clear = None if prepared is None or prepared.selection.plan is None else flow.near_field_plan_path_clear(prepared.selection.plan, 0)
        last = flow.step(now, perception=latest, heading_rad=0, cumulative_distance_m=distance,
                         left_speed_feedback_m_s=0 if last is None else last.linear_velocity_m_s,
                         right_speed_feedback_m_s=0 if last is None else last.linear_velocity_m_s,
                         near_field_preparation=prepared, near_field_path_clear=clear)
        if flow.state in {MatchState.BREAKUP_SETTLE, MatchState.BREAKUP_FORWARD, MatchState.BREAKUP_BACKWARD}:
            assert last.gripper_posture is GripperPosture.CLOSED
            assert last.gripper_angles_deg is None
            pushed |= last.linear_velocity_m_s > 0
            retreated |= last.linear_velocity_m_s < 0
        if last.reason == 'breakup_complete_replan_grasp_task':
            replanned = True
            assert flow._breakup_actual_forward_mm == pytest.approx(255, abs=1)
            assert flow._breakup_actual_backward_mm == pytest.approx(80, abs=1)
        if flow.grasp_task is not None:
            assert flow.grasp_task is task
            assert task.deadline_ns == deadline
        if replanned and last.gripper_angles_deg is not None:
            opened = True
        if opened and flow._transport_target_classes == (O,) and flow.grasp_task is None:
            break
    assert pushed and retreated and replanned and opened, last.reason
    assert flow._transport_target_classes == (O,)
    assert flow.grasp_task is None
    assert now < deadline


@pytest.mark.parametrize('poll_ms,delay_ms', [(5, 300), (10, 600)])
@pytest.mark.parametrize('risk', ['moving', 'old_frame', 'telemetry_lost', 'missing_heading'])
def test_pair_recovery_cannot_commit_without_stationary_capture_or_control_state(poll_ms, delay_ms, risk):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow._started = True
    flow._latest_heading_rad = 0
    flow._record_pose_history(0, 0, 0)
    flow._adopt_grasp_task(0, track_id=1, target_class=O,
                          point=GroundPoint(250, 0), field=FieldPoint(250, 0))
    flow._begin_near_field_grasp(0)
    scene = snapshot_at(1, 100_000_000, (orange_shape(),))
    prepared = session().update(scene, locked_ids=None, recovery_context=context())
    assert prepared.action is GraspSceneAction.RECOVERY
    now = (100 + delay_ms) * 1_000_000
    for stamp in range(0, now+1, poll_ms * 1_000_000):
        if risk == 'telemetry_lost' and stamp > 150_000_000:
            continue
        count = stamp // (poll_ms * 1_000_000) if risk == 'moving' else 0
        if risk == 'old_frame' and 150_000_000 <= stamp <= 250_000_000:
            count = (stamp-150_000_000) // (poll_ms * 1_000_000)
        elif risk == 'old_frame' and stamp > 250_000_000:
            count = 100 // poll_ms
        flow.observe_grasp_motion(motion_sample(stamp, count=count))
        flow._record_pose_history(stamp, 0, 0)
    prepared = replace(prepared, session_id=flow.near_field_session_id,
                       prepared_timestamp_ns=now, result_timestamp_ns=now)
    decision = flow.step(now, perception=scene, heading_rad=None if risk == 'missing_heading' else 0,
                         cumulative_distance_m=0, near_field_preparation=prepared)
    assert decision.state is not MatchState.BREAKUP_FORWARD
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert decision.gripper_posture is GripperPosture.CLOSED


@pytest.mark.parametrize('poll_ms,period_ms,delay_ms', [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize("origin,pair_x_mm,rejection", [
    (FieldPoint(0, -930), 450, "breakup_origin_in_safe_zone_margin"),
    (FieldPoint(0, -915), 450, "fixed_push_path_blocked"),
    (FieldPoint(1060, 0), 250, "edge_target_requires_direct_grasp"),
])
def test_unreachable_pair_exits_and_moves_even_when_same_region_reappears(
    poll_ms, period_ms, delay_ms, origin, pair_x_mm, rejection,
):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200,
                          breakup_confirmation_frames=1, misgrasp_breakup_forward_distance_m=.2,
                          safe_zone_calibration_stop_confirm_time_s=.01,
                          grasp_task_timeout_ms=4000)
    flow._started = True
    flow._fallback_field_position = origin
    flow._latest_heading_rad = 0
    flow._record_pose_history(0, 0, 0)
    flow._adopt_grasp_task(0, track_id=1, target_class=O,
                          point=GroundPoint(pair_x_mm, 0),
                          field=FieldPoint(origin.x + pair_x_mm, origin.y))
    flow._begin_near_field_grasp(0)
    task = flow.grasp_task
    worker = session()
    recovery_context = context()
    recovery_context = replace(
        recovery_context, origin=origin,
        config=replace(recovery_context.config, safe_zone_path_margin_mm=170,
                       breakup_gripper_offset_mm=200),
    )
    latest = prepared = pending = last = None
    frames = []
    exited_at = None
    moved_after_exit = False
    distance = 0.0
    for ms in range(0, 4000, poll_ms):
        now = ms * 1_000_000
        if last is not None:
            distance += last.linear_velocity_m_s * poll_ms / 1000
        flow.observe_grasp_motion(motion_sample(now, count=10000 + round(distance * 10000)))
        if ms >= 100 and (ms-100) % period_ms == 0:
            members = (orange_shape(i=1 if exited_at is None else 99, x=pair_x_mm-distance*1000),)
            frames.append((ms+delay_ms, snapshot_at(ms//period_ms+1, now, members)))
        if pending is not None:
            prepared = replace(pending, prepared_timestamp_ns=now)
            pending = None
        while frames and frames[0][0] <= ms:
            _, latest = frames.pop(0)
            latest = replace(latest, result_timestamp_ns=now, timing=None)
            if exited_at is None:
                pending = worker.update(latest, locked_ids=None, session_id=flow.near_field_session_id,
                                        recovery_context=recovery_context)
                assert pending.recovery_plan is None
                assert pending.action is GraspSceneAction.EXIT
                assert any(rejection in reason for reason in pending.recovery_rejections)
        speed = 0 if last is None else last.linear_velocity_m_s
        last = flow.step(now, perception=latest, heading_rad=0, cumulative_distance_m=distance,
                         left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed,
                         near_field_preparation=prepared)
        assert last.state not in {MatchState.BREAKUP_FORWARD, MatchState.BREAKUP_BACKWARD}
        if flow.grasp_task is not task and exited_at is None:
            exited_at = now
        if exited_at is not None:
            moved_after_exit |= bool(last.linear_velocity_m_s or last.angular_velocity_rad_s)
            assert flow.grasp_task is not task
        if exited_at is not None and now > exited_at + (delay_ms+2*period_ms)*1_000_000:
            break
    assert exited_at is not None and exited_at < 2_500_000_000, last.reason
    assert moved_after_exit, last.reason


@pytest.mark.parametrize("origin_x_mm", [0, 1060])
def test_single_orange_with_surface_notches_keeps_normal_grasp(origin_x_mm):
    prepared = session().update(snapshot_at(1, 100_000_000, (orange_shape('small_notches'),)),
                                locked_ids=None,
                                recovery_context=replace(context(), origin=FieldPoint(origin_x_mm, 0)))
    assert prepared.action is GraspSceneAction.GRASP
    assert prepared.selection.plan.member_ids == (1,)
    assert prepared.recovery_plan is None


def test_new_touching_pair_invalidates_cached_single_orange_confirmation():
    worker = session()
    first = worker.update(snapshot_at(1, 100_000_000, (
        target(1, x=250, cls=O, width=80, depth=40),)), locked_ids=None)
    assert first.ready and first.selection.plan is not None
    scene = snapshot_at(2, 350_000_000, (orange_shape(),))
    changed = worker.update(scene, locked_ids=first.selection.plan.member_ids,
                            recovery_context=context())
    assert changed.selection.plan is None
    assert changed.action is GraspSceneAction.RECOVERY
    assert changed.ready
    assert worker.update(scene, locked_ids=first.selection.plan.member_ids,
                         recovery_context=context()) is changed
