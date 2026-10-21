"""No-plan supply scenes must cause scanning, delivery, or measured relocation."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GraspPreparation, GraspPreparationSession
from rescue_vision.app.match import MatchState, GripperPosture
from rescue_vision.app.near_field_grasp import GraspTargetTracker, GraspSelection, NearFieldHandoffPrior
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.tracking import TrackingConfig
from test_gripper_width_sequence import motion_sample, snapshot_at
from test_match_near_field import _sequence
from test_near_field_grasp import GREEN, BLACK, BLUE, projector, selector, target
from test_near_gripper_control import near


def loaded_scan():
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow._started = True
    flow._latest_heading_rad = 0.0
    flow.config = replace(flow.config, green_max_age_ms=1200, opportunistic_single_green_enabled=True)
    flow._transport_target_classes = (GREEN, BLACK)
    flow._latest_near_observation = near(0, (GREEN, BLACK))
    flow._cargo_capture_floor_ns = 0
    flow._begin_greedy_scan(0)
    return flow


def test_supplementary_failure_belongs_to_current_handoff_not_old_task_entry():
    flow = loaded_scan()
    flow._adopt_grasp_task(0, track_id=47, target_class=GREEN,
        point=GroundPoint(270, 0), field=FieldPoint(270, 0))
    flow.grasp_task.failure_recorded_revision = flow.grasp_task.scene_revision
    flow._near_field_handoff_prior = NearFieldHandoffPrior(GREEN, GroundPoint(350, 0), 52)
    flow._latest_perception = snapshot_at(1, 100_000_000, (target(x=350),))
    flow._remember_near_field_failure(100_000_000, 'no_safe_supplementary_grasp')
    assert len(flow._near_field_failures) == 1
    failure = flow._near_field_failures[0]
    assert failure.field_point == FieldPoint(350, 0)
    assert failure.track_id == 52
    assert failure.target_class is GREEN
    assert flow._failed_grasp_scene_entries == [(GREEN, FieldPoint(350, 0))]


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250), (10,600,400)])
def test_capacity_blocked_supplementary_scene_scans_instead_of_using_twenty_seconds(poll_ms, delay_ms, period_ms):
    flow = loaded_scan()
    flow._adopt_grasp_task(0, track_id=47, target_class=GREEN,
        point=GroundPoint(270, 0), field=FieldPoint(270, 0))
    flow.grasp_task.failure_recorded_revision = flow.grasp_task.scene_revision
    planner = selector(confirmation_frames=1)
    session_id = -1
    prepared = latest = session = None
    queue = []
    blocked_at = None
    moved = False
    for ms in range(0, 2500, poll_ms):
        now = ms*1_000_000
        flow._record_pose_history(now, 0.0, 0.0)
        flow.observe_grasp_motion(motion_sample(now))
        if ms % period_ms == 0:
            members = (target(x=350, width=80, depth=80, timestamp=now, frame=ms//period_ms+1),
                       target(2,x=385,cls=BLACK,width=80,depth=80,timestamp=now,frame=ms//period_ms+1),
                       target(3,x=420,width=80,depth=80,timestamp=now,frame=ms//period_ms+1))
            if (ms//period_ms) % 2:
                members += (target(4,x=700,y=400,timestamp=now,frame=ms//period_ms+1),)
            snap = snapshot_at(ms//period_ms+1, now, members)
            queue.append((ms+delay_ms, replace(snap,result_timestamp_ns=now+delay_ms*1_000_000,timing=None)))
        while queue and queue[0][0] <= ms:
            _, latest = queue.pop(0)
        if flow.near_field_session_id != session_id:
            session_id = flow.near_field_session_id
            session = GraspPreparationSession(GraspTargetTracker(
                TrackingConfig(2,80,.1,500,1,.1).build_tracker(),projector(),planner.config),planner)
            prepared = None
        if (latest is not None and flow.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
                and flow.grasp_scene_capture_valid(latest, now)):
            result = session.update(latest,locked_ids=flow.near_field_locked_ids,
                session_id=session_id,policy=flow.near_field_policy,handoff_prior=flow.near_field_handoff_prior,
                require_handoff=flow.near_field_handoff_required)
            if prepared is None or prepared.capture_timestamp_ns != result.capture_timestamp_ns:
                prepared = replace(result,prepared_timestamp_ns=now)
            if 'incidental_capacity_exceeded' in result.selection.rejections:
                blocked_at = ms if blocked_at is None else blocked_at
        decision = flow.step(now, perception=latest, near_observation=near(ms,(GREEN,BLACK)),
            heading_rad=0.0,cumulative_distance_m=0.0,
            left_speed_feedback_m_s=0.0,right_speed_feedback_m_s=0.0,
            near_field_preparation=prepared,near_field_path_clear=None)
        if blocked_at is not None and flow._near_field_failures:
            # The first failure is the actual candidate, not the old nearby
            # target retained by the task's coarse identity association.
            assert flow._near_field_failures[0].field_point.x == pytest.approx(350)
            moved = bool(decision.angular_velocity_rad_s or decision.linear_velocity_m_s)
            if moved:
                break
    assert blocked_at is not None
    assert moved, decision.reason
    assert ms <= delay_ms+2*period_ms+500
    assert flow.carried_target_count == 2
    assert decision.gripper_posture is GripperPosture.CLOSED


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250), (10,600,400)])
def test_rejected_full_scene_changes_position_before_same_region_can_take_over(poll_ms,delay_ms,period_ms):
    flow = _sequence(transports=1,max_observation_age_ms=1200)
    flow._started = True
    flow.config = replace(flow.config,green_max_age_ms=1200)
    flow._fallback_field_position = FieldPoint(500, 0)
    flow._latest_heading_rad = 0.0
    flow._latest_cumulative_distance_m = 0.0
    flow._begin_near_field_grasp(0,handoff_prior=NearFieldHandoffPrior(GREEN,GroundPoint(350,0),52))
    capture_ns=period_ms*1_000_000
    members=(target(x=350,timestamp=capture_ns,frame=1),target(2,x=320,cls=BLUE,timestamp=capture_ns,frame=1))
    scene=replace(snapshot_at(1,capture_ns,members),result_timestamp_ns=(period_ms+delay_ms)*1_000_000,timing=None)
    rejected=GraspPreparation(capture_ns,GraspSelection(None,('blocked_target:2:blue_danger',)),members,
        session_id=flow.near_field_session_id,result_timestamp_ns=scene.result_timestamp_ns,
        prepared_timestamp_ns=scene.result_timestamp_ns+20_000_000,recovery_checked=True,
        recovery_rejections=('aim=1 reason=fixed_push_path_blocked',))
    decision=None
    for ms in range(0,period_ms+delay_ms+41,poll_ms):
        now=ms*1_000_000
        flow._record_pose_history(now,0.0,0.0)
        flow.observe_grasp_motion(motion_sample(now))
        if ms<period_ms+delay_ms+20:continue
        decision=flow.step(now,perception=scene,heading_rad=0.0,cumulative_distance_m=0.0,
            left_speed_feedback_m_s=0.0,right_speed_feedback_m_s=0.0,
            near_field_preparation=rejected,near_field_path_clear=None)
        if decision.state is MatchState.RELOCATE_FORWARD:break
    assert decision.state is MatchState.RELOCATE_FORWARD
    assert flow._relocate_for_failed_grasp
    assert 'fixed_push_path_blocked' in flow.near_field_last_failure_diagnostic
    assert 'blocked_target:2:blue_danger' in flow.near_field_last_failure_diagnostic
    for offset in range(poll_ms,1001,poll_ms):
        now=(ms+offset)*1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        # A new frame of the same region, with a different peripheral member,
        # must not interrupt the measured escape back to center.
        newer=replace(scene,frame_sequence=2,capture_timestamp_ns=now-period_ms*1_000_000,
            result_timestamp_ns=now,timing=None,observations=tuple(replace(m.observation,
                frame_sequence=2,capture_timestamp_ns=now-period_ms*1_000_000,result_timestamp_ns=now)
                for m in members[:1]))
        decision=flow.step(now,perception=newer,heading_rad=0.0,cumulative_distance_m=0.0,
            left_speed_feedback_m_s=0.0,right_speed_feedback_m_s=0.0)
        assert decision.state is MatchState.RELOCATE_FORWARD
        if decision.angular_velocity_rad_s or decision.linear_velocity_m_s:break
    assert decision.angular_velocity_rad_s or decision.linear_velocity_m_s


@pytest.mark.parametrize('poll_ms', [5, 10])
def test_full_scene_failure_at_center_finishes_a_measured_retreat(poll_ms):
    from rescue_vision.config import load_runtime_config
    flow = _sequence(transports=1,max_observation_age_ms=1200)
    flow.config = replace(flow.config,misgrasp_backup_distance_m=load_runtime_config(
        'configs/runtime.match.yaml').match.misgrasp_backup_distance_m)
    flow._started = True
    flow._latest_heading_rad = 0.0
    flow._latest_cumulative_distance_m = 0.0
    for ms in range(0,101,10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=10000))
        flow._record_pose_history(ms*1_000_000,0.0,0.0)
    first = flow._return_to_near_field_search(100_000_000,'no_safe_grasp_or_recovery')
    assert first.state is MatchState.RELOCATE_FORWARD
    assert flow._relocate_for_failed_grasp
    assert flow._relocate_retreat_distance_m == flow.config.misgrasp_backup_distance_m
    speed = distance = 0.0
    complete = False
    for ms in range(100+poll_ms,5100,poll_ms):
        distance += speed*poll_ms/1000
        now=ms*1_000_000
        flow.observe_grasp_motion(motion_sample(now,count=10000+round(distance*10000)))
        # The same supply group can reappear before the escape is finished.
        scene=snapshot_at(ms//250+1,max(100_000_000,now-300_000_000),
            (target(x=350-distance*1000),target(2,x=385-distance*1000,cls=BLACK)))
        scene=replace(scene,result_timestamp_ns=now,timing=None)
        decision=flow.step(now,perception=scene,heading_rad=0.0,cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        speed=decision.linear_velocity_m_s
        if decision.reason == 'grasp_scene_retreat_complete_resume_search':
            complete = True
            break
        assert decision.state is MatchState.RELOCATE_FORWARD
    assert complete, decision.reason
    assert -.17 <= distance <= -.13
    assert not flow._relocate_for_failed_grasp
    assert flow._relocate_retreat_distance_m is None


def test_failed_supplementary_handoff_stays_excluded_after_new_frame_and_renumbering():
    flow=loaded_scan()
    for ms in range(0,601,10):
        flow._record_pose_history(ms*1_000_000,0.0,0.0)
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
    flow._adopt_grasp_task(0,track_id=47,target_class=GREEN,
        point=GroundPoint(270,0),field=FieldPoint(270,0))
    flow._near_field_handoff_prior=NearFieldHandoffPrior(GREEN,GroundPoint(350,0),52)
    flow._latest_perception=snapshot_at(1,100_000_000,(target(x=350),))
    flow._remember_near_field_failure(100_000_000,'no_safe_supplementary_grasp')
    flow._near_field_handoff_prior=None
    flow._tracker.reset()
    newer=snapshot_at(2,400_000_000,(target(99,x=350),))
    flow._latest_perception=newer
    flow._update_tracker(600_000_000,newer)
    candidate=flow._tracker.tracks[0]
    assert flow._supplementary_failure_unchanged(replace(candidate,track_id=99),600_000_000)
    assert flow._find_approach_seed(600_000_000) is None
    shifted=replace(candidate,ground_point=GroundPoint(420,0))
    assert not flow._supplementary_failure_unchanged(shifted,600_000_000)
