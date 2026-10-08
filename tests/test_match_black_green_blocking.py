"""Occluded supplies share one stopped scene and advance despite slow perception."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GraspPreparationSession
from rescue_vision.app.near_field_grasp import GraspTargetTracker, NearFieldHandoffPrior, NearFieldGraspPolicy
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.perception import TargetClass
from rescue_vision.tracking import TrackingConfig
from test_gripper_width_sequence import motion_sample, snapshot_at
from test_match_near_field import _sequence
from test_near_field_grasp import GREEN, BLACK, BLUE, ORANGE, projector, selector, target


def stopped_session(planner):
    return GraspPreparationSession(
        GraspTargetTracker(TrackingConfig(2, 80, .1, 500, 1, .1).build_tracker(),
                           projector(), planner.config), planner)


@pytest.mark.parametrize('classes', [(GREEN, BLACK), (GREEN, GREEN), (BLACK, BLACK)])
@pytest.mark.parametrize('separation_mm', [5, 30])
def test_overlapping_supplies_form_a_group_on_the_first_frame(classes, separation_mm):
    planner = selector(confirmation_frames=1)
    members = tuple(target(i+1, x=350+i*separation_mm, cls=cls,
                           width=100, depth=100, timestamp=100_000_000, frame=1)
                    for i, cls in enumerate(classes))
    result = stopped_session(planner).update(snapshot_at(1, 100_000_000, members), locked_ids=None,
        handoff_prior=NearFieldHandoffPrior(classes[0], GroundPoint(350, 0), 52))
    assert members[0].observation.box.iou(members[1].observation.box) > .2
    # Same-class duplicate detections belong to the tracker, not another IoU gate.
    if len(result.targets) == 1:
        assert classes[0] is classes[1] and separation_mm == 5
    else:
        assert len(result.selection.plan.members) == 2
    assert result.ready
    assert result.selection.plan is not None
    assert all(item.confirmed for item in result.targets)
    assert not any(reason.startswith(('blocked_target:', 'target_not_isolated_track:'))
                   for reason in result.selection.rejections)


@pytest.mark.parametrize('case', ['blue', 'injured', 'capacity', 'delivered', 'missing_geometry'])
def test_supply_overlap_does_not_bypass_real_rule_or_geometry_constraints(case):
    planner = selector(confirmation_frames=1)
    classes = (GREEN, BLUE if case == 'blue' else ORANGE if case == 'injured' else BLACK)
    members = tuple(target(i+1, x=350+i*5, cls=cls, width=100, depth=100,
                           timestamp=100_000_000, frame=1) for i, cls in enumerate(classes))
    if case == 'missing_geometry':
        members = (members[0], replace(members[1], observation=replace(
            members[1].observation, ground_point=None, k0=None)))
    result = stopped_session(planner).update(snapshot_at(1, 100_000_000, members), locked_ids=None,
        policy=NearFieldGraspPolicy(frozenset((GREEN, BLACK)), 1 if case == 'capacity' else 3),
        excluded_observation_indices=frozenset((1,)) if case == 'delivered' else frozenset(),
        handoff_prior=NearFieldHandoffPrior(GREEN, GroundPoint(350, 0), 52))
    if case == 'missing_geometry':
        assert all(item.observation.ground_point is not None
                   for item in result.selection.plan.members)
        assert len(result.selection.plan.members) == 1
    else:
        assert result.selection.plan is None, case


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250), (10,600,400)])
def test_async_overlapping_group_advances_without_another_camera_frame(poll_ms, delay_ms, period_ms):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow._started = True
    flow._latest_heading_rad = 0.0
    flow.config = replace(flow.config, green_max_age_ms=1200)
    flow._begin_near_field_grasp(0, handoff_prior=NearFieldHandoffPrior(GREEN, GroundPoint(350, 0), 52))
    planner = selector(confirmation_frames=1)
    session = stopped_session(planner)
    capture_ns = period_ms * 1_000_000
    members = (target(x=350, width=100, depth=100, timestamp=capture_ns, frame=1),
               target(2, x=380, cls=BLACK, width=100, depth=100, timestamp=capture_ns, frame=1))
    scene = snapshot_at(1, capture_ns, members)
    scene = replace(scene, result_timestamp_ns=(period_ms+delay_ms)*1_000_000, timing=None)
    prepared = latest = None
    deadline = flow.grasp_task.deadline_ns
    for ms in range(0, period_ms+delay_ms+401, poll_ms):
        now = ms*1_000_000
        flow._record_pose_history(now, 0.0, 0.0)
        flow.observe_grasp_motion(motion_sample(now))
        if ms < period_ms+delay_ms:
            continue
        if ms == period_ms+delay_ms:
            latest = scene
            flow.record_grasp_planning_submission(scene, now)
            prepared = session.update(scene, locked_ids=None, session_id=flow.near_field_session_id,
                handoff_prior=flow.near_field_handoff_prior, policy=flow.near_field_policy)
            assert prepared.ready
        result = None if prepared is None or ms < period_ms+delay_ms+20 else replace(
            prepared, prepared_timestamp_ns=(period_ms+delay_ms+20)*1_000_000)
        clear = None if result is None else flow.near_field_plan_path_clear(result.selection.plan, 0.0)
        decision = flow.step(now, perception=latest, heading_rad=0.0, cumulative_distance_m=0.0,
            left_speed_feedback_m_s=0.0, right_speed_feedback_m_s=0.0,
            near_field_preparation=result, near_field_path_clear=clear)
        assert flow.grasp_task.deadline_ns == deadline
        if decision.linear_velocity_m_s > 0:
            break
    assert decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
    assert decision.linear_velocity_m_s > 0, decision.reason
    assert ms <= period_ms+delay_ms+100
    assert flow._latest_perception is scene


@pytest.mark.parametrize('case', ['motion', 'invalid_telemetry', 'old_frame', 'danger_intrusion'])
def test_overlapping_group_still_refuses_invalid_motion_evidence_or_new_danger(case):
    from rescue_vision.motion.protocol import SensorFlags
    flow = _sequence(transports=1,max_observation_age_ms=1200)
    flow._started = True
    flow._latest_heading_rad = 0.0
    flow.config = replace(flow.config,green_max_age_ms=1200)
    flow._begin_near_field_grasp(0,handoff_prior=NearFieldHandoffPrior(GREEN,GroundPoint(350,0),52))
    for ms in range(0,1001,10):
        flow._record_pose_history(ms*1_000_000,0.0,0.0)
        flow.observe_grasp_motion(motion_sample(ms*1_000_000,
            count=ms if case=='motion' and ms>=800 else 0,
            flags=SensorFlags(0) if case=='invalid_telemetry' and ms>=800 else SensorFlags(13)))
    capture=0 if case=='old_frame' else 400_000_000
    members=(target(x=350,width=100,depth=100,timestamp=capture,frame=1),
             target(2,x=380,cls=BLACK,width=100,depth=100,timestamp=capture,frame=1))
    scene=replace(snapshot_at(1,capture,members),result_timestamp_ns=1_000_000_000,timing=None)
    result=stopped_session(selector(confirmation_frames=1)).update(scene,locked_ids=None,
        session_id=flow.near_field_session_id,handoff_prior=flow.near_field_handoff_prior)
    assert result.ready
    result=replace(result,prepared_timestamp_ns=1_000_000_000)
    if case=='danger_intrusion':
        current=snapshot_at(2,650_000_000,(*members,target(3,x=200,cls=BLUE)))
        current=replace(current,result_timestamp_ns=1_000_000_000,timing=None)
    else:
        current=scene
    decision=flow.step(1_000_000_000,perception=current,heading_rad=0.0,cumulative_distance_m=0.0,
        left_speed_feedback_m_s=0.0,right_speed_feedback_m_s=0.0,
        near_field_preparation=result,near_field_path_clear=True)
    assert decision.gripper_angles_deg is None
    assert decision.linear_velocity_m_s == 0
