"""Short recovery strokes reach real contact without a slow approach session."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.gripper_width_sequence import GraspSceneAction
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.motion.protocol import SensorFlags
from test_breakup_planner import plans, target as breakup_target, tetrahedron_target
from test_gripper_width_sequence import motion_sample, snapshot_at
from test_near_field_grasp import target
from test_supplementary_breakup import B, G, K, O, loaded_flow, session_for


@pytest.fixture
def short_stroke_config():
    return replace(load_runtime_config('configs/runtime.match.yaml').match,
                   breakup_forward_distance_m=.2)


@pytest.mark.parametrize('x_mm', [250.0, 370.0, 420.0, 450.0])
def test_compensates_only_the_missing_contact_distance(x_mm, short_stroke_config):
    items = [breakup_target(1, x_mm, 0), breakup_target(2, x_mm, 80)]
    result = plans(items, config=short_stroke_config, approach=False, compensate_contact_gap=True,
                   backward_distance_mm=50)
    assert result
    plan = next(item for item in result if item.aim_id == 1)
    # The first body starts 20 mm before K0; the closed jaw extends 157.5 mm.
    gap_mm = max(0, x_mm - 20 - 157.5)
    assert plan.forward_distance_mm == pytest.approx(max(200, gap_mm + 30))
    assert plan.penetration_mm == pytest.approx(max(200 - gap_mm, 30))
    assert plan.approach_distance_mm == 0
    assert plan.backward_distance_mm == 50
    if x_mm >= 370:
        assert not plans(items, config=short_stroke_config, approach=False)


def test_shallow_black_contact_compensates_its_own_span(short_stroke_config):
    items = [tetrahedron_target(1, 450, 0), tetrahedron_target(2, 450, 80)]
    result = plans(items, config=short_stroke_config, approach=False, compensate_contact_gap=True,
                   allowed_classes=frozenset({K}))
    plan = next(item for item in result if item.aim_id == 1)
    radius = items[0].contact_radius_mm
    assert plan.penetration_mm == pytest.approx(2 * radius)
    assert plan.forward_distance_mm == pytest.approx(450 - radius - 157.5 + 2 * radius)
    # Compensation cannot manufacture extra penetration for the same failed aim.
    assert not plans(items, config=short_stroke_config, approach=False, compensate_contact_gap=True,
                     allowed_classes=frozenset({K}), required_aim_id=1,
                     previous_aim=plan.aim_field,
                     previous_penetration_mm=plan.penetration_mm)


@pytest.mark.parametrize('risk', ['field_edge', 'blue_displacement', 'safe_zone'])
def test_compensated_full_path_still_rejects_real_risks(risk, short_stroke_config):
    options = dict(config=short_stroke_config, approach=False, compensate_contact_gap=True)
    items = [breakup_target(1, 450, 0), breakup_target(2, 450, 80, B)]
    if risk == 'field_edge':
        options['field_bounds'] = (-1500, 480, -1500, 1500)
    elif risk == 'blue_displacement':
        options['origin'] = FieldPoint(850, 0)
        options['required_aim_id'] = 1
        items = [breakup_target(1, 400, 0), breakup_target(2, 450, 80, B)]
    else:
        options.update(origin=FieldPoint(0, 700), heading_rad=math.pi / 2)
    rejected = []
    assert not plans(items, rejections=rejected, **options)
    assert any('fixed_push_path_blocked' in reason for reason in rejected)
    if risk == 'blue_displacement':
        assert any('blue_danger' in reason for reason in rejected)


def recovery_flow(kind):
    flow = loaded_flow()
    flow.config = replace(flow.config, breakup_forward_speed_m_s=1.2,
                          breakup_deceleration_m_s2=3)
    flow.grasp_task.entry_class = kind
    flow.grasp_task.entry_ground = target(x=450).observation.ground_point
    flow.grasp_task.entry_field = FieldPoint(450, 0)
    if kind == O:
        flow._greedy_active = False
        flow._transport_target_classes = ()
    return flow


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('kind,blocker', [(K, O), (O, B)])
def test_delayed_recovery_drives_compensated_stroke_at_normal_speed(
    poll_ms, delay_ms, period_ms, kind, blocker,
):
    flow = recovery_flow(kind)
    task = flow.grasp_task
    deadline_ns = task.deadline_ns
    session = session_for(flow)
    frames = []
    submitted = set()
    pending = latest = prepared = last = None
    distance = peak_speed = 0.0
    published_without_new_frame = False
    frozen = None
    completed = False
    for ms in range(0, 5000, poll_ms):
        now = ms * 1_000_000
        speed = 0 if last is None else last.linear_velocity_m_s
        distance += speed * poll_ms / 1000
        flow.observe_grasp_motion(motion_sample(now, count=round(distance * 10000)))
        if ms >= 100 and (ms - 100) % period_ms == 0:
            frame = (ms - 100) // period_ms + 1
            members = [target(1, x=450-distance*1000, cls=kind, timestamp=now, frame=frame),
                       target(2, x=430-distance*1000, cls=blocker, timestamp=now, frame=frame)]
            if frame % 2 == 0:
                members.append(target(99, x=600, y=450, cls=G, timestamp=now, frame=frame))
            frames.append((ms + delay_ms, snapshot_at(frame, now, members)))
        while frames and frames[0][0] <= ms:
            _, latest = frames.pop(0)
            latest = replace(latest, result_timestamp_ns=now, timing=None)
        if pending is not None and pending[0] <= ms:
            _, frame, prepared = pending
            pending = None
            published_without_new_frame |= latest.frame_sequence == frame
            prepared = replace(prepared, prepared_timestamp_ns=now, result_timestamp_ns=now)
            flow.grasp_planning_pending = False
        if (flow.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP and latest is not None
                and flow.near_field_observation_window_open(now)
                and flow.grasp_scene_capture_valid(latest, now)
                and latest.frame_sequence not in submitted):
            submitted.add(latest.frame_sequence)
            flow.record_grasp_planning_submission(latest, now)
            flow.grasp_planning_pending = True
            result = session.update(latest, locked_ids=None, policy=flow.near_field_policy,
                                    session_id=flow.near_field_session_id,
                                    recovery_context=flow.grasp_recovery_context(latest))
            assert result.action is GraspSceneAction.RECOVERY, result
            pending = (ms + poll_ms, latest.frame_sequence, result)
        last = flow.step(now, perception=latest, heading_rad=0, cumulative_distance_m=distance,
                         left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed,
                         near_field_preparation=prepared)
        assert flow.grasp_task is task
        assert task.deadline_ns == deadline_ns
        if flow.state is MatchState.BREAKUP_FORWARD:
            frozen = flow._breakup_plan
            peak_speed = max(peak_speed, last.linear_velocity_m_s)
            assert last.gripper_posture is GripperPosture.CLOSED
            assert last.angular_velocity_rad_s == 0
            assert last.gripper_angles_deg is None
        if frozen is not None and flow.state is not MatchState.BREAKUP_FORWARD:
            completed = True
            break
    assert published_without_new_frame
    assert frozen is not None, last.reason
    assert frozen.forward_distance_mm > 200
    assert peak_speed >= .6
    assert distance * 1000 == pytest.approx(frozen.forward_distance_mm, abs=2)
    assert completed
    assert flow.state is MatchState.BREAKUP_BACKWARD or task.recovery_count == 1
    assert now < 3_000_000_000


@pytest.mark.parametrize('risk', ['moving', 'old_frame', 'telemetry_lost', 'telemetry_invalid',
                                 'missing_heading', 'deadline'])
def test_compensation_does_not_bypass_stationary_or_control_evidence(risk):
    flow = recovery_flow(K)
    scene = snapshot_at(1, 100_000_000, (target(1, x=450, cls=K),
                                          target(2, x=430, cls=O)))
    flow._record_pose_history(scene.capture_timestamp_ns, 0, 0)
    prepared = session_for(flow).update(scene, locked_ids=None, policy=flow.near_field_policy,
                                       recovery_context=flow.grasp_recovery_context(scene))
    assert prepared.action is GraspSceneAction.RECOVERY
    assert prepared.recovery_plan.forward_distance_mm > 200
    now = 700_000_000
    for stamp in range(0, now + 1, 10_000_000):
        if risk == 'telemetry_lost' and stamp > 150_000_000:
            continue
        count = stamp // 10_000_000 if risk == 'moving' else 0
        if risk == 'old_frame' and stamp >= 150_000_000:
            count = min(10, (stamp - 150_000_000) // 10_000_000)
        flow.observe_grasp_motion(motion_sample(
            stamp, count=count, flags=SensorFlags(0) if risk == 'telemetry_invalid' else None))
    if risk == 'deadline':
        flow.grasp_task.deadline_ns = now - 1
    prepared = replace(prepared, session_id=flow.near_field_session_id,
                       prepared_timestamp_ns=now, result_timestamp_ns=now)
    decision = flow.step(now, perception=scene, heading_rad=None if risk == 'missing_heading' else 0,
                         cumulative_distance_m=0, near_field_preparation=prepared)
    assert decision.state is not MatchState.BREAKUP_FORWARD
    assert decision.linear_velocity_m_s == 0


@pytest.mark.parametrize('poll_ms', [5, 10])
def test_timed_out_compensation_does_not_restart_on_same_target(poll_ms):
    flow = recovery_flow(K)
    task = flow.grasp_task
    task.deadline_ns = 700_000_000
    for stamp in range(0, 800_000_001, 10_000_000):
        flow.observe_grasp_motion(motion_sample(stamp))
        flow._record_pose_history(stamp, 0, 0)
    decision = flow.step(800_000_000, perception=None, heading_rad=0,
                         cumulative_distance_m=0)
    assert decision.reason == 'greedy_return:grasp_task_deadline'
    last = decision
    moved = False
    scene = None
    for ms in range(800 + poll_ms, 1600, poll_ms):
        now = ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        if scene is None or ms % 350 == 0:
            capture_ns = now - 300_000_000
            scene = snapshot_at(ms, capture_ns, (
                target(99, x=450, cls=K, timestamp=capture_ns, frame=ms),
                target(100, x=430, cls=O, timestamp=capture_ns, frame=ms)))
        last = flow.step(now, perception=scene, heading_rad=0, cumulative_distance_m=0,
                         left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
        assert not flow._greedy_active
        assert flow.state is not MatchState.BREAKUP_FORWARD
        moved |= bool(last.linear_velocity_m_s or last.angular_velocity_rad_s)
    assert moved
