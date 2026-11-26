from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import flow_with_half, half_observation
from test_near_gripper_control import B, G, O, near


def blue_half(now_ms, *, capture_ms=None):
    evidence = half_observation(now_ms, (G,), B, capture_ms=capture_ms)
    # Partial blue overlap participates in class presence even without an exact
    # cargo instance: this is the branch that previously opened the jaws fully.
    return replace(evidence, targets=(evidence.targets[0],
        replace(evidence.targets[1], closed_overlap_fraction=.5)))


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
@pytest.mark.parametrize('previous_adjustments', [0, 3])
def test_blue_half_overlap_micro_opens_then_retreats_and_resumes(poll_ms, delay_ms, period_ms,previous_adjustments):
    flow = flow_with_half()
    flow._near_adjust_count = previous_adjustments
    latest = None
    speed = distance = 0.
    opened_ms = closed_ms = started_ms = None
    retreat_ms = 0
    for ms in range(poll_ms, 6000, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,
                count=10000+round(distance*10000)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            capture = ms-delay_ms
            latest = (near(ms, (G,), capture_ms=capture)
                      if closed_ms is not None and capture >= closed_ms+50
                      else blue_half(ms, capture_ms=capture))
            if capture // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (G,),
                    inside=False, enclosed=False, capture_ms=capture).targets)
        d = flow.step(ms*1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert d.state is not MatchState.MISGRASP_OPEN, d.reason
        if d.state is MatchState.NEAR_CARGO_ADJUST:
            started_ms = started_ms or ms
            if d.gripper_posture is GripperPosture.OPEN:
                opened_ms = opened_ms or ms
                assert d.gripper_angles_deg == (45.,135.)
            if d.linear_velocity_m_s:
                assert d.linear_velocity_m_s == -.1
                assert ms-opened_ms >= 50
                retreat_ms += poll_ms
            if opened_ms is not None and d.gripper_posture is GripperPosture.CLOSED:
                closed_ms = closed_ms or ms
                assert flow._stationary_motion.stationary_since(ms*1_000_000) is not None
        elif started_ms is not None:
            assert d.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
            assert d.gripper_posture is GripperPosture.CLOSED
            assert flow._transport_target_classes == (G,)
            assert flow._near_adjust_count == previous_adjustments
            assert ms-started_ms < 4000
            break
        speed = d.linear_velocity_m_s
    else:
        pytest.fail('Blue half-clamp did not complete the retreat')
    assert retreat_ms == pytest.approx(flow.config.half_clamp_illegal_retreat_distance_m/.1*1000, abs=poll_ms)


@pytest.mark.parametrize('kind', ['enclosed', 'unusable', 'old', 'no_telemetry'])
def test_blue_half_exception_requires_current_usable_half_geometry(kind):
    flow = flow_with_half()
    evidence = blue_half(600)
    if kind == 'enclosed':
        evidence = near(600, (G,B))
    elif kind == 'unusable':
        evidence = replace(evidence, targets=(evidence.targets[0],
            replace(evidence.targets[1], instances_resolved=False, quality=('unresolved_contact',))))
    elif kind == 'old':
        evidence = blue_half(600, capture_ms=-1000)
    if kind != 'no_telemetry':
        for ms in (570,580,590,600):
            flow.observe_grasp_motion(motion_sample(ms*1_000_000))
    d = flow.step(600_000_000, perception=None, near_observation=evidence,
        heading_rad=0., cumulative_distance_m=0.)
    if kind in {'enclosed','unusable'}:
        assert d.state is MatchState.MISGRASP_OPEN
    else:
        assert d.state is not MatchState.MISGRASP_OPEN
        assert d.linear_velocity_m_s == 0
        assert d.gripper_posture is GripperPosture.CLOSED


def test_late_closed_blue_half_stops_forward_pulse_before_micro_retreat():
    flow=flow_with_half()
    flow.config=replace(flow.config,near_detection_max_wheel_speed_m_s=.5)
    flow.state=MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase="move"
    flow._near_adjust_distance_m=.03
    flow._near_adjust_phase_ns=500_000_000
    flow._near_adjust_move_until_ns=900_000_000
    flow._near_adjust_deadline_ns=3_000_000_000
    flow._near_adjust_observation=half_observation(400)
    for ms in (570,580,590,600):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=ms,gyro=300000))
    d=flow.step(600_000_000,perception=None,near_observation=blue_half(600,capture_ms=450),
        heading_rad=0.,cumulative_distance_m=.01,left_speed_feedback_m_s=.1,right_speed_feedback_m_s=.1)
    assert d.state is MatchState.NEAR_CARGO_ADJUST
    assert flow._near_adjust_phase=="stop"
    assert flow._near_adjust_distance_m<0
    assert d.linear_velocity_m_s==0
    assert flow._near_adjust_deadline_ns==3_000_000_000
    for ms in range(610,1800,10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=600))
        d=flow.step(ms*1_000_000,perception=None,heading_rad=0.,cumulative_distance_m=.01,
            left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
        assert d.state is MatchState.NEAR_CARGO_ADJUST
        assert flow._near_adjust_deadline_ns==3_000_000_000
        if d.linear_velocity_m_s:
            assert d.linear_velocity_m_s<0
            assert d.gripper_angles_deg==(45.,135.)
            break
    else:
        pytest.fail('Late blue half-clamp never advanced to retreat')


@pytest.mark.parametrize('phase',['completed','verify'])
def test_outside_blue_does_not_rearm_other_half_clamp(phase):
    flow=flow_with_half()
    flow._near_adjust_count = 3 if phase == 'completed' else 1
    evidence=half_observation(600,half=O)
    evidence=replace(evidence,targets=evidence.targets+near(600,(B,),inside=False,enclosed=False).targets)
    flow._latest_near_observation=evidence
    if phase=='completed':
        assert flow._maybe_adjust_half_clamped(600_000_000) is None
    else:
        flow.state=MatchState.NEAR_CARGO_ADJUST
        flow._near_adjust_phase='verify'
        flow._near_adjust_phase_ns=500_000_000
        flow._near_adjust_deadline_ns=3_000_000_000
        d=flow.step(600_000_000,perception=None,near_observation=evidence,
            heading_rad=0.,cumulative_distance_m=0.)
        assert d.state is MatchState.MISGRASP_OPEN
