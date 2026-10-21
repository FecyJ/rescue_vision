"""Endpoint closure consumes stop telemetry without waiting for perception."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample, sequence, start
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250), (10,600,400)])
@pytest.mark.parametrize('classes,carried', [((G,),()), ((K,),()), ((O,),()), ((G,K),()), ((G,),(G,))])
@pytest.mark.parametrize('evidence', ['missing', 'old', 'outside'])
def test_endpoint_closes_on_first_stopped_poll_despite_delayed_entry(
    poll_ms, delay_ms, period_ms, classes, carried, evidence,
):
    pickup=sequence(near_camera_control=True, max_observation_age_ms=1200,
        entry_confirmation_enabled=True, forward_speed_m_s=.3,
        deceleration_m_s2=2., terminal_speed_gain_s_inv=4.)
    plan=selector().select(tuple(target(i+1, y=(i-(len(classes)-1)/2)*50, cls=cls)
        for i,cls in enumerate(classes))).plan
    start(pickup,plan)
    distance=0.
    latest=None
    stopped_ms=None
    for ms in range(poll_ms,4000,poll_ms):
        now=ms*1_000_000
        if ms%10==0:
            pickup.observe_motion(motion_sample(now, count=round(distance*10000)))
        if evidence!='missing' and ms>=delay_ms and (ms-delay_ms)%period_ms==0:
            capture=0 if evidence=='old' else ms-delay_ms
            latest=near(ms,classes, capture_ms=capture, inside=False, enclosed=False)
            if ms//period_ms%2:
                latest=replace(latest,targets=latest.targets+
                    near(ms,(B,O),capture_ms=capture,inside=False,enclosed=False).targets)
        since=pickup.motion_evidence.stationary_since(now)
        decision=pickup.step(now,None,cumulative_distance_m=distance,
            near_observation=latest,carried_classes=carried)
        at_endpoint=distance*1000>=plan.forward_distance_mm
        if at_endpoint and since is not None:
            stopped_ms=ms
            assert decision.state is State.VERIFY_CARGO
            assert decision.gripper_angles_deg == pickup.closed_angles
            assert pickup._phase_ns == now
            assert pickup.result is None  # Actual cargo still needs a post-close image.
            break
        assert decision.gripper_angles_deg is None
        if at_endpoint:
            assert decision.state is State.STOPPING
            assert decision.linear_velocity_m_s == 0
        else:
            assert decision.linear_velocity_m_s > 0
        distance+=decision.linear_velocity_m_s*poll_ms/1000
    assert stopped_ms is not None and stopped_ms<3500
    assert plan.forward_distance_mm <= distance*1000 <= plan.forward_distance_mm+1


@pytest.mark.parametrize("has_entry", [False, True])
def test_endpoint_already_stopped_closes_in_same_poll(has_entry):
    pickup=sequence(near_camera_control=True)
    plan=selector().select((target(cls=O),)).plan
    start(pickup,plan)
    for ms in range(200,251,10):
        pickup.observe_motion(motion_sample(ms*1_000_000))
    closed=pickup.step(250_000_000,None,cumulative_distance_m=plan.forward_distance_mm/1000,
        near_observation=near(250,(O,)) if has_entry else None)
    assert closed.state is State.VERIFY_CARGO
    assert closed.gripper_angles_deg == pickup.closed_angles
    assert pickup._phase_ns == 250_000_000
    assert (pickup.result is not None) is has_entry


@pytest.mark.parametrize('case', ['motion','invalid','duplicate','stale','blocked_path'])
def test_endpoint_rejects_close_without_usable_stop_or_checked_path(case):
    pickup=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(pickup,plan)
    for ms in range(200,251,10):
        pickup.observe_motion(motion_sample(ms*1_000_000))
    now=260_000_000
    if case=='motion': pickup.observe_motion(motion_sample(now,count=100))
    elif case=='invalid': pickup.observe_motion(motion_sample(now,flags=SensorFlags(0)))
    elif case=='duplicate': pickup.observe_motion(replace(motion_sample(now),sample_timestamp_us=250000))
    elif case=='stale': now=900_000_000
    decision=pickup.step(now,None,cumulative_distance_m=plan.forward_distance_mm/1000,
        path_clear=case!='blocked_path',near_observation=near(now//1_000_000,(G,B)))
    assert decision.gripper_angles_deg is None and pickup.result is None
    assert decision.linear_velocity_m_s == 0
    assert decision.state in {State.STOPPING,State.ABORTED}
