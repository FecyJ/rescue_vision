"""Near-camera entry submits closure and braking before the checked limit."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.near_gripper import closure_ready, observe_near_cargo
from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample, prep, sequence, start
from test_near_field_grasp import selector, target
from test_near_gripper_control import G, K, O, B, near


def occupied(ms, classes=(G,), fraction=.80, capture_ms=None):
    observation = near(ms, classes, capture_ms=capture_ms)
    return replace(observation, targets=tuple(replace(t, closed_overlap_fraction=fraction)
                                              for t in observation.targets))


@pytest.mark.parametrize('kind', [G, K, O])
@pytest.mark.parametrize('fraction,ready', [(.599999,False),(.60,True),(.80,True),(.958,True)])
def test_single_entry_uses_sixty_percent_without_changing_cargo_threshold(kind, fraction, ready):
    observation = occupied(100, (kind,), fraction)
    assert closure_ready(observation, (kind,)) is ready
    assert observe_near_cargo(observation).classes == (kind,)
    # Half-clamp diagnostics do not override the requested area threshold.
    observation = replace(observation, targets=(replace(observation.targets[0], half_clamped=True),))
    assert closure_ready(observation, (kind,)) is ready


def test_entry_uses_area_fraction_even_when_old_boolean_or_tip_flags_are_false():
    observation=occupied(100)
    observation=replace(observation,targets=(replace(observation.targets[0],
        inside_closed_gripper=False,inside_closure=False),),left_tip=None,right_tip=None)
    assert closure_ready(observation,(G,))
    assert not closure_ready(observation,(G,),min_inside_fraction=.9)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
@pytest.mark.parametrize('classes,carried', [((G,),()),((K,),()),((O,),())])
def test_delayed_entry_closes_on_visual_trigger_then_waits_for_real_stop(poll_ms, delay_ms, period_ms, classes, carried):
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200)
    plan = selector().select(tuple(target(i+1,x=440,y=(i-(len(classes)-1)/2)*50,cls=kind)
                                  for i,kind in enumerate(classes))).plan
    assert plan is not None
    start(pickup, plan)
    distance = 0.
    latest = None
    brake_ms = close_ms = None
    stopped_count = None
    for ms in range(poll_ms, 2500, poll_ms):
        if ms % 10 == 0:
            count = round(distance*10000) if stopped_count is None else stopped_count
            pickup.observe_motion(motion_sample(ms*1_000_000, count=count))
        if brake_ms is None and ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            capture = ms-delay_ms
            latest = occupied(ms, carried+classes, .59 if capture < period_ms else .60, capture)
            if capture//period_ms % 2:
                outside = near(ms,(B,O),inside=False,enclosed=False,capture_ms=capture)
                latest = replace(latest,targets=latest.targets+outside.targets)
        decision = pickup.step(ms*1_000_000,None,cumulative_distance_m=distance,
                               near_observation=latest,carried_classes=carried)
        distance += decision.linear_velocity_m_s*poll_ms/1000
        if decision.state is State.STOPPING:
            brake_ms = brake_ms or ms
            stopped_count = round(distance*10000)
            assert distance*1000 < plan.forward_distance_mm
            assert decision.soft_brake and decision.gripper_angles_deg == pickup.closed_angles
            close_ms = close_ms or ms
            assert close_ms == brake_ms
            assert pickup.result is None
            # No fresh main image or further near image is required after latch.
            latest = None
        if pickup.result is not None:
            assert brake_ms is not None and close_ms-brake_ms <= 100
            assert decision.gripper_angles_deg == pickup.closed_angles
            assert pickup.motion_evidence.stationary_since(ms*1_000_000) is not None
            assert pickup.result is not None and not pickup.result.capture_confirmed
            assert pickup.result.completed_timestamp_ns == close_ms * 1_000_000
            break
    assert close_ms is not None and close_ms < 2000


@pytest.mark.parametrize('case', ['old','pre_action','future','only_carried','danger_path'])
@pytest.mark.parametrize('classes', [(G,), (G, K)])
def test_invalid_entry_or_new_path_danger_cannot_trigger_early_close(case, classes):
    pickup=sequence(near_camera_control=True)
    plan=selector().select(tuple(target(i+1, x=400, y=i*50, cls=kind)
                                  for i,kind in enumerate(classes))).plan
    start(pickup,plan)
    observation=occupied(200,classes)
    if case=='old': observation=occupied(200,classes,capture_ms=-1000)
    if case=='pre_action': observation=occupied(200,classes,capture_ms=0)
    if case=='future': observation=replace(observation,published_timestamp_ns=201_000_000)
    decision=pickup.step(200_000_000,None,cumulative_distance_m=.01,near_observation=observation,
                         carried_classes=(G,) if case=='only_carried' else (),path_clear=case!='danger_path')
    assert decision.state is (State.ABORTED if case=='danger_path' else State.FORWARD)
    assert decision.gripper_angles_deg is None


@pytest.mark.parametrize('classes', [(G,), (G, K)])
def test_new_danger_during_closed_jaw_braking_prevents_motion_handoff(classes):
    pickup=sequence(near_camera_control=True)
    plan=selector().select(tuple(target(i+1, x=400, y=i*50, cls=kind)
                                  for i,kind in enumerate(classes))).plan
    start(pickup,plan)
    closed = pickup.step(200_000_000,None,cumulative_distance_m=.01,
                         near_observation=occupied(200,classes))
    assert closed.state is State.STOPPING and closed.gripper_angles_deg == pickup.closed_angles
    assert pickup.result is None
    pickup.observe_motion(motion_sample(210_000_000))
    pickup.observe_motion(motion_sample(220_000_000))
    decision=pickup.step(230_000_000,None,cumulative_distance_m=.01,path_clear=False)
    assert decision.state is State.ABORTED and decision.gripper_angles_deg is None
    assert decision.reason == 'near_field_path_blocked'


@pytest.mark.parametrize('mode',['moving','invalid','stale','duplicate'])
@pytest.mark.parametrize('classes', [(G,), (G, K)])
def test_visual_close_requires_valid_stop_before_handoff_and_cannot_rearm_old_scene(mode, classes):
    pickup=sequence(near_camera_control=True)
    plan=selector().select(tuple(target(i+1, x=400, y=i*50, cls=kind)
                                  for i,kind in enumerate(classes))).plan
    start(pickup,plan)
    assert pickup.step(200_000_000,None,cumulative_distance_m=.01,
                       near_observation=occupied(200,classes)).state is State.STOPPING
    pickup.observe_motion(motion_sample(210_000_000))
    pickup.observe_motion(motion_sample(220_000_000))
    now=230_000_000
    if mode=='moving': pickup.observe_motion(motion_sample(now,count=100))
    elif mode=='invalid': pickup.observe_motion(motion_sample(now,flags=SensorFlags(0)))
    elif mode=='duplicate': pickup.observe_motion(replace(motion_sample(now),sample_timestamp_us=220000))
    else: now=800_000_000
    waiting = pickup.step(now,None,cumulative_distance_m=.01)
    assert waiting.gripper_angles_deg == pickup.closed_angles
    assert waiting.state is State.STOPPING and pickup.result is None
    expired=pickup.step(1_500_000_000,None,cumulative_distance_m=.01)
    assert expired.state is State.ABORTED and expired.gripper_angles_deg is None
    cached=replace(prep(plan,ready=False),checked_member_ids=None)
    for ms in range(1505,1700,5):
        assert pickup.step(ms*1_000_000,cached,cumulative_distance_m=.01).state is State.ABORTED
    # A genuinely new scene permits an actual new forward action.
    for ms in range(1600,1711,10):
        pickup.observe_motion(motion_sample(ms*1_000_000,count=100))
    now=1_710_000_000
    changed=selector().select((target(x=280,timestamp=now,frame=10),)).plan
    assert pickup.step(now,replace(prep(changed,timestamp=now,ready=False),checked_member_ids=None),
                       cumulative_distance_m=.01).state is State.VERIFYING
    resumed=pickup.step(now+5_000_000,prep(changed,timestamp=now),cumulative_distance_m=.01)
    assert resumed.state is State.OPENING and resumed.linear_velocity_m_s>0


@pytest.mark.parametrize('fraction',[0,-.1,1.01,float('nan'),True])
def test_entry_fraction_rejects_invalid_runtime_values(fraction):
    with pytest.raises(ValueError,match='entry_min_inside_fraction'):
        NearFieldGraspConfig(entry_min_inside_fraction=fraction)
