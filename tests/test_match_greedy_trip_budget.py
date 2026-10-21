from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.perception import TargetClass
from test_gripper_width_sequence import motion_sample
from test_match import observation, snapshot
from test_match_near_field import _sequence
from test_near_gripper_control import K, O, B, near


def loaded_trip():
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200, spin_angle_rad=1.5*math.pi)
    flow._started = True
    flow._latest_heading_rad = 0.0
    flow._transport_target_classes = (K,)
    flow._near_gripper_closed_floor_ns = 0
    assert flow._begin_greedy_scan(0).state is MatchState.TRANSPORT_GREEDY_SCAN
    for i in range(1,7):
        returned = flow._step_greedy_scan(i*100_000_000, -i*math.pi/4)
    assert returned.reason == 'greedy_return:scan_complete'
    return flow


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
def test_completed_scan_survives_empty_reselect_and_same_black_reappearing(poll_ms, delay_ms, period_ms):
    flow = loaded_trip()
    latest = None
    reselected = False
    restored = False
    moved = False
    for ms in range(700, 3800, poll_ms):
        now = ms*1_000_000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now))
        capture_ms = 700 + ((ms-700-delay_ms)//period_ms)*period_ms
        if capture_ms >= 700:
            classes = () if capture_ms < 700+3*period_ms else (K,)
            latest = near(ms,classes,capture_ms=capture_ms)
            if (capture_ms//period_ms) % 2:
                outside = near(ms,(O,B),inside=False,enclosed=False,capture_ms=capture_ms)
                latest = replace(latest,targets=latest.targets+outside.targets)
        decision = flow.step(now,perception=None,near_observation=latest,
            heading_rad=-1.5*math.pi,cumulative_distance_m=0.0,
            left_speed_feedback_m_s=0.0,right_speed_feedback_m_s=0.0)
        reselected |= 'near_closed_cargo_empty' in decision.reason
        restored |= decision.reason == 'near_actual_cargo_changed_destination'
        assert decision.state is not MatchState.TRANSPORT_GREEDY_SCAN
        assert flow._greedy_trip_scan_started
        if restored and (decision.linear_velocity_m_s or decision.angular_velocity_rad_s):
            moved = True
            break
    assert reselected and restored and moved, decision.reason
    assert flow.carried_target_count == 1


@pytest.mark.parametrize('cls,accepted', [(K,True),(TargetClass.GREEN_SUPPLY,True),(O,False),(B,False)])
def test_used_sweep_allows_new_legal_supply_without_another_rotation(cls,accepted):
    flow = loaded_trip()
    now = 1_000_000_000
    item = observation(1,now,GroundPoint(700,0),target_class=cls)
    scene = snapshot(1,now,item)
    flow._latest_perception = scene
    flow._update_tracker(now,scene)
    decision = flow._begin_greedy_scan(now)
    assert (decision.state is MatchState.TRANSPORT_ALIGN_GREEN) is accepted
    assert decision.state is not MatchState.TRANSPORT_GREEDY_SCAN
    assert flow._greedy_progress_rad == flow.config.spin_angle_rad
    if accepted:
        # A failed new target must resume delivery, never reset the empty sweep.
        returned = flow._finish_greedy_pickup(now+1,'no_direct_plan')
        assert returned.state is MatchState.TRANSPORT_ALIGN_RED_ZONE


@pytest.mark.parametrize('case', ['old','close_new','delivered','danger'])
def test_exhausted_sweep_rejects_ineligible_enroute_targets(case):
    flow = loaded_trip()
    now = 2_000_000_000
    capture = 0 if case == 'old' else now
    point = {'close_new':GroundPoint(100,0),'delivered':GroundPoint(100,1350)}.get(case,GroundPoint(700,0))
    members = [observation(1,capture,point)]
    if case == 'danger':
        members.append(observation(1,capture,GroundPoint(350,0),target_class=B,box_x=40))
    flow._record_pose_history(0,0.0,0.0)
    flow._record_pose_history(now,0.0,0.0)
    scene = snapshot(1,capture,*members)
    flow._latest_perception = scene
    flow._update_tracker(now,scene)
    decision = flow._begin_greedy_scan(now)
    if case == 'close_new':
        # Real carried observations are masked upstream; an outside-region
        # observation remains eligible even at K0.x=100 mm after a used sweep.
        assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
    else:
        assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        assert decision.reason == 'greedy_return:scan_already_used'


def test_delivery_starts_a_new_trip_scan_budget():
    flow = loaded_trip()
    flow._finish_safe_zone_exit(700_000_000)
    assert not flow._greedy_trip_scan_started
    flow._transport_target_classes = (K,)
    assert flow._begin_greedy_scan(800_000_000).state is MatchState.TRANSPORT_GREEDY_SCAN


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
def test_d2_delivery_advances_without_reopening_for_new_peripheral_supply(poll_ms,delay_ms,period_ms):
    from rescue_vision.geometry.types import FieldPoint
    from rescue_vision.app.match import GripperPosture
    flow=loaded_trip()
    flow._fallback_field_position=FieldPoint(-130,700)
    flow._safe_zone_phase='align_d2_line'
    flow._greedy_active=False
    flow._latest_heading_rad=math.pi/2
    flow._near_gripper_closed_floor_ns=0
    latest=None
    speed=distance=0.
    moved=False
    for ms in range(700,2400,poll_ms):
        distance+=speed*poll_ms/1000
        if ms%10==0:flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=10000+round(distance*10000)))
        if ms>=700+delay_ms and (ms-700-delay_ms)%period_ms==0:
            capture=(ms-delay_ms)*1_000_000
            item=observation(ms//period_ms,capture,GroundPoint(400,0),target_class=TargetClass.GREEN_SUPPLY)
            latest=snapshot(ms//period_ms,capture,item)
            latest=replace(latest,result_timestamp_ns=ms*1_000_000,timing=None)
        cargo=near(ms,(K,),capture_ms=max(700,ms-delay_ms))
        d=flow.step(ms*1_000_000,perception=latest,near_observation=cargo,heading_rad=math.pi/2,
            cumulative_distance_m=distance,left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        assert d.state not in {MatchState.TRANSPORT_ALIGN_GREEN,MatchState.TRANSPORT_NEAR_FIELD_GRASP,MatchState.TRANSPORT_GREEDY_SCAN,MatchState.MISGRASP_OPEN}
        assert d.gripper_posture is GripperPosture.CLOSED
        speed=d.linear_velocity_m_s
        moved|=bool(speed)
        if moved and latest is not None:break
    assert moved and latest is not None


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
def test_new_enroute_supply_after_used_sweep_consumes_async_plan_without_new_image(poll_ms,delay_ms,period_ms):
    from test_match_near_field import _preparation
    from test_near_field_grasp import selector, target

    flow = loaded_trip()
    now = (1000+delay_ms)*1_000_000
    capture = 1000*1_000_000
    for ms in range(700,1000+delay_ms+poll_ms,poll_ms):
        flow._record_pose_history(ms*1_000_000,0.0,0.0)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000))
    member = target(1,x=300,cls=TargetClass.GREEN_SUPPLY,timestamp=capture,frame=1)
    scene = snapshot(1,capture,member.observation)
    flow._latest_perception = scene
    flow._update_tracker(now,scene)
    entered = flow._begin_greedy_scan(now)
    assert entered.state is MatchState.TRANSPORT_ALIGN_GREEN
    flow._begin_near_field_grasp(now)
    plan = selector().select((member,),policy=flow.near_field_policy).plan
    assert plan is not None
    ready = _preparation(plan,session_id=flow.near_field_session_id,timestamp_ns=capture)
    ready = replace(ready,prepared_timestamp_ns=now+poll_ms*1_000_000,result_timestamp_ns=now+poll_ms*1_000_000)
    opening = flow._step_near_field_grasp(now+poll_ms*1_000_000,0.0,ready,True)
    assert opening.gripper_angles_deg == plan.opening_servo_angles_deg
    forward = flow._step_near_field_grasp(now+poll_ms*1_000_000+100_000_001,0.0,None,True)
    assert forward.linear_velocity_m_s > 0
    assert flow._latest_perception is scene
