from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.perception import TargetClass
from rescue_vision.world import TeamColor
from test_gripper_width_sequence import motion_sample
from test_match import snapshot
from test_match_near_field import _sequence, _preparation
from test_near_field_grasp import selector, target
from test_near_gripper_control import near

G, K, O, B = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE,
               TargetClass.ORANGE_INJURED, TargetClass.BLUE_DANGER)


def loaded_route(classes=(G,), *, scan_attempted=True):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200,spin_angle_rad=1.5*math.pi)
    flow._started = True
    flow._latest_heading_rad = 0.0
    flow._transport_target_classes = classes
    flow._latest_near_observation = near(0, classes)
    flow._start_safe_zone_transport(0, transport_opened=False,
        posture=GripperPosture.CLOSED,
        reason='test_loaded_route')
    flow._greedy_scan_attempted = scan_attempted
    return flow


@pytest.mark.parametrize('classes,allowed', [((G,),True),((K,),True),((G,K),True),
    ((),False),((G,K,G),False),((O,),False),((G,O),False),((G,B),False)])
def test_trigger_uses_actual_near_count_and_classes(classes, allowed):
    flow = loaded_route(classes,scan_attempted=False)
    assert (flow._maybe_begin_greedy_opportunity(0) is not None) is allowed
    flow._greedy_active=False
    flow.state=MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._latest_near_observation = None
    assert flow._maybe_begin_greedy_opportunity(0) is None
    assert flow._can_greedy_pickup() is allowed


def test_new_near_trigger_requires_current_resolved_actual_count():
    flow = loaded_route(scan_attempted=False)
    flow._latest_near_observation = near(100, (G,K,G))
    assert flow._maybe_begin_greedy_opportunity(100_000_000) is None
    flow._latest_near_observation = near(100)
    flow._cargo_capture_floor_ns = 101_000_000
    assert flow._maybe_begin_greedy_opportunity(200_000_000) is None
    flow._cargo_capture_floor_ns = 0
    assert flow._maybe_begin_greedy_opportunity(1_400_000_000) is None
    flow._latest_near_observation = replace(near(100), targets=tuple(
        replace(t, instances_resolved=False) for t in near(100).targets))
    assert flow._maybe_begin_greedy_opportunity(100_000_000) is None


@pytest.mark.parametrize('own_color', [TeamColor.RED, TeamColor.BLUE])
def test_both_safe_zones_and_deliveries_exhaust_stock_without_id_double_count(own_color):
    flow = loaded_route()
    flow._team_color = own_color
    own_y = 1350 if own_color is TeamColor.RED else -1350
    flow._record_pose_history(0, 0.0, 0.0)
    objects = tuple(replace(target(i+1).observation,ground_point=GroundPoint(-210+i*60,own_y))
                    for i in range(7)) + tuple(replace(target(20+i,cls=K).observation,
                        ground_point=GroundPoint(-90+i*60,-own_y)) for i in range(4))
    flow._observe_safe_supply_inventory(snapshot(1,0,*objects))
    flow._delivered_supply_counts.update((G,)*7)
    assert flow.preview_remaining_target_counts[G] == flow.preview_remaining_target_counts[K] == 0
    assert flow._can_greedy_pickup()
    # Repeated observations and tracker renumbering don't add zone stock.
    flow._observe_safe_supply_inventory(snapshot(2,0,*objects))
    assert flow._safe_supply_counts[own_color][G] == 7
    flow._observe_safe_supply_inventory(snapshot(3,0))
    assert flow.preview_remaining_target_counts[G] == flow.preview_remaining_target_counts[K] == 0
    flow._greedy_scan_attempted=False
    assert flow._begin_greedy_scan(10_000_000).state is MatchState.TRANSPORT_GREEDY_SCAN
    assert flow.preview_remaining_target_counts[G] == flow.preview_remaining_target_counts[K] == 0


def test_empty_view_does_not_claim_hidden_stock_is_exhausted():
    flow = loaded_route()
    flow._record_pose_history(0,0.0,0.0)
    flow._observe_safe_supply_inventory(snapshot(1,0))
    assert flow._remaining_supplies() == {G:7,K:4}
    assert flow._can_greedy_pickup()


def test_carried_projection_in_safe_zone_is_not_subtracted_twice():
    flow=loaded_route()
    flow._fallback_field_position=FieldPoint(0,1350)
    flow._record_pose_history(0,0.0,0.0)
    carried=target(x=100).observation
    flow._observe_safe_supply_inventory(snapshot(1,0,carried))
    assert flow._safe_supply_counts[TeamColor.RED][G]==0
    assert flow._remaining_supplies()[G]==7


@pytest.mark.parametrize('actual', [(G,),(G,K)])
def test_near_smaller_count_keeps_established_full_load(actual):
    flow=loaded_route((G,K,G))
    for ms in range(0,101,10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        flow._record_pose_history(ms*1_000_000,0.0,0.0)
    now=100_000_000
    scene=snapshot(1,now,target(x=350,timestamp=now,frame=1).observation)
    decision=flow.step(now,perception=scene,near_observation=near(100,actual),
                       heading_rad=0.0,cumulative_distance_m=0.0)
    assert flow._transport_target_classes==(G,K,G)
    assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE,MatchState.TRANSPORT_FORWARD}
    assert not flow._greedy_active


def test_scan_is_270_degrees_then_delivery_without_restarting_empty_sweep():
    flow = loaded_route(scan_attempted=False)
    assert flow._maybe_begin_greedy_opportunity(0).state is MatchState.TRANSPORT_GREEDY_SCAN
    for index in range(1,7):
        decision = flow._step_greedy_scan(index*100_000_000,-index*math.pi/4)
        assert (decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE) is (index==6)
    assert decision.reason == 'greedy_return:scan_complete'
    assert flow._maybe_begin_greedy_opportunity(610_000_000) is None


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
@pytest.mark.parametrize('phase', ['align_d1_line','forward_d1_line','align_d2_line','forward_d2_line'])
def test_delayed_enroute_opportunity_then_async_plan_moves_without_new_frame(poll_ms,delay_ms,period_ms,phase):
    flow = loaded_route((G,K))
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE if phase.startswith('align') else MatchState.TRANSPORT_FORWARD
    flow._safe_zone_phase = phase
    capture = period_ms*1_000_000
    frame = snapshot(1,capture,target(1,x=300,cls=G,timestamp=capture,frame=1).observation)
    trigger_ms = None
    for ms in range(0,period_ms+delay_ms+poll_ms,poll_ms):
        now=ms*1_000_000
        flow._record_pose_history(now,0.0,0.0)
        if ms%10==0:
            flow.observe_grasp_motion(motion_sample(now))
        if ms==period_ms+delay_ms:
            flow._latest_perception=frame
            flow._update_tracker(now,frame)
            # Outside cargo flickers; it cannot change the resolved two-block load.
            current=near(ms,(G,K),capture_ms=period_ms)
            outside=near(ms,(O,B),inside=False,enclosed=False,capture_ms=period_ms)
            flow._latest_near_observation=replace(current,targets=current.targets+outside.targets)
        decision=flow._maybe_begin_greedy_opportunity(now)
        if decision is not None:
            trigger_ms=ms
            assert decision.state is MatchState.TRANSPORT_ALIGN_GREEN
            break
    assert trigger_ms==period_ms+delay_ms
    assert flow.near_field_policy.max_targets==1
    # A preparation publishes later for the same main-camera frame, after the
    # route handoff. No new main image is necessary to start the actual pickup.
    now=(trigger_ms+poll_ms)*1_000_000
    flow._begin_near_field_grasp(now)
    plan=selector().select((target(1,x=300,cls=G,timestamp=capture,frame=1),),policy=flow.near_field_policy).plan
    ready=_preparation(plan,session_id=flow.near_field_session_id,timestamp_ns=capture)
    ready=replace(ready,prepared_timestamp_ns=now,result_timestamp_ns=now)
    opening=flow._step_near_field_grasp(now,0.0,ready,True)
    assert opening.gripper_angles_deg==plan.opening_servo_angles_deg, opening.reason
    forward=flow._step_near_field_grasp(now+100_000_001,0.0,None,True)
    assert forward.linear_velocity_m_s>0
    assert flow._latest_perception is frame


@pytest.mark.parametrize('case', ['safe_red','safe_blue','carried','danger','old','full','injured','d2','released','no_candidate'])
def test_enroute_excludes_invalid_opportunities(case):
    flow=loaded_route()
    now=100_000_000
    flow._record_pose_history(0,0.0,0.0)
    flow._record_pose_history(now,0.0,0.0)
    point={'safe_red':GroundPoint(100,1350),'safe_blue':GroundPoint(100,-1350),
           'carried':GroundPoint(100,0)}.get(case,GroundPoint(350,0))
    observations=[replace(target(timestamp=now,frame=1).observation,ground_point=point)]
    if case=='danger':
        observations.append(target(2,x=220,cls=B,timestamp=now,frame=1).observation)
    if case=='old': now=2_000_000_000
    if case in {'full','injured'}:
        flow._transport_target_classes=(G,G,K) if case=='full' else (O,)
    flow._latest_near_observation=near(now//1_000_000,flow._transport_target_classes)
    if case=='d2':flow._safe_zone_phase='forward_final_closed'
    if case=='released':flow.state=MatchState.RETURN_BACKUP
    if case=='no_candidate':observations=[]
    scene=snapshot(1,100_000_000,*observations)
    flow._latest_perception=scene
    flow._update_tracker(now,scene)
    assert flow._maybe_begin_greedy_opportunity(now) is None
    assert not flow._greedy_active


@pytest.mark.parametrize('poll_ms', [5,10])
@pytest.mark.parametrize('short_full_plan', [False, True])
@pytest.mark.parametrize('failure', ['no_direct_plan', 'pickup_attempt_timeout'])
def test_failed_enroute_target_cannot_restart_after_renumbering_and_delivery_moves(poll_ms, short_full_plan, failure):
    flow=loaded_route()
    if short_full_plan:
        flow._planned_full_supply_load = (G, G, G)
    for ms in range(0,201,10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        flow._record_pose_history(ms*1_000_000,0.0,0.0)
    flow._last_timestamp_ns=100_000_000
    scene=snapshot(1,100_000_000,target(x=350,timestamp=100_000_000,frame=1).observation)
    flow._latest_perception=scene
    flow._update_tracker(100_000_000,scene)
    flow._latest_near_observation=near(100)
    assert flow._maybe_begin_greedy_opportunity(100_000_000) is not None
    failed=flow._selected_target()
    flow._last_timestamp_ns=200_000_000
    returned=flow._finish_greedy_pickup(200_000_000,failure)
    assert returned.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert flow._target_reuses_failed_scene(replace(failed,track_id=99),200_000_000)
    flow._tracker.reset()
    moved=False
    for ms in range(210,701,poll_ms):
        if ms%10==0:flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        scene=None
        if ms==310:
            scene=snapshot(2,310_000_000,target(99,x=350,timestamp=310_000_000,frame=2).observation)
        decision=flow.step(ms*1_000_000,perception=scene,near_observation=near(ms),
                           heading_rad=0.0,cumulative_distance_m=0.0,
                           left_speed_feedback_m_s=0.0,right_speed_feedback_m_s=0.0)
        assert not flow._greedy_active
        assert flow.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE,MatchState.TRANSPORT_FORWARD}
        moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    assert moved


@pytest.mark.parametrize('config_path', ['configs/runtime.match.yaml',
    'configs/runtime.strategy.yaml','configs/runtime.example.yaml'])
def test_runtime_stock_configuration(config_path):
    config=load_runtime_config(config_path)
    assert config.match.green_supply_total==8
    assert config.match.black_core_total==4
    if config_path == 'configs/runtime.match.yaml':
        assert config.match.spin_angle_rad==pytest.approx(math.radians(270))
    with pytest.raises(ValueError,match='green_supply_total.*-1'):
        replace(config.match,green_supply_total=-1)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
def test_full_load_cannot_shrink_and_restart_pickup_with_new_ids(poll_ms,delay_ms,period_ms):
    flow = loaded_route((G,G,K))
    flow._greedy_active = True
    returned = flow._finish_greedy_pickup(0, 'supplementary_pickup_complete')
    assert returned.reason == 'greedy_return:supplementary_pickup_complete'
    latest = None
    moved = False
    for ms in range(0, 1800, poll_ms):
        now = ms * 1_000_000
        flow._record_pose_history(now, 0.0, 0.0)
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            capture = (ms-delay_ms) * 1_000_000
            # Same physical candidate returns under new IDs after a frame gap.
            member = target(100+ms, x=350, timestamp=capture, frame=ms+1)
            latest = snapshot(ms+1, capture, member.observation)
        cargo = near(ms, (G,K), capture_ms=max(0,ms-delay_ms))
        if ms % (2*period_ms) < period_ms:
            outside = near(ms,(O,B),inside=False,enclosed=False,
                           capture_ms=max(0,ms-delay_ms))
            cargo = replace(cargo,targets=cargo.targets+outside.targets)
        decision = flow.step(now,perception=latest,near_observation=cargo,
            heading_rad=0.0,cumulative_distance_m=0.0,
            left_speed_feedback_m_s=0.0,right_speed_feedback_m_s=0.0)
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE,MatchState.TRANSPORT_FORWARD}
        assert not flow._greedy_active
        assert flow._transport_target_classes == (G,G,K)
        moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    assert moved
    # Neither a direct scan entry nor a temporary count correction reopens pickup.
    flow._transport_target_classes = (G,)
    assert not flow._can_greedy_pickup()
    assert flow._begin_greedy_scan(1_800_000_000).reason == 'greedy_return:capacity_or_carried_member'
    flow._finish_safe_zone_exit(1_900_000_000)
    flow._transport_target_classes = (G,)
    assert flow._can_greedy_pickup()
    assert flow._begin_greedy_scan(2_000_000_000).state is MatchState.TRANSPORT_GREEDY_SCAN


def test_successful_supplement_can_repeat_until_full():
    flow = loaded_route((G,))
    flow._greedy_active = True
    flow._finish_greedy_pickup(0, 'supplementary_pickup_complete')
    assert flow._can_greedy_pickup()
    now = 100_000_000
    flow._latest_near_observation = near(100,(G,))
    scene = snapshot(1,now,target(9,x=350,timestamp=now,frame=1).observation)
    flow._latest_perception = scene
    flow._update_tracker(now,scene)
    assert flow._maybe_begin_greedy_opportunity(now).state is MatchState.TRANSPORT_ALIGN_GREEN
    assert flow._greedy_active


@pytest.mark.parametrize('observed', [(G,G,K,B),(G,O),(G,G,K,K)])
def test_full_load_does_not_hide_new_danger_mixed_or_excess_cargo(observed):
    flow = loaded_route((G,G,K))
    assert flow._retain_full_supply_load(observed) == observed
    assert not flow._can_greedy_pickup()
