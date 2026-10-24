from __future__ import annotations

from dataclasses import asdict, replace
import json
import cv2
import numpy as np
import pytest

from rescue_vision.app.near_gripper import closed_cargo_matches, closure_ready, observe_near_cargo, near_cargo_violation
from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception import TargetClass
from rescue_vision.geometry.types import RawPixel
from rescue_vision.camera.frame import CameraFrame
from test_near_cargo_recovery import cargo_observation
from test_gripper_width_sequence import sequence, start, motion_sample
from test_near_field_grasp import selector, target

G, K, O, B = TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE, TargetClass.ORANGE_INJURED, TargetClass.BLUE_DANGER


def near(now_ms, classes=(G,), *, enclosed=True, inside=True, capture_ms=None):
    capture = now_ms if capture_ms is None else capture_ms
    observation = cargo_observation(capture, capture*1_000_000, now_ms*1_000_000, classes)
    return replace(observation, targets=tuple(replace(t, inside_gripper=inside,
        inside_closed_gripper=inside, inside_closure=enclosed,
        closed_overlap_fraction=1.0 if inside else 0.0) for t in observation.targets))


@pytest.mark.parametrize('first,classes,reason', [
    (True,(G,),None), (True,(G,G),'first_delivery'), (True,(K,),'first_delivery'),
    (False,(G,K,G),None), (False,(G,G,G,G),'capacity_exceeded'),
    (False,(O,),None), (False,(O,O),'injured'), (False,(O,G),'injured'),
    (False,(G,B),'blue_danger'),
])
def test_actual_cargo_rules(first, classes, reason):
    observation = near(100, classes)
    violation = near_cargo_violation(observe_near_cargo(observation), first_delivery=first, capacity=3)
    assert (violation is None) if reason is None else reason in violation


def test_outside_danger_and_orange_do_not_become_cargo_or_block_close():
    observation = near(100)
    outside = near(100,(B,O),inside=False,enclosed=False)
    observation = replace(observation, targets=observation.targets+outside.targets)
    assert observe_near_cargo(observation).classes == (G,)
    assert closure_ready(observation,(G,))


def test_touching_supply_count_and_entry_use_area_without_instance_gate():
    observation = near(100)
    unresolved = replace(observation.targets[0],instances_resolved=False,quality=('unresolved_contact',))
    observation = replace(observation,targets=(unresolved,))
    assert observe_near_cargo(observation).count_resolved
    assert not closure_ready(observation,(G,G))
    assert closure_ready(observation,(G,))


def test_real_pixel_region_excludes_front_and_lateral_blocks():
    config = replace(load_near_camera_detector_config('configs/near_camera.white_board.yaml'),
                     green_single_area_px=20000.)
    detector = NearCameraDetector(config)
    image=np.full((616,820,3),245,np.uint8)
    for side in range(2):
        outline=np.array((config.left_arm_outline_normalized, config.right_arm_outline_normalized)[side])*(820,616)
        face = (140,118,107)
        cv2.fillPoly(image,[np.rint(outline).astype(np.int32)],face)
    green=(0,245,0)
    cv2.rectangle(image,(350,310),(475,435),green,-1)
    # Keep the outside blue silhouette ahead of the retraced cap at v~110;
    # extending to v=125 would test tip occlusion instead of an unobstructed claw.
    cv2.rectangle(image,(380,15),(500,70),(245,100,0),-1) # blue ahead
    cv2.rectangle(image,(680,300),(800,425),(0,140,245),-1) # orange outside right wall
    observation=detector.detect(CameraFrame(1,0,image))
    cargo=observe_near_cargo(observation)
    assert cargo.classes == (G,)
    assert observation.left_tip and observation.right_tip
    assert observation.gripper_polygon and observation.closure_polygon
    assert closure_ready(observation,(G,))
    assert all(isinstance(p,RawPixel) for p in observation.closure_polygon)
    # A front projection with roughly 81% occupancy is still below the new 90% entry threshold.
    image=image.copy()
    image[310:436,350:476]=245
    cv2.rectangle(image,(350,180),(475,330),green,-1)
    crossing=detector.detect(CameraFrame(2,10,image))
    assert .80 <= crossing.targets[0].closed_overlap_fraction < .90
    assert not crossing.targets[0].inside_closed_gripper
    assert not closure_ready(crossing, (G,), min_inside_fraction=config.gripper_min_inside_fraction)
    # Predicate results cross the JSONL recording boundary, including False.
    json.dumps(asdict(crossing))
    # An enclosed, resolved green component supplies a count lower bound
    # even when its visible area is below the calibrated first-area step.
    image=image.copy()
    image[180:331,350:476]=245
    cv2.rectangle(image,(350,450),(475,550),green,-1)
    rear=detector.detect(CameraFrame(3,20,image))
    assert observe_near_cargo(rear).classes == (G,)
    assert closure_ready(rear,(G,))
    assert closed_cargo_matches(rear,(G,))


def test_diagonal_orange_rear_projection_enters_without_open_tip_polygon():
    config=load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    image=np.full((616,820,3),245,np.uint8)
    for side in range(2):
        outline=np.array((config.left_arm_outline_normalized, config.right_arm_outline_normalized)[side])*(820,616)
        face = (140,118,107)
        cv2.fillPoly(image,[np.rint(outline).astype(np.int32)],face)
    # Diagonal orange top face crosses the left arc and rear ROI, as in the
    # reported pose. A blue block ahead and green outside remain excluded.
    cv2.fillPoly(image,[np.array(((250,250),(475,350),(275,610),(50,510)),np.int32)],(0,140,245))
    cv2.rectangle(image,(380,35),(500,125),(245,100,0),-1)
    cv2.rectangle(image,(680,300),(800,425),(0,245,0),-1)
    observation=NearCameraDetector(config).detect(CameraFrame(1,0,image))
    orange=next(t for t in observation.targets if t.appearance_class is O)
    assert not orange.quality and orange.inside_closure
    assert observe_near_cargo(observation).classes==(O,)
    assert closure_ready(observation,(O,)) == (orange.closed_overlap_fraction >= .60)
    occluded=replace(observation,left_tip=None,gripper_polygon=(),targets=tuple(
        replace(t,inside_gripper=False) for t in observation.targets))
    assert closure_ready(occluded,(O,)) == (orange.closed_overlap_fraction >= .60)
    assert closed_cargo_matches(occluded,(O,))


def test_preview_draws_open_arcs_without_tip_to_tip_chord(monkeypatch):
    from rescue_vision.perception.near_camera import render_near_camera_observation
    observation=replace(near(100,()),
        gripper_polygon=(RawPixel(100,100),RawPixel(80,200),RawPixel(70,300),
                         RawPixel(330,300),RawPixel(320,200),RawPixel(300,100)),
        closure_polygon=(RawPixel(200,100),RawPixel(100,300),RawPixel(300,300)))
    calls=[]
    original=cv2.polylines
    def draw(image,points,is_closed,*args):
        calls.append((points[0].copy(),is_closed))
        return original(image,points,is_closed,*args)
    monkeypatch.setattr(cv2,'polylines',draw)
    render_near_camera_observation(np.full((400,400,3),245,np.uint8),observation)
    assert [closed for _,closed in calls]==[False,False,True]
    assert calls[0][0].tolist()==[[100,100],[80,200],[70,300]]
    assert calls[1][0].tolist()==[[330,300],[320,200],[300,100]]


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms',[(5,300,250),(10,600,400)])
@pytest.mark.parametrize('classes', [(G,G), (G,K), (O,)])
def test_near_endpoint_advances_without_new_main_frame_and_stays_latched(poll_ms,delay_ms,period_ms,classes):
    seq=sequence(near_camera_control=True,max_observation_age_ms=1200,forward_speed_m_s=.6,
                 cruise_speed_scale=1.5,deceleration_m_s2=.8,terminal_speed_gain_s_inv=8.)
    members=tuple(target(i+1,y=(i-(len(classes)-1)/2)*50,cls=cls) for i,cls in enumerate(classes))
    plan=selector().select(members).plan
    start(seq,plan)
    latest=None
    distance=0.0
    brake_ms=close_ms=done_ms=None
    for ms in range(poll_ms,4000,poll_ms):
        if ms%10==0:
            count=0 if brake_ms is not None else round(distance*10000)
            # Real moving telemetry until braking, then fresh continuous zero.
            seq.observe_motion(motion_sample(ms*1_000_000,count=count))
        if ms>=delay_ms and (ms-delay_ms)%period_ms==0:
            capture_ms=ms-delay_ms
            observed=classes[:-1] if capture_ms<period_ms else classes
            latest=near(ms,observed,capture_ms=capture_ms)
            if classes==(O,):
                latest=replace(latest,gripper_polygon=(),left_tip=None,targets=tuple(
                    replace(t,inside_gripper=False,quality=('roi_clipped',)) for t in latest.targets))
            # Peripheral identities flicker, but never become closed-zone cargo.
            outside=near(ms,(B,),inside=False,enclosed=False,capture_ms=capture_ms)
            if capture_ms//period_ms%2:
                latest=replace(latest,targets=latest.targets+outside.targets)
        decision=seq.step(ms*1_000_000,None,cumulative_distance_m=distance,near_observation=latest)
        if distance*1000 < plan.forward_distance_mm and brake_ms is None and decision.state is not State.STOPPING:
            assert decision.state in {State.OPENING,State.FORWARD}
            assert decision.linear_velocity_m_s > 0
        distance+=decision.linear_velocity_m_s*poll_ms/1000
        if decision.state is State.STOPPING:
            brake_ms=brake_ms or ms
            assert decision.linear_velocity_m_s==0
            if seq._entry_capture_ns is not None:
                close_ms=close_ms or ms
                assert close_ms==brake_ms and decision.gripper_angles_deg==seq.closed_angles
                assert latest and closure_ready(latest,classes)
            else:
                assert decision.gripper_angles_deg is None
                assert 0 <= plan.forward_distance_mm-distance*1000 <= seq.stop_tolerance_m*1000
        if decision.state is State.VERIFY_CARGO:
            close_ms=close_ms or ms
            assert brake_ms is not None and close_ms>=brake_ms
            assert decision.linear_velocity_m_s==0
            # Neither a missing near result nor a falling encoder restarts travel.
            latest=None
        if decision.state is State.COMPLETE:
            done_ms=ms
            assert seq.result.capture_confirmed
            break
    assert brake_ms is not None
    assert 0 < distance*1000 <= plan.forward_distance_mm + 1
    assert done_ms is not None and done_ms<3500
    assert seq.result.member_ids==plan.member_ids


@pytest.mark.parametrize('kind', ['stale','pre_action','future','wrong_coordinates','wrong_camera','only_carried','outside'])
def test_invalid_or_already_carried_evidence_does_not_close(kind):
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    observation=near(200,(G,G))
    if kind=='stale': observation=near(200,(G,G),capture_ms=-1000)
    if kind=='pre_action': observation=replace(observation,captured_timestamp_ns=0)
    if kind=='future': observation=replace(observation,published_timestamp_ns=201_000_000)
    if kind=='wrong_coordinates': observation=replace(observation,coordinate_system='undistorted_pixel')
    if kind=='wrong_camera': observation=replace(observation,camera_id='main')
    if kind=='only_carried': observation=near(200,(G,))
    if kind=='outside': observation=near(200,(G,G),inside=False,enclosed=False)
    decision=seq.step(200_000_000,None,cumulative_distance_m=.01,near_observation=observation,carried_classes=(G,))
    assert decision.state is State.FORWARD and decision.gripper_angles_deg is None


@pytest.mark.parametrize('mode',['motion','invalid','stale','duplicate'])
def test_latched_entry_keeps_closed_but_requires_actual_stop_before_handoff(mode):
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    distance = plan.forward_distance_mm / 1000
    assert seq.step(190_000_000, None, cumulative_distance_m=distance - .003).state is State.FORWARD
    stopped=seq.step(200_000_000,None,cumulative_distance_m=distance,near_observation=near(200))
    assert stopped.state is State.STOPPING
    from rescue_vision.motion.protocol import SensorFlags
    seq.observe_motion(motion_sample(210_000_000))
    seq.observe_motion(motion_sample(220_000_000))
    now=400_000_000
    if mode=='motion': seq.observe_motion(motion_sample(now,count=100))
    if mode=='invalid': seq.observe_motion(motion_sample(now,flags=SensorFlags(0)))
    if mode=='duplicate': seq.observe_motion(replace(motion_sample(now),sample_timestamp_us=220000))
    if mode=='stale': now=2_000_000_000
    decision=seq.step(now,None,cumulative_distance_m=distance)
    assert decision.state in {State.STOPPING,State.ABORTED}
    assert decision.gripper_angles_deg == (seq.closed_angles if decision.state is State.STOPPING else None)
    assert decision.linear_velocity_m_s==0 and seq.result is None


def test_encoder_limit_waits_only_for_stop_then_checks_closed_cargo():
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    distance=plan.forward_distance_mm/1000
    limit=seq.step(200_000_000,None,cumulative_distance_m=distance)
    assert limit.state is State.STOPPING and not limit.soft_brake
    assert limit.gripper_angles_deg is None and seq.result is None
    for ms in range(210,241,10):
        seq.observe_motion(motion_sample(ms*1_000_000))
    closed=seq.step(240_000_000,None,cumulative_distance_m=distance)
    assert closed.state is State.VERIFY_CARGO
    assert closed.gripper_angles_deg == seq.closed_angles
    assert seq.result is not None and not seq.result.capture_confirmed  # Action submitted, cargo not measured.


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms',[(5,300,250),(10,600,400)])
def test_early_orange_closes_on_visual_trigger_and_transports_after_real_stop(poll_ms,delay_ms,period_ms):
    from test_match_near_field import _sequence
    from rescue_vision.app.match import MatchState, GripperPosture
    seq=_sequence(transports=1,max_observation_age_ms=1200)
    seq.config=replace(seq.config,green_max_age_ms=1200)
    seq._started=True
    seq.near_camera_control=True
    pickup=seq._near_field_pickup
    pickup.near_camera_control=True
    plan=selector().select((target(1,cls=O),)).plan
    start(pickup,plan)
    latest=None
    distance=0.0
    closed_ms=returned_ms=None
    for ms in range(poll_ms,4000,poll_ms):
        # Move slowly enough that delayed entry arrives before the checked
        # endpoint, exercising normal close-command transport handoff.
        if pickup.state in {State.OPENING,State.FORWARD}:
            distance=min(ms*.0001,plan.forward_distance_mm/1000)
        if ms%10==0:
            seq.observe_grasp_motion(motion_sample(ms*1_000_000,count=round(distance*10000)))
        if ms>=delay_ms and (ms-delay_ms)%period_ms==0:
            capture=ms-delay_ms
            latest=near(ms,(O,),enclosed=False,capture_ms=capture)
            # Main-camera targets and external near members may flicker.
            if capture//period_ms%2:
                outside=near(ms,(G,B),inside=False,enclosed=False,capture_ms=capture)
                latest=replace(latest,targets=latest.targets+outside.targets)
        decision=seq.step(ms*1_000_000,perception=None,near_observation=latest,
                          heading_rad=0.0,cumulative_distance_m=distance)
        assert decision.state not in {MatchState.SEARCH_CLUSTER,MatchState.RELOCATE_FORWARD,
                                      MatchState.TRANSPORT_GREEDY_SCAN,MatchState.TRANSPORT_APPROACH_GREEN}
        if pickup.state is State.FORWARD:
            assert decision.gripper_angles_deg is None or decision.gripper_angles_deg!=pickup.closed_angles
        if decision.gripper_angles_deg == pickup.closed_angles:
            closed_ms=closed_ms or ms
            assert decision.gripper_posture is GripperPosture.CLOSED
            if pickup.state is State.STOPPING:
                assert seq.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
                assert decision.soft_brake and pickup.result is None
        if decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE:
            returned_ms=ms
            assert not pickup.result.capture_confirmed
            assert pickup.state is State.VERIFY_CARGO
            assert seq.carried_target_count==1 and seq._transport_target_classes==(O,)
            assert seq._safe_zone_transport_endpoint()==seq.config.safe_zone_injured_target_field
            assert decision.reason=='near_field_grasp_complete_start_safe_zone_d1_line'
            assert not seq._can_greedy_pickup()
            break
    assert closed_ms is not None and returned_ms is not None and returned_ms<3500
    # Closure is immediate; transport waits only for the real chassis stop.
    assert returned_ms > closed_ms == pickup.result.completed_timestamp_ns / 1e6
    assert returned_ms - closed_ms <= 100
    # Returned cargo must advance the actual transport controller, even without
    # another main-camera frame. Do not merely change the state label.
    for ms in range(returned_ms+poll_ms,returned_ms+600,poll_ms):
        if ms%10==0:
            seq.observe_grasp_motion(motion_sample(ms*1_000_000,count=round(distance*10000)))
        decision=seq.step(ms*1_000_000,perception=None,near_observation=None,
                          heading_rad=0.0,cumulative_distance_m=distance,
                          left_speed_feedback_m_s=0.0,right_speed_feedback_m_s=0.0)
        assert seq._transport_target_classes==(O,)
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE,MatchState.TRANSPORT_FORWARD}
        if decision.linear_velocity_m_s or decision.angular_velocity_rad_s:
            break
    else:
        pytest.fail('confirmed orange did not start actual safe-zone transport')


@pytest.mark.parametrize('kind',['outside','stale','only_carried','wrong_class'])
def test_checked_endpoint_unusable_entry_does_not_bypass_real_stop(kind):
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(1,cls=O),)).plan
    start(seq,plan)
    seq.step(200_000_000,None,cumulative_distance_m=plan.forward_distance_mm/1000)
    assert seq.state is State.STOPPING
    observation=near(250,(O,),enclosed=False)
    carried=()
    if kind=='outside': observation=near(250,(O,),enclosed=False,inside=False)
    if kind=='stale': observation=near(250,(O,),enclosed=False,capture_ms=-1000)
    if kind=='only_carried': carried=(O,)
    if kind=='wrong_class': observation=near(250,(G,),enclosed=False)
    decision=seq.step(250_000_000,None,cumulative_distance_m=plan.forward_distance_mm/1000,
                      near_observation=observation,carried_classes=carried)
    assert decision.state is State.STOPPING and decision.gripper_angles_deg is None


def test_match_stopping_adapter_keeps_opening_angles_and_production_enables_near():
    from test_match_near_field import _sequence
    from rescue_vision.app.match import MatchSequence, GripperPosture
    seq=_sequence()
    plan=selector().select((target(),)).plan
    pickup=seq._near_field_pickup
    pickup.active_plan=plan
    pickup.state=State.STOPPING
    decision=seq._near_field_decision(100,pickup._decision(100,'near_endpoint_wait',brake=True))
    assert decision.gripper_angles_deg==pickup.grasp_angles_for_plan(plan)
    assert decision.gripper_posture is GripperPosture.TRANSPORT
    runtime=MatchSequence.from_app_config(load_runtime_config('configs/runtime.match.yaml'))
    assert runtime.near_camera_control and runtime._near_field_pickup.near_camera_control


@pytest.mark.parametrize('phase',['stopping_before_d2_opening','opening_at_d2','align_y_at_d2','stopping_after_d2_heading','closing_before_final_forward','opening_before_final_forward','forward_final_closed','forward_final_open','stopping_before_exit_opening','opening_after_transport'])
def test_delivery_pauses_cargo_after_d2_with_closed_or_open_jaws(phase):
    from test_match_near_field import _sequence
    from rescue_vision.app.match import MatchState, GripperPosture
    seq=_sequence(transports=1)
    seq._transport_target_classes=(G,)
    seq._cargo_capture_floor_ns=0
    seq._latest_near_observation=near(200,(G,B))
    seq.state=MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase=phase
    assert seq._near_cargo_conflict(200_000_000) is None
    assert 'check_phase=disabled_after_d2' in seq.near_cargo_diagnostic(200_000_000)
    seq._decision(200_000_000,0.0,0.0,'release',posture=GripperPosture.OPEN)
    assert seq._near_cargo_conflict(200_000_000) is None


@pytest.mark.parametrize('classes,reason', [
    ((G,B),'blue_danger'), ((G,O),'injured'), ((G,G,G,G),'capacity_exceeded'),
])
def test_illegal_cargo_is_checked_only_from_post_close_capture(classes,reason):
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    distance = plan.forward_distance_mm / 1000
    assert seq.step(190_000_000, None, cumulative_distance_m=distance - .003).state is State.FORWARD
    # Extra objects must neither veto the planned entry nor release open jaws.
    decision=seq.step(200_000_000,None,cumulative_distance_m=distance,near_observation=near(200,classes))
    assert decision.state is State.STOPPING
    assert decision.gripper_angles_deg == seq.closed_angles
    for ms in range(210,401,10):
        seq.observe_motion(motion_sample(ms*1_000_000))
    assert seq.step(400_000_000,None,cumulative_distance_m=distance,
                    near_observation=near(400,classes,capture_ms=250)).state is State.VERIFY_CARGO
    assert seq.step(500_000_000,None,cumulative_distance_m=distance,
                    near_observation=near(500,classes,capture_ms=250)).state is State.VERIFY_CARGO
    # A newly published result captured during mechanical travel is still old.
    assert seq.step(550_000_000,None,cumulative_distance_m=distance,
                    near_observation=near(550,classes,capture_ms=250)).state is State.VERIFY_CARGO
    danger=seq.step(600_000_000,None,cumulative_distance_m=distance,near_observation=near(600,classes),
                    wheel_speeds_m_s=(0.0, 0.0))
    assert danger.state is State.ABORTED and reason in danger.reason
    assert danger.gripper_angles_deg is None and seq.result is not None and not seq.result.capture_confirmed


def test_supplementary_grasp_defers_global_transport_rule_checker():
    from test_match_near_field import _sequence
    from rescue_vision.app.match import MatchState
    seq=_sequence(transports=1)
    seq._transport_target_classes=(G,)
    seq._cargo_capture_floor_ns=0
    seq._latest_near_observation=near(200,(G,B))
    seq.state=MatchState.TRANSPORT_NEAR_FIELD_GRASP
    seq._near_field_pickup.state=State.FORWARD
    assert seq._near_cargo_conflict(200_000_000) is None
    assert 'check_phase=deferred_until_close' in seq.near_cargo_diagnostic(200_000_000)
    seq.state=MatchState.TRANSPORT_GREEDY_SCAN
    assert seq._near_cargo_conflict(200_000_000)=='near_cargo_blue_danger'


def test_capture_verification_deadline_does_not_fail_or_claim_success():
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    distance = plan.forward_distance_mm / 1000
    assert seq.step(190_000_000, None, cumulative_distance_m=distance - .003).state is State.FORWARD
    seq.step(200_000_000,None,cumulative_distance_m=distance,near_observation=near(200))
    for ms in range(210,401,10): seq.observe_motion(motion_sample(ms*1_000_000))
    assert seq.step(400_000_000,None,cumulative_distance_m=distance).state is State.VERIFY_CARGO
    assert seq.step(500_000_000,None,cumulative_distance_m=distance).state is State.VERIFY_CARGO
    assert seq.result.completed_timestamp_ns == 200_000_000
    assert "post_close_floor_ns=300000000" in seq.near_entry_diagnostic(500_000_000, None)
    exit=seq.step(seq._near_wait_deadline_ns,None,cumulative_distance_m=distance)
    assert exit.state is State.VERIFY_CARGO and seq.result is not None and not seq.result.capture_confirmed
    confirmed = seq.step(seq._near_wait_deadline_ns + 100_000_000, None,
        cumulative_distance_m=distance, near_observation=near(seq._near_wait_deadline_ns // 1_000_000 + 100))
    assert confirmed.state is State.COMPLETE and seq.result.capture_confirmed


def mechanically_closed_transport(cls=O):
    from test_match_near_field import _sequence
    from rescue_vision.app.match import MatchState
    seq=_sequence(transports=1,max_observation_age_ms=1200)
    seq.config=replace(seq.config,green_max_age_ms=1200)
    seq._started=True
    seq.near_camera_control=True
    pickup=seq._near_field_pickup
    pickup.near_camera_control=True
    plan=selector().select((target(1,cls=cls),)).plan
    start(pickup,plan)
    distance = plan.forward_distance_mm / 1000
    assert pickup.step(190_000_000, None, cumulative_distance_m=distance - .003).state is State.FORWARD
    seq.step(200_000_000,perception=None,near_observation=near(200,(cls,)),heading_rad=0.0,cumulative_distance_m=distance)
    for ms in range(210,401,10):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
    seq.step(400_000_000,perception=None,heading_rad=0.0,cumulative_distance_m=distance)
    # Supply quantity is confirmed by area even if instances remain unresolved.
    # Orange keeps passive verification in motion, without a stationary wait.
    evidence=near(500,(cls,))
    evidence=replace(evidence,targets=tuple(replace(t,instances_resolved=False,
        quality=("unresolved_contact",)) for t in evidence.targets))
    returned=seq.step(500_000_000,perception=None,near_observation=evidence,
                      heading_rad=0.0,cumulative_distance_m=distance)
    assert returned.state is (MatchState.TRANSPORT_GREEDY_SCAN if cls is G else MatchState.TRANSPORT_ALIGN_RED_ZONE)
    assert pickup.state is (State.COMPLETE if cls is G else State.VERIFY_CARGO)
    assert pickup.result.capture_confirmed is (cls is G)
    return seq


@pytest.mark.parametrize('classes,reason', [((O,B),'blue_danger'),((O,G),'injured'),((O,O),'injured')])
def test_transport_checks_illegal_cargo_in_motion_but_ignores_pre_close_capture(classes,reason):
    from rescue_vision.app.match import MatchState
    seq=mechanically_closed_transport()
    seq.observe_grasp_motion(replace(motion_sample(550_000_000),gyro_z_urad_s=300000))
    old=seq.step(550_000_000,perception=None,near_observation=near(550,classes,capture_ms=450),
                 heading_rad=.1,cumulative_distance_m=.01,
                 left_speed_feedback_m_s=-.01,right_speed_feedback_m_s=.01)
    assert old.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert not seq.near_field_result.capture_confirmed
    seq.observe_grasp_motion(replace(motion_sample(560_000_000),gyro_z_urad_s=300000))
    checked=seq.step(560_000_000,perception=None,near_observation=near(560,classes,capture_ms=550),
                     heading_rad=.1,cumulative_distance_m=.01,
                     left_speed_feedback_m_s=-.01,right_speed_feedback_m_s=.01)
    assert checked.state is MatchState.MISGRASP_OPEN and reason in checked.reason
    assert checked.soft_brake and checked.linear_velocity_m_s==checked.angular_velocity_rad_s==0


def test_missing_verification_frames_do_not_stop_transport_or_erase_orange_load():
    from rescue_vision.app.match import MatchState
    seq=mechanically_closed_transport()
    movement=False
    for ms in range(510,2010,10):
        seq.observe_grasp_motion(replace(motion_sample(ms*1_000_000),gyro_z_urad_s=300000))
        decision=seq.step(ms*1_000_000,perception=None,near_observation=None,heading_rad=.3*(ms-500)/1000,
                          cumulative_distance_m=.01,left_speed_feedback_m_s=-.01,right_speed_feedback_m_s=.01)
        assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        assert seq.carried_target_count==1 and seq._transport_target_classes==(O,)
        assert not seq.near_field_result.capture_confirmed
        movement|=bool(decision.angular_velocity_rad_s or decision.linear_velocity_m_s)
    assert movement
    # Passive confirmation remains usable after the old stationary wait budget.
    checked=seq.step(2010_000_000,perception=None,near_observation=near(2010,(O,),capture_ms=1950),
                     heading_rad=.45,cumulative_distance_m=.01,
                     left_speed_feedback_m_s=-.01,right_speed_feedback_m_s=.01)
    assert checked.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert seq.near_field_result.capture_confirmed and seq.carried_target_count==1


def test_area_confirmed_green_keeps_supplementary_strategy_on_transport_handoff():
    from rescue_vision.app.match import MatchState
    seq=mechanically_closed_transport(G)
    assert seq._greedy_active and seq._can_greedy_pickup()
    # Area-confirmed cargo remains confirmed when the supplementary scan ends.
    returned=seq._finish_greedy_pickup(550_000_000,'scan_complete')
    assert returned.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert seq._near_field_pickup.state is State.COMPLETE
    seq.observe_grasp_motion(replace(motion_sample(600_000_000),gyro_z_urad_s=300000))
    checked=seq.step(600_000_000,perception=None,near_observation=near(600,(G,),capture_ms=550),
                     heading_rad=.1,cumulative_distance_m=.01,
                     left_speed_feedback_m_s=-.01,right_speed_feedback_m_s=.01)
    assert checked.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert seq.near_field_result.capture_confirmed and seq.carried_target_count==1


def test_post_close_rear_projection_keeps_instance_count_without_faking_entry():
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    distance = plan.forward_distance_mm / 1000
    assert seq.step(190_000_000, None, cumulative_distance_m=distance - .003).state is State.FORWARD
    seq.step(200_000_000,None,cumulative_distance_m=distance,near_observation=near(200))
    for ms in range(210,401,10): seq.observe_motion(motion_sample(ms*1_000_000))
    seq.step(400_000_000,None,cumulative_distance_m=distance)
    seq.step(500_000_000,None,cumulative_distance_m=distance)
    observation=near(600,enclosed=False)
    observation=replace(observation,targets=(replace(observation.targets[0],quality=('roi_clipped',)),))
    assert closure_ready(observation,(G,))
    decision=seq.step(600_000_000,None,cumulative_distance_m=distance,near_observation=observation)
    assert decision.state is State.COMPLETE and seq.result.capture_confirmed


def test_pose_and_snapshot_no_longer_expose_main_camera_gripper_roi():
    from rescue_vision.perception.visualization import PerceptionSnapshot
    from rescue_vision.perception.detector import PoseDetectionResult, RealtimeDetectionResult
    from dataclasses import fields
    for cls in (PerceptionSnapshot,PoseDetectionResult,RealtimeDetectionResult):
        assert 'gripper_color' not in {field.name for field in fields(cls)}
    from rescue_vision.config import load_runtime_config
    assert not hasattr(load_runtime_config('configs/runtime.match.yaml').perception,'gripper_color')
