from __future__ import annotations

from dataclasses import replace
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
        inside_closed_gripper=inside, inside_closure=enclosed) for t in observation.targets))


@pytest.mark.parametrize('first,classes,reason', [
    (True,(G,),None), (True,(G,G),'first_delivery'), (True,(K,),'first_delivery'),
    (False,(G,K,G),None), (False,(G,G,G,G),'capacity_exceeded'),
    (False,(O,),None), (False,(O,O),'injured'), (False,(O,G),'injured'),
    (False,(G,B),'blue_danger'),
])
def test_actual_cargo_rules(first, classes, reason):
    observation = near(100, classes)
    violation = near_cargo_violation(observe_near_cargo(observation, closed=True), first_delivery=first, capacity=3)
    assert (violation is None) if reason is None else reason in violation


def test_outside_danger_and_orange_do_not_become_cargo_or_block_close():
    observation = near(100)
    outside = near(100,(B,O),inside=False,enclosed=False)
    observation = replace(observation, targets=observation.targets+outside.targets)
    assert observe_near_cargo(observation,closed=True).classes == (G,)
    assert closure_ready(observation,(G,))


def test_touching_component_never_fakes_exact_count_or_last_target_entry():
    observation = near(100)
    unresolved = replace(observation.targets[0],instances_resolved=False,quality=('unresolved_contact',))
    observation = replace(observation,targets=(unresolved,))
    assert not observe_near_cargo(observation,closed=True).count_resolved
    assert not closure_ready(observation,(G,G))
    assert not closure_ready(observation,(G,))


def test_real_pixel_region_excludes_front_and_lateral_blocks():
    config = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    detector = NearCameraDetector(config)
    image=np.full((1232,1640,3),245,np.uint8)
    for side in range(2):
        outline=np.array(config.left_arm_outline_normalized)*(1640,1232)
        if side: outline[:,0]=1640-outline[:,0]
        cv2.fillPoly(image,[np.rint(outline).astype(np.int32)],(140,140,140))
    green=(0,245,0)
    cv2.rectangle(image,(700,620),(950,870),green,-1)
    cv2.rectangle(image,(760,70),(1000,250),(245,100,0),-1) # blue ahead
    cv2.rectangle(image,(1360,600),(1600,850),(0,140,245),-1) # orange outside right wall
    observation=detector.detect(CameraFrame(1,0,image))
    cargo=observe_near_cargo(observation,closed=True)
    assert cargo.classes == (G,)
    assert observation.left_tip and observation.right_tip
    assert observation.gripper_polygon and observation.closure_polygon
    assert closure_ready(observation,(G,))
    assert all(isinstance(p,RawPixel) for p in observation.closure_polygon)
    # Same block still overlaps the closure front, but center enters first.
    image=image.copy()
    image[620:872,700:952]=245
    cv2.rectangle(image,(700,360),(950,610),green,-1)
    crossing=detector.detect(CameraFrame(2,10,image))
    assert not closure_ready(crossing,(G,))
    # A rear block's top face can project over the white-board edge. Count
    # its center and majority as cargo without treating it as wholly enclosed.
    image=image.copy()
    image[360:612,700:952]=245
    cv2.rectangle(image,(700,960),(950,1160),green,-1)
    rear=detector.detect(CameraFrame(3,20,image))
    assert observe_near_cargo(rear,closed=True).classes == (G,)
    assert not closure_ready(rear,(G,))
    assert closed_cargo_matches(rear,(G,))


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms',[(5,300,250),(10,600,400)])
def test_near_endpoint_advances_without_new_main_frame_and_stays_latched(poll_ms,delay_ms,period_ms):
    seq=sequence(near_camera_control=True,max_observation_age_ms=1200)
    plan=selector().select((target(1,y=-25),target(2,y=25))).plan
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
            classes=(G,) if capture_ms<period_ms else (G,G)
            latest=near(ms,classes,capture_ms=capture_ms)
        decision=seq.step(ms*1_000_000,None,cumulative_distance_m=distance,near_observation=latest)
        distance+=decision.linear_velocity_m_s*poll_ms/1000
        if decision.state is State.STOPPING:
            brake_ms=brake_ms or ms
            assert decision.linear_velocity_m_s==0 and decision.gripper_angles_deg is None
            assert latest and len(latest.targets)==2
        if decision.state is State.CLOSING:
            close_ms=close_ms or ms
            assert brake_ms is not None and close_ms>=brake_ms
            assert decision.linear_velocity_m_s==0
            # Neither a missing near result nor a falling encoder restarts travel.
            latest=None
        if decision.state is State.COMPLETE:
            done_ms=ms
            assert seq.result.capture_confirmed
            break
    assert brake_ms is not None and brake_ms<=delay_ms+period_ms+poll_ms
    assert done_ms is not None and done_ms<3500
    assert seq.result.member_ids==(1,2)


@pytest.mark.parametrize('kind', ['stale','pre_action','future','wrong_coordinates','wrong_camera','only_carried','unresolved','outside'])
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
    if kind=='unresolved': observation=replace(observation,targets=tuple(replace(t,instances_resolved=False) for t in observation.targets))
    decision=seq.step(200_000_000,None,cumulative_distance_m=.01,near_observation=observation,carried_classes=(G,))
    assert decision.state is State.FORWARD and decision.gripper_angles_deg is None


@pytest.mark.parametrize('mode',['motion','invalid','stale','duplicate'])
def test_latched_entry_requires_actual_stationary_telemetry(mode):
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    stopped=seq.step(200_000_000,None,cumulative_distance_m=.01,near_observation=near(200))
    assert stopped.state is State.STOPPING
    from rescue_vision.motion.protocol import SensorFlags
    seq.observe_motion(motion_sample(210_000_000))
    seq.observe_motion(motion_sample(220_000_000))
    now=400_000_000
    if mode=='motion': seq.observe_motion(motion_sample(now,count=100))
    if mode=='invalid': seq.observe_motion(motion_sample(now,flags=SensorFlags(0)))
    if mode=='duplicate': seq.observe_motion(replace(motion_sample(now),sample_timestamp_us=220000))
    if mode=='stale': now=2_000_000_000
    decision=seq.step(now,None,cumulative_distance_m=.01)
    assert decision.state in {State.STOPPING,State.ABORTED}
    assert decision.gripper_angles_deg is None and decision.linear_velocity_m_s==0


def test_encoder_limit_waits_only_for_inflight_near_then_exits_without_false_capture():
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    limit=seq.step(200_000_000,None,cumulative_distance_m=plan.forward_distance_mm/1000)
    assert limit.state is State.WAIT_ENTRY and limit.soft_brake and limit.gripper_angles_deg is None
    deadline=seq._near_wait_deadline_ns
    for now in range(205_000_000,deadline,5_000_000):
        decision=seq.step(now,None,cumulative_distance_m=plan.forward_distance_mm/1000)
        assert decision.state is State.WAIT_ENTRY and decision.linear_velocity_m_s==0
    exit=seq.step(deadline,None,cumulative_distance_m=plan.forward_distance_mm/1000)
    assert exit.state is State.ABORTED and 'unconfirmed' in exit.reason and seq.result is None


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


@pytest.mark.parametrize('phase',['closing_before_final_forward','forward_final_closed','forward_final_open','stopping_before_exit_opening','opening_after_transport'])
def test_delivery_push_keeps_phase_boundary_for_near_conflicts(phase):
    from test_match_near_field import _sequence
    from rescue_vision.app.match import MatchState
    seq=_sequence(transports=1)
    seq._transport_target_classes=(G,)
    seq._cargo_capture_floor_ns=0
    seq._latest_near_observation=near(200,(G,B))
    seq.state=MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase=phase
    assert seq._near_cargo_conflict(200_000_000) is None
    seq._safe_zone_phase='forward_d2_line'
    assert seq._near_cargo_conflict(200_000_000)=='near_cargo_blue_danger'


def test_new_inside_danger_still_rejects_latched_safe_entry():
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    assert seq.step(200_000_000,None,cumulative_distance_m=.01,near_observation=near(200)).state is State.STOPPING
    danger=seq.step(210_000_000,None,cumulative_distance_m=.01,near_observation=near(210,(G,B)))
    assert danger.state is State.ABORTED and danger.reason=='near_cargo_blue_danger'
    assert danger.gripper_angles_deg is None and seq.result is None


def test_capture_verification_expires_without_claiming_success():
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    seq.step(200_000_000,None,cumulative_distance_m=.01,near_observation=near(200))
    for ms in range(210,401,10): seq.observe_motion(motion_sample(ms*1_000_000))
    assert seq.step(400_000_000,None,cumulative_distance_m=.01).state is State.CLOSING
    assert seq.step(500_000_000,None,cumulative_distance_m=.01).state is State.VERIFY_CARGO
    exit=seq.step(seq._near_wait_deadline_ns,None,cumulative_distance_m=.01)
    assert exit.state is State.ABORTED and exit.reason=='near_capture_unconfirmed' and seq.result is None


def test_post_close_rear_projection_keeps_instance_count_without_faking_entry():
    seq=sequence(near_camera_control=True)
    plan=selector().select((target(),)).plan
    start(seq,plan)
    seq.step(200_000_000,None,cumulative_distance_m=.01,near_observation=near(200))
    for ms in range(210,401,10): seq.observe_motion(motion_sample(ms*1_000_000))
    seq.step(400_000_000,None,cumulative_distance_m=.01)
    seq.step(500_000_000,None,cumulative_distance_m=.01)
    observation=near(600,enclosed=False)
    observation=replace(observation,targets=(replace(observation.targets[0],quality=('roi_clipped',)),))
    assert not closure_ready(observation,(G,))
    decision=seq.step(600_000_000,None,cumulative_distance_m=.01,near_observation=observation)
    assert decision.state is State.COMPLETE and seq.result.capture_confirmed


def test_pose_and_snapshot_no_longer_expose_main_camera_gripper_roi():
    from rescue_vision.perception.visualization import PerceptionSnapshot
    from rescue_vision.perception.detector import PoseDetectionResult, RealtimeDetectionResult
    from dataclasses import fields
    for cls in (PerceptionSnapshot,PoseDetectionResult,RealtimeDetectionResult):
        assert 'gripper_color' not in {field.name for field in fields(cls)}
    from rescue_vision.config import load_runtime_config
    assert not hasattr(load_runtime_config('configs/runtime.match.yaml').perception,'gripper_color')
