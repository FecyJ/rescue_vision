"""Sum unresolved green/black occupied areas before rounding the remainder."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import half_clamped_adjustment, near_cargo_violation, observe_near_cargo
from test_near_cargo_recovery import SINGLE_SUPPLY_AREA_PX
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import half_observation
from test_near_gripper_control import B, G, K, O, near


def fragmented_supplies(now_ms, *, capture_ms=None, extra_black_area=0.):
    # One green and two black tetrahedra appear as four independent black faces.
    evidence = near(now_ms, (G, K, K, K, K), capture_ms=capture_ms)
    return replace(evidence, targets=(evidence.targets[0],)+tuple(
        replace(t, visible_area_px=(1.80*SINGLE_SUPPLY_AREA_PX[1]+extra_black_area)/4,
                instances_resolved=False, quality=("occluded_or_irregular",) if i%2 else ())
        for i,t in enumerate(evidence.targets[1:])))


def confirmed_supplies(classes=(G, K, K)):
    flow = closed_transport()
    flow._greedy_active = False
    flow._latest_near_observation = near(600, classes, capture_ms=550)
    assert flow._near_cargo_conflict(600_000_000) is None
    assert flow._transport_target_classes == classes
    assert flow._near_field_pickup.result.capture_confirmed
    return flow


@pytest.mark.parametrize("kind", [G, K])
@pytest.mark.parametrize("ratio,count", [(.2, 0), (.6, 0), (.7999, 0), (.8, 1),
    (1.2, 1), (1.7999, 1), (1.8, 2), (2.7999, 2), (2.8, 3), (3.8, 4)])
def test_supply_fragments_sum_before_eighty_percent_remainder_rounding(kind, ratio, count):
    evidence = near(700, (kind,) * 4)
    single = SINGLE_SUPPLY_AREA_PX[0 if kind is G else 1]
    evidence = replace(evidence, targets=tuple(replace(t, visible_area_px=single * ratio / 4,
        instances_resolved=False, quality=("unresolved_contact", "occluded_or_irregular"))
        for t in evidence.targets))
    cargo = observe_near_cargo(evidence)
    assert cargo.classes == (kind,) * count
    assert cargo.count_resolved is bool(count)
    assert len(cargo.targets) == 4
    assert not evidence.targets[0].instances_resolved


def test_legal_three_supplies_split_into_five_components_do_not_release():
    flow = confirmed_supplies()
    evidence = fragmented_supplies(900,capture_ms=650)
    flow._latest_near_observation = evidence
    assert flow._near_cargo_conflict(900_000_000) is None
    assert flow._transport_target_classes == (G,K,K)
    assert flow._latest_near_observation is evidence
    assert len(observe_near_cargo(evidence).targets)==5
    assert observe_near_cargo(evidence).classes==(G,K,K)


def test_area_count_uses_profile_values_and_excludes_outside_objects():
    evidence = near(700,(G,K))
    outside=near(700,(G,K,B),inside=False,enclosed=False)
    evidence=replace(evidence,targets=evidence.targets+outside.targets,
        single_supply_area_px=(SINGLE_SUPPLY_AREA_PX[0]/2,SINGLE_SUPPLY_AREA_PX[1]))
    assert observe_near_cargo(evidence).classes==(G,K)


@pytest.mark.parametrize("classes,extra,reason", [((G,K,K),1.01*SINGLE_SUPPLY_AREA_PX[1],"capacity_exceeded"),
                                                 ((G,O),0.,"injured"),((G,B),0.,"blue_danger")])
def test_area_capacity_and_other_class_rules_remain_active(classes,extra,reason):
    evidence=fragmented_supplies(700,extra_black_area=extra) if extra else near(700,classes)
    assert reason in near_cargo_violation(observe_near_cargo(evidence),first_delivery=False,capacity=3)


def test_match0106_first_green_area_jitter_keeps_first_delivery_legal():
    evidence=near(700,(G,))
    evidence=replace(evidence,targets=(replace(evidence.targets[0],
        visible_area_px=SINGLE_SUPPLY_AREA_PX[0]*1.011552541247965),))
    cargo=observe_near_cargo(evidence)
    assert cargo.classes==(G,)
    assert near_cargo_violation(cargo,first_delivery=True,capacity=3) is None
    assert half_clamped_adjustment(replace(evidence,targets=(replace(evidence.targets[0],
        half_clamped=True,tip_front_fraction=.2,tip_rear_fraction=.8),)),
        first_delivery=True,capacity=3) is None


def test_area_rounding_uses_observation_tolerance_and_keeps_empty_cargo_empty():
    evidence=near(700,(G,))
    evidence=replace(evidence,targets=(replace(evidence.targets[0],
        visible_area_px=SINGLE_SUPPLY_AREA_PX[0]*1.15),),supply_count_round_up_fraction=.80)
    assert observe_near_cargo(evidence).classes==(G,)
    assert observe_near_cargo(replace(evidence,targets=())).classes==()


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5,300,250),(10,600,400)])
def test_delayed_first_green_area_jitter_advances_without_release(poll_ms,delay_ms,period_ms):
    flow=confirmed_supplies((G,))
    flow._transport_count=0
    speed=distance=0.
    latest=flow._latest_near_observation
    moved=False
    for ms in range(700,2800,poll_ms):
        distance+=speed*poll_ms/1000
        if ms%10==0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=10000+round(distance*10000)))
        if ms>=700+delay_ms and (ms-700-delay_ms)%period_ms==0:
            latest=near(ms,(G,),capture_ms=ms-delay_ms)
            latest=replace(latest,targets=(replace(latest.targets[0],
                visible_area_px=SINGLE_SUPPLY_AREA_PX[0]*1.011552541247965),)
                +near(ms,(O,B),inside=False,enclosed=False,capture_ms=ms-delay_ms).targets)
        decision=flow.step(ms*1_000_000,perception=None,near_observation=latest,heading_rad=0.,
            cumulative_distance_m=distance,left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        assert decision.state not in {MatchState.MISGRASP_OPEN,MatchState.MISGRASP_BACKUP}
        assert flow._transport_target_classes==(G,)
        speed=decision.linear_velocity_m_s
        moved|=bool(speed or decision.angular_velocity_rad_s)
    assert moved


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5,300,250),(10,600,400)])
def test_delayed_fragmentation_keeps_closed_transport_moving(poll_ms,delay_ms,period_ms):
    flow=confirmed_supplies()
    speed=distance=0.
    latest=flow._latest_near_observation
    moved=False
    for ms in range(700,2800,poll_ms):
        distance+=speed*poll_ms/1000
        if ms%10==0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=10000+round(distance*10000)))
        if ms>=700+delay_ms and (ms-700-delay_ms)%period_ms==0:
            latest=fragmented_supplies(ms,capture_ms=ms-delay_ms)
            if (ms-delay_ms)//period_ms%2:
                latest=replace(latest,targets=latest.targets+near(ms,(O,B),inside=False,enclosed=False,
                    capture_ms=ms-delay_ms).targets)
        decision=flow.step(ms*1_000_000,perception=None,near_observation=latest,heading_rad=0.,
            cumulative_distance_m=distance,left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        assert decision.state not in {MatchState.MISGRASP_OPEN,MatchState.MISGRASP_BACKUP}
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert flow.carried_target_count==3 and flow._transport_target_classes==(G,K,K)
        assert not flow._can_greedy_pickup()
        speed=decision.linear_velocity_m_s
        if len(latest.targets)>=5:
            moved|=bool(speed or decision.angular_velocity_rad_s)
    assert moved


@pytest.mark.parametrize("phase", ["open","move"])
def test_delayed_irregular_outside_black_does_not_reverse_legal_half_orange(phase):
    flow=closed_transport()
    flow._transport_target_classes=(O,)
    flow.state=MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase=phase
    flow._near_adjust_phase_ns=900_000_000
    flow._near_adjust_observation=half_observation(850,(),O,capture_ms=550)
    flow._near_adjust_distance_m=.03
    flow._near_adjust_move_until_ns=1_200_000_000
    flow._near_adjust_deadline_ns=3_000_000_000
    flow._near_adjust_heading_rad=0.
    for ms in range(800,961,10):
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
    evidence=half_observation(960,(),O,capture_ms=650)
    black=near(960,(K,),inside=False,enclosed=False,capture_ms=650).targets[0]
    evidence=replace(evidence,targets=(replace(evidence.targets[0],half_clamped=True,
        quality=("roi_clipped",),tip_front_fraction=.259,tip_rear_fraction=.739),
        replace(black,quality=("occluded_or_irregular",))))
    assert half_clamped_adjustment(evidence,first_delivery=False,capacity=3)==.03
    decision=flow.step(960_000_000,perception=None,near_observation=evidence,heading_rad=0.,
        cumulative_distance_m=0.,left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.NEAR_CARGO_ADJUST
    assert decision.linear_velocity_m_s==pytest.approx(.1)
    assert flow._near_adjust_distance_m==.03


def test_reclosed_fragmented_supplies_resume_transport_at_deadline():
    flow=confirmed_supplies()
    flow.state=MatchState.NEAR_CARGO_ADJUST
    flow._near_adjust_phase="verify"
    flow._near_adjust_phase_ns=flow._cargo_capture_floor_ns=700_000_000
    flow._near_adjust_deadline_ns=900_000_000
    evidence=fragmented_supplies(900,capture_ms=750)
    decision=flow.step(900_000_000,perception=None,near_observation=evidence,heading_rad=0.,
        cumulative_distance_m=0.,left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert flow._transport_target_classes==(G,K,K)
    assert decision.gripper_posture is GripperPosture.CLOSED


def test_detector_publishes_configured_raw_area_references():
    import cv2
    import numpy as np
    from rescue_vision.camera.frame import CameraFrame
    from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
    from rescue_vision.perception.near_camera import NearCameraDetector

    config=load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    config=replace(config,green_single_area_px=10000.,black_single_area_px=5000.,
        supply_count_round_up_fraction=.8)
    image=np.full((616,820,3),245,np.uint8)
    cv2.rectangle(image,(350,310),(475,435),(0,245,0),-1)
    evidence=NearCameraDetector(config).detect(CameraFrame(1,100,image))
    assert evidence.single_supply_area_px==(10000.,5000.)
    assert evidence.supply_count_round_up_fraction==.8
    cargo=observe_near_cargo(evidence)
    assert cargo.classes==(G,)  # A resolved enclosed instance counts once regardless of area.


@pytest.mark.parametrize("key", ["green_single_area_px","black_single_area_px", "supply_count_round_up_fraction"])
@pytest.mark.parametrize("value", [0.,-1.,float('nan'),True])
def test_area_reference_rejects_invalid_profile_values(tmp_path,key,value):
    from pathlib import Path
    import yaml
    from rescue_vision.config.near_camera_detection import load_near_camera_detector_config

    raw=yaml.safe_load(Path('configs/near_camera.white_board.yaml').read_text())
    raw[key]=value
    profile=tmp_path/'near.yaml'
    profile.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError,match=key):
        load_near_camera_detector_config(profile)



def test_saved_two_green_one_black_exposed_faces_document_area_overestimate():
    # Measured raw areas in the 1738 batch frame 1306: right green, left green, black.
    evidence=near(700,(G,G,K))
    evidence=replace(evidence,targets=tuple(replace(t,visible_area_px=area)
        for t,area in zip(evidence.targets,(192858.,173726.,31030.))))
    cargo=observe_near_cargo(evidence)
    # The measured instances are resolved; their exposed faces do not add objects.
    assert cargo.classes==(G,G,K)
    assert near_cargo_violation(cargo,first_delivery=False,capacity=3) is None
