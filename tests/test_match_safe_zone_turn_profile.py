"""2246 regression: D1 view changes finish on IMU progress, not delayed frames."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.geometry.types import UndistortedPixel
from rescue_vision.app.match import GripperPosture
from rescue_vision.localization import normalize_angle
from rescue_vision.perception import TargetClass, UndistortedBoundingBox
from test_match_safe_zone_latency import delayed_pair, setup_sequence


def carrying_sequence():
    seq = setup_sequence()
    seq._transport_count = 1
    seq._transport_target_classes = (TargetClass.ORANGE_INJURED,)
    seq._cargo_capture_floor_ns = 0
    seq.config = replace(seq.config,
        safe_zone_fallback_max_angular_velocity_rad_s=3,
        safe_zone_bbox_turn_max_angular_velocity_rad_s=.25)
    seq._motion_profile = replace(seq._motion_profile,
        angular_deceleration_rad_s2=1.5, fine_angular_velocity_rad_s=.08)
    return seq


@pytest.mark.parametrize('dt,delay,period', [(.005,.3,.25),(.01,.6,.4)])
@pytest.mark.parametrize('entry,heading_deg', [('recovery',-50),('no_bbox',-50),('clipped',-16.7)])
def test_large_d1_turn_brakes_and_finishes_without_another_frame(dt,delay,period,entry,heading_deg):
    seq = carrying_sequence()
    seq._safe_zone_phase = ('turning_for_safe_zone_calibration' if entry == 'recovery'
                            else 'searching_safe_zone_keypoints')
    plant = MotionPlant(seq,heading=math.radians(heading_deg),dt=dt,
                        latency_s=delay,frame_interval_s=period)
    if entry == 'clipped':
        snap = delayed_pair(1,plant.time_ns-round(delay*1e9),round(delay*1000))
        zone = snap.field_features.safe_zones[0]
        zone = replace(zone,box=UndistortedBoundingBox(0,10,70,90),
                       ground_anchor=replace(zone.ground_anchor,undistorted=UndistortedPixel(0,50)))
        plant.latest = replace(snap,field_features=replace(snap.field_features,safe_zones=(zone,)))
    start_ns = plant.time_ns
    plant.until(lambda d: d.reason == 'safe_zone_viewpoint_changed_stop_before_calibration',seconds=4)
    elapsed_s = (plant.time_ns-start_ns)/1e9
    assert elapsed_s < 3.5
    assert max(abs(d.angular_velocity_rad_s) for d in plant.records) > .8
    assert any('phase=fine' in d.reason for d in plant.records)
    assert any('phase=settle' in d.reason for d in plant.records)
    assert abs(normalize_angle(plant.heading-math.pi/2)) < .08
    assert abs(plant.angular) < .06
    assert all(d.linear_velocity_m_s == 0 for d in plant.records)
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    assert seq.safe_zone_calibration_pose is None
    assert seq.carried_target_count == 1
    assert seq._safe_zone_phase == 'stopping_after_bbox_keypoints'


@pytest.mark.parametrize('dt,delay,period', [(.005,.3,.25),(.01,.6,.4)])
def test_late_complete_bbox_brakes_large_turn_without_faking_stationarity(dt,delay,period):
    seq = carrying_sequence()
    seq._safe_zone_phase = 'searching_safe_zone_keypoints'
    plant = MotionPlant(seq,heading=math.radians(-50),dt=dt,
                        latency_s=delay,frame_interval_s=period)
    plant.tick()
    plant.perception = lambda frame,capture,pose: delayed_pair(frame,capture,0)
    plant.until(lambda d: plant.latest is not None,seconds=1)
    assert seq._safe_zone_phase == 'stopping_after_bbox_keypoints'
    assert plant.decision.soft_brake
    assert plant.decision.angular_velocity_rad_s == 0
    assert abs(plant.angular) > .06
    assert seq.safe_zone_calibration_pose is None
    plant.perception = None
    plant.pending.clear()
    plant.until(lambda d: d.reason == 'safe_zone_keypoints_stopped_start_calibration',seconds=4)
    assert abs(plant.angular) < .06
    assert seq.safe_zone_calibration_pose is None
    assert not seq._safe_zone_key_samples


def test_clipped_bbox_near_destination_keeps_precision_scan():
    seq = carrying_sequence()
    seq._safe_zone_phase = 'searching_safe_zone_keypoints'
    plant = MotionPlant(seq,heading=math.pi/2)
    snap = delayed_pair(1,600_000_000,400)
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone,box=UndistortedBoundingBox(0,10,70,90),
                   ground_anchor=replace(zone.ground_anchor,undistorted=UndistortedPixel(0,50)))
    plant.latest = replace(snap,field_features=replace(snap.field_features,safe_zones=(zone,)))
    decision = plant.tick()
    assert decision.angular_velocity_rad_s == pytest.approx(.25)
    assert seq._safe_zone_phase == 'scanning_safe_zone_keypoints'


def test_strategy_preserves_configured_turn_speed_with_feedback_profile():
    from test_match_strategy import strategy_sequence
    seq = strategy_sequence()
    assert seq._safe_zone_calibration_turn_speed() == seq.config.safe_zone_key_search_angular_velocity_rad_s
