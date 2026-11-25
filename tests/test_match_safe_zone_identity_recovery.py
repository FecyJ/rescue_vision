"""Regression for the 20261001 2203 transport calibration stalls."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import GroundPoint, UndistortedPixel
from rescue_vision.perception import SafeZoneColor, TargetClass, UndistortedBoundingBox
from rescue_vision.perception.field_feature_types import FieldFeatureQuality
from noncontact_support import MotionPlant
from test_match_safe_zone_latency import (
    calibration_poll, delayed_pair, feed_stationary, setup_sequence,
)


def unknown_zone(snapshot):
    original = snapshot.field_features.safe_zones[0]
    zone = replace(original, physical_color=SafeZoneColor.UNKNOWN,
                   quality=original.quality | {FieldFeatureQuality.IDENTITY_UNRESOLVED})
    return replace(snapshot, field_features=replace(snapshot.field_features, safe_zones=(zone,)))


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250), (10,600,400)])
def test_unknown_color_and_unused_corner_flicker_still_calibrate(poll_ms, delay_ms, period_ms):
    seq = setup_sequence()
    latest = None
    for ms in range(0, 2501, poll_ms):
        feed_stationary(seq, ms, ms)
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            frame = (ms-delay_ms)//period_ms + 1
            latest = unknown_zone(delayed_pair(frame, (ms-delay_ms)*1_000_000, delay_ms))
        if latest is None:
            continue
        decision = seq.step(ms*1_000_000, perception=latest, heading_rad=math.pi/2,
                            cumulative_distance_m=0, left_speed_feedback_m_s=0,
                            right_speed_feedback_m_s=0)
        assert decision.angular_velocity_rad_s == 0
        if seq.safe_zone_calibration_pose is not None:
            break
    assert ms <= delay_ms + 2*period_ms + 350
    assert seq._safe_zone_calibration_pose.physical_color is SafeZoneColor.RED
    assert latest.field_features.safe_zones[0].physical_color is SafeZoneColor.UNKNOWN
    assert len(seq._safe_zone_key_samples) == 2
    assert seq._safe_zone_phase == 'align_d2_line'


def test_explicit_opponent_is_excluded_and_known_destination_precedes_unknown():
    seq = setup_sequence()
    snap = delayed_pair(1,100,0)
    red = snap.field_features.safe_zones[0]
    blue = replace(red, physical_color=SafeZoneColor.BLUE, confidence=1)
    unknown = replace(unknown_zone(snap).field_features.safe_zones[0],confidence=1)
    seq._latest_perception = replace(snap, field_features=replace(
        snap.field_features, safe_zones=(unknown, blue, red)))
    assert seq._own_safe_zone_observation() is red
    seq._latest_perception = replace(snap, field_features=replace(
        snap.field_features, safe_zones=(blue,)))
    assert seq._own_safe_zone_observation() is None


def test_unknown_geometrically_resolved_to_opponent_cannot_commit():
    seq = setup_sequence()
    seq._safe_zone_stop_since_ns = 1
    # Red robot facing south near the blue landmarks. Identity must be inferred
    # from the actual geometry, not stamped red from the delivery intention.
    seq._fallback_field_position = replace(seq.estimated_field_position, y=-700)
    seq._latest_heading_rad = seq._raw_heading_rad = -math.pi/2
    for frame in (1,2):
        snap = unknown_zone(delayed_pair(frame,frame*100,0))
        seq._latest_perception = snap
        assert seq._collect_safe_zone_key_sample(frame*100)
    assert not seq._lock_safe_zone_calibration_plan(200)
    assert seq._safe_zone_calibration_last_failure == 'destination_identity_mismatch:blue'
    assert seq.safe_zone_calibration_pose is None


@pytest.mark.parametrize('invalid', ['stale', 'bad_geometry'])
def test_unknown_identity_does_not_bypass_age_or_geometry(invalid):
    seq = setup_sequence()
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi/2
    seq._latest_perception = unknown_zone(delayed_pair(1,100_000_000,300))
    if invalid == 'stale':
        feed_stationary(seq,0,1100)
        assert not seq._collect_safe_zone_key_sample(1_100_000_000)
    else:
        for frame,ms in ((1,700),(2,1100)):
            feed_stationary(seq,0 if frame == 1 else 705,ms)
            snap = unknown_zone(delayed_pair(frame,(ms-300)*1_000_000,300))
            zone = snap.field_features.safe_zones[0]
            zone = replace(zone,image_right_landmark=replace(
                zone.image_right_landmark, ground=GroundPoint(437,-900)))
            seq._latest_perception = replace(snap,field_features=replace(
                snap.field_features,safe_zones=(zone,)))
            assert seq._collect_safe_zone_key_sample(ms*1_000_000)
        assert not seq._lock_safe_zone_calibration_plan(1_100_000_000)
        assert seq._safe_zone_calibration_last_failure == 'k0_corner_distance_mismatch'
    assert seq.safe_zone_calibration_pose is None


@pytest.mark.parametrize('phase', ['reobserving_safe_zone_keypoints', 'calibration_unavailable'])
def test_unknown_clipped_bbox_at_observation_deadline_turns_in_place(phase):
    seq = setup_sequence()
    seq._safe_zone_phase = phase
    seq._safe_zone_key_reobserve_until_ns = 700_000_000
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._safe_zone_observation_deadline_ns = 700_000_000
    feed_stationary(seq,0,700)
    snap = unknown_zone(delayed_pair(1,400_000_000,300))
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone,box=UndistortedBoundingBox(0,10,70,90),
                   ground_anchor=replace(zone.ground_anchor,undistorted=UndistortedPixel(0,50)))
    snap = replace(snap,field_features=replace(snap.field_features,safe_zones=(zone,)))
    decision = calibration_poll(seq,700_000_000,snap)
    assert seq._safe_zone_phase == 'turning_for_safe_zone_calibration'
    assert "safe_zone_calibration_viewpoint" in decision.reason
    assert decision.angular_velocity_rad_s != 0
    assert decision.linear_velocity_m_s == 0
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert seq.safe_zone_calibration_pose is None


@pytest.mark.parametrize('dt,delay,period', [(0.005,0.3,0.25),(0.01,0.6,0.4)])
def test_no_new_evidence_exits_wait_and_real_viewpoint_change_allows_recovery(dt,delay,period):
    seq = setup_sequence()
    seq._safe_zone_phase = 'calibration_unavailable'
    seq._safe_zone_keypoint_reverse_attempted = True
    seq._transport_count = 1
    seq._transport_target_classes = (TargetClass.ORANGE_INJURED,)
    seq._cargo_capture_floor_ns = 0
    plant = MotionPlant(seq,heading=math.pi/2,dt=dt,latency_s=delay,frame_interval_s=period)
    turning = plant.until(lambda d: d.angular_velocity_rad_s != 0, seconds=2)
    assert turning.gripper_posture is GripperPosture.CLOSED
    deadline = seq._safe_zone_observation_deadline_ns
    plant.until(lambda d: d.reason == 'safe_zone_viewpoint_changed_stop_before_calibration',seconds=4)
    assert abs(plant.heading-math.pi/2) > 0.2
    assert seq._safe_zone_observation_deadline_ns is None
    assert seq.carried_target_count == 1
    assert seq.safe_zone_calibration_pose is None

    # The same region reappears after a measured turn, with unknown HSV identity.
    from test_match import safe_zone_snapshot_for_pose
    def frame(frame,now,pose):
        snap = unknown_zone(safe_zone_snapshot_for_pose(frame,now,pose))
        zone = replace(snap.field_features.safe_zones[0],box=UndistortedBoundingBox(10,10,70,90))
        return replace(snap,field_features=replace(snap.field_features,safe_zones=(zone,)))
    plant.perception = frame
    calibrated = plant.until(lambda d: seq.safe_zone_calibration_pose is not None,seconds=3)
    assert calibrated.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
    assert calibrated.gripper_posture is GripperPosture.CLOSED
    assert seq.carried_target_count == 1
    assert plant.time_ns > deadline


def test_invalid_telemetry_cannot_start_viewpoint_change():
    seq = setup_sequence()
    seq._safe_zone_phase = 'calibration_unavailable'
    seq._safe_zone_observation_deadline_ns = 1
    feed_stationary(seq,0,700)
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi/2
    decision = seq._step_transport_release(2_000_000_000)
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert seq._safe_zone_phase == 'calibration_unavailable'
    assert 'telemetry_age_invalid' in decision.reason
    assert seq._safe_zone_observation_deadline_ns == 1


def test_strategy_destination_color_uses_shared_unknown_selection():
    from test_match_strategy import strategy_sequence
    seq = strategy_sequence()
    seq._latest_perception = unknown_zone(delayed_pair(1,100,0))
    assert seq._transport_safe_zone_color() is SafeZoneColor.BLUE
    assert seq._own_safe_zone_observation().physical_color is SafeZoneColor.UNKNOWN
    seq._strategy_formal_phase = True
    assert seq._transport_safe_zone_color() is SafeZoneColor.RED
