"""03:15: complete off-center boxes stop view turns and never demand recentering."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint, UndistortedPixel
from rescue_vision.localization import FieldPose2D, SafeZoneCornerLocalizer, normalize_angle
from rescue_vision.perception import SafeZoneColor, TargetClass, UndistortedBoundingBox
from rescue_vision.world.static_map import TeamColor
from test_match import field_to_ground, make_sequence, make_static_map, safe_zone_snapshot, start_sequence
from test_match_safe_zone_latency import delayed_pair, feed_stationary, setup_sequence


def off_center_snapshot(frame, capture, pose, sign):
    snap = safe_zone_snapshot(frame, capture,
        *(field_to_ground(pose, FieldPoint(x, sign * 1137)) for x in (0, -330, 330)),
        box=UndistortedBoundingBox(35, 10, 95, 90))
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone, physical_color=SafeZoneColor.RED if sign == 1 else SafeZoneColor.BLUE)
    # Only the unused corner flickers. Two real ground points remain available.
    if frame % 2:
        zone = replace(zone, image_right_landmark=replace(zone.image_right_landmark,
            ground=None, undistorted=None, confidence=0))
    return replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))


@pytest.mark.parametrize('dt,delay,period', [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize('entry', ['large', 'local'])
@pytest.mark.parametrize('sign', [1, -1])
def test_full_off_center_box_brakes_then_new_stationary_frame_advances_delivery(dt, delay, period, entry, sign):
    seq = make_sequence(initial_field_position=FieldPoint(0, sign * 700),
                        team_color=TeamColor.RED if sign == 1 else TeamColor.BLUE)
    start_sequence(seq)
    seq.config = replace(seq.config, safe_zone_bbox_edge_margin_px=5,
        safe_zone_calibration_confirmation_frames=1, safe_zone_fallback_max_angular_velocity_rad_s=3,
        safe_zone_bbox_turn_max_angular_velocity_rad_s=.25)
    seq._safe_zone_corner_localizer = SafeZoneCornerLocalizer(make_static_map(), replace(
        seq._safe_zone_corner_localizer.config, max_observation_age_ms=800))
    seq.state = MatchState.TRANSPORT_RELEASE
    seq._safe_zone_phase = 'searching_safe_zone_keypoints'
    seq._safe_zone_forward_y_sign = sign
    seq._transport_count = 1
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)
    nominal = sign * math.pi / 2
    heading = nominal - sign * .8 if entry == 'large' else nominal
    plant = MotionPlant(seq, heading=heading, dt=dt, latency_s=delay, frame_interval_s=period,
        perception=lambda frame, capture, pose: off_center_snapshot(frame, capture, pose, sign))
    if entry == 'local':
        snap = off_center_snapshot(0, plant.time_ns - round(delay * 1e9),
                                  FieldPose2D(seq.estimated_field_position, heading), sign)
        zone = snap.field_features.safe_zones[0]
        clipped = UndistortedBoundingBox(0, 10, 70, 90) if sign == 1 else UndistortedBoundingBox(30, 10, 100, 90)
        plant.latest = replace(snap, field_features=replace(snap.field_features,
            safe_zones=(replace(zone, box=clipped, ground_anchor=replace(
                zone.ground_anchor, undistorted=UndistortedPixel(0, 50))),)))
    plant.until(lambda d: 'valid_zone_brake_before_calibration' in d.reason, seconds=2)
    deadline = seq._safe_zone_calibration_deadline_ns
    brake_ns = plant.time_ns
    brake_heading = plant.heading
    assert abs(plant.angular) > .06
    assert plant.decision.soft_brake
    assert seq.safe_zone_calibration_pose is None
    assert not seq._safe_zone_key_samples
    assert seq._noncontact_key is None
    brake_index = len(plant.records)
    plant.until(lambda d: seq.safe_zone_calibration_pose is not None, seconds=3)
    assert seq._safe_zone_calibration_snapshot.capture_timestamp_ns >= seq._safe_zone_stop_since_ns
    assert seq._safe_zone_calibration_snapshot.capture_timestamp_ns > brake_ns
    assert seq._safe_zone_calibration_deadline_ns == deadline
    assert all(d.angular_velocity_rad_s == 0 for d in plant.records[brake_index:])
    assert abs(normalize_angle(brake_heading - nominal)) > .03
    assert seq.carried_target_count == 2
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    assert seq._safe_zone_phase == 'align_d2_line'
    plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=5)
    assert plant.time_ns < brake_ns + 8_000_000_000


@pytest.mark.parametrize('invalid', ['stale', 'before_turn', 'clipped', 'wrong_zone'])
@pytest.mark.parametrize('entry', ['turning_for_safe_zone_calibration', 'scanning_safe_zone_keypoints'])
def test_old_or_incomplete_box_cannot_end_view_turn(invalid, entry):
    seq = setup_sequence()
    seq._safe_zone_phase = entry
    seq._safe_zone_bbox_turn_direction = 1
    seq._latest_heading_rad = math.pi / 2
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0, 0)
    feed_stationary(seq, 0, 1000)
    seq._noncontact_started_ns = 800_000_000
    snap = delayed_pair(1, 900_000_000, 100)
    if invalid == 'stale':
        snap = replace(snap, capture_timestamp_ns=100_000_000)
    elif invalid == 'before_turn':
        snap = replace(snap, capture_timestamp_ns=700_000_000)
    else:
        zone = snap.field_features.safe_zones[0]
        zone = replace(zone, box=UndistortedBoundingBox(0, 10, 70, 90), ground_anchor=replace(
            zone.ground_anchor, undistorted=UndistortedPixel(0, 50))) if invalid == 'clipped' else replace(
            zone, physical_color=SafeZoneColor.BLUE)
        snap = replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))
    seq._latest_perception = snap
    decision = (seq._step_safe_zone_calibration_recovery(1_000_000_000)
                if entry == 'turning_for_safe_zone_calibration' else
                seq._step_safe_zone_keypoint_scan(1_000_000_000))
    assert 'valid_zone_brake' not in decision.reason
    assert decision.angular_velocity_rad_s > 0
    assert seq.safe_zone_calibration_pose is None


def test_single_side_clip_follows_exposed_side_even_against_nominal_heading():
    seq = setup_sequence()
    seq._latest_heading_rad = math.pi / 2 - .4
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0, 0)
    feed_stationary(seq, 0, 1000)
    snap = delayed_pair(1, 800_000_000, 200)
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone, box=UndistortedBoundingBox(30, 10, 100, 90),
                   ground_anchor=replace(zone.ground_anchor, undistorted=UndistortedPixel(100, 50)))
    seq._latest_perception = replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))
    decision = seq._step_safe_zone_bbox_key_search(1_000_000_000)
    assert seq._safe_zone_phase == 'scanning_safe_zone_keypoints'
    assert decision.angular_velocity_rad_s < 0


def test_complete_box_with_bad_geometry_changes_position_without_heading_chase():
    seq = setup_sequence()
    seq.config = replace(seq.config, safe_zone_calibration_confirmation_frames=1)
    seq._safe_zone_phase = 'collecting_safe_zone_keys_closed'
    seq._safe_zone_observation_deadline_ns = 900_000_000
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2 + .4
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0, 0)
    snap = delayed_pair(1, 400_000_000, 300)
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone, image_right_landmark=replace(zone.image_right_landmark,
        ground=GroundPoint(437, -900)))
    seq._latest_perception = replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))
    feed_stationary(seq, 0, 700)
    decision = seq._step_transport_release(700_000_000)
    assert seq._safe_zone_phase == 'reobserving_safe_zone_keypoints'
    assert decision.angular_velocity_rad_s == 0
    assert seq._noncontact_key is None


@pytest.mark.parametrize('dt,delay,period', [(.005, .3, .25), (.01, .6, .4)])
def test_bad_geometry_reappearing_after_reposition_keeps_search_moving(dt, delay, period):
    seq = setup_sequence()
    seq._safe_zone_search_enabled = True
    seq.config = replace(seq.config, safe_zone_calibration_confirmation_frames=1)
    seq._safe_zone_phase = 'calibration_unavailable'
    seq._safe_zone_keypoint_reverse_attempted = True
    seq._transport_count = 1
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)

    def invalid_geometry(frame, capture, pose):
        snap = off_center_snapshot(frame, capture, pose, 1)
        zone = snap.field_features.safe_zones[0]
        zone = replace(zone, image_left_landmark=replace(zone.image_left_landmark,
            ground=GroundPoint(437, 900)), image_right_landmark=replace(zone.image_right_landmark,
            ground=None if zone.image_right_landmark.ground is None else GroundPoint(437, -900)))
        return replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))

    plant = MotionPlant(seq, heading=math.pi / 2 + .4, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=invalid_geometry)
    plant.until(lambda d: seq._safe_zone_phase == 'repositioning_for_calibration', seconds=3)
    assert seq.safe_zone_calibration_pose is None
    assert all('safe_zone_calibration_viewpoint' not in d.reason for d in plant.records)
    plant.until(lambda d: d.reason == 'safe_zone_reposition_complete_start_new_calibration', seconds=10)
    assert seq._safe_zone_calibration_relocated
    assert abs(plant.distance) > .1
    plant.until(lambda d: seq._safe_zone_phase == 'searching_any_safe_zone', seconds=15)
    for _ in range(round(2 / dt)):
        decision = plant.tick()
        assert seq._safe_zone_phase == 'searching_any_safe_zone'
        assert decision.linear_velocity_m_s == 0
        assert decision.angular_velocity_rad_s > 0
        assert not decision.soft_brake
    assert seq.safe_zone_calibration_pose is None
