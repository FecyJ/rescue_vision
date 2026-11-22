"""Visible legal keypoints allow localization despite a clipped box edge."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint, UndistortedPixel
from rescue_vision.localization import FieldPose2D, normalize_angle
from rescue_vision.perception import SafeZoneColor, TargetClass, UndistortedBoundingBox
from rescue_vision.world import TeamColor
from test_gripper_width_sequence import motion_sample
from test_match import field_to_ground, observation, safe_zone_snapshot
from test_match_safe_zone_latency import delayed_pair, feed_stationary, setup_sequence


def search_sequence(team=TeamColor.RED):
    seq = setup_sequence()
    seq._team_color = team
    seq._safe_zone_forward_y_sign = 1.0 if team is TeamColor.RED else -1.0
    seq._fallback_field_position = FieldPoint(0, seq._safe_zone_forward_y_sign * 700)
    seq._safe_zone_phase = "searching_safe_zone_keypoints"
    seq._transport_count = 1
    seq._transport_target_classes = (TargetClass.BLACK_CORE,)
    seq._cargo_capture_floor_ns = 0
    seq.config = replace(seq.config, safe_zone_calibration_confirmation_frames=1,
                         safe_zone_calibration_stop_confirm_time_s=.03,
                         safe_zone_fallback_max_angular_velocity_rad_s=3)
    return seq


def cropped_pair(frame, capture_ns, delay_ms, box=(0, 10, 70, 90)):
    snap = delayed_pair(frame, capture_ns, delay_ms)
    zone = replace(snap.field_features.safe_zones[0], box=UndistortedBoundingBox(*box))
    # Both selected keypoints remain clear of every edge and geometry is valid.
    return replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))


@pytest.mark.parametrize("box", [(0,10,70,90), (30,10,100,90), (10,0,70,90), (0,0,100,100)])
def test_cropped_bbox_keeps_cached_pair_when_keypoints_are_valid(box):
    seq = search_sequence()
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    feed_stationary(seq, 0, 700)
    seq._latest_perception = delayed_pair(1, 400_000_000, 300)
    assert seq._collect_safe_zone_key_sample(700_000_000)
    seq._latest_perception = cropped_pair(2, 410_000_000, 290, box)
    assert seq._collect_safe_zone_key_sample(700_000_000)
    assert seq._safe_zone_calibration_last_failure is None
    assert len(seq._safe_zone_key_samples) == 2
    assert seq._lock_safe_zone_calibration_plan(700_000_000)


@pytest.mark.parametrize("team,heading_deg,box", [
    (TeamColor.RED, 36.5, (0,10,70,90)),
    (TeamColor.BLUE, -36.5, (30,10,100,90)),
    (TeamColor.RED, 36.5, (0,0,100,100)),
])
def test_legal_cropped_box_brakes_without_chasing_nominal_heading(team, heading_deg, box):
    seq = search_sequence(team)
    plant = MotionPlant(seq, heading=math.radians(heading_deg))
    snap = cropped_pair(2, 600_000_000, 400, box)
    if team is TeamColor.BLUE:
        z = replace(snap.field_features.safe_zones[0], physical_color=SafeZoneColor.BLUE)
        snap = replace(snap, field_features=replace(snap.field_features, safe_zones=(z,)))
    plant.latest = snap
    decision = plant.tick()
    assert decision.linear_velocity_m_s == 0
    assert decision.angular_velocity_rad_s == 0
    assert decision.soft_brake
    assert seq._safe_zone_phase == "stopping_after_bbox_keypoints"
    assert seq._noncontact_controller is None
    assert not seq._safe_zone_keypoint_reverse_attempted
    assert not seq._safe_zone_key_samples


def test_geometry_failure_with_full_bbox_reobserves_without_heading_chase():
    seq = search_sequence()
    seq._safe_zone_phase = "collecting_safe_zone_keys_closed"
    seq._latest_heading_rad = seq._raw_heading_rad = math.radians(36.5)
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0, 0)
    feed_stationary(seq, 0, 700)
    snap = delayed_pair(1, 400_000_000, 300)
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone, image_right_landmark=replace(zone.image_right_landmark, ground=GroundPoint(437,-900)))
    seq._latest_perception = replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))
    decision = seq._step_transport_release(700_000_000)
    assert seq._noncontact_controller is None
    assert seq._safe_zone_phase == 'reobserving_safe_zone_keypoints'
    assert decision.angular_velocity_rad_s == 0
    assert decision.linear_velocity_m_s == 0
    assert not seq._safe_zone_keypoint_reverse_attempted


@pytest.mark.parametrize("dt,delay,period", [(.005,.3,.25), (.01,.6,.4)])
@pytest.mark.parametrize("team", [TeamColor.RED, TeamColor.BLUE])
def test_delayed_bbox_search_turns_then_calibrates_from_stationary_frame(dt, delay, period, team):
    seq = search_sequence(team)
    direction = seq._safe_zone_forward_y_sign
    initial = direction * math.radians(36.5)
    def perception(frame, capture_ns, pose):
        snap = safe_zone_snapshot(frame, capture_ns,
            field_to_ground(pose, FieldPoint(0, direction * 1137)),
            field_to_ground(pose, FieldPoint(-direction * 330, direction * 1137)),
            field_to_ground(pose, FieldPoint(direction * 330, direction * 1137)))
        zone = replace(snap.field_features.safe_zones[0], physical_color=SafeZoneColor(team.value))
        # Early frames really lack a visible K0. A later valid pair can brake
        # the turn without requiring another correction to the nominal heading.
        if abs(normalize_angle(pose.heading_rad - initial)) < .15:
            zone = replace(zone, box=UndistortedBoundingBox(0,10,70,90) if direction > 0
                           else UndistortedBoundingBox(30,10,100,90), ground_anchor=replace(
                               zone.ground_anchor, undistorted=UndistortedPixel(0, 50)))
        else:
            zone = replace(zone, box=UndistortedBoundingBox(10,10,70,90))
        # Nonessential point and unrelated target flicker independently.
        if frame % 2:
            zone = replace(zone, image_left_landmark=replace(zone.image_left_landmark,
                           ground=None, undistorted=None, confidence=0))
        members = (observation(frame, capture_ns, GroundPoint(1000, 300)),) if frame % 2 else ()
        return replace(snap, observations=members,
                       field_features=replace(snap.field_features, safe_zones=(zone,)))

    plant = MotionPlant(seq, heading=initial, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=perception)
    # Prime the current side view with its genuinely clipped K0.
    plant.latest = perception(2, plant.time_ns - round(delay * 1e9),
                              FieldPose2D(seq.estimated_field_position, initial))
    plant.tick()
    deadline = seq._safe_zone_calibration_deadline_ns
    plant.until(lambda d: "valid_zone_brake_before_calibration" in d.reason, seconds=4)
    turn_finished = plant.time_ns
    assert seq._safe_zone_calibration_deadline_ns == deadline
    assert abs(normalize_angle(plant.heading - initial)) > .03
    assert seq.safe_zone_calibration_pose is None
    assert all(d.linear_velocity_m_s == 0 for d in plant.records)
    assert not seq._safe_zone_keypoint_reverse_attempted
    plant.until(lambda d: seq.safe_zone_calibration_pose is not None, seconds=3)
    assert seq._safe_zone_calibration_snapshot.capture_timestamp_ns >= turn_finished
    assert (plant.time_ns - 1_000_000_000) / 1e9 < 5
    assert seq._safe_zone_phase == "align_d2_line"
    assert seq.carried_target_count == 1
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    # Prepared motion progresses on the next control poll without a new image.
    frame = plant.latest.frame_sequence
    decision = plant.tick()
    assert plant.latest.frame_sequence == frame
    assert decision.linear_velocity_m_s or decision.angular_velocity_rad_s


def test_single_side_scan_does_not_stop_for_clipped_interior_points():
    seq = search_sequence()
    feed_stationary(seq, 0, 1000)
    seq._latest_cumulative_distance_m = 0.
    seq._latest_speed_feedback = (0., 0.)
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    seq._latest_perception = cropped_pair(2, 600_000_000, 400)
    zone = seq._latest_perception.field_features.safe_zones[0]
    zone = replace(zone, ground_anchor=replace(zone.ground_anchor, undistorted=UndistortedPixel(0, 50)))
    seq._latest_perception = replace(seq._latest_perception, field_features=replace(
        seq._latest_perception.field_features, safe_zones=(zone,)))
    seq._safe_zone_phase = "scanning_safe_zone_keypoints"
    seq._safe_zone_bbox_turn_direction = 1
    decision = seq._step_safe_zone_keypoint_scan(1_000_000_000)
    assert decision.angular_velocity_rad_s > 0
    assert seq._safe_zone_phase == "scanning_safe_zone_keypoints"
    assert not seq._safe_zone_key_samples


@pytest.mark.parametrize("dt,delay,period", [(.005,.3,.25), (.01,.6,.4)])
def test_frozen_heading_search_finishes_without_any_new_image(dt, delay, period):
    seq = search_sequence()
    plant = MotionPlant(seq, heading=math.radians(36.5), dt=dt,
                        latency_s=delay, frame_interval_s=period)
    plant.latest = cropped_pair(2, plant.time_ns - round(delay * 1e9), round(delay * 1000))
    plant.tick()
    deadline = seq._safe_zone_calibration_deadline_ns
    plant.until(lambda d: d.reason == "safe_zone_viewpoint_changed_stop_before_calibration", seconds=4)
    assert abs(normalize_angle(plant.heading - math.pi / 2)) < .08
    assert seq._safe_zone_calibration_deadline_ns == deadline
    assert seq.safe_zone_calibration_pose is None
    assert not seq._safe_zone_keypoint_reverse_attempted
    assert all(d.linear_velocity_m_s == 0 for d in plant.records)
