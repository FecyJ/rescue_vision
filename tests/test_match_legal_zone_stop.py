"""1954: stop a zone search only for known-color, usable localization geometry."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import MatchState
from rescue_vision.geometry.types import FieldPoint, UndistortedPixel
from rescue_vision.localization import FieldPose2D
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import SafeZoneColor, TargetClass, UndistortedBoundingBox
from rescue_vision.perception.field_feature_types import FieldFeatureQuality
from test_gripper_width_sequence import motion_sample
from test_match_missing_zone_search import carrying_sequence, zone_scene


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("invalid", ["unknown", "missing_pair", "bad_geometry"])
def test_invalid_zone_frames_keep_search_rotating_without_stop_cycles(dt, delay, period, invalid):
    seq = carrying_sequence()
    seq._transport_target_classes = (TargetClass.ORANGE_INJURED,)
    seq._begin_safe_zone_acquisition(500_000_000)
    seq._safe_zone_phase = "searching_any_safe_zone"

    def scene(frame, capture, pose):
        snap = zone_scene(frame, capture, pose, SafeZoneColor.RED)
        zone = snap.field_features.safe_zones[0]
        if invalid == "unknown":
            zone = replace(zone, physical_color=SafeZoneColor.UNKNOWN,
                           quality=zone.quality | {FieldFeatureQuality.IDENTITY_UNRESOLVED})
        elif invalid == "missing_pair":
            zone = replace(zone,
                image_left_landmark=replace(zone.image_left_landmark, ground=None),
                image_right_landmark=replace(zone.image_right_landmark, ground=None))
        else:
            zone = replace(zone, ground_anchor=replace(
                zone.ground_anchor, ground=zone.image_left_landmark.ground))
        # An unrelated second box flickers without changing the legal evidence.
        zones = (zone,) if frame % 2 else (zone, replace(zone, confidence=.2))
        return replace(snap, field_features=replace(snap.field_features, safe_zones=zones))

    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    for _ in range(round(2.5 / dt)):
        decision = plant.tick()
        assert decision.angular_velocity_rad_s > 0
        assert decision.linear_velocity_m_s == 0
        assert seq._safe_zone_phase == "searching_any_safe_zone"
        assert not decision.soft_brake
    assert seq.safe_zone_calibration_pose is None
    assert seq._heading_offset_rad == 0


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
def test_search_waits_for_full_box_then_advances_on_stationary_new_frame(dt, delay, period):
    seq = carrying_sequence()
    seq._transport_target_classes = (TargetClass.ORANGE_INJURED,)
    seq._begin_safe_zone_acquisition(500_000_000)
    seq._safe_zone_phase = "searching_any_safe_zone"

    def scene(frame, capture, pose):
        snap = zone_scene(frame, capture, pose, SafeZoneColor.RED)
        box = ((0, 10, 100, 90) if capture < 1_800_000_000 else (10, 10, 70, 90))
        zone = replace(snap.field_features.safe_zones[0], box=UndistortedBoundingBox(*box))
        if frame % 2:
            zone = replace(zone, image_right_landmark=replace(
                zone.image_right_landmark, ground=None, undistorted=None, confidence=0))
        return replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))

    plant = MotionPlant(seq, heading=math.pi / 2, dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    plant.until(lambda d: "safe_zone_search_seen_stop" in d.reason, seconds=3)
    stopped_at = plant.time_ns
    assert stopped_at >= 1_800_000_000 + round(delay * 1e9)
    assert plant.decision.soft_brake
    assert abs(plant.angular) > .06
    assert seq.safe_zone_calibration_pose is None
    assert not seq._safe_zone_key_samples
    first_stop = len(plant.records)
    plant.until(lambda d: seq._safe_zone_phase == "align_d2_line", seconds=4)
    assert seq.safe_zone_calibration_pose is not None
    assert seq._safe_zone_calibration_snapshot.capture_timestamp_ns > stopped_at
    assert seq._safe_zone_calibration_snapshot.capture_timestamp_ns >= seq._safe_zone_stop_since_ns
    assert all(d.angular_velocity_rad_s == 0 for d in plant.records[first_stop:])
    assert sum("safe_zone_search_seen_stop" in d.reason for d in plant.records) == 1
    assert seq.carried_target_classes == (TargetClass.ORANGE_INJURED,)
    plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=4)


def test_repeated_bad_geometry_is_checked_once_per_frame_before_search_brakes(monkeypatch):
    seq = carrying_sequence()
    seq._begin_safe_zone_acquisition(100_000_000)
    seq._safe_zone_phase = "searching_any_safe_zone"
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    snap = zone_scene(1, 400_000_000, FieldPose2D(FieldPoint(0, 700), math.pi / 2), SafeZoneColor.RED)
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone, ground_anchor=replace(zone.ground_anchor, ground=zone.image_left_landmark.ground))
    seq._latest_perception = replace(snap, field_features=replace(snap.field_features, safe_zones=(zone,)))
    calls = []
    original = seq._safe_zone_corner_localizer.localize

    def localize(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(seq._safe_zone_corner_localizer, "localize", localize)
    for ms in range(700, 800, 5):
        decision = seq._step_safe_zone_acquisition(ms * 1_000_000)
        assert decision.angular_velocity_rad_s > 0
    assert len(calls) == 2


def test_full_off_center_box_brakes_even_before_stationary_keypoints_are_available():
    seq = carrying_sequence()
    seq.config = replace(seq.config, safe_zone_bbox_edge_margin_px=12)
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    snap = zone_scene(1, 400_000_000, FieldPose2D(FieldPoint(0, 700), math.pi / 2), SafeZoneColor.RED)
    zone = snap.field_features.safe_zones[0]
    zone = replace(zone, box=UndistortedBoundingBox(1373.4, 102.6, 2295, 277.65),
                   ground_anchor=replace(zone.ground_anchor, undistorted=UndistortedPixel(1813.5, 226.35)),
                   image_left_landmark=replace(zone.image_left_landmark, undistorted=UndistortedPixel(1384.2, 226.35)),
                   image_right_landmark=replace(zone.image_right_landmark, undistorted=UndistortedPixel(2284.2, 226.8)))
    seq._latest_perception = replace(snap, field_features=replace(
        snap.field_features, image_size=(2304, 1296), safe_zones=(zone,)))
    assert not seq._safe_zone_bbox_fully_visible(zone)
    assert seq._safe_zone_pair_points_visible(zone, (0, 1))
    assert seq._stop_safe_zone_view_turn_if_visible(700_000_000) is None

    full = replace(zone, box=UndistortedBoundingBox(1373.4, 102.6, 2292, 277.65),
                   ground_anchor=replace(zone.ground_anchor, ground=None))
    seq._latest_perception = replace(seq._latest_perception, field_features=replace(
        seq._latest_perception.field_features, safe_zones=(full,)))
    decision = seq._stop_safe_zone_view_turn_if_visible(700_000_000)
    assert decision is not None and decision.soft_brake
    assert decision.angular_velocity_rad_s == 0
    assert seq.safe_zone_calibration_pose is None


@pytest.mark.parametrize("invalid", ["old_capture", "motion", "invalid_telemetry"])
def test_moving_precheck_never_commits_pose_from_old_or_invalid_stationary_evidence(invalid):
    seq = carrying_sequence()
    seq._begin_safe_zone_acquisition(100_000_000)
    seq._safe_zone_phase = "searching_any_safe_zone"
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    snap = zone_scene(1, 400_000_000, FieldPose2D(FieldPoint(0, 700), math.pi / 2), SafeZoneColor.RED)
    seq._latest_perception = snap
    seq.observe_grasp_motion(motion_sample(700_000_000, gyro=1_000_000))
    decision = seq._step_safe_zone_acquisition(700_000_000)
    assert "safe_zone_search_seen_stop" in decision.reason
    assert seq.safe_zone_calibration_pose is None
    assert seq._heading_offset_rad == 0
    if invalid == "invalid_telemetry":
        seq.observe_grasp_motion(motion_sample(710_000_000, flags=SensorFlags(0)))
        seq.observe_grasp_motion(motion_sample(720_000_000, flags=SensorFlags(0)))
    elif invalid == "motion":
        seq.observe_grasp_motion(motion_sample(720_000_000, gyro=1_000_000))
    else:
        for ms in range(710, 721, 5):
            seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    seq._step_safe_zone_acquisition(720_000_000)
    assert seq.safe_zone_calibration_pose is None
    assert seq._safe_zone_phase != "align_d2_line"
