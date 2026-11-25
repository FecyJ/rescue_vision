"""A launch heading anchor supersedes preparation gaps, not later gaps."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchPreflight, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D, normalize_angle
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import SafeZoneColor, TargetClass, UndistortedBoundingBox
from test_gripper_width_sequence import motion_sample
from test_match import make_sequence, observation, snapshot
from test_match_missing_zone_search import zone_scene
from test_match_safe_zone_identity_recovery import unknown_zone
from test_match_safe_zone_latency import feed_stationary, setup_sequence


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_launch_discards_preparation_gap_but_new_transport_gap_still_recovers(
    poll_ms, delay_ms, period_ms,
):
    seq = make_sequence(initial_field_position=FieldPoint(-500, -300))
    seq.preflight(0, MatchPreflight(True, True, True, True, True, True))
    seq.observe_heading_gap(100_000_000)
    seq.start(1_000_000_000)

    def flickering(frame, capture_ns, pose):
        del pose
        targets = (observation(frame, capture_ns, GroundPoint(1500, 700)),) if frame % 2 else ()
        return snapshot(frame, capture_ns, *targets)

    position, target = seq.estimated_field_position, seq._safe_zone_d1_target()
    heading = math.atan2(target.y - position.y, target.x - position.x)
    plant = MotionPlant(seq, heading=heading, dt=poll_ms / 1000,
        latency_s=delay_ms / 1000, frame_interval_s=period_ms / 1000, perception=flickering)
    # Handoff through the production close-complete path with one supply.
    seq.state = MatchState.TRANSPORT_CLOSE_GRIPPER
    seq._gripper_phase_started_ns = 0
    plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=2)
    assert seq.carried_target_count == 1
    assert seq._safe_zone_phase == "forward_d1_line"
    assert not seq._heading_requires_visual_correction
    assert seq._heading_gap_timestamp_ns is None
    assert not any("safe_zone_nominal_heading" in d.reason for d in plant.records)
    plant.until(lambda d: plant.frame >= 4 and plant.latest is not None, seconds=2)
    assert plant.distance > 0

    # A gap during delivery must still cancel the absolute route, even with
    # no new image. Carrying cargo and the gap's actual time are retained.
    plant.perception = None
    plant.pending.clear()
    previous_frame = plant.latest
    gap_ns = plant.time_ns
    seq.observe_heading_gap(gap_ns)
    assert seq._heading_requires_visual_correction
    assert seq._heading_gap_timestamp_ns == gap_ns
    assert seq._safe_zone_phase == "aligning_to_safe_zone_nominal"
    plant.until(lambda d: d.angular_velocity_rad_s != 0, seconds=1)
    assert plant.latest is previous_frame
    assert seq.carried_target_count == 1
    assert "safe_zone_nominal_heading" in plant.decision.reason


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
@pytest.mark.parametrize("view_restored", [True, False])
def test_clipped_unknown_d1_turns_in_place_before_delivery(dt, delay, period, view_restored):
    seq = setup_sequence()
    formal = load_runtime_config("configs/runtime.match.yaml")
    seq._motion_max_angular_rad_s = formal.motion.max_angular_velocity_rad_s
    seq.config = replace(
        seq.config, safe_zone_calibration_confirmation_frames=1,
        safe_zone_calibration_min_offset_mm=400, safe_zone_calibration_start_offset_mm=700,
        safe_zone_open_offset_mm=300,
        safe_zone_fallback_max_angular_velocity_rad_s=formal.match.safe_zone_fallback_max_angular_velocity_rad_s,
    )
    seq._transport_target_classes = (TargetClass.ORANGE_INJURED,)
    seq._transport_count = 1
    seq._cargo_capture_floor_ns = 0
    seq._fallback_field_position = FieldPoint(-100, 435)
    target_heading = seq._safe_zone_view_heading_rad()

    def scene(frame, capture, pose):
        snap = unknown_zone(zone_scene(frame, capture, pose, SafeZoneColor.RED))
        zone = snap.field_features.safe_zones[0]
        if not view_restored or abs(normalize_angle(pose.heading_rad - target_heading)) > .2:
            zone = replace(zone, box=UndistortedBoundingBox(30, 10, 100, 90))
        zones = (zone,)
        if frame % 3 == 0 and abs(normalize_angle(pose.heading_rad - target_heading)) < .5:
            zones = ()
        targets = (observation(frame, capture, GroundPoint(1500, 700)),) if frame % 2 else ()
        return replace(snap, observations=targets, field_features=replace(snap.field_features, safe_zones=zones))

    plant = MotionPlant(seq, heading=math.radians(122), dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    capture = plant.time_ns - plant.latency_ns
    plant.latest = replace(scene(0, capture, FieldPose2D(seq.estimated_field_position, plant.heading)),
                           result_timestamp_ns=plant.time_ns, timing=None)
    seq._perception_interval_ns = plant.interval_ns
    plant.until(lambda d: seq._safe_zone_observation_deadline_ns is not None, seconds=.5)
    deadline = seq._safe_zone_observation_deadline_ns
    attempt_deadline = seq._safe_zone_calibration_deadline_ns
    assert deadline is not None
    turn = plant.until(lambda d: d.angular_velocity_rad_s != 0, seconds=delay + 2 * period + .3)
    assert deadline <= turn.timestamp_ns <= deadline + round(dt * 1e9)
    assert "safe_zone_calibration_viewpoint" in turn.reason
    assert turn.angular_velocity_rad_s < 0
    assert seq.safe_zone_calibration_pose is None

    if view_restored:
        plant.until(lambda d: seq._safe_zone_phase == "align_d2_line", seconds=4)
        assert seq._safe_zone_calibration_deadline_ns == attempt_deadline
        fit = seq._safe_zone_calibration_pose
        assert fit is not None and fit.physical_color is SafeZoneColor.RED
        assert fit.capture_timestamp_ns >= seq._safe_zone_stop_since_ns > turn.timestamp_ns
        assert all(d.linear_velocity_m_s == 0 for d in plant.records)
        assert plant.distance == 0
        plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=4)
        assert seq._safe_zone_phase == "forward_d2_line"
    else:
        plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=16)
        assert seq._safe_zone_phase in {"repositioning_for_safe_zone_search", "repositioning_for_calibration"}
        assert all(d.linear_velocity_m_s == 0 for d in plant.records[:-1])
        assert seq.safe_zone_calibration_pose is None
    assert seq.carried_target_count == 1
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    assert seq._inventory_last_delivery_ns is None


@pytest.mark.parametrize("invalid", ["before_stop", "stale", "motion", "invalid_feedback"])
def test_d1_needs_fresh_stopped_capture_to_calibrate(invalid):
    seq = setup_sequence()
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._begin_safe_zone_acquisition(100_000_000, aim=False)
    seq._safe_zone_observation_deadline_ns = 1_000_000_000
    feed_stationary(seq, 200, 1000)
    if invalid == "motion":
        seq.observe_grasp_motion(motion_sample(1_010_000_000, gyro=1_000_000))
    elif invalid == "invalid_feedback":
        seq.observe_grasp_motion(motion_sample(1_010_000_000, flags=SensorFlags(0)))
        seq.observe_grasp_motion(motion_sample(1_020_000_000, flags=SensorFlags(0)))
    capture = {"before_stop": 150_000_000, "stale": 210_000_000}.get(invalid, 750_000_000)
    pose = FieldPose2D(seq.estimated_field_position, math.pi/2)
    snap = unknown_zone(zone_scene(1, capture, pose, SafeZoneColor.RED))
    decision = seq.step(1_020_000_000, perception=snap, heading_rad=pose.heading_rad,
                        cumulative_distance_m=0, left_speed_feedback_m_s=0,
                        right_speed_feedback_m_s=0)
    assert seq.safe_zone_calibration_pose is None
    assert seq._safe_zone_phase != "align_d2_line"
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.linear_velocity_m_s == 0
