"""A launch heading anchor supersedes preparation gaps, not later gaps."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchPreflight, MatchState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D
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
@pytest.mark.parametrize("outcome", ["own", "opponent", "missing"])
def test_unknown_d1_color_moves_in_to_inspect_before_delivering(dt, delay, period, outcome):
    seq = setup_sequence()
    formal = load_runtime_config("configs/runtime.match.yaml")
    seq._motion_max_angular_rad_s = formal.motion.max_angular_velocity_rad_s
    seq.config = replace(
        seq.config, safe_zone_opponent_relocalization_enabled=False,
        safe_zone_calibration_confirmation_frames=1,
        safe_zone_calibration_min_offset_mm=400,
        safe_zone_calibration_start_offset_mm=700, safe_zone_open_offset_mm=300,
        safe_zone_d1_to_d2_speed_m_s=1.0, safe_zone_d2_to_final_speed_m_s=0.5,
        safe_zone_fallback_max_angular_velocity_rad_s=formal.match.safe_zone_fallback_max_angular_velocity_rad_s,
    )
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY, TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)
    seq._transport_count = 3
    seq._cargo_capture_floor_ns = 0
    seq._fallback_field_position = FieldPoint(117, 439)
    d2 = seq._safe_zone_d2_target()

    def scene(frame, capture, pose):
        # A cropped zone has unknown color at D1. Only the close view can
        # confirm the correct zone, reveal the other zone, or still fail.
        near = math.hypot(pose.position.x - d2.x, pose.position.y - d2.y) < 55
        if near and outcome == "opponent":
            actual = replace(pose, position=FieldPoint(-pose.position.x, -pose.position.y),
                             heading_rad=pose.heading_rad - math.pi)
            return zone_scene(frame, capture, actual, SafeZoneColor.BLUE)
        snap = zone_scene(frame, capture, pose, SafeZoneColor.RED)
        if not (near and outcome == "own"):
            snap = unknown_zone(snap)
        zone = snap.field_features.safe_zones[0]
        if near and outcome == "own":
            zone = replace(zone, box=UndistortedBoundingBox(0, 0, 100, 90))
        else:
            zone = replace(zone, box=UndistortedBoundingBox(30, 10, 100, 90),
                           color_fractions=(.043, .06),
                           ground_anchor=replace(zone.ground_anchor, ground=None))
        targets = (observation(frame, capture, GroundPoint(1500, 700)),) if frame % 2 else ()
        return replace(snap, observations=targets,
                       field_features=replace(snap.field_features, safe_zones=(zone,)))

    plant = MotionPlant(seq, heading=math.radians(113.4), dt=dt, latency_s=delay,
                        frame_interval_s=period, perception=scene)
    capture = plant.time_ns - plant.latency_ns
    plant.latest = replace(scene(0, capture, FieldPose2D(seq.estimated_field_position, plant.heading)),
                           result_timestamp_ns=plant.time_ns, timing=None)
    seq._perception_interval_ns = plant.interval_ns
    plant.until(lambda d: seq._safe_zone_phase == "observing_nominal_safe_zone", seconds=5)
    first_deadline = seq._safe_zone_observation_deadline_ns
    decision = plant.until(lambda d: "d1_unconfirmed_approach_for_inspection" in d.reason,
                           seconds=delay + 2 * period + .25)
    assert decision.timestamp_ns <= first_deadline + round(dt * 1e9)
    approach = plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=4)
    assert (seq.config.safe_zone_d2_to_final_speed_m_s < approach.linear_velocity_m_s
            <= seq.config.safe_zone_d1_to_d2_speed_m_s)
    assert seq._safe_zone_phase == "forward_d2_line"
    assert seq.safe_zone_calibration_pose is None
    if outcome == "missing":
        decision = plant.until(lambda d: "delivery_inspection_no_valid_zone" in d.reason
                               and seq._safe_zone_phase == "waiting_for_safe_zone_search_path", seconds=12)
        assert decision.soft_brake
        turning = plant.until(lambda d: "safe_zone_calibration_reposition_align" in d.reason, seconds=1)
        assert turning.linear_velocity_m_s == 0
        plant.until(lambda d: d.linear_velocity_m_s != 0, seconds=6)
        assert seq._safe_zone_phase == "repositioning_for_safe_zone_search"
    elif outcome == "opponent":
        decision = plant.until(lambda d: "delivery_inspection_opponent_zone:blue" in d.reason, seconds=12)
        assert seq.estimated_field_position.y > 0
        assert seq.safe_zone_calibration_pose is None
        assert seq._heading_offset_rad == 0
        assert seq._safe_zone_phase == "waiting_for_safe_zone_search_path"
        assert decision.linear_velocity_m_s == 0
    else:
        plant.until(lambda d: "safe_zone_inspection_confirmed_start_delivery" in d.reason, seconds=12)
        assert seq.safe_zone_calibration_pose is not None
        fit = seq._safe_zone_calibration_pose
        assert fit.physical_color is SafeZoneColor.RED
        assert fit.capture_timestamp_ns >= seq._safe_zone_stop_since_ns
    assert abs(plant.distance) >= .25
    assert all(d.gripper_posture is GripperPosture.CLOSED for d in plant.records)
    assert not any("keypoint_reobserve_scan" in d.reason for d in plant.records)
    assert seq.carried_target_count == 3
    assert seq._transport_count == 3
    assert seq._inventory_last_delivery_ns is None
    if outcome == "own":
        push = plant.until(lambda d: "safe_zone_final_forward_open_loop" in d.reason, seconds=5)
        assert push.linear_velocity_m_s == pytest.approx(seq.config.safe_zone_d2_to_final_speed_m_s)


@pytest.mark.parametrize("invalid", ["before_stop", "stale", "motion", "invalid_feedback"])
def test_unknown_d1_color_cannot_start_approach_without_fresh_stopped_capture(invalid):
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
    assert not seq._safe_zone_inspecting_delivery
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.linear_velocity_m_s == 0


@pytest.mark.parametrize("dt,delay,period", [(.005, .3, .25), (.01, .6, .4)])
def test_unconfirmed_d2_keeps_driving_when_blue_appears_on_remaining_path(dt, delay, period):
    seq = setup_sequence()
    seq.config = replace(seq.config, safe_zone_open_offset_mm=300,
                         d3_delivery=replace(seq.config.d3_delivery, enabled=True))
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._fallback_field_position = FieldPoint(-165, 650)
    seq._start_safe_zone_inspection(1_000_000_000)
    plant = MotionPlant(seq, heading=math.pi/2, dt=dt, latency_s=delay, frame_interval_s=period,
                        perception=lambda f, c, p: zone_scene(f, c, p))
    plant.until(lambda d: d.linear_velocity_m_s > 0, seconds=3)
    now = plant.time_ns
    plant.pending.clear()
    plant.latest = snapshot(100, now, observation(
        100, now, GroundPoint(200, 0), target_class=TargetClass.BLUE_DANGER))
    decision = plant.tick()
    assert decision.linear_velocity_m_s > 0
    assert not decision.soft_brake
    assert decision.gripper_posture is GripperPosture.CLOSED
    plant.until(lambda d: d.reason == "safe_zone_inspection_arrived_face_delivery", seconds=5)


@pytest.mark.parametrize("invalid", ["old_frame", "motion", "invalid_feedback"])
def test_inspection_rejects_correct_zone_without_current_stationary_evidence(invalid):
    seq = setup_sequence()
    seq.config = replace(seq.config, safe_zone_open_offset_mm=300)
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._fallback_field_position = seq._safe_zone_d2_target()
    seq._start_safe_zone_inspection(100_000_000)
    seq._safe_zone_phase = "stopping_after_d2_heading"
    seq._safe_zone_acquisition_floor_ns = 200_000_000
    feed_stationary(seq, 200, 700)
    if invalid == "motion":
        seq.observe_grasp_motion(motion_sample(710_000_000, gyro=1_000_000))
    elif invalid == "invalid_feedback":
        seq.observe_grasp_motion(motion_sample(710_000_000, flags=SensorFlags(0)))
        seq.observe_grasp_motion(motion_sample(720_000_000, flags=SensorFlags(0)))
    capture = 150_000_000 if invalid == "old_frame" else 400_000_000
    pose = FieldPose2D(seq.estimated_field_position, math.pi/2)
    snap = zone_scene(1, capture, pose, SafeZoneColor.RED)
    decision = seq.step(720_000_000, perception=snap, heading_rad=pose.heading_rad,
                        cumulative_distance_m=0, left_speed_feedback_m_s=0,
                        right_speed_feedback_m_s=0)
    assert seq.safe_zone_calibration_pose is None
    assert decision.gripper_posture is GripperPosture.CLOSED
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert seq._safe_zone_phase == "stopping_after_d2_heading"
