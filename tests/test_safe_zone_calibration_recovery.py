"""Calibration must advance with delayed frames or leave a failed viewpoint."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rescue_vision.app import MatchState
from rescue_vision.app.match import GripperPosture
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import TargetClass, UndistortedBoundingBox
from test_gripper_width_sequence import motion_sample
from test_match import safe_zone_snapshot_for_pose
from test_match_safe_zone_latency import setup_sequence


def pair_snapshot(frame: int, capture_ns: int, delay_ms: int, failure: str):
    snap = safe_zone_snapshot_for_pose(
        frame, capture_ns, FieldPose2D(FieldPoint(0, 700), math.pi / 2))
    zone = snap.field_features.safe_zones[0]
    preferred = zone.image_right_landmark
    if failure == "missing":
        preferred = replace(preferred, ground=None, undistorted=None, confidence=0)
    elif failure == "distance":
        preferred = replace(preferred, ground=GroundPoint(437, -900))
    zone = replace(zone, box=UndistortedBoundingBox(10, 10, 70, 90),
                   image_right_landmark=preferred)
    ready_ns = capture_ns + delay_ms * 1_000_000
    return replace(snap, result_timestamp_ns=ready_ns, timing=None,
                   field_features=replace(snap.field_features, result_timestamp_ns=ready_ns,
                                          safe_zones=(zone,)))


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 500, 350), (5, 600, 400)])
@pytest.mark.parametrize("failure", ["missing", "distance"])
def test_valid_alternate_pair_calibrates_without_recovery(poll_ms, delay_ms, period_ms, failure):
    seq = setup_sequence()
    latest = None
    for ms in range(0, 2501, poll_ms):
        now = ms * 1_000_000
        seq.observe_grasp_motion(motion_sample(now))
        if ms >= delay_ms + period_ms and (ms - delay_ms) % period_ms == 0:
            frame = (ms - delay_ms) // period_ms
            latest = pair_snapshot(frame, (ms - delay_ms) * 1_000_000, delay_ms,
                                   failure if frame % 2 else "none")
        if latest is None:
            continue
        decision = seq.step(now, perception=latest, heading_rad=math.pi / 2,
                            cumulative_distance_m=0, left_speed_feedback_m_s=0,
                            right_speed_feedback_m_s=0)
        assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
        if seq.safe_zone_calibration_pose is not None:
            break
    assert seq._safe_zone_phase == "align_d2_line"
    assert seq.safe_zone_calibration_pose.position.y == pytest.approx(700)
    assert len(seq._safe_zone_key_samples) == 2
    assert ms <= delay_ms + 2 * period_ms + 350


def test_pair_selection_fits_each_input_frame_only_once(monkeypatch):
    seq = setup_sequence()
    seq._latest_heading_rad = math.pi / 2
    seq._latest_perception = pair_snapshot(1, 400_000_000, 300, "distance")
    original = seq._safe_zone_corner_localizer.localize
    calls = []

    def localize(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(seq._safe_zone_corner_localizer, "localize", localize)
    for _ in range(200):
        seq._latest_perception = replace(seq._latest_perception)
        assert seq._safe_zone_required_indices() == (0, 1)
    assert len(calls) == 2


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 500, 350), (5, 600, 400)])
def test_missing_zone_searches_whole_view_before_actual_reposition(poll_ms, delay_ms, period_ms):
    from noncontact_support import MotionPlant
    from test_match_missing_zone_search import carrying_sequence, zone_scene
    seq = carrying_sequence()
    seq._motion_max_angular_rad_s = 3
    seq.config = replace(seq.config, safe_zone_fallback_max_angular_velocity_rad_s=3,
                         safe_zone_keypoint_reobserve_timeout_s=10)
    seq._perception_interval_ns = period_ms * 1_000_000
    seq._safe_zone_phase = 'calibration_evidence_required'
    plant = MotionPlant(seq, heading=math.pi/2, dt=poll_ms/1000,
        latency_s=delay_ms/1000, frame_interval_s=period_ms/1000,
        perception=lambda frame,capture,pose: zone_scene(frame,capture,pose))
    plant.until(lambda d: seq._safe_zone_phase == 'searching_any_safe_zone', seconds=4)
    plant.until(lambda d: seq._safe_zone_phase == 'waiting_for_safe_zone_search_path', seconds=12)
    assert seq._safe_zone_search_progress_rad >= 2*math.pi
    assert all(d.linear_velocity_m_s == 0 for d in plant.records)
    plant.until(lambda d: 'reposition_complete' in d.reason, seconds=12)
    assert abs(plant.distance) > .1
    assert seq._safe_zone_calibration_relocated
    assert seq.carried_target_count == 1


@pytest.mark.parametrize("invalid", ["old_frame", "telemetry", "motion"])
def test_attempt_deadline_never_submits_invalid_geometry(invalid):
    seq = setup_sequence()
    seq._safe_zone_phase = "collecting_safe_zone_keys_closed"
    seq._safe_zone_calibration_deadline_ns = 1_000_000_000
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0, 0)
    for ms in range(0, 701, 5):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    seq._latest_perception = pair_snapshot(1, 400_000_000, 300, "none")
    assert seq._collect_safe_zone_key_sample(700_000_000)
    for ms in range(705, 1001, 5):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    capture_ns = 0 if invalid == "old_frame" else 600_000_000
    snap = pair_snapshot(2, capture_ns, 400, "none")
    if invalid == "telemetry":
        seq.observe_grasp_motion(replace(motion_sample(1_005_000_000), sensor_flags=SensorFlags(0)))
    elif invalid == "motion":
        seq.observe_grasp_motion(motion_sample(1_005_000_000, gyro=500_000))
    seq.step(1_005_000_000, perception=snap, heading_rad=math.pi / 2,
             cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert seq.safe_zone_calibration_pose is None
    assert seq._safe_zone_phase in {"stopping_before_calibration_reposition", "repositioning_for_calibration"}


def test_second_valid_frame_at_attempt_deadline_wins_over_reposition():
    seq = setup_sequence()
    seq._safe_zone_phase = "collecting_safe_zone_keys_closed"
    seq._safe_zone_calibration_deadline_ns = 1_000_000_000
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    for ms in range(0, 751, 5):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    seq._latest_perception = pair_snapshot(1, 350_000_000, 400, "none")
    assert seq._collect_safe_zone_key_sample(750_000_000)
    for ms in range(755, 1001, 5):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = seq.step(1_000_000_000,
        perception=pair_snapshot(2, 600_000_000, 400, "none"), heading_rad=math.pi / 2,
        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0)
    assert seq.safe_zone_calibration_pose is not None
    assert seq._safe_zone_phase == "align_d2_line"
    assert "recovered_at_attempt_deadline" in decision.reason


def test_full_bbox_geometry_failure_stops_without_chasing_nominal_heading():
    seq = setup_sequence()
    seq._safe_zone_phase = "turning_for_safe_zone_calibration"
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2 - 0.5
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0, 0)
    seq._latest_perception = pair_snapshot(1, 400_000_000, 300, "distance")
    for ms in range(0, 701, 5):
        seq.observe_grasp_motion(motion_sample(ms * 1_000_000))
    decision = seq._step_safe_zone_calibration_recovery(700_000_000)
    assert decision.angular_velocity_rad_s == 0
    assert decision.soft_brake
    assert seq._noncontact_controller is None
    assert seq._safe_zone_phase == "stopping_after_bbox_keypoints"
    assert seq.safe_zone_calibration_pose is None


def test_calibration_attempt_budget_is_loaded_and_validated():
    from rescue_vision.config import MatchRuntimeConfig, load_runtime_config
    config = load_runtime_config("configs/runtime.match.yaml")
    assert config.match.safe_zone_calibration_attempt_timeout_s == 6
    with pytest.raises(ValueError, match="safe_zone_calibration_attempt_timeout_s"):
        MatchRuntimeConfig(enabled=True, safe_zone_calibration_attempt_timeout_s=0)


def test_calibration_phase_changes_do_not_extend_whole_attempt_deadline():
    seq = setup_sequence()
    seq._latest_heading_rad = seq._raw_heading_rad = math.pi / 2
    seq._latest_cumulative_distance_m = 0
    seq._latest_speed_feedback = (0, 0)
    deadline = None
    for ms, phase in enumerate(("stopping_before_calibration", "reobserving_safe_zone_keypoints",
                                "turning_for_safe_zone_calibration", "stopping_after_bbox_keypoints",
                                "calibration_unavailable"), 1):
        now = ms * 100_000_000
        seq.observe_grasp_motion(motion_sample(now))
        seq._safe_zone_phase = phase
        seq._step_transport_release(now)
        if deadline is None:
            deadline = seq._safe_zone_calibration_deadline_ns
        assert seq._safe_zone_calibration_deadline_ns == deadline


@pytest.mark.parametrize("flag", ["safety_accident", "external_stop_requested", "lost_control"])
def test_direct_risk_preempts_expired_calibration_reposition(flag):
    from rescue_vision.mission import SafetySignals
    seq = setup_sequence()
    seq._safe_zone_calibration_deadline_ns = 1
    seq.observe_grasp_motion(motion_sample(1_000_000_000))
    decision = seq.step(1_000_000_000,
        perception=pair_snapshot(1, 400_000_000, 600, "none"), heading_rad=math.pi / 2,
        cumulative_distance_m=0, left_speed_feedback_m_s=0, right_speed_feedback_m_s=0,
        safety=replace(SafetySignals.nominal(1_000_000_000), **{flag: True}))
    assert decision.state is MatchState.TERMINAL_STOP
    assert decision.linear_velocity_m_s == decision.angular_velocity_rad_s == 0
    assert seq.safe_zone_calibration_pose is None
