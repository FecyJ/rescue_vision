from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.match import MatchPreflight, MatchSequence
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import GroundPoint, UndistortedPixel
from rescue_vision.localization.wheel_travel import WheelTravelTrust
from rescue_vision.motion.protocol import OdometryImu, SensorFlags
from rescue_vision.perception import PerceptionSnapshot, UndistortedBoundingBox
from rescue_vision.perception.field_feature_types import (
    CenterCrossPoseObservation, FieldFeatureDetectionResult, FieldPoseKeypoint,
)


NS_PER_MS = 1_000_000


def _snapshot(frame: int, capture_ms: int, delay_ms: int, point: GroundPoint) -> PerceptionSnapshot:
    cross = CenterCrossPoseObservation(
        UndistortedBoundingBox(100, 100, 200, 200),
        FieldPoseKeypoint(UndistortedPixel(150, 150), point, 0.9),
        (), 0.9, frozenset(),
    )
    capture_ns = capture_ms * NS_PER_MS
    result_ns = (capture_ms + delay_ms) * NS_PER_MS
    features = FieldFeatureDetectionResult(frame, capture_ns, result_ns, (2304, 1296), (), cross)
    return PerceptionSnapshot(frame, capture_ns, result_ns, (), features)


def _sequence(config):
    sequence = MatchSequence.from_app_config(config)
    sequence.preflight(0, MatchPreflight(True, True, True, True, True, True))
    sequence.start(0)
    return sequence


def test_new_pose_anchor_disregards_pre_anchor_yaw_window():
    config = load_runtime_config("configs/runtime.match.yaml")
    trust = WheelTravelTrust(config.localization.center_cross, max_observation_age_ms=800)
    trust.observe_motion(220 * NS_PER_MS, yaw_since_ns=100 * NS_PER_MS, gyro_gap_start_ns=None)
    assert trust.uncertain_since_ns == 100 * NS_PER_MS

    trust.reset(250 * NS_PER_MS)
    trust.observe_motion(270 * NS_PER_MS, yaw_since_ns=150 * NS_PER_MS, gyro_gap_start_ns=None)
    assert trust.uncertain_since_ns is None
    trust.observe_motion(390 * NS_PER_MS, yaw_since_ns=270 * NS_PER_MS, gyro_gap_start_ns=None)
    assert trust.uncertain_since_ns == 270 * NS_PER_MS


@pytest.mark.parametrize("poll_ms, interval_ms, delay_ms", [(5, 250, 300), (10, 400, 600)])
@pytest.mark.parametrize("evidence", ["overcount", "actual_travel", "no_yaw", "gyro_gap", "stale"])
def test_delayed_cross_changes_only_corroborated_field_travel(poll_ms, interval_ms, delay_ms, evidence):
    config = load_runtime_config("configs/runtime.match.yaml")
    sequence = _sequence(config)
    baseline = _sequence(config)
    margin_mm = 2 * config.localization.center_cross.position_uncertainty_floor_mm
    start_ms = 100
    end_ms = start_ms + interval_ms
    heading_rad = math.pi / 2
    travel_m_s = 0.65
    wheel_mm = interval_ms * travel_m_s
    landmark_mm = wheel_mm if evidence == "actual_travel" else 40.0
    # Cross coordinates also show a lateral displacement, which cannot be added by a wheel discount.
    first = _snapshot(1, start_ms, delay_ms, GroundPoint(500, 100))
    second = _snapshot(2, end_ms, delay_ms, GroundPoint(500 - landmark_mm, -100))
    if evidence == "stale":
        second = replace(second, dropped_stale_age_ms=801.0)
    snapshots = (first, second)
    tick_end_ms = end_ms + delay_ms + 100
    moved = False

    for tick_ms in range(0, tick_end_ms + 1, poll_ms):
        now_ns = tick_ms * NS_PER_MS
        if tick_ms % 10 == 0:
            sequence_id = tick_ms // 10
            counts = sequence_id * 20
            sample = OdometryImu(
                sequence_id, now_ns, sequence_id, tick_ms * 1000, counts, counts,
                0, 0, 0, 0, 0, 9800, 2500,
                SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID,
            )
            for candidate in (sequence, baseline):
                candidate.observe_grasp_motion(sample)
            sequence.observe_wheel_travel_motion(
                now_ns,
                yaw_since_ns=((start_ms + 10) * NS_PER_MS
                              if tick_ms == start_ms + 150 and evidence != "no_yaw" else None),
                gyro_gap_start_ns=((tick_ms - 10) * NS_PER_MS
                                   if tick_ms == start_ms + 180 and evidence == "gyro_gap" else None),
            )
        # Between results the control loop sees the same snapshot repeatedly.
        snapshot = next((item for item in reversed(snapshots) if item.result_timestamp_ns <= now_ns), None)
        inputs = dict(
            perception=snapshot, heading_rad=heading_rad, cumulative_distance_m=tick_ms * travel_m_s / 1000,
            left_speed_feedback_m_s=travel_m_s, right_speed_feedback_m_s=travel_m_s,
        )
        decision = sequence.step(now_ns, **inputs)
        nominal = baseline.step(now_ns, **inputs)
        moved |= abs(decision.linear_velocity_m_s) > 0 or abs(decision.angular_velocity_rad_s) > 0
        assert (decision.state, decision.linear_velocity_m_s, decision.angular_velocity_rad_s) == (
            nominal.state, nominal.linear_velocity_m_s, nominal.angular_velocity_rad_s,
        )
        if tick_ms == end_ms + delay_ms and evidence == "overcount":
            assert sequence.wheel_travel_last_reduction is not None
            assert sequence.wheel_travel_last_reduction.end_ns == second.capture_timestamp_ns
        if tick_ms < end_ms + delay_ms:
            assert sequence.estimated_field_position == baseline.estimated_field_position

    assert moved
    expected_mm = wheel_mm - landmark_mm - margin_mm if evidence == "overcount" else 0.0
    if evidence == "overcount":
        reduction = sequence.wheel_travel_last_reduction
        assert reduction is not None
        assert reduction.removed_mm == pytest.approx(expected_mm)
        assert reduction.landmark_along_mm == pytest.approx(landmark_mm)
    else:
        assert sequence.wheel_travel_last_reduction is None
    assert (sequence.wheel_travel_uncertain_since_ns is not None) == (evidence != "no_yaw")
    assert sequence.estimated_field_position.x == pytest.approx(baseline.estimated_field_position.x)
    assert sequence.estimated_field_position.y == pytest.approx(baseline.estimated_field_position.y - expected_mm)
    assert sequence.grasp_capture_pose(first.capture_timestamp_ns) == baseline.grasp_capture_pose(first.capture_timestamp_ns)
    corrected = sequence.grasp_capture_pose(second.capture_timestamp_ns)
    nominal = baseline.grasp_capture_pose(second.capture_timestamp_ns)
    assert corrected.heading_rad == nominal.heading_rad
    assert corrected.position.y == pytest.approx(nominal.position.y - expected_mm)
    assert sequence._pose_at(second.capture_timestamp_ns).cumulative_distance_m == pytest.approx(end_ms * travel_m_s / 1000)
