"""Retain the sample that cleared stationary evidence through recovery/log polls."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.motion.stationary import StationaryMotionEvidence
from test_gripper_width_sequence import motion_sample


def evidence() -> StationaryMotionEvidence:
    result = StationaryMotionEvidence(
        max_gap_ns=250_000_000, max_gyro_rad_s=0.06,
        exit_gyro_rad_s=0.12, motion_confirm_ns=80_000_000,
        encoder_tolerance_counts=40,
    )
    result.observe(motion_sample(0))
    result.observe(motion_sample(10_000_000))
    return result


@pytest.mark.parametrize(
    "sample,reason,details",
    [
        (motion_sample(20_000_000, flags=SensorFlags(9)), "sensor_invalid",
         ("flags=9,missing_flags=LEFT_ENCODER_VALID", "previous_flags=13")),
        (motion_sample(20_000_000, flags=SensorFlags(13) | SensorFlags.SAMPLE_OVERRUN),
         "sample_overrun_or_gyro_saturated", ("flags=77",)),
        (motion_sample(20_000_000, flags=SensorFlags(13) | SensorFlags.GYRO_SATURATED),
         "sample_overrun_or_gyro_saturated", ("flags=29",)),
        (replace(motion_sample(20_000_000), sample_timestamp_us=10_000),
         "duplicate_or_reversed_device_sample", ("device_gap_us=0", "host_gap_ns=10000000")),
        (replace(motion_sample(20_000_000), sample_timestamp_us=9_000),
         "duplicate_or_reversed_device_sample", ("device_gap_us=-1000",)),
        (motion_sample(270_000_000), "host_sample_gap", ("host_gap_ns=260000000",)),
        (replace(motion_sample(20_000_000), sample_timestamp_us=270_000),
         "device_sample_gap", ("host_gap_ns=10000000", "device_gap_us=260000")),
        (motion_sample(20_000_000, gyro=200_000), "rotation",
         ("gyro_z_rad_s=0.200000", "gyro_exit_rad_s=0.12")),
    ],
)
def test_reset_preserves_triggering_sample(sample, reason, details):
    result = evidence()
    result.observe(sample)
    text = result.diagnostic(sample.received_timestamp_ns)
    assert result.stationary_since(sample.received_timestamp_ns) is None
    assert "stationary_reset_count=1" in text
    assert f"stationary_last_reset=(reason={reason}," in text
    assert "old_since_ns=10000000" in text
    assert f"received_ns={sample.received_timestamp_ns}" in text
    for detail in details:
        assert detail in text

    # Later valid samples use coherent device time even after a device gap.
    for index in range(1, 5):
        result.observe(replace(
            motion_sample(sample.received_timestamp_ns + index * 10_000_000),
            sample_timestamp_us=sample.sample_timestamp_us + index * 10_000,
        ))
    now = sample.received_timestamp_ns + 40_000_000
    assert result.stationary_since(now) is not None
    recovered = result.diagnostic(now)
    assert "stationary_reason=continuous_stationary" in recovered
    assert recovered.split("stationary_last_reset=", 1)[1] == text.split("stationary_last_reset=", 1)[1]
    assert "stationary_reset_count=1" in recovered


def test_persistent_encoder_motion_records_reference_delta_and_debounce():
    result = evidence()
    for ms in range(20, 110, 10):
        result.observe(motion_sample(ms * 1_000_000, count=41))
    text = result.diagnostic(100_000_000)
    assert "stationary_last_reset=(reason=encoder_motion," in text
    assert "encoder_delta_counts=41:41,encoder_tolerance_counts=40" in text
    assert "motion_pending_ns=80000000,motion_pending_samples=9" in text
    assert "stationary_reset_count=1" in text


def test_short_motion_excursion_and_repeated_queries_do_not_record_reset():
    result = evidence()
    result.observe(motion_sample(20_000_000, count=41, gyro=150_000))
    assert result.stationary_since(20_000_000) is None
    assert "stationary_reset_count=0 stationary_last_reset=(none)" in result.diagnostic(20_000_000)
    result.observe(motion_sample(30_000_000))
    for now in (30_000_000, 35_000_000, 40_000_000):
        assert result.stationary_since(now) == 10_000_000
        assert "stationary_reset_count=0" in result.diagnostic(now)


def test_new_stationary_interval_reset_increments_count_and_replaces_record():
    result = evidence()
    for ms in (20, 30, 40):
        result.observe(motion_sample(ms * 1_000_000, flags=SensorFlags(12)))
    for ms in (50, 60, 70):
        result.observe(motion_sample(ms * 1_000_000))
    result.observe(motion_sample(80_000_000, gyro=200_000))
    text = result.diagnostic(80_000_000)
    assert "stationary_reset_count=2" in text
    assert "stationary_last_reset=(reason=rotation,received_ns=80000000,old_since_ns=70000000" in text


@pytest.mark.parametrize("poll_ms", [5, 10])
@pytest.mark.parametrize("delay_ms,frame_interval_ms", [(300, 250), (600, 400)])
def test_match_wait_log_retains_reset_after_recovery_and_delayed_frame(poll_ms, delay_ms, frame_interval_ms):
    from test_match_near_field import _sequence
    from test_match import observation, snapshot
    from rescue_vision.geometry.types import GroundPoint

    flow = _sequence()
    last_scene = None
    for ms in range(0, 1001, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(
                now, flags=SensorFlags(12) if ms in (100, 110, 120) else SensorFlags(13),
            ))
        if ms >= delay_ms and (ms - delay_ms) % frame_interval_ms == 0:
            capture_ns = (ms - delay_ms) * 1_000_000
            last_scene = replace(
                snapshot(ms, capture_ns, observation(ms, capture_ns, GroundPoint(300, 0))),
                result_timestamp_ns=now,
                timing=None,
            )
            flow._latest_perception = last_scene
        flow.near_field_observation_window_open(now)
    assert last_scene is not None
    assert flow.grasp_scene_capture_valid(last_scene, now)
    assert flow._stationary_motion.stationary_since(now) == 150_000_000
    text = flow.near_field_confirmation_diagnostic(now, None)
    assert "stationary_reason=continuous_stationary" in text
    assert "stationary_reset_count=1" in text
    assert "stationary_last_reset=(reason=sensor_invalid,received_ns=120000000" in text
    assert "flags=12,missing_flags=IMU_VALID" in text
    assert "imu_invalid_samples=3,imu_invalid_limit=2" in text
