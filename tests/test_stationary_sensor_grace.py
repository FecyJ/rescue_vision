"""Encoder validity and duplicate packets must not restart a stopped scene."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample
from test_stationary_reset_diagnostics import evidence


@pytest.mark.parametrize("flags", [0, 1, 5, 9])
@pytest.mark.parametrize("invalid_frames", [1, 2])
def test_missing_encoders_recover_without_restarting_stationary_interval(flags, invalid_frames):
    result = evidence()
    for i in range(invalid_frames):
        now = (20+10*i)*1_000_000
        sample = motion_sample(now, flags=SensorFlags(flags))
        # Unavailable encoder values are not trustworthy motion measurements.
        sample = replace(sample,
            left_encoder_count=0 if flags & 4 else 999999,
            right_encoder_count=0 if flags & 8 else -999999)
        result.observe(sample)
        assert result.since_ns == 10_000_000
        assert result.stationary_since(now) is None
        assert f"sensor_invalid_samples={i+1} sensor_invalid_limit=2" in result.diagnostic(now)
    now = (20+10*invalid_frames)*1_000_000
    result.observe(motion_sample(now))
    assert result.stationary_since(now) == 10_000_000
    assert result.capture_valid(15_000_000, now, max_age_ns=500_000_000)
    assert "stationary_reset_count=0" in result.diagnostic(now)


def test_alternating_missing_sensors_share_one_two_sample_budget():
    result = evidence()
    for ms, flags in [(20, 12), (30, 9), (40, 5)]:
        result.observe(motion_sample(ms*1_000_000, flags=SensorFlags(flags)))
    assert result.since_ns is None
    text = result.diagnostic(40_000_000)
    assert "stationary_last_reset=(reason=sensor_invalid,received_ns=40000000" in text
    assert "missing_flags=RIGHT_ENCODER_VALID" in text
    assert "sensor_invalid_samples=3,sensor_invalid_limit=2" in text


@pytest.mark.parametrize("kind", ["valid_wheel_during_gap", "gyro_during_gap", "wheel_after_gap", "gyro_after_gap"])
def test_available_motion_and_recovery_motion_still_clear_cached_geometry(kind):
    result = evidence()
    sample = motion_sample(20_000_000, flags=SensorFlags(9), count=0)
    if kind == "valid_wheel_during_gap":
        sample = replace(sample, right_encoder_count=41)
    elif kind == "gyro_during_gap":
        sample = replace(sample, gyro_z_urad_s=150000)
    result.observe(sample)
    if kind.endswith("after_gap"):
        result.observe(motion_sample(30_000_000,
            count=41 if kind == "wheel_after_gap" else 0,
            gyro=150000 if kind == "gyro_after_gap" else 0))
    assert result.since_ns is None
    assert "stationary_reset_count=1" in result.diagnostic(30_000_000)


def test_duplicates_do_not_refresh_sample_time_or_count_as_new_invalid_frames():
    result = evidence()
    result.observe(motion_sample(20_000_000, flags=SensorFlags(9)))
    original = result.latest
    for now in (25_000_000, 30_000_000, 35_000_000):
        result.observe(replace(original, received_timestamp_ns=now))
        assert result.latest is original
        assert result.since_ns == 10_000_000
        assert result.stationary_since(now) is None
        assert not result.capture_valid(15_000_000, now, max_age_ns=500_000_000)
        text = result.diagnostic(now)
        assert "sensor_invalid_samples=1 sensor_invalid_limit=2" in text
        assert "duplicate_pending=1" in text
        assert "stationary_reason=duplicate_sample_pending" in text
    result.observe(motion_sample(40_000_000))
    assert result.stationary_since(40_000_000) == 10_000_000
    assert result.capture_valid(15_000_000, 40_000_000, max_age_ns=500_000_000)


def test_continuous_duplicates_cannot_extend_telemetry_freshness():
    result = evidence()
    original = result.latest
    for ms in range(20, 261, 10):
        result.observe(replace(original, received_timestamp_ns=ms*1_000_000))
    assert result.latest is original
    assert result.since_ns == 10_000_000
    result.observe(replace(original, received_timestamp_ns=270_000_000))
    assert result.since_ns is None
    text = result.diagnostic(270_000_000)
    assert "stationary_last_reset=(reason=host_sample_gap,received_ns=270000000" in text
    assert "host_gap_ns=260000000" in text


@pytest.mark.parametrize("count,gyro", [(41, 0), (0, 150000)])
def test_duplicate_timestamp_does_not_hide_updated_motion_fields(count, gyro):
    result = evidence()
    result.observe(replace(motion_sample(20_000_000, count=count, gyro=gyro), sample_timestamp_us=10_000))
    assert result.since_ns is None


def test_recovery_after_duplicate_rejects_motion_and_old_capture():
    result = evidence()
    result.observe(replace(result.latest, received_timestamp_ns=20_000_000))
    result.observe(motion_sample(30_000_000, count=41))
    assert result.since_ns is None
    assert not result.capture_valid(15_000_000, 30_000_000, max_age_ns=500_000_000)
