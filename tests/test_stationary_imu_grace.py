"""Short IMU dropouts retain a stopped scene without masking motion or bad telemetry."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GraspPreparationSession, GripperWidthPickupState
from rescue_vision.app.near_field_grasp import GraspTargetTracker, NearFieldHandoffPrior
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.tracking import TrackingConfig
from test_gripper_width_sequence import motion_sample, sequence, snapshot_at
from test_near_field_grasp import GREEN, projector, selector, target
from test_stationary_reset_diagnostics import evidence


@pytest.mark.parametrize("invalid_frames", [1, 2])
def test_short_imu_dropout_restores_original_capture_interval(invalid_frames):
    result = evidence()
    for i in range(invalid_frames):
        now = (20 + 10*i) * 1_000_000
        # The invalid payload must never be interpreted as a real angular rate.
        result.observe(motion_sample(now, flags=SensorFlags(12), gyro=900_000))
        for poll_ns in (now, now + 5_000_000):
            assert result.stationary_since(poll_ns) is None
            assert not result.capture_valid(15_000_000, poll_ns, max_age_ns=500_000_000)
            assert result.since_ns == 10_000_000
            text = result.diagnostic(poll_ns)
            assert "stationary_reason=sensor_invalid_pending" in text
            assert f"sensor_invalid_samples={i+1} sensor_invalid_limit=2" in text
            assert "stationary_retained_since_ms=10.0" in text
            assert "stationary_reset_count=0" in text
    now = (20 + 10*invalid_frames) * 1_000_000
    result.observe(motion_sample(now))
    assert result.stationary_since(now) == 10_000_000
    assert result.capture_valid(15_000_000, now, max_age_ns=500_000_000)
    assert not result.capture_valid(0, now, max_age_ns=500_000_000)
    assert "sensor_invalid_samples=0" in result.diagnostic(now)
    assert "stationary_reset_count=0" in result.diagnostic(now)


def test_third_invalid_imu_sample_clears_interval_and_records_limit():
    result = evidence()
    for ms in (20, 30, 40):
        result.observe(motion_sample(ms*1_000_000, flags=SensorFlags(12)))
    assert result.since_ns is None
    text = result.diagnostic(40_000_000)
    assert "stationary_reset_count=1" in text
    assert "stationary_last_reset=(reason=sensor_invalid,received_ns=40000000" in text
    assert "sensor_invalid_samples=3,sensor_invalid_limit=2" in text
    for ms in (50, 60, 70):
        result.observe(motion_sample(ms*1_000_000))
    assert result.stationary_since(70_000_000) == 70_000_000
    assert not result.capture_valid(15_000_000, 70_000_000, max_age_ns=500_000_000)


@pytest.mark.parametrize("failure,reason", [
    ("encoder", "encoder_motion"),
    ("overrun", "sensor_invalid"),
    ("saturated", "sensor_invalid"),
    ("host_gap", "host_sample_gap"),
    ("device_gap", "device_sample_gap"),
    ("reversed", "duplicate_or_reversed_device_sample"),
])
def test_imu_grace_does_not_hide_other_invalidation(failure, reason):
    result = evidence()
    result.observe(motion_sample(20_000_000, flags=SensorFlags(12)))
    bad = motion_sample(30_000_000, flags=SensorFlags(12))
    if failure == "encoder":
        bad = replace(bad, left_encoder_count=41)
    elif failure == "overrun":
        bad = replace(bad, sensor_flags=bad.sensor_flags | SensorFlags.SAMPLE_OVERRUN)
    elif failure == "saturated":
        bad = replace(bad, sensor_flags=bad.sensor_flags | SensorFlags.GYRO_SATURATED)
    elif failure == "host_gap":
        bad = replace(bad, received_timestamp_ns=300_000_000)
    elif failure == "device_gap":
        bad = replace(bad, sample_timestamp_us=300_000)
    elif failure == "reversed":
        bad = replace(bad, sample_timestamp_us=19_000)
    result.observe(bad)
    assert result.since_ns is None
    assert f"stationary_last_reset=(reason={reason}," in result.diagnostic(bad.received_timestamp_ns)


def test_recovery_with_real_rotation_cannot_restore_stopped_capture():
    result = evidence()
    result.observe(motion_sample(20_000_000, flags=SensorFlags(12)))
    result.observe(motion_sample(30_000_000, gyro=200_000))
    assert result.since_ns is None
    assert "stationary_last_reset=(reason=rotation," in result.diagnostic(30_000_000)


def test_invalid_samples_cannot_establish_stationarity_or_outlive_telemetry():
    result = evidence()
    result.observe(motion_sample(20_000_000, flags=SensorFlags(12)))
    assert result.stationary_since(300_000_000) is None
    assert "stationary_reason=telemetry_age_invalid" in result.diagnostic(300_000_000)
    result.observe(motion_sample(300_000_000))
    assert result.since_ns is None
    result.observe(motion_sample(310_000_000, flags=SensorFlags(12)))
    assert result.since_ns is None
    assert result.stationary_since(310_000_000) is None


@pytest.mark.parametrize("poll_ms", [5, 10])
@pytest.mark.parametrize("delay_ms,period_ms", [(300, 250), (600, 400)])
@pytest.mark.parametrize("failure", ["imu", "encoder", "duplicate"])
@pytest.mark.parametrize("gyro_calibration", [GyroZCalibration(), GyroZCalibration(-.2, .001)])
def test_delayed_async_plan_opens_after_short_sensor_gap_without_new_image(poll_ms, delay_ms, period_ms, failure, gyro_calibration):
    planner = selector(confirmation_frames=2)
    session = GraspPreparationSession(
        GraspTargetTracker(TrackingConfig(1, 80, .1, 500, 1, .1).build_tracker(),
                           projector(), planner.config), planner,
    )
    pickup = sequence(max_observation_age_ms=800, gyro_calibration=gyro_calibration)
    ready_ms = 100 + period_ms + delay_ms + 20
    published = prepared = latest = None
    last = None
    for ms in range(0, ready_ms + 101, poll_ms):
        now = ms*1_000_000
        if ms % 10 == 0:
            # A biased sample just beyond the fixed entry threshold can stop
            # after calibration and noise allowance, without rewriting time.
            raw_rate = gyro_calibration.bias_rad_s + (0.031 if gyro_calibration.noise_std_rad_s else 0)
            sample = motion_sample(now, gyro=round(raw_rate * 1e6))
            if ms in (ready_ms, ready_ms+10):
                if failure == "imu":
                    sample = replace(sample, sensor_flags=SensorFlags(12))
                elif failure == "encoder":
                    sample = replace(sample, sensor_flags=SensorFlags(9), left_encoder_count=999999)
                else:
                    sample = replace(sample, sample_timestamp_us=(ready_ms-10)*1000)
            pickup.observe_motion(sample)
        if ms >= 100+delay_ms and (ms-100-delay_ms) % period_ms == 0:
            capture = (ms-delay_ms)*1_000_000
            frame = (ms-100-delay_ms)//period_ms + 1
            core = target(timestamp=capture, frame=frame)
            # A distant member appears only on alternate frames.
            members = (core,) if frame % 2 else (core, target(2, y=400, timestamp=capture, frame=frame))
            latest = replace(snapshot_at(frame, capture, members), result_timestamp_ns=now, timing=None)
            published = session.update(latest, locked_ids=None,
                handoff_prior=NearFieldHandoffPrior(GREEN, core.observation.ground_point, 52))
            publish_ms = ms + 20
        if published is not None and ms == publish_ms:
            prepared = replace(published, prepared_timestamp_ns=now)
        last = pickup.step(now, prepared, cumulative_distance_m=0)
        if ms in (ready_ms, ready_ms+10):
            assert prepared.ready
            assert last.gripper_angles_deg is None
            assert pickup.active_plan is None
        if last.state is GripperWidthPickupState.OPENING:
            break
    assert last.state is GripperWidthPickupState.OPENING
    assert ms == ready_ms + 20
    assert latest.frame_sequence == 2
    assert prepared.confirmation_progress == (2, 2)
    assert pickup.motion_evidence.stationary_since(now) == 10_000_000
    assert "stationary_reset_count=0" in pickup.motion_diagnostic(now)
    forward = pickup.step(now + pickup.travel_ns, None, cumulative_distance_m=0)
    assert forward.linear_velocity_m_s > 0
