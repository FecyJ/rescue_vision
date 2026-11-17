from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.localization import OdometryCalibration
from rescue_vision.motion import OdometryImu, SensorFlags
from rescue_vision.motion.gyro_verification import RotationTelemetryWindow, verify_runtime_gyro


CALIBRATION = OdometryCalibration(1000, 1000 / (2 * math.pi), 1000 / (2 * math.pi), -1)
FLAGS = SensorFlags.IMU_VALID | SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID


def sample(index: int, direction: int = 1) -> OdometryImu:
    return OdometryImu(
        uart_sequence=index, received_timestamp_ns=1_000_000_000 + index * 100_000_000,
        telemetry_sequence=index, sample_timestamp_us=index * 100_000,
        left_encoder_count=-index * 5 * direction,
        right_encoder_count=index * 5 * direction,
        gyro_x_urad_s=0, gyro_y_urad_s=0, gyro_z_urad_s=-500_000 * direction,
        accel_x_mm_s2=0, accel_y_mm_s2=0, accel_z_mm_s2=9807,
        imu_temperature_cdeg=2500, sensor_flags=FLAGS,
    )


def verify(samples: list[OdometryImu], calibration=CALIBRATION) -> dict[str, object]:
    return verify_runtime_gyro(samples, calibration, wheel_track_m=0.2, max_sample_gap_s=0.2)


@pytest.mark.parametrize("direction", [1, -1])
def test_configured_sign_compares_both_rotation_directions(direction: int) -> None:
    report = verify([sample(index, direction) for index in range(21)])
    assert report["runtime_heading_deg"] == pytest.approx(math.degrees(direction))
    assert report["gyro_minus_encoder_deg"] == pytest.approx(0, abs=1e-12)
    assert report["direction_matches_encoder"] is True
    assert report["gyro_data_complete"] is True


def test_wrong_configured_sign_is_not_corrected_by_new_calibration() -> None:
    report = verify([sample(index) for index in range(21)], replace(CALIBRATION, gyro_z_sign=1))
    assert report["direction_matches_encoder"] is False
    assert report["gyro_minus_encoder_deg"] == pytest.approx(math.degrees(-2))


def test_static_bias_is_reported_without_subtracting_it() -> None:
    samples = [replace(sample(index), left_encoder_count=5, right_encoder_count=8,
                       gyro_z_urad_s=1000) for index in range(21)]
    report = verify(samples)
    assert report["configured_mean_yaw_rate_deg_s"] == pytest.approx(math.degrees(-0.001))
    assert report["runtime_heading_deg"] == pytest.approx(math.degrees(-0.002))
    assert report["gyro_noise_std_rad_s_sensor_frame"] == [0, 0, 0]
    assert report["encoder_count_range"] == [0, 0]


def test_installation_axis_change_remains_visible() -> None:
    report = verify([replace(sample(index), gyro_x_urad_s=-500_000, gyro_z_urad_s=0)
                     for index in range(21)])
    assert report["gyro_mean_rad_s_sensor_frame"] == [-0.5, 0, 0]
    assert report["gyro_only_heading_deg"] == 0
    assert report["direction_matches_encoder"] is False


@pytest.mark.parametrize("problem", ["gap", "imu_invalid", "overrun", "duplicate", "reset"])
def test_unreliable_gyro_cannot_pass_using_encoder_fallback(problem: str) -> None:
    samples = [sample(0), sample(1), sample(2)]
    if problem == "gap":
        samples[1] = replace(samples[1], sample_timestamp_us=500_000)
        samples[2] = replace(samples[2], sample_timestamp_us=600_000)
    elif problem == "imu_invalid":
        samples[1] = replace(samples[1], sensor_flags=FLAGS & ~SensorFlags.IMU_VALID)
    elif problem == "overrun":
        samples[1] = replace(samples[1], sensor_flags=FLAGS | SensorFlags.SAMPLE_OVERRUN)
    elif problem == "duplicate":
        samples[1] = replace(samples[1], sample_timestamp_us=0)
    else:
        samples[2] = replace(samples[2], sample_timestamp_us=50_000)
    report = verify(samples)
    assert report["gyro_data_complete"] is False
    assert report["direction_matches_encoder"] is None
    assert report["gyro_minus_encoder_deg"] is None


def test_invalid_encoder_does_not_claim_an_independent_reference() -> None:
    report = verify([replace(sample(index), sensor_flags=SensorFlags.IMU_VALID)
                     for index in range(3)])
    assert report["gyro_data_complete"] is True
    assert report["encoder_heading_deg"] is None
    assert report["direction_matches_encoder"] is None


def test_braking_tail_is_included_in_actual_angle() -> None:
    samples = [sample(index) for index in range(3)]
    samples += [replace(sample(3), gyro_z_urad_s=-250_000,
                        left_encoder_count=-12, right_encoder_count=12),
                replace(sample(4), gyro_z_urad_s=0,
                        left_encoder_count=-12, right_encoder_count=12)]
    report = verify(samples)
    assert report["runtime_heading_deg"] == pytest.approx(math.degrees(0.125))
    assert report["device_duration_s"] == pytest.approx(0.4)


def test_empty_capture_is_rejected() -> None:
    with pytest.raises(ValueError, match="got 0"):
        verify([])


@pytest.mark.parametrize("flags", [SensorFlags(12), FLAGS | SensorFlags.SAMPLE_OVERRUN])
def test_rotation_tolerates_short_imu_loss_without_renewing_its_age(flags: SensorFlags) -> None:
    window = RotationTelemetryWindow(max_age_s=0.16)
    first = sample(0)
    window.observe(first)
    for index in range(1, 17):
        current = replace(
            sample(index), received_timestamp_ns=first.received_timestamp_ns + index * 10_000_000,
            sample_timestamp_us=index * 10_000, sensor_flags=flags,
        )
        window.observe(current)
        assert window.require_available(current.received_timestamp_ns) is current
        assert window.latest_valid_imu is first
    with pytest.raises(RuntimeError, match="imu_age_s=0.160000001"):
        window.require_available(current.received_timestamp_ns + 1)
    recovered = replace(
        sample(17), received_timestamp_ns=current.received_timestamp_ns + 10_000_000,
        sample_timestamp_us=170_000,
    )
    window.observe(recovered)
    assert window.require_available(recovered.received_timestamp_ns) is recovered


@pytest.mark.parametrize("problem", [
    "no_telemetry", "no_imu", "stale", "future", "left_encoder", "right_encoder",
    "saturated", "duplicate", "reset",
])
def test_rotation_rejects_unavailable_control_feedback(problem: str) -> None:
    window = RotationTelemetryWindow(max_age_s=0.16)
    first = sample(1)
    now_ns = first.received_timestamp_ns
    if problem != "no_telemetry":
        window.observe(
            replace(first, sensor_flags=SensorFlags(12)) if problem == "no_imu" else first
        )
        if problem == "stale":
            now_ns += 160_000_001
        elif problem == "future":
            now_ns -= 1
        elif problem in ("duplicate", "reset"):
            now_ns += 170_000_000
            window.observe(replace(
                first, received_timestamp_ns=now_ns,
                sample_timestamp_us=first.sample_timestamp_us if problem == "duplicate" else 0,
            ))
        elif problem in ("left_encoder", "right_encoder", "saturated"):
            flags = {
                "left_encoder": FLAGS & ~SensorFlags.LEFT_ENCODER_VALID,
                "right_encoder": FLAGS & ~SensorFlags.RIGHT_ENCODER_VALID,
                "saturated": FLAGS | SensorFlags.GYRO_SATURATED,
            }[problem]
            current = replace(sample(1), sensor_flags=flags)
            window.observe(current)
            now_ns = current.received_timestamp_ns
    with pytest.raises(RuntimeError, match="Active rotation telemetry unavailable"):
        window.require_available(now_ns)
