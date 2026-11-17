from __future__ import annotations

from dataclasses import replace
import json
import math
from types import SimpleNamespace

import pytest

from manual_tests.imu_static_calibration import (
    RotationObservation,
    RotationPhase,
    StaticImuCalibration,
    analyze_rotation_phase,
    combine_rotation_reports,
    _matrix_vector,
    sensor_to_robot_rotation_from_gravity,
)
from rescue_vision.motion import OdometryImu, SensorFlags
from rescue_vision.motion.gyro_calibration import GyroZCalibration


def odometry(
    sequence: int,
    *,
    gyro_z_urad_s: int = 0,
    left_encoder_count: int = 10,
    right_encoder_count: int = 20,
    flags: SensorFlags = (
        SensorFlags.IMU_VALID
        | SensorFlags.LEFT_ENCODER_VALID
        | SensorFlags.RIGHT_ENCODER_VALID
    ),
) -> OdometryImu:
    return OdometryImu(
        uart_sequence=sequence,
        received_timestamp_ns=sequence,
        telemetry_sequence=sequence,
        sample_timestamp_us=10_000 * sequence,
        left_encoder_count=left_encoder_count,
        right_encoder_count=right_encoder_count,
        gyro_x_urad_s=1_000,
        gyro_y_urad_s=-2_000,
        gyro_z_urad_s=gyro_z_urad_s,
        accel_x_mm_s2=10,
        accel_y_mm_s2=-20,
        accel_z_mm_s2=9_807,
        imu_temperature_cdeg=2_500,
        sensor_flags=flags,
    )


def test_static_calibration_accumulates_bias_noise_and_recommendation() -> None:
    calibration = StaticImuCalibration()

    assert calibration.observe(odometry(1, gyro_z_urad_s=100_000))
    assert calibration.observe(odometry(2, gyro_z_urad_s=300_000))

    report = calibration.report()

    assert report["sample_count"] == 2
    assert report["gyro_bias_rad_s_sensor_frame"] == pytest.approx(
        [0.001, -0.002, 0.2]
    )
    assert report["gyro_noise_std_rad_s_sensor_frame"] == pytest.approx(
        [0.0, 0.0, 0.1]
    )
    recommended = report["recommended_config"]
    assert recommended == {"motion": {"odometry": {
        "gyro_z_bias_rad_s": pytest.approx(0.2),
        "gyro_z_noise_std_rad_s": pytest.approx(0.1),
    }}}
    assert report["reference_temperature_c"] == pytest.approx(25.0)
    rotation = report["sensor_to_robot_rotation"]
    mapped = _matrix_vector(
        tuple(tuple(float(value) for value in row) for row in rotation),
        (10.0, -20.0, 9_807.0),
    )
    assert mapped[0] == pytest.approx(0.0, abs=1e-5)
    assert mapped[1] == pytest.approx(0.0, abs=1e-5)
    assert mapped[2] == pytest.approx(
        (10.0**2 + 20.0**2 + 9_807.0**2) ** 0.5,
        rel=1e-9,
    )


def test_gravity_rotation_rejects_zero_vector_and_aligns_tilt() -> None:
    with pytest.raises(ValueError, match="norm"):
        sensor_to_robot_rotation_from_gravity((0.0, 0.0, 0.0))

    rotation = sensor_to_robot_rotation_from_gravity((0.0, -1.0, 1.0))
    mapped = _matrix_vector(rotation, (0.0, -1.0, 1.0))
    assert mapped[0] == pytest.approx(0.0, abs=1e-12)
    assert mapped[1] == pytest.approx(0.0, abs=1e-12)
    assert mapped[2] == pytest.approx(2.0**0.5)


def test_active_rotation_compares_integrated_gyro_with_encoder_angle() -> None:
    phase = RotationPhase(
        direction=1,
        baseline_left_count=0,
        baseline_right_count=0,
        baseline_sample_timestamp_us=0,
        encoder_counts_per_revolution=100,
        left_wheel_radius_m=0.1,
        right_wheel_radius_m=0.1,
        wheel_track_m=0.5,
        observations=[
            RotationObservation(100_000, 0.0, (0.0, 0.0, 0.5)),
            RotationObservation(200_000, 0.05, (0.0, 0.0, 0.5)),
        ],
    )

    result = analyze_rotation_phase(
        phase,
        sensor_to_robot_rotation=(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        gyro_bias_rad_s_sensor_frame=(0.0, 0.0, 0.0),
    )

    assert result["gyro_integrated_yaw_rad"] == pytest.approx(0.05)
    assert result["encoder_yaw_rad"] == pytest.approx(0.05)
    assert result["gyro_to_encoder_scale"] == pytest.approx(1.0)
    assert result["gyro_z_sign"] == 1
    combined = combine_rotation_reports([result])
    assert combined["gyro_z_sign"] == 1
    assert combined["sign_consistent"] is True


def test_static_calibration_rejects_bad_quality_and_motion() -> None:
    calibration = StaticImuCalibration()

    assert not calibration.observe(
        odometry(1, flags=SensorFlags.IMU_VALID)
    )
    assert not calibration.observe(
        odometry(
            2,
            left_encoder_count=11,
            flags=(
                SensorFlags.IMU_VALID
                | SensorFlags.LEFT_ENCODER_VALID
                | SensorFlags.RIGHT_ENCODER_VALID
                | SensorFlags.SAMPLE_OVERRUN
            ),
        )
    )
    assert not calibration.observe(odometry(3, left_encoder_count=12))

    assert calibration.accepted_sample_count == 0
    assert calibration.rejected_sample_count == 3
    assert calibration.rejected_reasons == {
        "encoder_invalid": 1,
        "sample_overrun": 1,
        "vehicle_moved": 1,
    }


def test_static_calibration_requires_enough_samples() -> None:
    with pytest.raises(ValueError, match="at least two"):
        StaticImuCalibration().report()

    with pytest.raises(ValueError, match="non-negative"):
        StaticImuCalibration(max_encoder_delta_count=-1)


@pytest.mark.parametrize("poll_ms", [5, 10])
@pytest.mark.parametrize("failure", [
    None, "lost_rotation", "imu_unavailable", "imu_flicker",
    "imu_lost_rotation", "encoder_invalid_rotation", "gyro_saturated_rotation",
])
def test_runtime_verification_rotates_automatically_and_releases_uart(
    tmp_path, monkeypatch, failure: str | None, poll_ms: int,
) -> None:
    from manual_tests import imu_static_calibration as app
    from rescue_vision.localization import OdometryCalibration

    now_ns = 1_000_000_000
    commands: list[float] = []
    closed = False
    braked = False

    class Channel:
        device = "test-uart"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            nonlocal closed
            closed = True

    class Controller:
        angular_speed = 0.0
        sequence = 0
        wheel_count = 0
        last_ns = now_ns - 10_000_000

        def synchronize(self, **kwargs):
            pass

        def update(self, **kwargs):
            pass

        def drain_messages(self):
            if failure == "lost_rotation" and any(commands):
                return []
            if now_ns - self.last_ns < 10_000_000:
                return []
            elapsed_s = (now_ns - self.last_ns) / 1e9
            self.last_ns = now_ns
            self.sequence += 1
            self.wheel_count += self.angular_speed * elapsed_s * 0.235 / 2 * 1000 / (2 * math.pi * 0.033)
            message = replace(
                odometry(self.sequence), received_timestamp_ns=now_ns,
                sample_timestamp_us=now_ns // 1000,
                left_encoder_count=-round(self.wheel_count),
                right_encoder_count=round(self.wheel_count),
                gyro_z_urad_s=round(-self.angular_speed * 1e6),
            )
            if failure == "imu_unavailable":
                message = replace(
                    message, sample_timestamp_us=0,
                    sensor_flags=SensorFlags(76),
                    gyro_x_urad_s=0, gyro_y_urad_s=0, gyro_z_urad_s=0,
                    accel_x_mm_s2=0, accel_y_mm_s2=0, accel_z_mm_s2=0,
                )
            elif failure == "imu_flicker" and self.sequence % 5 in (0, 1):
                message = replace(message, sensor_flags=SensorFlags(12))
            elif any(commands):
                if failure == "imu_lost_rotation":
                    message = replace(message, sensor_flags=SensorFlags(12))
                elif failure == "encoder_invalid_rotation":
                    message = replace(
                        message, sensor_flags=message.sensor_flags & ~SensorFlags.LEFT_ENCODER_VALID,
                    )
                elif failure == "gyro_saturated_rotation":
                    message = replace(
                        message, sensor_flags=message.sensor_flags | SensorFlags.GYRO_SATURATED,
                    )
            return [message]

        def drive_wheel_limited(self, linear, angular):
            assert linear == 0
            self.angular_speed = angular
            commands.append(angular)

        def soft_brake(self):
            nonlocal braked
            braked = True

    calibration = OdometryCalibration(1000, 33, 33, -1)
    config = SimpleNamespace(
        uart=SimpleNamespace(build_channel=Channel),
        motion=SimpleNamespace(
            enabled=True, build_controller=lambda channel: Controller(),
            odometry=SimpleNamespace(enabled=True, build_calibration=lambda: calibration,
                gyro_calibration=GyroZCalibration(),
                encoder_counts_per_revolution=1000,
                left_wheel_radius_mm=33, right_wheel_radius_mm=33),
            max_angular_velocity_rad_s=1, wheel_track_m=0.235,
            synchronization_timeout_s=1,
            action_profile=SimpleNamespace(max_telemetry_age_s=0.05),
        ),
        localization=SimpleNamespace(fusion=SimpleNamespace(
            imu_frame_calibration=SimpleNamespace(reference_temperature_c=25))),
    )
    output = tmp_path / "verification.json"
    output.write_text("previous report\n")
    output.with_suffix(".jsonl").write_text("previous telemetry\n")
    args = SimpleNamespace(
        config="configs/runtime.match.yaml", output=output,
        duration_seconds=0.05, warmup_seconds=0, min_samples=2,
        max_encoder_delta_count=0, verify_runtime=True,
        rotation_angle_deg=5, rotation_direction="both",
        rotation_angular_velocity_rad_s=0.2, rotation_timeout_seconds=2,
        rotation_settle_seconds=0.05,
    )
    monkeypatch.setattr(app, "_parse_args", lambda: args)
    monkeypatch.setattr(app, "load_runtime_config", lambda path: config)
    monkeypatch.setattr(app.time, "monotonic_ns", lambda: now_ns)

    def advance():
        nonlocal now_ns
        now_ns += poll_ms * 1_000_000

    monkeypatch.setattr(app, "_sleep_control_period", advance)
    if failure in (
        "lost_rotation", "imu_lost_rotation", "encoder_invalid_rotation",
        "gyro_saturated_rotation",
    ):
        with pytest.raises(RuntimeError, match="telemetry unavailable"):
            app.main()
        report = json.loads(args.output.read_text())
        assert report["status"] == "failed"
        assert report["failure_phase"] == "left"
        assert report["sample_count"] >= args.min_samples
        assert report["incomplete_rotation"]["direction"] == "left"
        assert now_ns < 1_200_000_000
        if failure == "imu_lost_rotation":
            assert "imu_age_s=" in report["failure_reason"]
            assert report["rotation_telemetry_diagnostic"]["flags"] == 12
    elif failure == "imu_unavailable":
        with pytest.raises(RuntimeError, match="IMU_VALID is unset") as caught:
            app.main()
        assert "sensor_flags={76:" in str(caught.value)
        assert "sample_timestamp_us=0->0" in str(caught.value)
        report = json.loads(args.output.read_text())
        assert report["status"] == "failed"
        assert report["accepted_sample_count"] == 0
        assert report["telemetry_diagnostic"]["latest_set_flags"] == [
            "LEFT_ENCODER_VALID", "RIGHT_ENCODER_VALID", "SAMPLE_OVERRUN",
        ]
        assert report["telemetry_diagnostic"]["latest_telemetry"]["accel_z_mm_s2"] == 0
        assert not commands
    else:
        app.main()
        assert any(speed > 0 for speed in commands)
        assert any(speed < 0 for speed in commands)
        report = json.loads(args.output.read_text())
        assert report["runtime_stationary_verification"]["gyro_data_complete"] is (failure != "imu_flicker")
        phases = report["active_rotation"]["phase_reports"]
        assert [phase["direction"] for phase in phases] == ["left", "right"]
        if failure == "imu_flicker":
            assert all(phase["rejected_reasons"]["imu_invalid"] > 0 for phase in phases)
            assert all(not phase["runtime_verification"]["gyro_data_complete"] for phase in phases)
            assert all(phase["runtime_verification"]["direction_matches_encoder"] is None for phase in phases)
        else:
            assert all(phase["runtime_verification"]["direction_matches_encoder"] for phase in phases)
    assert closed and braked
    assert output.read_text() == "previous report\n"
    assert output.with_suffix(".jsonl").read_text() == "previous telemetry\n"
    assert args.output != output
    records = [json.loads(line) for line in args.output.with_suffix(".jsonl").read_text().splitlines()]
    assert records[0]["odometry"]["gyro_z_sign"] == -1
    assert any(record.get("phase") == "stationary" for record in records)
    if failure in (None, "imu_flicker"):
        assert any(record.get("phase") == "left" for record in records)
