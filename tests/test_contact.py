from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.motion.collision import CollisionEvidence
from rescue_vision.motion.contact import VehicleContactMonitor
from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.protocol import OdometryImu, SensorFlags


VALID_FLAGS = SensorFlags.IMU_VALID | SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID


def sample(index: int, *, gyro_rad_s: float, wheel_rad_s: float) -> OdometryImu:
    time_s = index * 0.01
    return OdometryImu(
        uart_sequence=index, telemetry_sequence=index, sample_timestamp_us=index * 10_000,
        received_timestamp_ns=1_000_000_000 + index * 10_000_000,
        left_encoder_count=0, right_encoder_count=round(wheel_rad_s * time_s * 10_000),
        gyro_x_urad_s=0, gyro_y_urad_s=0, gyro_z_urad_s=round(-gyro_rad_s * 1_000_000),
        accel_x_mm_s2=0, accel_y_mm_s2=0, accel_z_mm_s2=9800, imu_temperature_cdeg=2500,
        sensor_flags=VALID_FLAGS,
    )


@pytest.fixture
def monitor() -> VehicleContactMonitor:
    return VehicleContactMonitor(
        left_m_per_count=0.000025, right_m_per_count=0.000025,
        wheel_track_m=0.25, gyro_z_sign=-1, gyro_calibration=GyroZCalibration(),
    )


@pytest.mark.parametrize(("gyro", "wheel", "expected_ms"), [
    (-2.2, 2.0, 120),  # side impact turns the body opposite the wheel prediction
    (-0.4, -1.4, 300),  # wheels turn further than the body during a sustained contact
])
def test_contact_windows_and_late_visual_corroboration(monitor, gyro, wheel, expected_ms):
    for index in range(expected_ms // 10 + 1):
        msg = sample(index, gyro_rad_s=gyro, wheel_rad_s=wheel)
        monitor.observe(msg)
        event = monitor.latest(msg.received_timestamp_ns)
        if index * 10 < expected_ms:
            assert event is None
    assert event is not None and event.yaw is not None
    assert event.yaw.window_us == expected_ms * 1000
    assert event.yaw.difference_rad == pytest.approx((gyro - wheel) * expected_ms / 1000, abs=1e-4)
    assert event.level == "suspected"
    assert event.preview_lines()[0] == "CONTACT SUSPECTED"

    # The image arrives 600 ms later. Use its capture time, not its publication time.
    read_ns = msg.received_timestamp_ns + 600_000_000
    monitor.observe_near_opponent(captured_ns=read_ns, published_ns=read_ns)
    assert monitor.latest(read_ns).level == "suspected"
    monitor.observe_near_opponent(captured_ns=msg.received_timestamp_ns, published_ns=read_ns)
    assert monitor.latest(read_ns).level == "opponent_near"
    assert monitor.latest(read_ns).preview_lines()[0] == "CONTACT LIKELY"
    assert monitor.latest(msg.received_timestamp_ns + 1_501_000_000) is None


@pytest.mark.parametrize("fault", ["invalid", "overrun", "gap", "delivery_push"])
def test_contact_evidence_requires_continuous_independent_samples(monitor, fault):
    for index in range(11):
        monitor.observe(sample(index, gyro_rad_s=2, wheel_rad_s=-2))
    index = 15 if fault == "gap" else 11
    msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
    if fault == "invalid":
        msg = replace(msg, sensor_flags=VALID_FLAGS & ~SensorFlags.IMU_VALID)
    if fault == "overrun":
        msg = replace(msg, sensor_flags=VALID_FLAGS | SensorFlags.SAMPLE_OVERRUN)
    monitor.observe(msg, enabled=fault != "delivery_push")
    for index in range(index + 1, index + 11):
        msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
        monitor.observe(msg)
        assert monitor.latest(msg.received_timestamp_ns) is None


def test_normal_fast_turn_and_repeated_sample_do_not_create_contact(monitor):
    for index in range(60):
        msg = sample(index, gyro_rad_s=math.pi, wheel_rad_s=math.pi)
        monitor.observe(msg)
        monitor.observe(msg)
        assert monitor.latest(msg.received_timestamp_ns) is None
    monitor.observe_near_opponent(captured_ns=msg.received_timestamp_ns, published_ns=msg.received_timestamp_ns)
    assert monitor.latest(msg.received_timestamp_ns) is None


def test_blockage_and_yaw_are_reported_in_same_contact_episode(monitor):
    for index in range(16):
        msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
        blockage = CollisionEvidence(msg.received_timestamp_ns, "right", -.128, .036, .16, .033)
        monitor.observe(msg, blockage=blockage if index == 15 else None)
    event = monitor.latest(msg.received_timestamp_ns)
    assert event is not None and event.yaw is not None and event.blockage is blockage
    assert event.event_ns == sample(12, gyro_rad_s=2, wheel_rad_s=-2).received_timestamp_ns
    assert "deficit_mm=33.0" in event.diagnostic()

    for index in range(60, 73):
        msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
        monitor.observe(msg)
    next_event = monitor.latest(msg.received_timestamp_ns)
    assert next_event is not None and next_event.event_ns > event.event_ns
    assert next_event.blockage is None
