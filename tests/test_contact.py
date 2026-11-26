from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.motion.collision import CollisionEvidence
from rescue_vision.motion.contact import ContactHeadingTracker, ContactYaw, SevereYawMonitor, VehicleContactMonitor
from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.heading import HeadingTracker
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
        gyro_history_ns=1_600_000_000,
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


@pytest.mark.parametrize("fault", ["consecutive_imu_loss", "encoder", "saturation", "overrun", "gap", "delivery_push"])
def test_contact_evidence_requires_continuous_independent_samples(monitor, fault):
    for index in range(11):
        monitor.observe(sample(index, gyro_rad_s=2, wheel_rad_s=-2))
    index = 15 if fault == "gap" else 11
    msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
    if fault == "consecutive_imu_loss":
        msg = replace(msg, sensor_flags=VALID_FLAGS & ~SensorFlags.IMU_VALID)
        monitor.observe(msg)
        index += 1
        msg = replace(sample(index, gyro_rad_s=2, wheel_rad_s=-2), sensor_flags=msg.sensor_flags)
    if fault == "encoder":
        msg = replace(msg, sensor_flags=VALID_FLAGS & ~SensorFlags.LEFT_ENCODER_VALID)
    if fault == "saturation":
        msg = replace(msg, sensor_flags=VALID_FLAGS | SensorFlags.GYRO_SATURATED)
    if fault == "overrun":
        msg = replace(msg, sensor_flags=VALID_FLAGS | SensorFlags.SAMPLE_OVERRUN)
    monitor.observe(msg, enabled=fault != "delivery_push")
    for index in range(index + 1, index + 11):
        msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
        monitor.observe(msg)
        assert monitor.latest(msg.received_timestamp_ns) is None


@pytest.mark.parametrize(("rate", "wheel", "missing", "finish"), [(2.2, -2.0, (7,), 12), (0.4, 1.4, (17, 27), 30)])
def test_contact_keeps_both_detection_windows_across_isolated_imu_loss(monitor, rate, wheel, missing, finish):
    first = sample(0, gyro_rad_s=rate, wheel_rad_s=wheel)
    for index in range(finish + 1):
        msg = sample(index, gyro_rad_s=rate, wheel_rad_s=wheel)
        if index in missing:
            msg = replace(msg, sensor_flags=VALID_FLAGS & ~SensorFlags.IMU_VALID, gyro_z_urad_s=90_000_000)
        yaw = monitor.observe(msg)
        assert (yaw is not None) == (index == finish)
    assert yaw.start_ns == first.received_timestamp_ns
    assert yaw.gyro_rad == pytest.approx(rate * finish * .01)


def test_gyro_lookup_keeps_delayed_captures_on_their_side_of_a_real_gap(monitor):
    start = sample(0, gyro_rad_s=2, wheel_rad_s=0).received_timestamp_ns
    for index in range(15):
        msg = sample(index, gyro_rad_s=2, wheel_rad_s=0)
        if index in {4, 8, 9}:
            msg = replace(msg, sensor_flags=VALID_FLAGS & ~SensorFlags.IMU_VALID)
        monitor.observe(msg)
    assert monitor.gyro_turn_between(start + 15_000_000, start + 45_000_000) == pytest.approx(.06)
    assert monitor.gyro_turn_between(start + 45_000_000, start + 115_000_000) is None
    assert monitor.gyro_turn_between(start + 105_000_000, start + 135_000_000) == pytest.approx(.06)


def test_normal_fast_turn_and_repeated_sample_do_not_create_contact(monitor):
    for index in range(60):
        msg = sample(index, gyro_rad_s=math.pi, wheel_rad_s=math.pi)
        if index in {16, 43}:
            msg = replace(msg, sensor_flags=VALID_FLAGS & ~SensorFlags.IMU_VALID)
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


def test_contact_heading_replaces_the_evidence_window_and_keeps_the_correction(monitor):
    ordinary = HeadingTracker(.000025, .000025, .25, -1, .16)
    heading = ContactHeadingTracker(-1, GyroZCalibration())
    accumulated = 0.0
    for index in range(14):
        msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
        if index in {7, 13}:
            msg = replace(msg, sensor_flags=VALID_FLAGS & ~SensorFlags.IMU_VALID)
        result = heading.observe(msg, ordinary.observe(msg), monitor.observe(msg))
        accumulated += result.delta_rad
        if index == 7:
            assert result.source == "encoder"
        if index == 12:
            assert result.source == "contact_gyro"
            assert accumulated == pytest.approx(.24)
        if index == 13:
            assert result.source == "contact_imu_pending"
            assert accumulated == pytest.approx(.24)
    # The active contact uses valid gyro even when neither wheel is usable.
    resumed = replace(sample(14, gyro_rad_s=4, wheel_rad_s=-2), sensor_flags=SensorFlags.IMU_VALID)
    result = heading.observe(resumed, ordinary.observe(resumed), monitor.observe(resumed))
    assert result.source == "contact_gyro_interpolated"
    assert result.delta_rad == pytest.approx(.07)
    duplicate = heading.observe(resumed, ordinary.observe(resumed), monitor.observe(resumed))
    assert duplicate.source == "duplicate"
    assert duplicate.delta_rad == 0
    for index in range(15, 53):
        msg = sample(index, gyro_rad_s=0, wheel_rad_s=0)
        accumulated += heading.observe(msg, ordinary.observe(msg), None).delta_rad
    assert accumulated + result.delta_rad == pytest.approx(.31)
    msg = replace(sample(53, gyro_rad_s=0, wheel_rad_s=1),
                  sensor_flags=VALID_FLAGS & ~SensorFlags.IMU_VALID)
    assert heading.observe(msg, ordinary.observe(msg), None).source == "encoder"


@pytest.mark.parametrize("fault", ["double_missing", "absent", "saturation", "overrun", "clock_reset"])
def test_contact_heading_reports_gaps_without_applying_wheel_yaw(monitor, fault):
    ordinary = HeadingTracker(.000025, .000025, .25, -1, .16)
    heading = ContactHeadingTracker(-1, GyroZCalibration())

    def feed(msg):
        return heading.observe(msg, ordinary.observe(msg), monitor.observe(msg))

    for index in range(13):
        result = feed(sample(index, gyro_rad_s=2, wheel_rad_s=-2))
    assert result.source == "contact_gyro"

    msg = sample(13, gyro_rad_s=70, wheel_rad_s=-2)
    if fault == "double_missing":
        flags = VALID_FLAGS & ~SensorFlags.IMU_VALID
        pending = feed(replace(msg, sensor_flags=flags))
        assert pending.source == "contact_imu_pending"
        msg = replace(sample(14, gyro_rad_s=70, wheel_rad_s=-2), sensor_flags=flags)
    elif fault == "absent":
        msg = sample(15, gyro_rad_s=70, wheel_rad_s=-2)
    elif fault == "saturation":
        msg = replace(msg, sensor_flags=VALID_FLAGS | SensorFlags.GYRO_SATURATED)
    elif fault == "overrun":
        msg = replace(msg, sensor_flags=VALID_FLAGS | SensorFlags.SAMPLE_OVERRUN)
    else:
        msg = replace(msg, sample_timestamp_us=100_000)
    gap = feed(msg)
    assert gap.requires_visual_correction
    assert gap.delta_rad == 0
    # Continue the relative turn from the new usable device baseline.
    feed(sample(16, gyro_rad_s=2, wheel_rad_s=-2))
    result = feed(sample(17, gyro_rad_s=2, wheel_rad_s=-2))
    assert result.source == "contact_gyro"
    assert result.delta_rad == pytest.approx(.02)


def test_contact_heading_cannot_rewrite_a_new_visual_anchor(monitor):
    ordinary = HeadingTracker(.000025, .000025, .25, -1, .16)
    heading = ContactHeadingTracker(-1, GyroZCalibration())
    for index in range(13):
        msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
        if index == 6:
            heading.anchor(msg.received_timestamp_ns)
        result = heading.observe(msg, ordinary.observe(msg), monitor.observe(msg))
    assert result.source == "gyro"  # evidence still spans the previous anchor
    for index in range(13, 19):
        msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
        result = heading.observe(msg, ordinary.observe(msg), monitor.observe(msg))
    assert result.source == "contact_gyro"


def test_contact_heading_interpolates_one_missing_device_sample(monitor):
    ordinary = HeadingTracker(.000025, .000025, .25, -1, .16)
    heading = ContactHeadingTracker(-1, GyroZCalibration())
    for index in range(13):
        msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
        heading.observe(msg, ordinary.observe(msg), monitor.observe(msg))
    msg = sample(14, gyro_rad_s=6, wheel_rad_s=-2)
    recovered = heading.observe(msg, ordinary.observe(msg), monitor.observe(msg))
    assert recovered.source == "contact_gyro_interpolated"
    assert recovered.delta_rad == pytest.approx(.10)


def test_new_contact_can_replay_across_the_end_of_the_previous_episode():
    ordinary = HeadingTracker(.000025, .000025, .25, -1, .16)
    heading = ContactHeadingTracker(-1, GyroZCalibration())
    accumulated = 0.
    for index in range(61):
        msg = sample(index, gyro_rad_s=2, wheel_rad_s=-2)
        cue = None
        if index == 12:
            cue = ContactYaw(msg.received_timestamp_ns - 120_000_000, 120_000, .24, -.24)
        elif index == 60:
            cue = ContactYaw(msg.received_timestamp_ns - 200_000_000, 200_000, .4, -.4)
        elif index == 56:
            msg = replace(msg, sensor_flags=VALID_FLAGS & ~SensorFlags.IMU_VALID)
        increment = heading.observe(msg, ordinary.observe(msg), cue)
        accumulated += increment.delta_rad
    assert increment.source == "contact_gyro"
    assert accumulated == pytest.approx(1.2)


def test_severe_yaw_needs_a_sustained_error_that_is_not_receding():
    monitor = SevereYawMonitor()
    for index in range(13):
        assert not monitor.observe(index * 10_000, math.radians(50 - index))
    # Duplicates and the time between usable samples cannot confirm the error.
    assert not monitor.observe(120_000, math.radians(50))
    assert not monitor.observe(170_000, math.radians(50))
    for index in range(18, 29):
        assert not monitor.observe(index * 10_000, math.radians(50))
    assert monitor.observe(290_000, math.radians(50))
