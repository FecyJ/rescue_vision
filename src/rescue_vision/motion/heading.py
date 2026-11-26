"""Device-time gyro increments and recoverable encoder yaw across telemetry gaps."""
from __future__ import annotations

from dataclasses import dataclass, field

from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.protocol import OdometryImu, SensorFlags


_IMU_PERIOD_US = 10_000
_GYRO_FAULTS = SensorFlags.SAMPLE_OVERRUN | SensorFlags.GYRO_SATURATED


@dataclass(frozen=True, slots=True)
class HeadingIncrement:
    delta_rad: float
    source: str
    elapsed_s: float
    requires_visual_correction: bool = False


@dataclass(slots=True)
class HeadingTracker:
    left_m_per_count: float
    right_m_per_count: float
    wheel_track_m: float
    gyro_z_sign: float
    max_sample_gap_s: float
    previous: OdometryImu | None = None
    gyro_calibration: GyroZCalibration = GyroZCalibration()
    _overrun_pending: bool = field(default=False, init=False)

    def observe(self, sample: OdometryImu) -> HeadingIncrement:
        if sample.sensor_flags & SensorFlags.SAMPLE_OVERRUN:
            self._overrun_pending = True
            return HeadingIncrement(0.0, "sample_overrun", 0.0)
        previous = self.previous
        if previous is None:
            self.previous = sample
            self._overrun_pending = False
            return HeadingIncrement(0.0, "initial", 0.0)
        elapsed_s = (sample.sample_timestamp_us - previous.sample_timestamp_us) / 1e6
        if elapsed_s == 0:
            return HeadingIncrement(0.0, "duplicate", 0.0)
        self.previous = sample
        overrun_pending = self._overrun_pending
        self._overrun_pending = False
        if elapsed_s < 0:
            return HeadingIncrement(0.0, "device_time_reset", elapsed_s, True)
        gap = elapsed_s > self.max_sample_gap_s
        gyro_valid = (sample.sensor_flags & SensorFlags.IMU_VALID
                      and not sample.sensor_flags & SensorFlags.GYRO_SATURATED)
        # Bridge skipped samples with cumulative wheel yaw. The first good
        # gyro rate only describes its own sample, not the missing interval.
        if not gap and not overrun_pending and gyro_valid:
            return HeadingIncrement(self.gyro_z_sign * self.gyro_calibration.corrected_z_rad_s(sample) * elapsed_s,
                                    "gyro", elapsed_s)
        encoders = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
        if (sample.sensor_flags & encoders == encoders
                and previous.sensor_flags & encoders == encoders):
            left = (sample.left_encoder_count - previous.left_encoder_count) * self.left_m_per_count
            right = (sample.right_encoder_count - previous.right_encoder_count) * self.right_m_per_count
            return HeadingIncrement((right - left) / self.wheel_track_m,
                                    "encoder_gap" if gap else "encoder", elapsed_s, gap)
        return HeadingIncrement(0.0, "unrecoverable_gap" if gap else "unavailable",
                                elapsed_s, True)


@dataclass(slots=True)
class GyroTurnTracker:
    """Integrate a continuous device-time gyro run, bridging only an isolated missing sample."""

    gyro_z_sign: float
    gyro_calibration: GyroZCalibration
    previous: OdometryImu | None = None
    _last_stamp_us: int | None = None
    _missing_stamp_us: int | None = None

    def reset(self) -> None:
        self.previous = None
        self._last_stamp_us = None
        self._missing_stamp_us = None

    def observe(self, sample: OdometryImu) -> HeadingIncrement:
        stamp = sample.sample_timestamp_us
        last_stamp = self._last_stamp_us
        self._last_stamp_us = stamp
        if sample.sensor_flags & _GYRO_FAULTS or (last_stamp is not None and stamp < last_stamp):
            self.previous = None
            self._missing_stamp_us = None
            return HeadingIncrement(0.0, "contact_imu_gap", 0.0, True)
        if stamp == last_stamp:
            return HeadingIncrement(0.0, "duplicate", 0.0)

        previous = self.previous
        valid = bool(sample.sensor_flags & SensorFlags.IMU_VALID)
        if previous is None:
            if valid:
                self.previous = sample
                return HeadingIncrement(0.0, "initial", 0.0)
            return HeadingIncrement(0.0, "contact_imu_gap", 0.0, True)
        elapsed_us = stamp - previous.sample_timestamp_us
        elapsed_s = elapsed_us / 1e6
        missing_stamp = self._missing_stamp_us
        if not valid:
            if missing_stamp is None and 0 < elapsed_us <= _IMU_PERIOD_US:
                self._missing_stamp_us = stamp
                return HeadingIncrement(0.0, "contact_imu_pending", elapsed_s)
            self.previous = None
            self._missing_stamp_us = None
            return HeadingIncrement(0.0, "contact_imu_gap", elapsed_s, True)

        self.previous = sample
        self._missing_stamp_us = None
        if not 0 < elapsed_us <= 2 * _IMU_PERIOD_US:
            return HeadingIncrement(0.0, "contact_imu_gap", elapsed_s, True)
        rate = self.gyro_calibration.corrected_z_rad_s(sample)
        if missing_stamp is None and elapsed_us > _IMU_PERIOD_US:
            missing_stamp = previous.sample_timestamp_us + _IMU_PERIOD_US
        integral = rate * elapsed_us
        source = "contact_gyro"
        if missing_stamp is not None:
            missing_us = missing_stamp - previous.sample_timestamp_us
            previous_rate = self.gyro_calibration.corrected_z_rad_s(previous)
            integral += (previous_rate - rate) * (1 - missing_us / elapsed_us) * missing_us
            source = "contact_gyro_interpolated"
        return HeadingIncrement(self.gyro_z_sign * integral / 1e6, source, elapsed_s)
