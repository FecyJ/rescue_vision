"""Device-time gyro increments and recoverable encoder yaw across telemetry gaps."""
from __future__ import annotations

from dataclasses import dataclass, field

from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.protocol import OdometryImu, SensorFlags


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
