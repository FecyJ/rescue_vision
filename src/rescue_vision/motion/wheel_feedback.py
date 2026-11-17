"""Bounded motion feedback during encoder or IMU validity flicker."""
from __future__ import annotations

from dataclasses import dataclass

from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.protocol import OdometryImu, SensorFlags


@dataclass(slots=True)
class WheelFeedbackWindow:
    left_m_per_count: float
    right_m_per_count: float
    max_age_ns: int
    latest: OdometryImu | None = None
    previous_valid: OdometryImu | None = None
    speeds_m_s: tuple[float | None, float | None] = (None, None)
    measured_timestamp_ns: int | None = None
    imu_timestamp_ns: int | None = None
    sample_advancing: bool = False
    gyro_calibration: GyroZCalibration = GyroZCalibration()

    def observe(self, sample: OdometryImu) -> None:
        previous = self.latest
        self.sample_advancing = (previous is None or
                                 sample.sample_timestamp_us > previous.sample_timestamp_us)
        self.latest = sample
        if not self.sample_advancing:
            self.previous_valid = None
            self.measured_timestamp_ns = None
            self.imu_timestamp_ns = None
            self.speeds_m_s = (None, None)
            return
        if (sample.sensor_flags & SensorFlags.IMU_VALID
                and not sample.sensor_flags & SensorFlags.GYRO_SATURATED):
            self.imu_timestamp_ns = sample.received_timestamp_ns
        encoder_flags = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
        if sample.sensor_flags & encoder_flags != encoder_flags:
            return
        valid = self.previous_valid
        self.previous_valid = sample
        if valid is None:
            return
        if sample.received_timestamp_ns - valid.received_timestamp_ns > self.max_age_ns:
            return
        elapsed_s = (sample.sample_timestamp_us - valid.sample_timestamp_us) / 1e6
        self.speeds_m_s = (
            (sample.left_encoder_count - valid.left_encoder_count) * self.left_m_per_count / elapsed_s,
            (sample.right_encoder_count - valid.right_encoder_count) * self.right_m_per_count / elapsed_s,
        )
        self.measured_timestamp_ns = sample.received_timestamp_ns

    def usable(self, timestamp_ns: int) -> bool:
        sample = self.latest
        return (sample is not None and self.sample_advancing
                and not bool(sample.sensor_flags & SensorFlags.GYRO_SATURATED)
                and self.imu_timestamp_ns is not None
                and self.measured_timestamp_ns is not None
                and 0 <= timestamp_ns - sample.received_timestamp_ns <= self.max_age_ns
                and 0 <= timestamp_ns - self.measured_timestamp_ns <= self.max_age_ns
                and 0 <= timestamp_ns - self.imu_timestamp_ns <= self.max_age_ns)

    def angular_velocity_rad_s(
        self, timestamp_ns: int, *, wheel_track_m: float, gyro_z_sign: float,
    ) -> float | None:
        """Use valid gyro, or wheel yaw during bounded IMU loss; never stop evidence."""
        if not self.usable(timestamp_ns):
            return None
        sample = self.latest
        assert sample is not None
        if sample.sensor_flags & SensorFlags.IMU_VALID:
            return gyro_z_sign * self.gyro_calibration.corrected_z_rad_s(sample)
        left, right = self.speeds_m_s
        assert left is not None and right is not None
        return (right - left) / wheel_track_m

    def diagnostic(self, timestamp_ns: int) -> str:
        age_ms = (None if self.measured_timestamp_ns is None else
                  (timestamp_ns - self.measured_timestamp_ns) / 1e6)
        imu_age_ms = (None if self.imu_timestamp_ns is None else
                      (timestamp_ns - self.imu_timestamp_ns) / 1e6)
        return (f"wheel_feedback_age_ms={age_ms} imu_feedback_age_ms={imu_age_ms} "
                f"sample_advancing={self.sample_advancing}")
