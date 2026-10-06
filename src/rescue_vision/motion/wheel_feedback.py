"""Bounded use of measured wheel feedback during encoder validity flicker."""
from __future__ import annotations

from dataclasses import dataclass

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
    sample_advancing: bool = False

    def observe(self, sample: OdometryImu) -> None:
        previous = self.latest
        self.sample_advancing = (previous is None or
                                 sample.sample_timestamp_us > previous.sample_timestamp_us)
        self.latest = sample
        if not self.sample_advancing:
            self.previous_valid = None
            self.measured_timestamp_ns = None
            self.speeds_m_s = (None, None)
            return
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
                and bool(sample.sensor_flags & SensorFlags.IMU_VALID)
                and self.measured_timestamp_ns is not None
                and 0 <= timestamp_ns - sample.received_timestamp_ns <= self.max_age_ns
                and 0 <= timestamp_ns - self.measured_timestamp_ns <= self.max_age_ns)

    def diagnostic(self, timestamp_ns: int) -> str:
        age_ms = (None if self.measured_timestamp_ns is None else
                  (timestamp_ns - self.measured_timestamp_ns) / 1e6)
        return f"wheel_feedback_age_ms={age_ms} sample_advancing={self.sample_advancing}"
