"""Observe possible vehicle contact independently of collision recovery."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

from rescue_vision.motion.collision import CollisionEvidence
from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.protocol import OdometryImu, SensorFlags


# Initial screening values from the 2026-11-25 device-time telemetry replay.
_WINDOWS = ((120_000, math.radians(12)), (300_000, math.radians(15)))
_MAX_SAMPLE_GAP_US = 30_000  # Nominal period 10 ms, replayed gaps up to 20 ms.
_EPISODE_GAP_NS = 400_000_000
_VISUAL_SKEW_NS = 300_000_000
_DISPLAY_NS = 1_500_000_000
_REQUIRED = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID
_INVALID = SensorFlags.SAMPLE_OVERRUN | SensorFlags.GYRO_SATURATED


@dataclass(frozen=True, slots=True)
class ContactYaw:
    start_ns: int
    window_us: int
    gyro_rad: float
    wheel_rad: float

    @property
    def difference_rad(self) -> float:
        return self.gyro_rad - self.wheel_rad


@dataclass(frozen=True, slots=True)
class ContactObservation:
    event_ns: int
    first_sample_ns: int
    last_evidence_ns: int
    yaw: ContactYaw | None
    blockage: CollisionEvidence | None
    opponent_capture_ns: int | None = None
    opponent_published_ns: int | None = None

    @property
    def level(self) -> str:
        return "opponent_near" if self.opponent_capture_ns is not None else "suspected"

    def diagnostic(self) -> str:
        details = (
            f"level={self.level} event_ns={self.event_ns} evidence_since_ns={self.first_sample_ns} "
            f"evidence_ns={self.last_evidence_ns} opponent_capture_ns={self.opponent_capture_ns} "
            f"opponent_published_ns={self.opponent_published_ns}"
        )
        if self.yaw is not None:
            details += (
                f" window_ms={self.yaw.window_us / 1000:g}"
                f" yaw_residual_deg={math.degrees(self.yaw.difference_rad):+.1f}"
                f" gyro_deg={math.degrees(self.yaw.gyro_rad):+.1f}"
                f" wheel_deg={math.degrees(self.yaw.wheel_rad):+.1f}"
            )
        if self.blockage is not None:
            details += " " + self.blockage.diagnostic()
        return details

    def preview_lines(self) -> tuple[str, ...]:
        title = "CONTACT LIKELY" if self.opponent_capture_ns is not None else "CONTACT SUSPECTED"
        lines = [title]
        if self.yaw is not None:
            lines.append(f"Yaw delta {abs(math.degrees(self.yaw.difference_rad)):.1f} deg / {self.yaw.window_us / 1000:g} ms")
        if self.blockage is not None:
            lines.append(f"{self.blockage.wheel.capitalize()} wheel obstructed")
        return tuple(lines)


class VehicleContactMonitor:
    """Compare independent yaw measurements and associate nearby visual evidence by capture time."""

    def __init__(self, *, left_m_per_count: float, right_m_per_count: float,
                 wheel_track_m: float, gyro_z_sign: float, gyro_calibration: GyroZCalibration) -> None:
        self.left_rad_per_count = left_m_per_count / wheel_track_m
        self.right_rad_per_count = right_m_per_count / wheel_track_m
        self.gyro_z_sign = gyro_z_sign
        self.gyro_calibration = gyro_calibration
        self._samples: deque[tuple[OdometryImu, float]] = deque()
        self._latest: ContactObservation | None = None
        self._near_opponent_times_ns: tuple[int, int] | None = None

    def _yaw_evidence(self, sample: OdometryImu) -> ContactYaw | None:
        samples = self._samples
        if sample.sensor_flags & _REQUIRED != _REQUIRED or sample.sensor_flags & _INVALID:
            samples.clear()
            return None
        gyro_integral = 0.0
        stamp = sample.sample_timestamp_us
        if samples:
            previous, gyro_integral = samples[-1]
            elapsed_us = stamp - previous.sample_timestamp_us
            if elapsed_us == 0:
                return None
            if not 0 < elapsed_us <= _MAX_SAMPLE_GAP_US:
                samples.clear()
                gyro_integral = 0.0
            else:
                gyro_integral += (
                    self.gyro_z_sign * self.gyro_calibration.corrected_z_rad_s(sample) * elapsed_us / 1e6
                )
        samples.append((sample, gyro_integral))
        oldest_us = stamp - _WINDOWS[-1][0]
        while len(samples) > 1 and samples[1][0].sample_timestamp_us <= oldest_us:
            samples.popleft()
        for window_us, threshold_rad in _WINDOWS:
            cutoff_us = stamp - window_us
            for first, first_integral in reversed(samples):
                if first.sample_timestamp_us > cutoff_us:
                    continue
                wheel_rad = ((sample.right_encoder_count - first.right_encoder_count) * self.right_rad_per_count
                             - (sample.left_encoder_count - first.left_encoder_count) * self.left_rad_per_count)
                gyro_rad = gyro_integral - first_integral
                residual_rad = gyro_rad - wheel_rad
                elapsed_us = stamp - first.sample_timestamp_us
                if abs(residual_rad) >= threshold_rad * elapsed_us / window_us:
                    return ContactYaw(first.received_timestamp_ns, elapsed_us, gyro_rad, wheel_rad)
                break
        return None

    def observe(self, sample: OdometryImu, *, blockage: CollisionEvidence | None = None,
                enabled: bool = True) -> ContactYaw | None:
        if not enabled:
            self._samples.clear()
            return None
        yaw = self._yaw_evidence(sample)
        if yaw is None and blockage is None:
            return None
        now_ns = sample.received_timestamp_ns
        first_ns = yaw.start_ns if yaw is not None else now_ns
        if blockage is not None:
            first_ns = min(first_ns, now_ns - round(blockage.duration_s * 1e9))
        previous = self._latest
        if previous is None or now_ns - previous.last_evidence_ns > _EPISODE_GAP_NS:
            self._latest = ContactObservation(now_ns, first_ns, now_ns, yaw, blockage)
        else:
            self._latest = replace(
                previous, first_sample_ns=min(previous.first_sample_ns, first_ns), last_evidence_ns=now_ns,
                yaw=yaw or previous.yaw, blockage=blockage or previous.blockage,
            )
        self._associate_opponent()
        return yaw

    def observe_near_opponent(self, *, captured_ns: int, published_ns: int) -> None:
        self._near_opponent_times_ns = captured_ns, published_ns
        self._associate_opponent()

    def _associate_opponent(self) -> None:
        event, times = self._latest, self._near_opponent_times_ns
        if event is None or event.opponent_capture_ns is not None or times is None:
            return
        captured_ns, published_ns = times
        if event.first_sample_ns - _VISUAL_SKEW_NS <= captured_ns <= event.last_evidence_ns + _VISUAL_SKEW_NS:
            self._latest = replace(event, opponent_capture_ns=captured_ns, opponent_published_ns=published_ns)

    def latest(self, now_ns: int) -> ContactObservation | None:
        event = self._latest
        return event if event is not None and 0 <= now_ns - event.last_evidence_ns <= _DISPLAY_NS else None
