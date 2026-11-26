"""Observe possible vehicle contact independently of collision recovery."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

from rescue_vision.motion.collision import CollisionEvidence
from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.heading import GyroTurnTracker, HeadingIncrement
from rescue_vision.motion.protocol import OdometryImu, SensorFlags


# Initial screening values from the 2026-11-25 device-time telemetry replay.
_WINDOWS = ((120_000, math.radians(12)), (300_000, math.radians(15)))
_EPISODE_GAP_NS = 400_000_000
_VISUAL_SKEW_NS = 300_000_000
_DISPLAY_NS = 1_500_000_000
_ENCODERS = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID


@dataclass(frozen=True, slots=True)
class ContactYaw:
    start_ns: int
    window_us: int
    gyro_rad: float
    wheel_rad: float

    @property
    def difference_rad(self) -> float:
        return self.gyro_rad - self.wheel_rad


class ContactHeadingTracker:
    """Replace ordinary heading increments only within a gyro-evidenced contact."""

    def __init__(self, gyro_z_sign: float, gyro_calibration: GyroZCalibration) -> None:
        self._gyro = GyroTurnTracker(gyro_z_sign, gyro_calibration)
        # At 100 Hz, 64 distinct samples cover the longest 300 ms evidence window.
        self._applied: deque[tuple[int, float]] = deque(maxlen=64)
        self._last_evidence_us: int | None = None
        self._anchor_ns = 0
        self._pending = False
        self._gap_reported = False

    def anchor(self, timestamp_ns: int) -> None:
        if timestamp_ns == self._anchor_ns:
            return
        self._anchor_ns = timestamp_ns
        self._applied.clear()
        self._gap_reported = False

    def _end_contact(self) -> None:
        self._last_evidence_us = None
        self._gyro.reset()
        self._pending = self._gap_reported = False

    def observe(self, sample: OdometryImu, ordinary: HeadingIncrement,
                yaw: ContactYaw | None, *, enabled: bool = True) -> HeadingIncrement:
        if not enabled:
            self._end_contact()
            self._applied.clear()
            return ordinary

        stamp_us = sample.sample_timestamp_us
        last = self._last_evidence_us
        increment = ordinary
        if last is not None:
            if yaw is not None:
                self._last_evidence_us = stamp_us
            gyro = self._gyro.observe(sample)
            if gyro.source == "duplicate":
                return gyro
            expired = yaw is None and stamp_us - last > _EPISODE_GAP_NS // 1000
            if not expired or self._pending or gyro.requires_visual_correction:
                increment = gyro
            self._pending = increment.source == "contact_imu_pending"
            if gyro.requires_visual_correction:
                increment = replace(gyro, requires_visual_correction=not self._gap_reported)
                self._gap_reported = True
            if expired and not self._pending:
                self._end_contact()
        elif (yaw is not None and yaw.start_ns >= self._anchor_ns and self._applied
              and self._applied[0][0] <= yaw.start_ns):
            turn_already_applied = sum(delta for stamp, delta in self._applied if stamp > yaw.start_ns)
            self._last_evidence_us = stamp_us
            self._gyro.observe(sample)
            increment = HeadingIncrement(yaw.gyro_rad - turn_already_applied,
                                         "contact_gyro", ordinary.elapsed_s)

        if increment.source not in {"duplicate", "sample_overrun"}:
            self._applied.append((sample.received_timestamp_ns, increment.delta_rad))
        return increment


@dataclass(slots=True)
class SevereYawMonitor:
    """Confirm persistent heading error against the current committed forward action."""

    _start_us: int | None = None
    _previous_us: int | None = None
    _start_error_rad: float = 0.0

    def reset(self) -> None:
        self._start_us = self._previous_us = None

    def observe(self, sample_us: int, error_rad: float) -> bool:
        previous = self._previous_us
        if sample_us == previous:
            return False
        if previous is not None and not 0 < sample_us - previous <= 30_000:
            self.reset()
        self._previous_us = sample_us
        if error_rad < math.radians(35):
            self._start_us = None
            return False
        if self._start_us is None:
            self._start_us = sample_us
            self._start_error_rad = error_rad
            return False
        return (sample_us - self._start_us >= 120_000
                and error_rad >= self._start_error_rad - math.radians(5))


@dataclass(frozen=True, slots=True)
class _YawSample:
    odometry: OdometryImu
    gyro_rad: float
    run: int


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
                 wheel_track_m: float, gyro_z_sign: float, gyro_calibration: GyroZCalibration,
                 gyro_history_ns: int = 0) -> None:
        self.left_rad_per_count = left_m_per_count / wheel_track_m
        self.right_rad_per_count = right_m_per_count / wheel_track_m
        self.gyro_z_sign = gyro_z_sign
        self.gyro_calibration = gyro_calibration
        self._gyro_history_ns = gyro_history_ns
        self._samples: deque[_YawSample] = deque()
        self._gyro_run = 0
        self._gyro = GyroTurnTracker(gyro_z_sign, gyro_calibration)
        self._latest: ContactObservation | None = None
        self._near_opponent_times_ns: tuple[int, int] | None = None

    def _end_gyro_run(self) -> None:
        self._gyro_run += 1

    def _record_gyro_yaw(self, sample: OdometryImu) -> _YawSample | None:
        if sample.sensor_flags & _ENCODERS != _ENCODERS:
            self._end_gyro_run()
            self._gyro.reset()
            return None
        increment = self._gyro.observe(sample)
        if increment.requires_visual_correction:
            self._end_gyro_run()
        if increment.source == "duplicate" or self._gyro.previous is not sample:
            return None
        previous = self._samples[-1] if self._samples and self._samples[-1].run == self._gyro_run else None
        gyro_rad = 0.0 if previous is None else previous.gyro_rad + increment.delta_rad
        current = _YawSample(sample, gyro_rad, self._gyro_run)
        self._samples.append(current)
        return current

    def _trim_gyro_history(self, sample: OdometryImu) -> None:
        samples = self._samples
        cutoff_ns = sample.received_timestamp_ns - self._gyro_history_ns
        oldest_us = sample.sample_timestamp_us - _WINDOWS[-1][0]
        while len(samples) > 1:
            second = samples[1]
            if second.odometry.received_timestamp_ns > cutoff_ns:
                break
            if second.run == self._gyro_run and second.odometry.sample_timestamp_us > oldest_us:
                break
            samples.popleft()

    def _gyro_at(self, timestamp_ns: int) -> tuple[int, float] | None:
        following = None
        for point in reversed(self._samples):
            stamp = point.odometry.received_timestamp_ns
            if timestamp_ns == stamp:
                return point.run, point.gyro_rad
            if timestamp_ns > stamp:
                if following is None or following.run != point.run:
                    return None
                fraction = (timestamp_ns - stamp) / (following.odometry.received_timestamp_ns - stamp)
                return point.run, point.gyro_rad + fraction * (following.gyro_rad - point.gyro_rad)
            following = point
        return None

    def gyro_turn_between(self, start_ns: int, end_ns: int) -> float | None:
        """Read capture-time relative yaw without any encoder-derived increments."""
        start, end = self._gyro_at(start_ns), self._gyro_at(end_ns)
        return end[1] - start[1] if start is not None and end is not None and start[0] == end[0] else None

    def _yaw_evidence(self, current: _YawSample) -> ContactYaw | None:
        sample = current.odometry
        stamp = sample.sample_timestamp_us
        for window_us, threshold_rad in _WINDOWS:
            cutoff_us = stamp - window_us
            for point in reversed(self._samples):
                if point.run != current.run:
                    break
                first = point.odometry
                if first.sample_timestamp_us > cutoff_us:
                    continue
                wheel_rad = ((sample.right_encoder_count - first.right_encoder_count) * self.right_rad_per_count
                             - (sample.left_encoder_count - first.left_encoder_count) * self.left_rad_per_count)
                gyro_rad = current.gyro_rad - point.gyro_rad
                residual_rad = gyro_rad - wheel_rad
                elapsed_us = stamp - first.sample_timestamp_us
                if abs(residual_rad) >= threshold_rad * elapsed_us / window_us:
                    return ContactYaw(first.received_timestamp_ns, elapsed_us, gyro_rad, wheel_rad)
                break
        return None

    def observe(self, sample: OdometryImu, *, blockage: CollisionEvidence | None = None,
                enabled: bool = True) -> ContactYaw | None:
        if not enabled:
            self._end_gyro_run()
            self._gyro.reset()
            self._trim_gyro_history(sample)
            return None
        current = self._record_gyro_yaw(sample)
        self._trim_gyro_history(sample)
        yaw = None if current is None else self._yaw_evidence(current)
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
