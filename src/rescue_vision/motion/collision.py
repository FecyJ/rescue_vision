"""Command/encoder disagreement evidence; recovery belongs to the task layer."""
from __future__ import annotations

import math
from dataclasses import dataclass

from rescue_vision.motion.protocol import OdometryImu, SensorFlags


@dataclass(frozen=True, slots=True)
class CollisionRecoveryConfig:
    enabled: bool = True
    min_command_speed_m_s: float = 0.12
    max_feedback_ratio: float = 0.25
    confirmation_time_s: float = 0.12
    command_grace_time_s: float = 0.40
    command_change_speed_m_s: float = 0.12
    min_deficit_m: float = 0.015
    retreat_distance_m: float = 0.20
    retreat_speed_m_s: float = 0.50
    recovery_timeout_s: float = 1.8

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"collision_recovery.enabled must be boolean, got {self.enabled!r}")
        for name in self.__dataclass_fields__:
            if name == "enabled":
                continue
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"collision_recovery.{name} must be finite and positive, got {value!r}")
        if self.max_feedback_ratio >= 1:
            raise ValueError(f"collision_recovery.max_feedback_ratio must be < 1, got {self.max_feedback_ratio!r}")


@dataclass(frozen=True, slots=True)
class CollisionEvidence:
    timestamp_ns: int
    wheel: str
    commanded_speed_m_s: float
    measured_speed_m_s: float
    duration_s: float
    deficit_m: float

    def diagnostic(self) -> str:
        return (f"wheel={self.wheel},command_m_s={self.commanded_speed_m_s:.3f},"
                f"encoder_m_s={self.measured_speed_m_s:.3f},"
                f"mismatch_s={self.duration_s:.3f},deficit_mm={self.deficit_m * 1000:.1f}")


class CollisionDetector:
    """Count only advancing, valid device samples, never control-loop polls."""

    def __init__(self, config: CollisionRecoveryConfig, *, max_sample_gap_s: float) -> None:
        self.config = config
        self.max_sample_gap_s = max_sample_gap_s
        self._previous: OdometryImu | None = None
        self._directions = [0, 0]
        self._command_times_s = [0.0, 0.0]
        self._command_since_ns = [0, 0]
        self._mismatch_since_ns = [0, 0]
        self._mismatch_times_s = [0.0, 0.0]
        self._deficits_m = [0.0, 0.0]
        self._reference_targets_m_s = [0.0, 0.0]

    def reset(self) -> None:
        self._directions = [0, 0]
        self._command_times_s = [0.0, 0.0]
        self._command_since_ns = [0, 0]
        self._mismatch_since_ns = [0, 0]
        self._mismatch_times_s = [0.0, 0.0]
        self._deficits_m = [0.0, 0.0]
        self._reference_targets_m_s = [0.0, 0.0]

    def observe(
        self, sample: OdometryImu, *, commanded_speeds_m_s: tuple[float, float],
        target_speeds_m_s: tuple[float, float],
        measured_speeds_m_s: tuple[float | None, float | None], enabled: bool,
    ) -> CollisionEvidence | None:
        previous, self._previous = self._previous, sample
        flags = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
        valid = (sample.sensor_flags & flags == flags
                 and not sample.sensor_flags & SensorFlags.SAMPLE_OVERRUN)
        dt_s = (0.0 if previous is None else
                (sample.sample_timestamp_us - previous.sample_timestamp_us) / 1e6)
        host_dt_s = (0.0 if previous is None else
                     (sample.received_timestamp_ns - previous.received_timestamp_ns) / 1e9)
        if (not self.config.enabled or not enabled or not valid or previous is None
                or previous.sensor_flags & flags != flags
                or not 0 < dt_s <= self.max_sample_gap_s
                or not 0 <= host_dt_s <= self.max_sample_gap_s):
            self.reset()
            return None
        for index, (command, target, measured) in enumerate(zip(
                commanded_speeds_m_s, target_speeds_m_s, measured_speeds_m_s)):
            direction = (0 if abs(command) < self.config.min_command_speed_m_s
                         else 1 if command > 0 else -1)
            # The wheel command is still ramping during intentional braking.
            # Its old nonzero value cannot prove an impact against a zero or
            # reversed target. Same-sign slowdowns/restarts also need a fresh
            # motor response window, even when the command never crosses zero.
            if direction * target < self.config.min_command_speed_m_s:
                direction = 0
            target_changed = abs(target - self._reference_targets_m_s[index]) >= self.config.command_change_speed_m_s
            if (direction != self._directions[index] or direction == 0
                    or measured is None or target_changed):
                self._directions[index] = direction
                self._reference_targets_m_s[index] = target
                self._command_times_s[index] = 0.0
                self._command_since_ns[index] = sample.received_timestamp_ns
                self._mismatch_times_s[index] = self._deficits_m[index] = 0.0
                continue
            self._command_times_s[index] += dt_s
            if (self._command_times_s[index] < self.config.command_grace_time_s
                    or (sample.received_timestamp_ns - self._command_since_ns[index]) / 1e9
                        < self.config.command_grace_time_s):
                continue
            # Signed progress catches a wheel driven backwards by impact as
            # well as a wheel that still creeps instead of becoming motionless.
            progress = direction * measured
            if progress >= abs(command) * self.config.max_feedback_ratio:
                self._mismatch_times_s[index] = self._deficits_m[index] = 0.0
                continue
            if self._mismatch_times_s[index] == 0:
                self._mismatch_since_ns[index] = sample.received_timestamp_ns
            self._mismatch_times_s[index] += dt_s
            self._deficits_m[index] += (abs(command) - progress) * dt_s
            if (self._mismatch_times_s[index] + 1e-9 >= self.config.confirmation_time_s
                    and (sample.received_timestamp_ns - self._mismatch_since_ns[index]) / 1e9
                        + 1e-9 >= self.config.confirmation_time_s
                    and self._deficits_m[index] + 1e-9 >= self.config.min_deficit_m):
                evidence = CollisionEvidence(sample.received_timestamp_ns,
                    "left" if index == 0 else "right", command, measured,
                    self._mismatch_times_s[index], self._deficits_m[index])
                self.reset()
                return evidence
        return None
