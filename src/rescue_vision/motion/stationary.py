"""Continuous encoder/IMU evidence, independent of application state changes."""
from __future__ import annotations

import math
from dataclasses import dataclass

from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.protocol import OdometryImu, SensorFlags

_MAX_SENSOR_INVALID_SAMPLES = 2


@dataclass(frozen=True, slots=True)
class _StationaryReset:
    reason: str
    stationary_since_ns: int
    sample: OdometryImu
    previous_sample: OdometryImu | None
    encoder_delta_counts: tuple[int, int]
    motion_pending_since_ns: int | None
    motion_pending_samples: int
    sensor_invalid_samples: int


class StationaryMotionEvidence:
    """Host monotonic ns are compared to camera capture ns; device time checks continuity."""

    def __init__(
        self,
        *,
        max_gap_ns: int,
        max_gyro_rad_s: float,
        exit_gyro_rad_s: float | None = None,
        motion_confirm_ns: int = 80_000_000,
        encoder_tolerance_counts: int = 0,
        gyro_calibration: GyroZCalibration = GyroZCalibration(),
    ):
        if isinstance(max_gap_ns, bool) or not isinstance(max_gap_ns, int) or max_gap_ns <= 0:
            raise ValueError(f"Invalid max_gap_ns={max_gap_ns!r}")
        if (isinstance(max_gyro_rad_s, bool) or not isinstance(max_gyro_rad_s, (int, float))
                or not math.isfinite(max_gyro_rad_s) or max_gyro_rad_s <= 0):
            raise ValueError(f"Invalid max_gyro_rad_s={max_gyro_rad_s!r}")
        if exit_gyro_rad_s is None:
            exit_gyro_rad_s = max(max_gyro_rad_s * 2.0, max_gyro_rad_s + 0.01)
        if (isinstance(exit_gyro_rad_s, bool) or not isinstance(exit_gyro_rad_s, (int, float))
                or not math.isfinite(exit_gyro_rad_s) or exit_gyro_rad_s < max_gyro_rad_s):
            raise ValueError(
                "Invalid exit_gyro_rad_s="
                f"{exit_gyro_rad_s!r}; it must be finite and >= max_gyro_rad_s."
            )
        if (isinstance(motion_confirm_ns, bool) or not isinstance(motion_confirm_ns, int)
                or motion_confirm_ns <= 0):
            raise ValueError(f"Invalid motion_confirm_ns={motion_confirm_ns!r}")
        if (isinstance(encoder_tolerance_counts, bool)
                or not isinstance(encoder_tolerance_counts, int)
                or encoder_tolerance_counts < 0):
            raise ValueError(
                f"Invalid encoder_tolerance_counts={encoder_tolerance_counts!r}"
            )
        self.max_gap_ns = max_gap_ns
        self.max_gyro_rad_s = max_gyro_rad_s
        self.exit_gyro_rad_s = exit_gyro_rad_s
        self.motion_confirm_ns = motion_confirm_ns
        self.encoder_tolerance_counts = encoder_tolerance_counts
        self.gyro_calibration = gyro_calibration
        self.latest: OdometryImu | None = None
        self.since_ns: int | None = None
        self.invalid_reason = "no_sample"
        self._stationary_reference_counts: tuple[int, int] | None = None
        self._motion_pending_since_ns: int | None = None
        self._motion_pending_reason: str | None = None
        self._motion_pending_samples = 0
        self._needs_continuous_sample = False
        self._sensor_invalid_samples = 0
        self._duplicate_pending = False
        self._reset_count = 0
        self._last_reset: _StationaryReset | None = None

    def _data_valid(self, sample: OdometryImu) -> bool:
        required = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID
        return (sample.sensor_flags & required == required
                and not sample.sensor_flags & (SensorFlags.SAMPLE_OVERRUN | SensorFlags.GYRO_SATURATED)
                and math.isfinite(sample.gyro_z_rad_s))

    @staticmethod
    def _encoder_counts(sample: OdometryImu) -> tuple[int, int]:
        return sample.left_encoder_count, sample.right_encoder_count

    def _encoder_delta(self, sample: OdometryImu) -> tuple[int, int]:
        if self._stationary_reference_counts is None:
            return (0, 0)
        return tuple(
            current - reference
            for current, reference in zip(
                self._encoder_counts(sample), self._stationary_reference_counts
            )
        )

    def _clear_motion_pending(self) -> None:
        self._motion_pending_since_ns = None
        self._motion_pending_reason = None
        self._motion_pending_samples = 0

    def _motion_reason(self, sample: OdometryImu) -> str | None:
        if (sample.sensor_flags & SensorFlags.IMU_VALID
                and abs(self.gyro_calibration.corrected_z_rad_s(sample)) >= self.exit_gyro_rad_s):
            return "rotation"
        flags = (SensorFlags.LEFT_ENCODER_VALID, SensorFlags.RIGHT_ENCODER_VALID)
        if any(sample.sensor_flags & flag and abs(delta) > self.encoder_tolerance_counts
               for flag, delta in zip(flags, self._encoder_delta(sample))):
            return "encoder_motion"
        return None

    def _invalidate(self, reason: str, previous: OdometryImu | None) -> None:
        # Retain the triggering sample before recovery clears its context.
        # Subsequent bad/recovery samples must not replace the original cause.
        if self.since_ns is not None:
            assert self.latest is not None
            self._reset_count += 1
            self._last_reset = _StationaryReset(
                reason, self.since_ns, self.latest, previous,
                self._encoder_delta(self.latest),
                self._motion_pending_since_ns, self._motion_pending_samples,
                self._sensor_invalid_samples,
            )
        self.invalid_reason = reason
        self.since_ns = None
        self._stationary_reference_counts = None
        self._clear_motion_pending()
        self._needs_continuous_sample = True
        self._sensor_invalid_samples = 0
        self._duplicate_pending = False

    def observe(self, sample: OdometryImu) -> None:
        if not isinstance(sample, OdometryImu):
            raise TypeError("sample must be OdometryImu")
        previous = self.latest
        self.latest = sample
        encoders = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
        imu_invalid = not sample.sensor_flags & SensorFlags.IMU_VALID
        sensor_invalid = imu_invalid or sample.sensor_flags & encoders != encoders
        recovering = self._sensor_invalid_samples > 0 or self._duplicate_pending
        if sample.sensor_flags & (SensorFlags.SAMPLE_OVERRUN | SensorFlags.GYRO_SATURATED):
            self._invalidate("sensor_invalid" if sensor_invalid else "sample_overrun_or_gyro_saturated", previous)
            return
        elif not imu_invalid and not math.isfinite(sample.gyro_z_rad_s):
            self._invalidate("rotation", previous)
            return
        elif previous is None:
            if sensor_invalid:
                self._invalidate("sensor_invalid", previous)
                return
            self.invalid_reason = "first_sample"
            self._clear_motion_pending()
            self._stationary_reference_counts = None
            self.since_ns = None
            self._needs_continuous_sample = False
            return
        elif not self._data_valid(previous) and self._sensor_invalid_samples == 0:
            self._invalidate("previous_sample_invalid", previous)
            return
        elif not 0 <= sample.received_timestamp_ns - previous.received_timestamp_ns <= self.max_gap_ns:
            self._invalidate("host_sample_gap", previous)
            return
        elif sample.sample_timestamp_us < previous.sample_timestamp_us:
            self._invalidate("duplicate_or_reversed_device_sample", previous)
            return
        elif (sample.sample_timestamp_us - previous.sample_timestamp_us) * 1000 > self.max_gap_ns:
            self._invalidate("device_sample_gap", previous)
            return

        motion_reason = self._motion_reason(sample)
        if sample.sample_timestamp_us == previous.sample_timestamp_us:
            if motion_reason is not None:
                self._invalidate(motion_reason, previous)
            else:
                # A duplicate is not another sample or proof of freshness.
                self.latest = previous
                self._duplicate_pending = True
                self.invalid_reason = "duplicate_sample_pending"
            return
        self._duplicate_pending = False

        if sensor_invalid:
            self._sensor_invalid_samples += 1
            if self.since_ns is None or self._sensor_invalid_samples > _MAX_SENSOR_INVALID_SAMPLES:
                self._invalidate("sensor_invalid", previous)
            elif motion_reason is not None:
                # Only fields whose valid bits are set provide motion evidence.
                self._invalidate(motion_reason, previous)
            else:
                # Preserve the established interval, but close the capture gate
                # until valid sensors confirm that it can be reused.
                self.invalid_reason = "sensor_invalid_pending"
            return
        if recovering and motion_reason is not None:
            # Motion across the blind interval invalidates its cached geometry.
            self._invalidate(motion_reason, previous)
            return
        self._sensor_invalid_samples = 0

        if self._needs_continuous_sample:
            # The first valid packet after a gap/duplicate/invalid packet is
            # only a continuity recovery point.  Do not use it to manufacture
            # a new stationary interval before another consecutive sample.
            self._needs_continuous_sample = False
            self._clear_motion_pending()
            self.since_ns = None
            self._stationary_reference_counts = self._encoder_counts(sample)
            self.invalid_reason = "continuity_recovered"
            return

        gyro_abs = abs(self.gyro_calibration.corrected_z_rad_s(sample))

        if motion_reason is not None:
            if self._motion_pending_since_ns is None:
                self._motion_pending_since_ns = sample.received_timestamp_ns
                self._motion_pending_reason = motion_reason
                self._motion_pending_samples = 0
            self._motion_pending_samples += 1
            pending_elapsed_ns = (
                sample.received_timestamp_ns - self._motion_pending_since_ns
            )
            # A clearly impossible-to-ignore angular rate remains an immediate
            # invalidation.  Smaller excursions must persist before discarding
            # the complete stationary interval.
            hard_rotation = gyro_abs >= max(
                self.exit_gyro_rad_s * 1.5,
                self.max_gyro_rad_s + 0.05,
            )
            if hard_rotation or pending_elapsed_ns >= self.motion_confirm_ns:
                self._invalidate(motion_reason, previous)
            else:
                self.invalid_reason = motion_reason
            return

        # The excursion ended before the debounce interval.  Keep the original
        # stationary start; capture_valid() remains closed while pending via
        # stationary_since(), but a one-sample jitter does not erase evidence.
        self._clear_motion_pending()
        if self.since_ns is None:
            if gyro_abs <= self.max_gyro_rad_s + self.gyro_calibration.stationary_noise_margin_rad_s:
                self.since_ns = sample.received_timestamp_ns
                self._stationary_reference_counts = self._encoder_counts(sample)
                self.invalid_reason = "continuous_stationary"
            else:
                self.invalid_reason = "waiting_stationary_threshold"
        else:
            self.invalid_reason = "continuous_stationary"

    def stationary_since(self, now_ns: int) -> int | None:
        if self.latest is None or not 0 <= now_ns-self.latest.received_timestamp_ns <= self.max_gap_ns:
            return None
        if self._motion_pending_since_ns is not None or self._sensor_invalid_samples or self._duplicate_pending:
            return None
        return self.since_ns

    def capture_valid(self, capture_ns: int, now_ns: int, *, max_age_ns: int) -> bool:
        since = self.stationary_since(now_ns)
        return (since is not None and self.latest is not None
                and since <= capture_ns <= self.latest.received_timestamp_ns
                and 0 <= now_ns-capture_ns <= max_age_ns)

    def diagnostic(self, now_ns: int) -> str:
        effective_since = self.stationary_since(now_ns)
        since = "none" if effective_since is None else f"{effective_since/1e6:.1f}"
        age = "none" if self.latest is None else f"{(now_ns-self.latest.received_timestamp_ns)/1e6:.1f}"
        gyro = ("none" if self.latest is None else
                f"{self.gyro_calibration.corrected_z_rad_s(self.latest):.4f}")
        reason = self.invalid_reason
        if self.latest is not None and not 0 <= now_ns-self.latest.received_timestamp_ns <= self.max_gap_ns:
            reason = "telemetry_age_invalid"
        pending = self._motion_pending_since_ns is not None
        pending_age = (
            "none"
            if self._motion_pending_since_ns is None
            else f"{(now_ns-self._motion_pending_since_ns)/1e6:.1f}"
        )
        delta = self._encoder_delta(self.latest) if self.latest is not None else (0, 0)
        retained_since = "none" if self.since_ns is None else f"{self.since_ns/1e6:.1f}"
        return (
            f"stationary_since_ms={since} motion_age_ms={age} gyro_z_rad_s={gyro} "
            f"gyro_bias_rad_s={self.gyro_calibration.bias_rad_s:g} "
            f"gyro_noise_std_rad_s={self.gyro_calibration.noise_std_rad_s:g} "
            f"gyro_enter_rad_s={self.max_gyro_rad_s + self.gyro_calibration.stationary_noise_margin_rad_s:g} "
            f"stationary_reason={reason} motion_pending={int(pending)} "
            f"motion_pending_ms={pending_age} motion_pending_samples={self._motion_pending_samples} "
            f"encoder_delta_counts={delta[0]},{delta[1]} "
            f"sensor_invalid_samples={self._sensor_invalid_samples} sensor_invalid_limit={_MAX_SENSOR_INVALID_SAMPLES} "
            f"duplicate_pending={int(self._duplicate_pending)} "
            f"stationary_retained_since_ms={retained_since} "
            f"stationary_reset_count={self._reset_count} "
            f"stationary_last_reset=({self._reset_diagnostic()})"
        )

    def _reset_diagnostic(self) -> str:
        reset = self._last_reset
        if reset is None:
            return "none"
        sample, previous = reset.sample, reset.previous_sample
        required = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID
        missing = required & ~sample.sensor_flags
        missing_names = "|".join(flag.name for flag in SensorFlags if flag & missing) or "none"
        host_gap_ns = None if previous is None else sample.received_timestamp_ns - previous.received_timestamp_ns
        device_gap_us = None if previous is None else sample.sample_timestamp_us - previous.sample_timestamp_us
        pending_ns = (None if reset.motion_pending_since_ns is None
                      else sample.received_timestamp_ns - reset.motion_pending_since_ns)
        return (
            f"reason={reset.reason},received_ns={sample.received_timestamp_ns},"
            f"old_since_ns={reset.stationary_since_ns},"
            f"uart_sequence={sample.uart_sequence},telemetry_sequence={sample.telemetry_sequence},"
            f"previous_telemetry_sequence={None if previous is None else previous.telemetry_sequence},"
            f"sample_us={sample.sample_timestamp_us},"
            f"previous_sample_us={None if previous is None else previous.sample_timestamp_us},"
            f"host_gap_ns={host_gap_ns},device_gap_us={device_gap_us},max_gap_ns={self.max_gap_ns},"
            f"flags={int(sample.sensor_flags)},missing_flags={missing_names},"
            f"previous_flags={None if previous is None else int(previous.sensor_flags)},"
            f"encoder_counts={sample.left_encoder_count}:{sample.right_encoder_count},"
            f"encoder_delta_counts={reset.encoder_delta_counts[0]}:{reset.encoder_delta_counts[1]},"
            f"encoder_tolerance_counts={self.encoder_tolerance_counts},"
            f"gyro_z_rad_s={sample.gyro_z_rad_s:.6f},"
            f"corrected_gyro_z_rad_s={self.gyro_calibration.corrected_z_rad_s(sample):.6f},"
            f"gyro_enter_rad_s={self.max_gyro_rad_s},gyro_exit_rad_s={self.exit_gyro_rad_s},"
            f"gyro_noise_margin_rad_s={self.gyro_calibration.stationary_noise_margin_rad_s:g},"
            f"motion_pending_ns={pending_ns},motion_pending_samples={reset.motion_pending_samples},"
            f"motion_confirm_ns={self.motion_confirm_ns}"
            f",sensor_invalid_samples={reset.sensor_invalid_samples},sensor_invalid_limit={_MAX_SENSOR_INVALID_SAMPLES}"
        )
