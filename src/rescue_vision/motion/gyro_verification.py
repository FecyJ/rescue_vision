"""Compare raw IMU telemetry with the heading path used by formal match."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
import statistics
from typing import TYPE_CHECKING

from rescue_vision.motion.heading import HeadingTracker
from rescue_vision.motion.gyro_calibration import GyroZCalibration
from rescue_vision.motion.protocol import OdometryImu, SensorFlags

if TYPE_CHECKING:
    from rescue_vision.localization import OdometryCalibration


@dataclass(slots=True)
class RotationTelemetryWindow:
    """Bound encoder-controlled rotation by the last real usable IMU sample.

    IMU validity may flicker independently of encoder telemetry. Invalid,
    overrun and repeated device samples never refresh the IMU receive time.
    This window permits control to continue; it supplies no calibration data.
    """

    max_age_s: float
    latest: OdometryImu | None = None
    latest_valid_imu: OdometryImu | None = None

    def observe(self, sample: OdometryImu) -> None:
        previous = self.latest
        self.latest = sample
        if (
            sample.sensor_flags & SensorFlags.IMU_VALID
            and not sample.sensor_flags & (
                SensorFlags.GYRO_SATURATED | SensorFlags.SAMPLE_OVERRUN
            )
            and (previous is None or sample.sample_timestamp_us > previous.sample_timestamp_us)
        ):
            self.latest_valid_imu = sample

    def diagnostic(self, timestamp_ns: int) -> dict[str, object]:
        latest, imu = self.latest, self.latest_valid_imu
        return {
            "age_s": (
                (timestamp_ns - latest.received_timestamp_ns) / 1e9 if latest else None
            ),
            "imu_age_s": (
                (timestamp_ns - imu.received_timestamp_ns) / 1e9 if imu else None
            ),
            "max_age_s": self.max_age_s,
            "flags": int(latest.sensor_flags) if latest else None,
            "latest_telemetry": asdict(latest) if latest else None,
            "last_valid_imu_sample_timestamp_us": imu.sample_timestamp_us if imu else None,
        }

    def require_available(self, timestamp_ns: int) -> OdometryImu:
        latest, imu = self.latest, self.latest_valid_imu
        encoder_flags = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
        if (
            latest is None or imu is None
            or not 0 <= timestamp_ns - latest.received_timestamp_ns <= self.max_age_s * 1e9
            or not 0 <= timestamp_ns - imu.received_timestamp_ns <= self.max_age_s * 1e9
            or latest.sensor_flags & encoder_flags != encoder_flags
            or latest.sensor_flags & SensorFlags.GYRO_SATURATED
            or latest.sample_timestamp_us < imu.sample_timestamp_us
        ):
            diagnostic = self.diagnostic(timestamp_ns)
            raise RuntimeError(
                "Active rotation telemetry unavailable: "
                f"age_s={diagnostic['age_s']}, imu_age_s={diagnostic['imu_age_s']}, "
                f"max_age_s={self.max_age_s}, flags={diagnostic['flags']}, "
                f"last_valid_imu_sample_timestamp_us="
                f"{diagnostic['last_valid_imu_sample_timestamp_us']}."
            )
        return latest


def verify_runtime_gyro(
    samples: Sequence[OdometryImu],
    calibration: OdometryCalibration,
    *,
    wheel_track_m: float,
    max_sample_gap_s: float,
    gyro_calibration: GyroZCalibration = GyroZCalibration(),
) -> dict[str, object]:
    """Report match Z integration using its configured bias and polarity.

    Device timestamps determine integration intervals; receive timestamps remain
    host monotonic ns. Encoder fallback is reported, never counted as proof of
    a working gyro. Angles are relative to the first sample, including braking.
    """

    if len(samples) < 2:
        raise ValueError(f"At least two telemetry samples are required, got {len(samples)}.")
    scale = 2 * math.pi / calibration.encoder_counts_per_revolution / 1000
    tracker = HeadingTracker(
        calibration.left_wheel_radius_mm * scale,
        calibration.right_wheel_radius_mm * scale,
        wheel_track_m,
        calibration.gyro_z_sign,
        max_sample_gap_s,
        gyro_calibration=gyro_calibration,
    )
    sources: Counter[str] = Counter()
    bad_samples = 0
    valid_rates: list[tuple[float, float, float]] = []
    runtime_heading_rad = 0.0
    gyro_only_heading_rad = 0.0
    for sample in samples:
        valid = bool(sample.sensor_flags & SensorFlags.IMU_VALID) and not bool(
            sample.sensor_flags & (SensorFlags.GYRO_SATURATED | SensorFlags.SAMPLE_OVERRUN)
        )
        if valid:
            valid_rates.append((
                sample.gyro_x_urad_s / 1e6,
                sample.gyro_y_urad_s / 1e6,
                sample.gyro_z_urad_s / 1e6,
            ))
        else:
            bad_samples += 1
        increment = tracker.observe(sample)
        sources[increment.source] += 1
        runtime_heading_rad += increment.delta_rad
        if increment.source == "gyro":
            gyro_only_heading_rad += increment.delta_rad

    first, last = samples[0], samples[-1]
    encoder_flags = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
    encoder_valid = all(
        sample.sensor_flags & encoder_flags == encoder_flags for sample in samples
    )
    encoder_yaw_rad = (
        ((last.right_encoder_count - first.right_encoder_count) * tracker.right_m_per_count
         - (last.left_encoder_count - first.left_encoder_count) * tracker.left_m_per_count)
        / wheel_track_m
        if encoder_valid else None
    )
    complete = bad_samples == 0 and set(sources) <= {"initial", "gyro"}
    mean = (
        [statistics.fmean(rate[axis] for rate in valid_rates) for axis in range(3)]
        if valid_rates else None
    )
    noise = (
        [statistics.pstdev(rate[axis] for rate in valid_rates) for axis in range(3)]
        if valid_rates else None
    )
    comparison_available = complete and encoder_yaw_rad is not None
    return {
        "sample_count": len(samples),
        "device_duration_s": (last.sample_timestamp_us - first.sample_timestamp_us) / 1e6,
        "first_received_timestamp_ns": first.received_timestamp_ns,
        "last_received_timestamp_ns": last.received_timestamp_ns,
        "gyro_z_sign": calibration.gyro_z_sign,
        "gyro_z_bias_rad_s": gyro_calibration.bias_rad_s,
        "gyro_z_noise_std_rad_s": gyro_calibration.noise_std_rad_s,
        "gyro_data_complete": complete,
        "invalid_gyro_sample_count": bad_samples,
        "heading_sources": dict(sources),
        "gyro_mean_rad_s_sensor_frame": mean,
        "gyro_noise_std_rad_s_sensor_frame": noise,
        "configured_mean_yaw_rate_deg_s": (
            math.degrees((mean[2] - gyro_calibration.bias_rad_s) * calibration.gyro_z_sign)
            if mean else None
        ),
        "runtime_heading_deg": math.degrees(runtime_heading_rad),
        "gyro_only_heading_deg": math.degrees(gyro_only_heading_rad),
        "encoder_heading_deg": (
            math.degrees(encoder_yaw_rad) if encoder_yaw_rad is not None else None
        ),
        "gyro_minus_encoder_deg": (
            math.degrees(gyro_only_heading_rad - encoder_yaw_rad)
            if comparison_available else None
        ),
        "direction_matches_encoder": (
            gyro_only_heading_rad * encoder_yaw_rad > 0
            if comparison_available and abs(encoder_yaw_rad) > 1e-6 else None
        ),
        "encoder_count_range": [
            max(getattr(sample, name) for sample in samples)
            - min(getattr(sample, name) for sample in samples)
            for name in ("left_encoder_count", "right_encoder_count")
        ],
    }
