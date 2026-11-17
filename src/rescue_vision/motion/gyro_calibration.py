"""Raw sensor Z-axis calibration for the planar match motion path."""
from __future__ import annotations

from dataclasses import dataclass
import math

from rescue_vision.motion.protocol import OdometryImu


@dataclass(frozen=True, slots=True)
class GyroZCalibration:
    """Bias and noise are sensor-frame rad/s; polarity is applied by callers."""

    bias_rad_s: float = 0.0
    noise_std_rad_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("bias_rad_s", "noise_std_rad_s"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError(f"{name} must be finite, got {value!r}.")
        if self.noise_std_rad_s < 0:
            raise ValueError(f"noise_std_rad_s must be non-negative, got {self.noise_std_rad_s!r}.")

    def corrected_z_rad_s(self, sample: OdometryImu) -> float:
        """Subtract bias without a deadband, filtering or changing raw telemetry."""
        return sample.gyro_z_rad_s - self.bias_rad_s

    @property
    def stationary_noise_margin_rad_s(self) -> float:
        """Three standard deviations for entering the existing stopped interval."""
        return 3.0 * self.noise_std_rad_s
