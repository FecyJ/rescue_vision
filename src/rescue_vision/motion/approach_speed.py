"""Speed bounds for terminal linear approach and angular braking."""
from __future__ import annotations

import math


def angular_speed_limit_rad_s(
    remaining_rad: float, measured_speed_rad_s: float,
    deceleration_rad_s2: float, response_delay_s: float,
) -> float:
    """Bound a turn by command latency and its remaining braking arc.

    Inputs are nonnegative magnitudes; deceleration is positive. The caller
    owns the motion floor, direction, arrival tolerance and stop evidence.
    """
    requested_bound = deceleration_rad_s2 * (
        math.sqrt(response_delay_s**2 + 2.0 * remaining_rad / deceleration_rad_s2)
        - response_delay_s
    )
    measured_bound = math.sqrt(2.0 * deceleration_rad_s2 * max(
        0.0, remaining_rad - measured_speed_rad_s * response_delay_s))
    return min(requested_bound, measured_bound)


def approach_speed_m_s(
    remaining_m: float, baseline_m_s: float, scale: float,
    deceleration_m_s2: float, *, precision_approach: bool,
    terminal_speed_gain_s_inv: float = 1.0,
) -> float:
    """Reserve 150 ms reaction travel and decelerate before the terminal zone.

    Pickup retains the original last 50 mm proportional approach. Transport
    returns to its calibrated baseline at least 150 mm before its stop target.
    """
    if (
        not math.isfinite(terminal_speed_gain_s_inv)
        or terminal_speed_gain_s_inv <= 0.0
    ):
        raise ValueError("terminal_speed_gain_s_inv must be finite and positive.")
    terminal_zone_m = 0.05 if precision_approach else 0.15
    minimum_speed = min(baseline_m_s, 0.005)
    terminal_speed = (
        min(
            baseline_m_s,
            max(minimum_speed, terminal_speed_gain_s_inv * terminal_zone_m),
        )
        if precision_approach
        else baseline_m_s
    )
    cruise = baseline_m_s * scale
    distance = max(0.0, remaining_m - terminal_zone_m - cruise * 0.15)
    braking_cap = math.sqrt(terminal_speed**2 + 2 * deceleration_m_s2 * distance)
    if precision_approach:
        proportional = max(
            minimum_speed,
            terminal_speed_gain_s_inv * remaining_m
            + (scale - 1) * max(0.0, remaining_m - terminal_zone_m),
        )
        return min(cruise, proportional, braking_cap)
    return min(cruise, braking_cap)
