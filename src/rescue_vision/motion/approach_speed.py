"""Speed bounds for terminal linear approach and angular braking."""
from __future__ import annotations

import math


def linear_braking_speed_m_s(
    remaining_m: float, measured_speed_m_s: float,
    deceleration_m_s2: float, response_delay_s: float,
) -> float:
    """Limit straight-line speed after reserving travel during the response delay."""
    braking_room_m = max(0.0, remaining_m - measured_speed_m_s * response_delay_s)
    return math.sqrt(2.0 * deceleration_m_s2 * braking_room_m)


def timed_push_speed_m_s(
    remaining_s: float, cruise_speed_m_s: float, last_target_m_s: float,
    measured_speed_m_s: float | None, deceleration_m_s2: float, response_delay_s: float,
) -> float:
    """Shape the end of a timed push using the nominal distance left before its deadline."""
    if remaining_s <= 0.0:
        return 0.0
    if measured_speed_m_s is None:
        return last_target_m_s
    # A slower chassis on the ramp needs less distance to brake. Avoid treating
    # the timed push as an encoder distance goal that can restart or run long.
    remaining_m = cruise_speed_m_s * remaining_s
    brake_speed_m_s = linear_braking_speed_m_s(
        remaining_m, max(0.0, measured_speed_m_s), deceleration_m_s2, response_delay_s,
    )
    # Later samples may undershoot after braking. Keep reducing the same push.
    return min(last_target_m_s, brake_speed_m_s)


def angular_speed_limit_rad_s(
    remaining_rad: float, measured_speed_rad_s: float,
    deceleration_rad_s2: float, response_delay_s: float,
    *, measured_margin_rad: float = 0.0,
) -> float:
    """Bound a turn by command latency and its remaining braking arc.

    Inputs are nonnegative magnitudes and deceleration is positive. The
    optional measured margin leaves room for travel at the current speed
    during the response delay. It keeps the requested-speed bound unchanged.
    """
    requested_bound = deceleration_rad_s2 * (
        math.sqrt(response_delay_s**2 + 2.0 * remaining_rad / deceleration_rad_s2)
        - response_delay_s
    )
    measured_bound = math.sqrt(2.0 * deceleration_rad_s2 * max(
        0.0, remaining_rad + measured_margin_rad - measured_speed_rad_s * response_delay_s))
    return min(requested_bound, measured_bound)


def alignment_angular_velocity_rad_s(
    error_rad: float, measured_rad_s: float, *,
    tolerance_rad: float, max_rad_s: float, min_rad_s: float, gain_s_inv: float,
    deceleration_rad_s2: float, response_delay_s: float,
) -> float:
    """Reduce turn speed toward the target, with a floor only at low speed."""
    if abs(error_rad) <= tolerance_rad:
        return 0.0
    direction = math.copysign(1.0, error_rad)
    toward_target = max(0.0, direction * measured_rad_s)
    limit = angular_speed_limit_rad_s(
        abs(error_rad), toward_target, deceleration_rad_s2, response_delay_s,
        # Aim for the center, but allow the measured braking tail to use the
        # far edge of the band before commanding zero outside the band.
        measured_margin_rad=tolerance_rad,
    )
    # For tiny errors, a command below the motor's usable speed can stall.
    # When the wheels are already turning faster, follow the braking curve.
    floor = min_rad_s if toward_target <= min_rad_s else 0.0
    # Increase the taper while the vehicle still has a long braking arc.
    taper_time_s = 1.0 / gain_s_inv + toward_target / (2.0 * deceleration_rad_s2)
    speed = min(abs(error_rad) / taper_time_s, limit)
    return direction * min(max_rad_s, max(floor, speed))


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
