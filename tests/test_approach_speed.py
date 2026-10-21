from __future__ import annotations

import math

import pytest

from rescue_vision.motion.approach_speed import approach_speed_m_s


@pytest.mark.parametrize('dt', [0.005, 0.01])
@pytest.mark.parametrize('precision', [True, False])
def test_accelerated_run_reaches_endpoint_with_baseline_terminal_speed(dt, precision):
    def run(scale):
        x, v, elapsed = 0.0, 0.0, 0.0
        baseline = 0.15 if precision else 0.35
        terminal_max = 0.0
        while x < 1.0 and elapsed < 20:
            command = approach_speed_m_s(1 - x, baseline, scale, 0.5, precision_approach=precision)
            v += max(-0.5 * dt, min(0.5 * dt, command - v))
            x += v * dt
            elapsed += dt
            if x > (0.99 if precision else 0.9):
                terminal_max = max(terminal_max, v)
        assert x >= 1.0
        # Include physical braking tail after the encoder stop threshold.
        stop_x = x + v * v / (2 * 0.5)
        return elapsed, stop_x, terminal_max
    slow, fast = run(1.0), run(1.5)
    assert fast[0] < slow[0]
    assert fast[1] <= slow[1] + 0.004
    assert fast[2] <= slow[2] + 0.001


@pytest.mark.parametrize('remaining', [0.0, 0.001, 0.01, 0.03, 0.05])
def test_last_50mm_pickup_profile_is_unchanged(remaining):
    assert approach_speed_m_s(remaining, .15, 1.5, .5, precision_approach=True) == pytest.approx(max(.005, remaining))


@pytest.mark.parametrize('gain', [0.5, 1.0, 2.0])
@pytest.mark.parametrize('remaining', [0.01, 0.03, 0.05])
def test_last_50mm_pickup_profile_uses_configured_gain(gain, remaining):
    assert approach_speed_m_s(
        remaining,
        .15,
        1.5,
        .5,
        precision_approach=True,
        terminal_speed_gain_s_inv=gain,
    ) == pytest.approx(max(.005, gain * remaining))


@pytest.mark.parametrize('gain', [0.0, -1.0, math.inf, math.nan])
def test_terminal_speed_gain_must_be_finite_and_positive(gain):
    with pytest.raises(ValueError, match='terminal_speed_gain_s_inv'):
        approach_speed_m_s(
            .05,
            .15,
            1.5,
            .5,
            precision_approach=True,
            terminal_speed_gain_s_inv=gain,
        )


def test_transport_cruises_faster_but_preserves_calibrated_stop_speed():
    assert approach_speed_m_s(1., .35, 1.5, .5, precision_approach=False) == pytest.approx(.525)
    assert approach_speed_m_s(.1, .35, 1.5, .5, precision_approach=False) == pytest.approx(.35)


@pytest.mark.parametrize('dt', [0.005, 0.01])
def test_formal_pickup_gain_shortens_terminal_travel_without_increasing_stop_error(dt):
    from rescue_vision.app.match import MatchSequence
    from rescue_vision.config import load_runtime_config

    runtime = load_runtime_config('configs/runtime.match.yaml')
    flow = MatchSequence.from_app_config(runtime)
    pickup = flow._near_field_pickup
    assert pickup.terminal_speed_gain_s_inv == 4.0

    def run(gain):
        remaining, speed, elapsed = .05, .1, 0.0
        while remaining > 0 and elapsed < 5.0:
            command = approach_speed_m_s(
                remaining, pickup.speed, pickup.cruise_speed_scale,
                pickup.deceleration_m_s2, precision_approach=True,
                terminal_speed_gain_s_inv=gain,
            )
            assert command <= pickup.speed * pickup.cruise_speed_scale
            acceleration_step = pickup.deceleration_m_s2 * dt
            speed += max(-acceleration_step, min(acceleration_step, command - speed))
            remaining -= speed * dt
            elapsed += dt
        assert remaining <= 0
        return elapsed, -remaining + speed**2 / (2 * pickup.deceleration_m_s2)

    previous = run(2.0)
    current = run(pickup.terminal_speed_gain_s_inv)
    assert current[0] < previous[0] * .65
    assert current[1] <= previous[1] + .001

    for remaining in (.005, .01, .025, .05):
        previous_speed = approach_speed_m_s(
            remaining, pickup.speed, pickup.cruise_speed_scale,
            pickup.deceleration_m_s2, precision_approach=True,
            terminal_speed_gain_s_inv=2.0,
        )
        current_speed = approach_speed_m_s(
            remaining, pickup.speed, pickup.cruise_speed_scale,
            pickup.deceleration_m_s2, precision_approach=True,
            terminal_speed_gain_s_inv=pickup.terminal_speed_gain_s_inv,
        )
        assert current_speed == pytest.approx(2 * previous_speed)
