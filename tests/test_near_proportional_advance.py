"""Checked pickup strokes slow down throughout the approach, across frame rates."""
from __future__ import annotations

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from test_gripper_width_sequence import motion_sample, prep, sequence, start
from test_near_field_grasp import selector, target


@pytest.mark.parametrize("gain_s_inv", [.7, 8.])
def test_whole_stroke_halves_speed_when_remaining_distance_halves(gain_s_inv):
    pickup = sequence(forward_speed_m_s=.6, cruise_speed_scale=1.5,
                      terminal_speed_gain_s_inv=gain_s_inv, deceleration_m_s2=100.)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    speeds = [pickup.step(ms * 1_000_000, None,
                         cumulative_distance_m=plan.forward_distance_mm / 1000 * fraction).linear_velocity_m_s
              for ms, fraction in enumerate((0., .5, .75), 1)]
    assert speeds[0] > speeds[1] > speeds[2] > 0
    assert speeds[1] == pytest.approx(speeds[0] / 2)
    assert speeds[2] == pytest.approx(speeds[0] / 4)
    assert speeds[0] <= .9


def test_reaction_travel_and_braking_fit_remaining_stroke():
    pickup = sequence(forward_speed_m_s=.6, cruise_speed_scale=1.5,
                      terminal_speed_gain_s_inv=8., deceleration_m_s2=.8)
    plan = selector().select((target(x=440),)).plan
    start(pickup, plan)
    total_m = plan.forward_distance_mm / 1000
    speeds = []
    for ms, fraction in enumerate((0., .25, .5, .75, .9), 1):
        distance = total_m * fraction
        decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance)
        speed = decision.linear_velocity_m_s
        assert speed * .15 + speed**2 / (2 * .8) <= total_m - distance + 1e-12
        speeds.append(speed)
    assert all(a > b for a, b in zip(speeds, speeds[1:]))
    assert pickup._forward_speed(plan, total_m) == 0


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_proportional_advance_reaches_checked_endpoint_with_delayed_main_frames(poll_ms, delay_ms, period_ms):
    pickup = sequence(near_camera_control=True, entry_confirmation_enabled=False,
                      forward_speed_m_s=.6, cruise_speed_scale=1.5,
                      terminal_speed_gain_s_inv=8., deceleration_m_s2=.8)
    plan = selector().select((target(x=440),)).plan
    opening = start(pickup, plan)
    distance = 0.
    previous_speed = opening.linear_velocity_m_s
    latest = None
    for ms in range(poll_ms, 8000, poll_ms):
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000, count=round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            latest = prep(plan, (ms - delay_ms) * 1_000_000)
        decision = pickup.step(ms * 1_000_000, latest, cumulative_distance_m=distance)
        if decision.state is State.FORWARD:
            assert 0 < decision.linear_velocity_m_s <= previous_speed
            previous_speed = decision.linear_velocity_m_s
        distance += decision.linear_velocity_m_s * poll_ms / 1000
        if pickup.result is not None:
            assert distance == pytest.approx(plan.forward_distance_mm / 1000, abs=.001)
            assert decision.gripper_angles_deg == pickup.closed_angles
            assert pickup.motion_evidence.stationary_since(ms * 1_000_000) is not None
            break
    else:
        pytest.fail("proportional advance did not reach and close at the checked endpoint")
