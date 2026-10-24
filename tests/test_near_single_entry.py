"""Single cargo closes on 60% visible occupancy; groups finish the checked stroke."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.near_gripper import closure_ready, observe_near_cargo
from test_gripper_width_sequence import motion_sample, sequence, start
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize("kind", [G, K, O])
@pytest.mark.parametrize("fraction,ready", [(.599999, False), (.60, True), (.958, True)])
def test_single_entry_ignores_area_counts_quality_and_inside_boolean(kind, fraction, ready):
    observation = near(200, (kind,))
    observation = replace(observation, targets=tuple(replace(
        t, closed_overlap_fraction=fraction, visible_area_px=1.,
        instances_resolved=False, inside_closed_gripper=False, inside_closure=False,
        quality=("unresolved_contact", "partial_shape")) for t in observation.targets))
    assert not observe_near_cargo(observation).count_resolved
    assert closure_ready(observation, (kind,)) is ready
    pickup = sequence(near_camera_control=True)
    plan = selector().select((target(x=440, cls=kind),)).plan
    start(pickup, plan)
    decision = pickup.step(200_000_000, None, cumulative_distance_m=.01,
                           near_observation=observation)
    assert decision.state is (State.STOPPING if ready else State.FORWARD)
    assert decision.gripper_angles_deg == (pickup.closed_angles if ready else None)


@pytest.mark.parametrize("extra", [(O,), (G,), (G, K, B)])
def test_near_object_count_does_not_veto_single_orange_entry(extra):
    observation = near(200, (O,) + extra)
    assert closure_ready(observation, (O,))
    assert not closure_ready(near(200, (G, K, B)), (O,))
    assert not closure_ready(observation, ())


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("classes,carried", [((G, G), ()), ((G, K), ()), ((G,), (G,)), ((K,), (G, G))])
def test_group_uses_distance_even_when_delayed_near_says_every_member_is_inside(
    poll_ms, delay_ms, period_ms, classes, carried,
):
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200,
                      forward_speed_m_s=.6, cruise_speed_scale=1.5,
                      terminal_speed_gain_s_inv=8., deceleration_m_s2=.8)
    plan = selector().select(tuple(target(i + 1, x=440, y=(i - (len(classes)-1)/2)*50, cls=kind)
                                  for i, kind in enumerate(classes))).plan
    start(pickup, plan)
    distance = 0.
    latest = None
    stopping_ms = None
    for ms in range(poll_ms, 5000, poll_ms):
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000, count=round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            latest = near(ms, carried + classes, capture_ms=ms - delay_ms)
            if (ms - delay_ms) // period_ms % 2:
                outside = near(ms, (B, O), inside=False, capture_ms=ms - delay_ms)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
                               near_observation=latest, carried_classes=carried)
        if distance * 1000 < plan.forward_distance_mm - pickup.stop_tolerance_m*1000:
            assert decision.state is State.FORWARD
            assert decision.gripper_angles_deg is None and decision.linear_velocity_m_s > 0
            assert pickup._entry_capture_ns is None
        distance += decision.linear_velocity_m_s * poll_ms / 1000
        if decision.state is State.STOPPING:
            stopping_ms = stopping_ms or ms
            assert decision.gripper_angles_deg is None and pickup.result is None
            assert 0 <= plan.forward_distance_mm - distance*1000 <= pickup.stop_tolerance_m*1000
        if pickup.result is not None:
            assert stopping_ms is not None and ms - stopping_ms <= 100
            assert decision.gripper_angles_deg == pickup.closed_angles
            assert pickup.motion_evidence.stationary_since(ms * 1_000_000) is not None
            assert pickup._entry_capture_ns is None
            break
    else:
        pytest.fail("group did not reach its checked endpoint and close after stopping")
