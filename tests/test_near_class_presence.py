"""Class evidence survives uncertain counts, occlusion and slow perception."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.app.near_gripper import (
    EmptyCargoConfirmation, closure_ready, legal_observed_cargo,
    near_cargo_violation, observe_near_cargo,
)
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, K, O, near


def uncertain_extra(now_ms, kind, *, capture_ms=None, orange_visible=True):
    obs = near(now_ms, (O, kind) if orange_visible else (kind,), capture_ms=capture_ms)
    return replace(obs, targets=tuple(replace(t, visible_area_px=100.,
        instances_resolved=False, quality=("unresolved_contact", "partial_shape"))
        if t.appearance_class is kind else t for t in obs.targets))


@pytest.mark.parametrize("kind,reason", [(G, "injured_mixed"), (K, "injured_mixed"), (B, "blue_danger")])
@pytest.mark.parametrize("orange_visible", [False, True])
def test_single_injured_checks_presence_before_counts(kind, reason, orange_visible):
    obs = uncertain_extra(900, kind, orange_visible=orange_visible)
    cargo = observe_near_cargo(obs)
    assert kind in cargo.present_classes
    if kind in {G, K}:
        assert cargo.supply_counts[kind] == 0
    assert not cargo.count_resolved
    assert reason in near_cargo_violation(cargo, first_delivery=False, capacity=3, expected_classes=(O,))
    assert not legal_observed_cargo(obs, first_delivery=False, capacity=3, expected_classes=(O,))
    assert not closure_ready(obs, (O,))


def test_uncounted_supply_cannot_establish_empty_gripper():
    confirmation = EmptyCargoConfirmation()
    for ms in (700, 1000, 1300):
        obs = uncertain_extra(ms, K, orange_visible=False)
        assert not confirmation.observe(obs, ms * 1_000_000,
            floor_ns=500_000_000, max_age_ns=1_200_000_000)
    assert confirmation.frames == 0


@pytest.mark.parametrize("enabled", [False, True])
def test_blue_presence_is_danger_even_with_unresolved_geometry_or_checks_disabled(enabled):
    cargo = observe_near_cargo(uncertain_extra(900, B))
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3,
        load_violation_checks_enabled=enabled) == "near_cargo_blue_danger"


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("kind", [G, K, B])
@pytest.mark.parametrize("orange_visible", [False, True])
def test_delayed_mixed_class_advances_to_recovery_without_count_confirmation(
    poll_ms, delay_ms, period_ms, kind, orange_visible,
):
    flow = closed_transport()
    flow._greedy_active = False
    flow._transport_target_classes = (O,)
    latest = None
    # An older pre-close conflict cannot start recovery.
    old = uncertain_extra(600, kind, capture_ms=450, orange_visible=orange_visible)
    flow.step(600_000_000, perception=None, near_observation=old,
        heading_rad=0., cumulative_distance_m=0.)
    assert flow.state is not MatchState.MISGRASP_OPEN
    for ms in range(700, 2200, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= 700 + delay_ms and (ms - 700 - delay_ms) % period_ms == 0:
            latest = uncertain_extra(ms, kind, capture_ms=ms-delay_ms, orange_visible=orange_visible)
            outside = near(ms, (B, G), inside=False, enclosed=False, capture_ms=ms-delay_ms)
            latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=0.,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        if decision.state is MatchState.MISGRASP_OPEN:
            assert ms <= 700 + delay_ms + poll_ms
            assert ("blue_danger" if kind is B else "injured_mixed") in decision.reason
            break
    else:
        pytest.fail("Mixed class was hidden by zero count or missing orange")


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_uncertain_orange_without_mixed_class_keeps_nonzero_transport(poll_ms, delay_ms, period_ms):
    flow = closed_transport()
    flow._greedy_active = False
    flow._transport_target_classes = (O,)
    latest = None
    moved = False
    for ms in range(700, 2400, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= 700 + delay_ms and (ms - 700 - delay_ms) % period_ms == 0:
            latest = near(ms, (O,), capture_ms=ms-delay_ms)
            latest = replace(latest, targets=tuple(replace(t, instances_resolved=False,
                quality=("unresolved_contact",)) for t in latest.targets))
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=0.,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST}
        if latest is not None:
            moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    assert moved


@pytest.mark.parametrize('kind', [G, K, B])
def test_partial_mixed_class_is_not_lost_at_majority_occupancy_threshold(kind):
    obs = uncertain_extra(900, kind)
    obs = replace(obs, targets=tuple(replace(t, inside_closed_gripper=False,
        closed_overlap_fraction=.1) if t.appearance_class is kind else t for t in obs.targets))
    cargo = observe_near_cargo(obs)
    assert kind in cargo.present_classes
    assert not cargo.count_resolved
    assert ('blue_danger' if kind is B else 'injured_mixed') in near_cargo_violation(
        cargo, first_delivery=False, capacity=3, expected_classes=(O,))
