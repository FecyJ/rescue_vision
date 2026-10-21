"""Class evidence survives uncertain counts, occlusion and slow perception."""
from __future__ import annotations

from dataclasses import replace
import math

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


@pytest.mark.parametrize("kind", [G, K, B])
@pytest.mark.parametrize("orange_visible", [False, True])
def test_single_injured_requires_counted_mixing_but_keeps_blue_presence(kind, orange_visible):
    obs = uncertain_extra(900, kind, orange_visible=orange_visible)
    cargo = observe_near_cargo(obs)
    assert kind in cargo.present_classes
    if kind in {G, K}:
        assert cargo.supply_counts[kind] == 0
    assert not cargo.count_resolved
    violation = near_cargo_violation(cargo, first_delivery=False, capacity=3, expected_classes=(O,))
    assert violation == ("near_cargo_blue_danger" if kind is B else None)
    assert not legal_observed_cargo(obs, first_delivery=False, capacity=3, expected_classes=(O,))
    assert closure_ready(obs, (O,)) is orange_visible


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
def test_delayed_uncounted_class_keeps_transport_until_counted_mix_arrives(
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
            assert kind is B
            assert ms <= 700 + delay_ms + poll_ms
            assert "blue_danger" in decision.reason
            break
        if latest is not None:
            assert decision.linear_velocity_m_s or decision.angular_velocity_rad_s
    else:
        assert kind in {G, K}
        counted = near(2300, (O, kind) if orange_visible else (kind,), capture_ms=2300-delay_ms)
        decision = flow.step(2_300_000_000, perception=None, near_observation=counted,
            heading_rad=0., cumulative_distance_m=0.,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state is MatchState.MISGRASP_OPEN
        assert "injured_mixed" in decision.reason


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
    violation = near_cargo_violation(cargo, first_delivery=False, capacity=3, expected_classes=(O,))
    assert violation == ('near_cargo_blue_danger' if kind is B else None)


@pytest.mark.parametrize('kind', [G, K])
@pytest.mark.parametrize('ratio,count', [(.06284722944849115, 0), (.7999, 0), (.8, 1), (1., 1)])
@pytest.mark.parametrize('orange_visible', [False, True])
def test_injured_mix_uses_supply_count_boundary(kind, ratio, count, orange_visible):
    obs = uncertain_extra(900, kind, orange_visible=orange_visible)
    single_area = obs.single_supply_area_px[0 if kind is G else 1]
    obs = replace(obs, targets=tuple(replace(t, visible_area_px=single_area * ratio)
        if t.appearance_class is kind else t for t in obs.targets))
    cargo = observe_near_cargo(obs)
    assert cargo.supply_counts[kind] == count
    assert kind in cargo.present_classes
    violation = near_cargo_violation(cargo, first_delivery=False, capacity=3, expected_classes=(O,))
    assert violation == ('near_cargo_injured_mixed_or_multiple' if count else None)


def test_counted_supply_does_not_mix_with_uncounted_orange_overlap():
    obs = near(900, (G, O))
    obs = replace(obs, targets=(obs.targets[0], replace(obs.targets[1],
        inside_closed_gripper=False, closed_overlap_fraction=.1)))
    cargo = observe_near_cargo(obs)
    assert cargo.classes == (G,)
    assert cargo.present_classes == {G, O}
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) is None


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_small_black_overlap_allows_orange_d2_push_and_exit(poll_ms, delay_ms, period_ms):
    from noncontact_support import MotionPlant
    from test_match_d2_cargo import delivery_sequence

    flow = delivery_sequence()
    flow.config = replace(flow.config, green_max_age_ms=1200,
        safe_zone_d1_to_d2_speed_m_s=.15, safe_zone_d2_to_final_speed_m_s=.15)
    flow._transport_target_classes = (O,)
    flow.state = MatchState.TRANSPORT_FORWARD
    flow._safe_zone_phase = 'forward_d2_line'
    flow._d2_line_heading_rad = math.pi / 2
    flow._transport_forward_base_distance_m = 0.
    flow._transport_forward_distance_m = .2
    flow._near_gripper_closed_floor_ns = 500_000_000
    plant = MotionPlant(flow, heading=math.pi / 2, dt=poll_ms / 1000)
    next_frame_ms = 1000 + delay_ms
    frames = 0
    pushed = False
    for _ in range(6000 // poll_ms):
        ms = plant.time_ns // 1_000_000
        if ms >= next_frame_ms:
            obs = near(ms, (O, K), capture_ms=ms-delay_ms)
            # Match frame 4123: usable black contour, but only a small overlap
            # and no full enclosed instance; its occupied area counts as zero.
            obs = replace(obs, single_supply_area_px=(52500., 10000.),
                targets=(obs.targets[0], replace(obs.targets[1], visible_area_px=6284.722944849115,
                    inside_closed_gripper=False, closed_overlap_fraction=.1)))
            if frames % 2:
                outside = near(ms, (G, B), inside=False, enclosed=False, capture_ms=ms-delay_ms)
                obs = replace(obs, targets=obs.targets + outside.targets)
            assert observe_near_cargo(obs).supply_counts[K] == 0
            flow._latest_near_observation = obs
            next_frame_ms += period_ms
            frames += 1
        decision = plant.tick()
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST}
        if 'safe_zone_final_forward_open_loop' in decision.reason:
            assert decision.linear_velocity_m_s > 0.
            pushed = True
        if decision.state is MatchState.RETURN_BACKUP:
            assert pushed and frames >= 2
            assert decision.linear_velocity_m_s < 0.
            assert flow._transport_count == 2
            return
    pytest.fail(f'Orange delivery did not progress: {decision.reason}')
