"""A small black mask remains visible and cannot alone initiate a retreat."""
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.match import MatchState
from rescue_vision.app.near_gripper import (
    half_clamped_adjustment, legal_observed_cargo, near_cargo_violation, observe_near_cargo,
)
from rescue_vision.app.supply_entry import SupplyEntryWindow
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from test_actual_near_cargo import closed_transport
from test_half_clamped_cargo import half_observation
from test_near_gripper_control import B, G, K, O, near


def with_black_area(observation, visible_area, overlap):
    return replace(observation, targets=tuple(
        replace(target, visible_area_px=visible_area, closed_overlap_fraction=overlap,
                inside_closed_gripper=overlap >= .80,
                inside_supply_count_region=overlap >= .50)
        if target.appearance_class is K else target for target in observation.targets))


@pytest.mark.parametrize("area,overlap,blocked", [(1499, 1., False), (2700, .52, False),
                                                    (3000, .50, True), (4000, .40, False)])
@pytest.mark.parametrize("carried,first,capacity", [((G,), True, 3), ((O,), False, 3),
                                                    ((G, G, G), False, 3)])
def test_new_black_must_fill_minimum_area_inside_closure(area, overlap, blocked, carried, first, capacity):
    obs = with_black_area(near(600, carried + (K,)), area, overlap)
    cargo = observe_near_cargo(obs)
    assert K in cargo.present_classes
    assert cargo.supply_counts[K] == int(overlap >= .5)
    assert bool(near_cargo_violation(cargo, first_delivery=first, capacity=capacity,
                                     expected_classes=carried)) is blocked
    if not blocked and overlap >= .5:
        assert legal_observed_cargo(obs, first_delivery=first, capacity=capacity,
                                   expected_classes=carried) == carried


def test_black_area_does_not_remove_saved_inventory_or_other_conflicts():
    obs = with_black_area(near(600, (G, K)), 600., 1.)
    raw = observe_near_cargo(obs)
    assert raw.for_recovery(known_black=1).classes == (G, K)
    assert raw.with_entry_counts((1, 1)).for_recovery().classes == (G, K)
    assert raw.classes == (G, K)
    dangerous = observe_near_cargo(replace(obs, targets=obs.targets + near(600, (B,)).targets))
    assert near_cargo_violation(dangerous, first_delivery=True, capacity=3) == "near_cargo_blue_danger"


@pytest.mark.parametrize("configured_area,count", [(600, 0), (1500, 1)])
def test_closed_inventory_cannot_promote_small_black_mask(configured_area, count):
    entry = SupplyEntryWindow(0, ())
    entry.close_command_ns = 100_000_000
    for ms in (200, 250, 300):
        obs = with_black_area(near(ms, (K,)), configured_area, 1.)
        entry.reconcile(obs, observe_near_cargo(obs), 200_000_000, 500_000_000, 3)
    assert entry.closed_counts(300_000_000, 200_000_000, 500_000_000) == (0, count)


@pytest.mark.parametrize("visible_area,expected", [(1000, .03), (2000, -.06)])
def test_small_black_does_not_turn_a_legal_half_clamp_into_retreat(visible_area, expected):
    obs = with_black_area(half_observation(600, (K,), O), visible_area, 1.)
    assert half_clamped_adjustment(obs, first_delivery=False, capacity=3) == expected
    assert half_clamped_adjustment(obs, first_delivery=False, capacity=3, known_black=1) == -.06


@pytest.mark.parametrize("lag_ms,period_ms", [(300, 250), (600, 400)])
def test_single_orange_transport_keeps_load_until_black_area_supports_recovery(lag_ms, period_ms):
    flow = closed_transport()
    flow._greedy_active = False
    flow._transport_target_classes = (O,)
    flow._near_gripper_closed_floor_ns = 500_000_000
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    for i, area in enumerate((900., 1200., 2800.)):
        capture = 600 + i * period_ms
        ready = capture + lag_ms
        obs = with_black_area(near(ready, (O, K), capture_ms=capture), area, .80)
        flow._latest_near_observation = obs
        reason = flow._near_cargo_conflict(ready * 1_000_000)
        assert flow._transport_target_classes == (O,)
        assert reason == ("near_cargo_injured_mixed_or_multiple" if i == 2 else None)


def test_black_recovery_area_profile_override_and_default(tmp_path):
    data = yaml.safe_load(Path("configs/near_camera.white_board.yaml").read_text(encoding="utf-8"))
    profile = tmp_path / "near.yaml"
    for value in (2000., None):
        if value is None:
            del data["black_recovery_min_closed_area_px"]
        else:
            data["black_recovery_min_closed_area_px"] = value
        profile.write_text(yaml.safe_dump(data), encoding="utf-8")
        assert load_near_camera_detector_config(profile).black_recovery_min_closed_area_px == (value or 1500.)
