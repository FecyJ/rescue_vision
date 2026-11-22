"""Disabling closed-jaw inventory preserves visual cargo and field accounting."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import SupplyConfirmationWindow, observe_near_cargo
from rescue_vision.app.supply_entry import SupplyEntryWindow
from rescue_vision.config.runtime import load_runtime_config
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_match_near_field import _sequence
from test_near_gripper_control import B, G, K, O, near


@pytest.mark.parametrize("enabled", [True, False, None])
def test_inventory_switch_loads_and_assembles(tmp_path, enabled):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    assert raw["match"]["near_supply_inventory_enabled"] is False
    if enabled is None:
        raw["match"].pop("near_supply_inventory_enabled")
    else:
        raw["match"]["near_supply_inventory_enabled"] = enabled
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    expected = True if enabled is None else enabled
    assert config.match.near_supply_inventory_enabled is expected
    assert config.build_match_sequence().config.near_supply_inventory_enabled is expected


@pytest.mark.parametrize("value", ["false", 0, None])
def test_inventory_switch_requires_boolean(tmp_path, value):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["match"]["near_supply_inventory_enabled"] = value
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="near_supply_inventory_enabled.*got"):
        load_runtime_config(path)


@pytest.mark.parametrize("enabled", [True, False])
def test_inventory_switch_controls_collection_and_existing_counts(enabled):
    flow = _sequence()
    flow.config = replace(flow.config, near_supply_inventory_enabled=enabled)
    flow._near_field_pickup.state = GripperWidthPickupState.FORWARD
    flow._decision(0, .1, 0, "collect", posture=GripperPosture.TRANSPORT,
                   gripper_angles_deg=(40, 140))
    assert (flow._supply_entries is not None) is enabled

    window = SupplyEntryWindow(0, (G,), close_command_ns=50_000_000, frozen=True)
    flow._supply_entries = window
    flow._near_gripper_closed_floor_ns = 100_000_000
    observation = near(900, (G, K))
    flow._latest_near_observation = observation
    flow._observe_supply_entries(observation, 900_000_000)
    assert flow._entry_counts(observation) == ((1, 0) if enabled else (0, 0))
    cargo = flow._closed_transport_cargo(observe_near_cargo(observation))
    assert cargo.classes == ((G,) if enabled else (G, K))
    if not enabled:
        assert window.last_sequence == -1
    flow._decision(900_000_000, 0, 0, "close", posture=GripperPosture.CLOSED)
    assert (flow._supply_entries is not None) is enabled


def visual_transport(*, inventory_enabled):
    flow = closed_transport()
    flow.config = replace(flow.config, near_supply_inventory_enabled=inventory_enabled,
                          suspend_near_cargo_recovery_en_route=False, green_max_age_ms=2000)
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5)
    flow._near_gripper_closed_floor_ns = 500_000_000
    flow._greedy_active = False
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._safe_zone_phase = "align_d1_line"
    flow._supply_entries = SupplyEntryWindow(0, (G,), close_command_ns=50_000_000, frozen=True)
    flow._supply_cargo_peak.retain((G,))
    return flow


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("enabled", [True, False])
def test_slow_visual_cargo_updates_without_frozen_inventory(enabled, poll_ms, delay_ms, period_ms):
    flow = visual_transport(inventory_enabled=enabled)
    pending = []
    latest = None
    moved = accepted = False
    expected = (G,) if enabled else (G, K)
    for ms in range(550, 2400, poll_ms):
        now = ms * 1_000_000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(now))
        if ms % period_ms == 0:
            observation = near(ms + delay_ms, (G, K), capture_ms=ms)
            if ms // period_ms % 2:
                outside = near(ms + delay_ms, (B, O), inside=False, enclosed=False, capture_ms=ms)
                observation = replace(observation, targets=observation.targets + outside.targets)
            pending.append((ms + delay_ms, observation))
        while pending and pending[0][0] <= ms:
            _, latest = pending.pop(0)
        decision = flow.step(now, perception=None, near_observation=latest,
                             heading_rad=0., cumulative_distance_m=0.,
                             left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state is not MatchState.MISGRASP_OPEN, decision.reason
        moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
        accepted |= flow.carried_target_classes == expected and flow._near_cargo_last_reconciled_ns > 500_000_000
    assert moved and accepted
    assert flow.carried_target_classes == expected
    assert flow.near_field_result.observed_classes == expected
    remaining = flow.preview_remaining_target_counts
    assert remaining == {G: 7, K: 4 if enabled else 3, O: 4, B: 4}
    flow._record_supply_delivery(2_400_000_000)
    assert flow.preview_remaining_target_counts == remaining
    assert flow._delivered_supply_counts == Counter(expected)
    assert f"near_supply_inventory_enabled={enabled}" in flow.near_cargo_diagnostic(2_400_000_000)


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_disabled_inventory_allows_confirmed_excess_cargo_recovery(poll_ms, delay_ms, period_ms):
    flow = visual_transport(inventory_enabled=False)
    flow._transport_target_classes = (G, G, G)
    flow._supply_cargo_peak.retain((G, G, G))
    flow._supply_entries = SupplyEntryWindow(0, (G, G, G), close_command_ns=50_000_000, frozen=True)
    latest = None
    for ms in range(550, 2600, poll_ms):
        now = ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            latest = near(ms, (G, G, G, K), capture_ms=ms - delay_ms)
        decision = flow.step(now, perception=None, near_observation=latest,
                             heading_rad=0., cumulative_distance_m=0.,
                             left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        if decision.state is MatchState.MISGRASP_OPEN:
            assert "near_cargo_capacity_exceeded:4>3" in decision.reason
            assert ms <= 2400
            assert flow._supply_entries is None
            return
    pytest.fail("Four observed supplies never entered misgrasp recovery")


def test_disabled_inventory_keeps_old_frames_rejected_and_blue_checked():
    flow = visual_transport(inventory_enabled=False)
    flow.step(900_000_000, perception=None, near_observation=near(900, (G, G, G, K), capture_ms=450),
              heading_rad=0., cumulative_distance_m=0.,
              left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert flow.carried_target_classes == (G,)
    decision = flow.step(1_000_000_000, perception=None, near_observation=near(1000, (G, B), capture_ms=700),
                         heading_rad=0., cumulative_distance_m=0.,
                         left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert "near_cargo_blue_danger" in decision.reason


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("kind", [G, K, O, B])
def test_field_inventory_and_one_time_delivery_are_independent_of_near_inventory(enabled, kind):
    flow = _sequence()
    flow.config = replace(flow.config, near_supply_inventory_enabled=enabled)
    flow._delivered_supply_counts.update((G, K, O, B))
    flow._transport_target_classes = (kind,)
    expected = {G: 7, K: 3, O: 3, B: 3}
    expected[kind] -= 1
    assert flow.preview_remaining_target_counts == expected
    flow._record_supply_delivery(100_000_000)
    assert flow.carried_target_classes == ()
    assert flow.preview_remaining_target_counts == expected
    assert flow._delivered_supply_counts[kind] == 2
    flow._record_supply_delivery(200_000_000)
    assert flow.preview_remaining_target_counts == expected
    assert flow._delivered_supply_counts[kind] == 2
