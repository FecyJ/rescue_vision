"""Only task loads and completed deliveries debit field inventory."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from noncontact_support import MotionPlant
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetClass
from rescue_vision.world import TeamColor
from test_match import snapshot, start_sequence
from test_match_near_field import _sequence
from test_near_field_grasp import target

G, K, O, B = tuple(TargetClass)


@pytest.mark.parametrize("color", [TeamColor.RED, TeamColor.BLUE])
def test_far_zone_boxes_and_pose_changes_never_change_inventory(color):
    flow = _sequence()
    flow._team_color = color
    flow._transport_target_classes = (G, K)
    initial = flow.preview_remaining_target_counts
    for frame in range(1, 7):
        stamp = frame * 400_000_000
        flow._fallback_field_position = FieldPoint(frame * 20, frame * -10)
        flow._record_pose_history(stamp, frame * .2, 0)
        # Duplicate boxes, different classes, full safe zones and empty views
        # must all leave task accounting alone.
        items = tuple(replace(target(i + 1, cls=kind, timestamp=stamp, frame=frame).observation,
                      ground_point=GroundPoint(i * 50, 1350 if frame % 2 else -1350))
                      for i, kind in enumerate((G, G, K, O, B))) if frame % 3 else ()
        flow._update_tracker(stamp, snapshot(frame, stamp, *items))
        if frame == 4:
            flow._reset_tracker_for_new_preview_epoch()
        assert flow.preview_remaining_target_counts == initial
    assert initial == {G: 7, K: 3, O: 4, B: 4}
    assert not flow._delivered_supply_counts


@pytest.mark.parametrize("kind", tuple(TargetClass))
def test_delivery_moves_each_class_out_of_current_load_once(kind):
    flow = _sequence()
    flow._transport_target_classes = (kind,)
    before = flow.preview_remaining_target_counts
    flow._record_supply_delivery(100_000_000)
    assert flow.carried_target_classes == ()
    assert flow.preview_remaining_target_counts == before
    assert flow._delivered_supply_counts[kind] == 1
    # Repeating the bookkeeping with an empty load cannot add a delivery.
    flow._record_supply_delivery(200_000_000)
    assert flow.preview_remaining_target_counts == before
    assert flow._delivered_supply_counts[kind] == 1


def test_first_green_then_green_black_then_orange_preserves_green_six():
    flow = _sequence()
    for stamp, cargo, green_remaining in [(100, (G,), 7), (200, (G, K), 6), (300, (O,), 6)]:
        flow._transport_target_classes = cargo
        assert flow.preview_remaining_target_counts[G] == green_remaining
        flow._record_supply_delivery(stamp)
        assert flow.carried_target_classes == ()
        assert flow.preview_remaining_target_counts[G] == green_remaining
    assert flow.preview_remaining_target_counts == {G: 6, K: 3, O: 3, B: 4}
    diagnostic = flow.field_inventory_diagnostic()
    for kind in TargetClass:
        assert kind.value in diagnostic
    assert "carried=" in diagnostic and "delivered=" in diagnostic
    assert "last_delivery_ns=300" in diagnostic


def test_released_load_restores_field_count_without_creating_delivery():
    flow = _sequence()
    flow._transport_target_classes = (G, K)
    assert flow.preview_remaining_target_counts == {G: 7, K: 3, O: 4, B: 4}
    flow._restart_after_empty_cargo(0)
    assert flow.preview_remaining_target_counts == {G: 8, K: 4, O: 4, B: 4}
    assert not flow._delivered_supply_counts


def test_configured_totals_and_new_match_reset_are_authoritative():
    flow = _sequence()
    flow.config = replace(flow.config, green_supply_total=10, black_core_total=6,
                          orange_injured_total=2, blue_danger_total=5)
    flow._transport_target_classes = (G, K)
    flow._record_supply_delivery(100)
    assert flow.preview_remaining_target_counts == {G: 9, K: 5, O: 2, B: 5}
    flow.state = MatchState.BOOT
    start_sequence(flow)
    assert flow.preview_remaining_target_counts == {G: 10, K: 6, O: 2, B: 5}
    assert "last_delivery_ns=None" in flow.field_inventory_diagnostic()


@pytest.mark.parametrize("dt,delay,interval", [(.005, .3, .25), (.01, .6, .4)])
def test_slow_flickering_perception_does_not_delay_delivery_or_double_count(dt, delay, interval):
    flow = _sequence()
    flow._started = True
    flow._transport_target_classes = (G, K)
    flow._start_safe_zone_transport(0, transport_opened=False,
        posture=GripperPosture.CLOSED, reason="inventory_regression")
    flow.state = MatchState.TRANSPORT_RELEASE
    flow._safe_zone_phase = "opening_before_final_forward"
    flow._gripper_phase_started_ns = 0
    def scene(frame, stamp, pose):
        item = target(cls=O, timestamp=stamp, frame=frame).observation
        return snapshot(frame, stamp, *((item,) if frame % 2 else ()))
    plant = MotionPlant(flow, heading=math.pi / 2, dt=dt, perception=scene,
                        latency_s=delay, frame_interval_s=interval)
    before = flow.preview_remaining_target_counts
    for _ in range(round(3 / dt)):
        decision = plant.tick()
        assert flow.preview_remaining_target_counts == before
        if decision.state is MatchState.RETURN_BACKUP:
            assert decision.linear_velocity_m_s < 0
            assert flow.carried_target_classes == ()
            break
    else:
        pytest.fail("Delivery did not advance into reverse exit")
    assert any(item.linear_velocity_m_s > 0 for item in plant.records)
