from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupResult, GripperWidthPickupState
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import SupplyConfirmationWindow
from rescue_vision.app.supply_entry import SupplyEntryWindow, SupplyOverloadCount, enclosed_supply_counts
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import GroundPoint
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample, snapshot_at
from test_near_field_grasp import target
from test_near_gripper_control import B, G, K, O, near
from test_supply_entry import crossing


def ms(value):
    return value * 1_000_000


def overload_flow():
    flow = closed_transport()
    flow.config = replace(flow.config, near_supply_inventory_enabled=False,
                          supply_entry_overload_enabled=True, green_max_age_ms=1000,
                          suspend_near_cargo_recovery_en_route=False)
    flow._near_supply_confirmation = SupplyConfirmationWindow(3, 5)
    flow._latest_heading_rad = 0.0
    return flow


def open_for_pickup(flow, now):
    flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    flow._near_field_pickup.state = GripperWidthPickupState.FORWARD
    flow._decision(ms(now), .12, 0, "pickup", posture=GripperPosture.TRANSPORT, gripper_angles_deg=(45, 135))


def deliver_observation(flow, now, observation, perception=None):
    flow._latest_near_observation = observation
    if observation is not None:
        flow._near_supply_confirmation.observe(observation)
    flow._update_tracker(ms(now), perception)
    flow._observe_supply_overload(ms(now), perception)


def close_pickup(flow, now):
    pickup = flow._near_field_pickup
    pickup.state = GripperWidthPickupState.VERIFY_CARGO
    flow._decision(ms(now), 0, 0, "closure", posture=GripperPosture.CLOSED)


@pytest.mark.parametrize("poll,delay,period", [(5, 300, 250), (10, 600, 400)])
def test_two_black_then_two_green_trigger_recovery_despite_occlusion(poll, delay, period):
    flow = overload_flow()
    open_for_pickup(flow, 0)
    close_pickup(flow, 100)
    flow.state = MatchState.TRANSPORT_GREEDY_SCAN
    for i in range(1, 4):
        capture = 200 + i * period
        deliver_observation(flow, capture + delay, near(capture + delay, (K, K), capture_ms=capture))
    assert flow._supply_overload.count == 2

    now = capture + delay + poll
    for expected in (3, 4):
        open_for_pickup(flow, now)
        opened = now
        captures = [opened + i * period for i in range(1, 5)]
        close_at = captures[-1] + poll
        latest = None
        for now in range(opened + poll, captures[-1] + delay + poll, poll):
            if now == close_at:
                close_pickup(flow, now)
            if now - delay in captures:
                y = (82, 95, 105, 118)[captures.index(now - delay)]
                latest = crossing(now - delay, [(85, y)], kind=G, published=now)
                outside = near(now, (B, O), inside=False, enclosed=False, capture_ms=now - delay)
                if y in (82, 105):
                    latest = replace(latest, targets=latest.targets + outside.targets)
            deliver_observation(flow, now, latest)
        assert flow._supply_overload.count == expected

        # A fresh closed view still misses one black, as in the 22:19 run.
        pickup = flow._near_field_pickup
        result_classes = (G, K) if expected == 3 else (G, G, K)
        pickup.result = GripperWidthPickupResult(
            (1,), (G.value,), ms(close_at), pickup.closed_angles,
            capture_confirmed=True, observed_classes=result_classes, observed_count_resolved=True,
        )
        flow._near_field_session_id += 1
        flow._transport_target_classes = (K, K) if expected == 3 else (G, K)
        decision = flow._near_field_decision(ms(now), pickup._decision(ms(now), "handoff"))
        if expected == 3:
            assert decision.state in {MatchState.TRANSPORT_GREEDY_SCAN, MatchState.TRANSPORT_ALIGN_RED_ZONE}
            assert flow._transport_target_classes == (G, K)
            now += poll
        else:
            assert decision.state is MatchState.MISGRASP_OPEN
            assert decision.soft_brake
            assert "near_cargo_capacity_exceeded:4>3:entry_count" in decision.reason
            assert flow._transport_target_classes == (G, K)


def test_far_crossings_and_near_entry_count_the_same_stroke_once():
    flow = overload_flow()
    open_for_pickup(flow, 100)
    for i, x in enumerate((231, 196, 161, 126), 1):
        capture = 100 + i * 250
        now = capture + 300
        flow._record_pose_history(ms(capture), 0, i * .035)
        scene = snapshot_at(i, ms(capture), (
            target(1, x=x, y=-45), target(2, x=x, y=45),
            target(3, x=x, y=0, cls=O),
        ))
        raw = crossing(capture, [(85, (82, 95, 105, 118)[i - 1])], kind=G, published=now)
        deliver_observation(flow, now, raw, scene)
        deliver_observation(flow, now + 5, raw, scene)

    assert sum(flow._supply_overload.near.counts) == 1
    assert len(flow._supply_overload.far_entries) == 2
    assert flow._supply_overload.count == 2


@pytest.mark.parametrize("end,advance", [
    (GroundPoint(145, 0), False),
    (GroundPoint(180, 0), True),
    (GroundPoint(145, 115), True),
])
def test_far_requires_motion_through_finite_mouth_and_full_entry(end, advance):
    window = SupplyOverloadCount(SupplyEntryWindow(0, (), retain_entries=True), 2,
                                 forward_ns=0, mouth=(GroundPoint(200, 100), GroundPoint(200, -100)))
    window.observe_far(ms(100), 0, ((1, GroundPoint(240, end.y), 23),), ms(1000))
    window.observe_far(ms(350), .1 if advance else 0, ((1, end, 23),), ms(1000))
    assert window.count == 2


def test_dropout_keeps_total_and_half_clamp_retreat_can_remove_observed_exit():
    window = SupplyOverloadCount(SupplyEntryWindow(0, (), retain_entries=True), 2)
    for i, y in enumerate((82, 95, 105, 118), 1):
        window.near.observe(crossing(i, [(85, y)], kind=G), ms(1000))
    window.near.interrupt()
    window.near.observe(crossing(2000, []), ms(1000))
    assert window.count == 3

    correction = SupplyOverloadCount(SupplyEntryWindow(ms(2001), (), retain_entries=True, exit_motion_ns=ms(2004)),
                                     window.count)
    for i, y in enumerate((118, 105, 95, 82), 2002):
        correction.near.observe(crossing(i, [(85, y)], kind=G), ms(1000))
    assert correction.count == 2
    half = near(3000, (G, K))
    half = replace(half, targets=(replace(half.targets[0], half_clamped=True), half.targets[1]))
    assert enclosed_supply_counts(half) == (0, 1)


def test_closed_independent_instances_keep_black_count_when_green_obscures_it():
    flow = overload_flow()
    for i, (observed, expected) in enumerate([((K, K), 2), ((G, K), 3), ((G, G, K), 4)]):
        start = i * 2000
        open_for_pickup(flow, start)
        close_pickup(flow, start + 50)
        flow.state = MatchState.TRANSPORT_GREEDY_SCAN
        flow._transport_target_classes = observed
        for offset in (250, 650, 1050):
            capture = start + offset
            deliver_observation(flow, capture + 600, near(capture + 600, observed, capture_ms=capture))
        assert flow._supply_overload.count == expected
        assert flow.carried_target_classes == observed
    assert flow._supply_overload_reason(ms(capture + 600))
    flow._safe_zone_phase = "opening_at_d2"
    assert flow._supply_overload_reason(ms(capture + 650)) is None
    flow._record_supply_delivery(ms(capture + 700))
    assert flow._supply_overload is None
    assert flow._delivered_supply_counts == {G: 2, K: 1}


def test_late_fourth_entry_during_transport_is_consumed_without_new_near_frame():
    flow = overload_flow()
    open_for_pickup(flow, 100)
    window = flow._supply_overload
    window.carried_count = 3
    close_pickup(flow, 950)
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._safe_zone_phase = "align_d1_line"
    flow._transport_target_classes = (G, G, K)
    for i, x in enumerate((231, 196, 161, 126), 1):
        capture = 100 + i * 200
        now = capture + 300
        flow._record_pose_history(ms(capture), 0, i * .035)
        scene = snapshot_at(i, ms(capture), (target(x=x, y=0),))
        deliver_observation(flow, now, None, scene)
    assert window.count == 4
    flow.observe_grasp_motion(motion_sample(ms(1205)))
    decision = flow.step(ms(1205), perception=None, near_observation=None,
                         heading_rad=0.0, cumulative_distance_m=.14,
                         left_speed_feedback_m_s=.7, right_speed_feedback_m_s=.7)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert decision.soft_brake
    assert "supply_entry_near=0,supply_entry_far=1" in decision.reason


def test_formal_profile_enables_only_overload_counting():
    config = load_runtime_config("configs/runtime.match.yaml")
    assert config.match.supply_entry_overload_enabled
    assert not config.match.near_supply_inventory_enabled


@pytest.mark.parametrize("departed", [True, False])
def test_retaining_retreat_needs_evidence_the_fourth_piece_left(departed):
    flow = overload_flow()
    open_for_pickup(flow, 0)
    flow._supply_overload.closed_counts = (2, 2)
    close_pickup(flow, 100)
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._transport_target_classes = (G, G, K)
    reason = flow._supply_overload_reason(ms(220))
    assert reason
    flow._begin_misgrasp_recovery(ms(220), reason)
    flow._misgrasp_recheck_phase = "move"
    flow._decision(ms(400), -.15, 0, "retreat", posture=GripperPosture.OPEN)

    for capture, y in zip((450, 500, 550, 600), (118, 105, 95, 82)):
        evidence = crossing(capture, [(85, y)] if departed else [], published=capture + 300)
        deliver_observation(flow, capture + 300, evidence)
    assert flow._supply_overload.count == (3 if departed else 4)

    flow._misgrasp_recheck_phase = "verify"
    flow._misgrasp_recheck_phase_ns = ms(1100)
    flow._decision(ms(1000), 0, 0, "retreat_closed", posture=GripperPosture.CLOSED)
    for capture in (1200, 1450, 1700):
        deliver_observation(flow, capture + 300, near(capture + 300, (G, G, K), capture_ms=capture))
    for now in range(1100, 2001, 10):
        flow.observe_grasp_motion(motion_sample(ms(now)))
    decision = flow._step_misgrasp_recheck(ms(2000), .2)
    if departed:
        assert decision.state is MatchState.TRANSPORT_ALIGN_RED_ZONE
        assert flow._supply_overload.count == 3
    else:
        assert decision.state is MatchState.MISGRASP_OPEN
        assert "recheck_failed=near_cargo_capacity_exceeded:4>3:entry_count" in decision.reason
        assert flow._supply_overload is None
