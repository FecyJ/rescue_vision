from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import observe_near_cargo
from rescue_vision.app.supply_entry import SupplyEntryWindow
from rescue_vision.geometry.types import RawPixel
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, K, O, near


def crossing(ms, xys, *, kind=K, width=12, published=None):
    obs = near(published or ms, (kind,) * len(xys), inside=False, enclosed=False, capture_ms=ms)
    targets = []
    for item, (x, y) in zip(obs.targets, xys):
        box = tuple(RawPixel(x+dx, y+dy) for dx, dy in
                    [(-width, -12), (width, -12), (width, 12), (-width, 12)])
        targets.append(replace(item, center=RawPixel(x, y), rotated_box=box, contour=box,
                               visible_area_px=width*48, component_id=ms))
    return replace(obs, targets=tuple(targets), half_clamp_boundary=(RawPixel(40, 100), RawPixel(180, 100)))


@pytest.mark.parametrize('kind', [G, K])
def test_two_separate_approaches_merge_before_crossing_and_exit_again(kind):
    window = SupplyEntryWindow(0, ())
    for ms, y in [(1, 82), (2, 95)]:
        window.observe(crossing(ms, [(80, y), (108, y)], kind=kind), 500_000_000)
    for ms, y in [(3, 105), (4, 118), (5, 101), (6, 83)]:
        obs = crossing(ms, [(94, y)], width=28, kind=kind)
        window.observe(obs, 500_000_000)
        window.observe(obs, 500_000_000)
        assert sum(window.counts) == (2 if ms in (4, 5) else 0)


@pytest.mark.parametrize('mode', ['side', 'gap', 'moving_jaw', 'closed_template', 'no_outside'])
def test_incomplete_or_stationary_path_does_not_add(mode):
    window = SupplyEntryWindow(0, ())
    for n, y in enumerate([82, 95, 105, 118], 1):
        x = 200 if mode == 'side' else 80
        ms = n + (900 if mode == 'gap' and n >= 3 else 0)
        obs = crossing(ms, [(x, 99 if mode == 'moving_jaw' else y)])
        if mode == 'no_outside' and n == 1:
            continue
        if mode == 'moving_jaw':
            obs = replace(obs, half_clamp_boundary=(RawPixel(40, 200-y), RawPixel(180, 200-y)))
        if mode == 'closed_template':
            obs = replace(obs, quality=('half_clamp_closed_profile_used',))
        window.observe(obs, 500_000_000)
    assert window.counts == (0, 0)


@pytest.mark.parametrize('period,delay,poll', [(250, 300, 5), (400, 600, 10)])
def test_match_keeps_black_at_edge_and_through_repeated_empty_views(period, delay, poll):
    flow = closed_transport()
    flow._greedy_active = False
    pickup = flow._near_field_pickup
    flow.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
    pickup.state = GripperWidthPickupState.FORWARD
    flow._decision(0, .1, 0, 'pickup', posture=GripperPosture.TRANSPORT, gripper_angles_deg=(40, 140))
    assert flow._supply_entries is not None
    close_ms = 4 * period + 10
    last = None
    for i, y in enumerate((82, 95, 105, 118), 1):
        capture = i*period
        last = crossing(capture, [(80, y), (120, y)], published=capture+delay)
        if capture + delay >= close_ms and flow._supply_entries.close_command_ns is None:
            flow._decision(close_ms*1_000_000, 0, 0, 'close', posture=GripperPosture.CLOSED)
        flow._latest_near_observation = last
        flow._observe_supply_entries(last, (capture+delay)*1_000_000)
    assert flow._supply_entries.counts == (0, 2)
    flow.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
    flow._safe_zone_phase = 'align_d1_line'
    floor = flow._near_gripper_closed_floor_ns
    pickup.state = GripperWidthPickupState.VERIFY_CARGO
    pickup._near_capture_floor_ns = floor
    start = (floor//1_000_000 + delay + poll) // poll * poll
    moved = False
    for ms in range(start, start+5*period, poll):
        if (ms-start) % period == 0:
            classes = (K,) if (ms-start) % (2*period) == 0 else ()
            last = near(ms, classes, inside=False, enclosed=False, capture_ms=ms-delay)
        flow.observe_grasp_motion(motion_sample(ms*1_000_000))
        decision = flow.step(ms*1_000_000, perception=None, near_observation=last,
                             heading_rad=.1, cumulative_distance_m=.01,
                             left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert flow._transport_target_classes == (K, K)
        moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    assert moved, decision.reason
    assert pickup.result.capture_confirmed and pickup.result.observed_classes == (K, K)
    for kind in (O, B):
        direct = observe_near_cargo(near(ms+period, (kind,)))
        assert direct.with_entry_counts((0, 2)).classes == (kind,)
    flow._decision((ms+period)*1_000_000, 0, 0, 'release', posture=GripperPosture.OPEN)
    assert flow._supply_entries is None


@pytest.mark.parametrize('kind', [O, B])
def test_current_closed_class_overrides_supply_inventory_in_match(kind):
    flow = closed_transport()
    flow._greedy_active = False
    flow._supply_entries = SupplyEntryWindow(0, (K, K), close_command_ns=50_000_000, frozen=True)
    flow._transport_target_classes = (K, K)
    flow.state = MatchState.TRANSPORT_RELEASE
    flow._safe_zone_phase = 'stopping_before_calibration'
    decision = flow.step(700_000_000, perception=None, near_observation=near(700, (kind,), capture_ms=550),
                         heading_rad=0., cumulative_distance_m=0.,
                         left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert flow._supply_entries is None
    if kind is B:
        assert decision.state is MatchState.MISGRASP_OPEN
    else:
        assert flow._transport_target_classes == (O,)


def test_reopening_does_not_add_stock_again_or_reuse_old_capture():
    win = SupplyEntryWindow(500_000_000, (K, K))
    for ms, y in [(450, 82), (550, 95), (650, 105), (750, 118)]:
        win.observe(crossing(ms, [(80, y)]), 500_000_000)
    assert win.counts == (0, 2)
    win.close_command_ns = 800_000_000
    win.observe(crossing(810, [(80, 82)]), 500_000_000)
    assert win.closed_counts(899_000_000, 900_000_000, 500_000_000) == (0, 0)
    assert win.closed_counts(901_000_000, 900_000_000, 500_000_000) == (0, 2)


def test_closed_valid_duplicate_detections_do_not_add_inventory():
    flow = closed_transport()
    flow._greedy_active = False
    flow._supply_entries = SupplyEntryWindow(0, (K, K), close_command_ns=50_000_000, frozen=True)
    flow._transport_target_classes = (K, K)
    for ms in (600, 850, 1100, 1350):
        current = near(ms, (K, K, K))
        flow._latest_near_observation = current
        flow._observe_supply_entries(current, ms*1_000_000)
        assert flow._near_cargo_conflict(ms*1_000_000) is None
        assert flow._transport_target_classes == (K, K)
    for ms in (1600, 1850):
        current = near(ms, (G, G, G, G))
        flow._latest_near_observation = current
        flow._observe_supply_entries(current, ms*1_000_000)
        assert flow._near_cargo_conflict(ms*1_000_000) is None
    current = near(2100, (G, G, G, G))
    flow._latest_near_observation = current
    flow._observe_supply_entries(current, 2100_000_000)
    assert flow._near_cargo_conflict(2100_000_000) == 'near_cargo_capacity_exceeded:4>3'
