"""Measured near-camera areas from the 22:22 one-green/two-black load."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.match import MatchState, GripperPosture
from rescue_vision.app.near_gripper import legal_observed_cargo, near_cargo_violation, observe_near_cargo
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, K, O, near
from test_supplementary_opportunities import loaded_route


def frame1141(now_ms, capture_ms=None):
    profile = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    evidence = near(now_ms, (G, K, K), capture_ms=capture_ms)
    return replace(evidence,
        single_supply_area_px=(profile.green_single_area_px, profile.black_single_area_px),
        targets=(
            replace(evidence.targets[0], visible_area_px=39502.0,
                    closed_overlap_fraction=.9862515366667503),
            replace(evidence.targets[1], visible_area_px=4477.0,
                    closed_overlap_fraction=1., quality=("occluded_or_irregular",)),
            replace(evidence.targets[2], visible_area_px=8507.5,
                    closed_overlap_fraction=.9576701268742791),
        ))


def test_frame1141_confirms_three_supplies_instead_of_opening_a_spare_slot():
    evidence = frame1141(700)
    assert evidence.single_supply_area_px[1] == 10000.0
    cargo = observe_near_cargo(evidence)
    assert cargo.supply_area_ratios == pytest.approx((
        39502.0 * .9862515366667503 / evidence.single_supply_area_px[0], 1.26243786))
    assert cargo.classes == (G, K, K)
    assert cargo.count_resolved
    assert legal_observed_cargo(evidence, first_delivery=False, capacity=3) == (G, K, K)
    old = replace(evidence, single_supply_area_px=(52500.0, 13125.0))
    assert observe_near_cargo(old).classes == (G, K)


@pytest.mark.parametrize("area,count", [(6000.0, 0), (6000.0025, 1),
    (12000.0, 1), (12000.0025, 2), (18000.0, 2), (18000.0025, 3),
    (24000.0, 3), (24000.0025, 4)])
def test_recalibrated_black_keeps_strict_area_boundaries(area, count):
    evidence = frame1141(700)
    evidence = replace(evidence, targets=(replace(evidence.targets[1], visible_area_px=area),))
    assert observe_near_cargo(evidence).classes == (K,) * count


@pytest.mark.parametrize("extra,reason", [((G,), "capacity_exceeded"),
    ((O,), "capacity_exceeded"), ((B,), "blue_danger")])
def test_full_area_load_preserves_actual_overcapacity_and_danger(extra, reason):
    evidence = frame1141(700)
    evidence = replace(evidence, targets=evidence.targets + near(700, extra).targets)
    assert reason in near_cargo_violation(observe_near_cargo(evidence), first_delivery=False, capacity=3)


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_delayed_full_black_load_blocks_supplement_and_transport_makes_progress(
    poll_ms, delay_ms, period_ms,
):
    flow = loaded_route((G, K), scan_attempted=True)
    # No visible candidate before the delayed full-load frame; no new main
    # image is required to reconcile cargo and continue the existing route.
    flow._latest_near_observation = None
    flow._cargo_capture_floor_ns = 0
    flow._near_gripper_closed_floor_ns = 0
    flow._supply_cargo_peak.retain((G, K))
    distance = speed = 0.
    latest = None
    full_ms = moved_ms = None
    for ms in range(poll_ms, 2200, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 100000)))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            latest = frame1141(ms, ms-delay_ms)
            outside = near(ms, (B, O) if ms // period_ms % 2 else (G,),
                           inside=False, enclosed=False, capture_ms=ms-delay_ms)
            latest = replace(latest, targets=latest.targets+outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
        speed = decision.linear_velocity_m_s
        if latest is not None:
            full_ms = ms if full_ms is None else full_ms
            assert flow.carried_target_count == 3
            assert flow._transport_target_classes == (G, K, K)
            assert not flow._can_greedy_pickup()
            if speed or decision.angular_velocity_rad_s:
                moved_ms = ms
                break
    assert full_ms is not None and full_ms <= delay_ms + poll_ms
    assert moved_ms is not None and moved_ms < 2200


def test_old_frame1141_cannot_confirm_full_load():
    flow = loaded_route((G, K), scan_attempted=True)
    flow._cargo_capture_floor_ns = 1_000_000_000
    flow._latest_near_observation = frame1141(1500, 900)
    assert flow._near_cargo_conflict(1_500_000_000) is None
    assert flow.carried_target_count == 2
