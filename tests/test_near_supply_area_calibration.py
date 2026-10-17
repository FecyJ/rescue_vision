"""Area evidence from the 21:02 run, without image files or hardware in CI."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from rescue_vision.app.near_gripper import legal_observed_cargo, near_cargo_violation, observe_near_cargo
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from test_gripper_width_sequence import motion_sample, sequence, start
from test_near_field_grasp import selector, target
from test_near_gripper_control import B, G, K, O, near


def frame2163(now_ms=700, capture_ms=None):
    """Measured contour areas/overlap from 00002163_1556555532977.jpg."""
    evidence = near(now_ms, (G, K), capture_ms=capture_ms)
    return replace(evidence, single_supply_area_px=(210000., 52500.), targets=(
        replace(evidence.targets[0], visible_area_px=314742., closed_overlap_fraction=.8302867451336589,
                instances_resolved=False, quality=("roi_clipped", "unresolved_contact")),
        replace(evidence.targets[1], visible_area_px=39802., closed_overlap_fraction=.8603412565341749,
                quality=("occluded_or_irregular",)),
    ))


def test_frame2163_confirms_two_green_one_black_by_enclosed_area():
    profile = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    assert profile.supply_count_area_step_ratio == .6
    observation = frame2163()
    cargo = observe_near_cargo(observation)
    assert cargo.supply_area_ratios == pytest.approx((1.244419, .652252), abs=1e-5)
    assert cargo.classes == (G, G, K)
    assert cargo.count_resolved
    assert legal_observed_cargo(observation, first_delivery=False, capacity=3) == (G, G, K)
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) is None
    assert near_cargo_violation(cargo, first_delivery=True, capacity=3) == (
        "near_cargo_first_delivery_requires_single_green")
    for extra, reason in [((O,), "injured_mixed"), ((B,), "blue_danger")]:
        conflict = replace(observation, targets=observation.targets + near(700, extra).targets)
        assert reason in near_cargo_violation(observe_near_cargo(conflict), first_delivery=False, capacity=3)


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_delayed_frame2163_completes_failed_entry_verification_without_new_main_frame(
    poll_ms, delay_ms, period_ms,
):
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200)
    plan = selector().select((target(1, y=-40), target(2), target(3, y=40, cls=K))).plan
    assert plan is not None
    start(pickup, plan)
    # Reproduce the post-close failed-entry branch, with the real area evidence
    # arriving at a slower rate than control polling. Mechanical stop is real.
    pickup.state = State.VERIFY_CARGO
    pickup._checking_failed_entry = True
    pickup._near_capture_floor_ns = 500_000_000
    pickup._near_wait_deadline_ns = 2_000_000_000
    latest = None
    completed_ms = None
    for ms in range(500, 1800, poll_ms):
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000))
        if ms >= 500 + delay_ms and (ms - 500 - delay_ms) % period_ms == 0:
            latest = frame2163(ms, capture_ms=ms - delay_ms)
            outside = near(ms, (O, B) if ms // period_ms % 2 else (G,),
                           inside=False, enclosed=False, capture_ms=ms - delay_ms)
            latest = replace(latest, targets=latest.targets + outside.targets)
        decision = pickup.step(ms * 1_000_000, None,
            cumulative_distance_m=plan.forward_distance_mm / 1000,
            near_observation=latest, first_delivery=False, capacity=3)
        if decision.state is State.COMPLETE:
            completed_ms = ms
            break
        assert decision.state is State.VERIFY_CARGO
    assert completed_ms is not None and completed_ms <= 500 + delay_ms + poll_ms
    assert pickup.result.capture_confirmed
    assert pickup.result.observed_count_resolved
    assert pickup.result.observed_classes == (G, G, K)
