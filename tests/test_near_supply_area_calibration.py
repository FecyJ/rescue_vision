"""Replay measured areas from the October 9 evening near-camera calibration."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.near_gripper import near_cargo_violation, observe_near_cargo
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from test_near_gripper_control import B, G, K, near


@pytest.fixture
def profile():
    return load_near_camera_detector_config("configs/near_camera.white_board.yaml")


def measured_cargo(profile, green_area_px, black_area_px, *, resolved=True):
    # Supply contour count is deliberately one per class: quantity comes from
    # measured area, including the unresolved silhouettes in the release log.
    pairs = [(kind, area) for kind, area in ((G, green_area_px), (K, black_area_px)) if area]
    observation = near(700, tuple(kind for kind, _ in pairs))
    observation = replace(observation,
        single_supply_area_px=(profile.green_single_area_px, profile.black_single_area_px),
        supply_area_rounding_tolerance_ratio=profile.supply_area_rounding_tolerance_ratio,
        green_one_to_two_area_ratio_threshold=profile.green_one_to_two_area_ratio_threshold,
        green_two_to_three_area_ratio_threshold=profile.green_two_to_three_area_ratio_threshold,
        green_three_to_four_area_ratio_threshold=profile.green_three_to_four_area_ratio_threshold,
        targets=tuple(replace(target, visible_area_px=area, instances_resolved=resolved,
            quality=() if resolved else ("roi_clipped", "unresolved_contact"))
            for target, (_, area) in zip(observation.targets, pairs)))
    return observation


@pytest.mark.parametrize("green_area_px,black_area_px,expected,resolved", [
    (263420., 0., (G,), True),                 # 18:33 saved frame 1146, blurred single.
    (455452., 0., (G, G), True),              # 18:33 saved frame 3148, two green faces.
    (433964., 30544., (G, G, K), True),       # 18:25 saved frame 2578, two green / black.
    (466514., 0., (G, G, G), True),           # 18:33 saved frame 2386, three green.
    (604308., 0., (G, G, G), False),          # 18:33 release log frame 2327.
    (637140., 0., (G, G, G), False),          # 18:33 release log frame 2446.
    (419614., 37850., (G, G, K), True),       # 18:33 release log frame 2878.
    (0., 49284., (K,), True),                 # 18:33 log: single black ratio 1.208178.
])
def test_evening_measured_legal_cargo_does_not_exceed_capacity(
    profile, green_area_px, black_area_px, expected, resolved,
):
    cargo = observe_near_cargo(measured_cargo(profile, green_area_px, black_area_px, resolved=resolved))
    assert cargo.classes == expected
    assert cargo.count_resolved is resolved
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) is None


@pytest.mark.parametrize("green_area_px,count", [
    (268800., 1), (268802., 2),
    (460800., 2), (460802., 3),
    (671998., 3), (672000., 4),
])
def test_calibrated_raw_area_boundaries(profile, green_area_px, count):
    cargo = observe_near_cargo(measured_cargo(profile, green_area_px, 0.))
    assert cargo.classes == (G,) * count
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) == (
        "near_cargo_capacity_exceeded:4>3" if count == 4 else None)


def test_blue_and_first_delivery_rules_remain_active(profile):
    observation = measured_cargo(profile, 433964., 30544.)
    cargo = observe_near_cargo(observation)
    assert near_cargo_violation(cargo, first_delivery=True, capacity=3) == (
        "near_cargo_first_delivery_requires_single_green")
    dangerous = replace(observation, targets=observation.targets + near(700, (B,)).targets)
    assert near_cargo_violation(observe_near_cargo(dangerous), first_delivery=False, capacity=3) == (
        "near_cargo_blue_danger")
