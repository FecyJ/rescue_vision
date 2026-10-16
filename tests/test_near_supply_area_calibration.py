"""Replay measured near-camera areas, including recent side-face counterexamples."""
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
        black_min_count_area_ratio=profile.black_min_count_area_ratio,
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
    (604308., 0., (G, G, G), False),          # 18:33 release log frame 2327.
    (637140., 0., (G, G, G), False),          # 18:33 release log frame 2446.
    (419614., 37850., (G, G, K), True),       # 18:33 release log frame 2878.
    (0., 49284., (K,), True),                 # 18:33 log: single black ratio 1.208178.
    (221104., 0., (G,), True),                # Oct 9 20:34 frame 251, single with side face.
    (278116., 0., (G, G), True),              # Oct 13 18:46 frame 1083, two green.
    (428908., 14666., (G, G), True),          # Black side face is below the new 30% threshold.
    (500830., 13784., (G, G), True),          # Tilted black sliver is below 30%; undercount retained.
    (509006., 0., (G, G, G), True),           # Oct 9 20:06 frame 1176, three green.
    (519834., 0., (G, G, G), True),           # Oct 9 20:06 frame 1257, three green.
    (567474., 0., (G, G, G), True),           # Oct 9 20:06 frame 1318, three green / exposed sides.
    (0., 48962., (K,), False),                # Oct 9 20:06 frame 3664, blurred single black.
    (0., 53322., (K, K), True),               # Oct 9 21:14 frame 1424, two touching black blocks.
])
def test_evening_measured_legal_cargo_does_not_exceed_capacity(
    profile, green_area_px, black_area_px, expected, resolved,
):
    cargo = observe_near_cargo(measured_cargo(profile, green_area_px, black_area_px, resolved=resolved))
    assert cargo.classes == expected
    assert cargo.count_resolved is resolved
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) is None


@pytest.mark.parametrize("green_area_px,count", [
    (270000., 1), (270002., 2),
    (504000., 2), (504002., 3),
    (665998., 3), (666000., 4),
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


def test_recent_four_green_area_still_exceeds_capacity(profile):
    # Oct 13 18:46 frame 1772 has four visible green blocks, plus a black block.
    cargo = observe_near_cargo(measured_cargo(profile, 745778., 19384., resolved=False))
    assert cargo.classes == (G, G, G, G, K)
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) == (
        "near_cargo_capacity_exceeded:5>3")


@pytest.mark.parametrize("green_area_px,black_area_px", [
    (466514., 0.),           # Oct 9 18:33 frame 2386: three green, overlapping area bands.
    (426266., 0.),           # Oct 13 19:17 frame 2890: cropped three green.
    (486128., 35164.),       # Oct 13 18:46 frame 1691: three green / one black.
])
def test_overlapping_area_bands_are_not_claimed_as_exact_counts(
    profile, green_area_px, black_area_px,
):
    # These three-green photos have LESS area than the two-green 500830 px²
    # counterexample above. This configuration retains the documented undercount;
    # lowering a threshold cannot resolve both kinds of photograph.
    cargo = observe_near_cargo(measured_cargo(profile, green_area_px, black_area_px))
    assert cargo.supply_counts[G] == 2
