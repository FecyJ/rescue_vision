"""Reviewed 19:18/19:28 single-load areas after the near-camera angle change.

Areas are native 820x616 closed-envelope contour intersections, not model
plans or whole contours. Raw photos and the frozen replay stay local under
output/near_supply_area_20261021; sample selection is documented in the
near-camera acceptance document. These are tuning samples, not a holdout set.
"""
from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.near_gripper import observe_near_cargo
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from test_near_gripper_control import G, K, near


SINGLE_AREAS = (
    (G, "1918", 440, 47972.43815196593),
    (G, "1918", 481, 48536.81207078711),
    (G, "1918", 522, 42505.98969374457),
    (G, "1918", 563, 48993.0),
    (G, "1918", 2266, 46127.5),
    (G, "1918", 2307, 50728.0),
    (G, "1918", 2389, 42426.83442507521),
    (G, "1928", 389, 45628.5),
    (G, "1928", 429, 41203.8499793265),
    (G, "1928", 470, 44548.287214015196),
    (G, "1928", 2665, 45538.379588601165),
    (K, "1918", 1376, 7372.894460700231),
    (K, "1918", 2348, 8884.5),
    (K, "1918", 2389, 8864.0),
    (K, "1928", 1567, 7997.5),
    (K, "1928", 1607, 8838.907027498908),
    (K, "1928", 3069, 9348.176633699972),
    (K, "1928", 3110, 9282.0),
)


@pytest.mark.parametrize("kind,index", [(G, 0), (K, 1)])
def test_current_denominator_covers_at_least_ninety_percent_of_reviewed_single_areas(kind, index):
    profile = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    reference = (profile.green_single_area_px, profile.black_single_area_px)[index]
    areas = sorted(area for sample_kind, _, _, area in SINGLE_AREAS if sample_kind is kind)
    # Nearest-rank P90: a seven-frame sample needs all seven to cover >=90%.
    p90 = areas[math.ceil(.90 * len(areas)) - 1]
    assert p90 <= reference < p90 + 500
    assert sum(area <= reference for area in areas) / len(areas) >= .90


@pytest.mark.parametrize("kind,run,frame,occupied_area", SINGLE_AREAS)
def test_reviewed_single_area_counts_one_with_current_profile(kind, run, frame, occupied_area):
    profile = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    obs = near(700, (kind,))
    obs = replace(obs, single_supply_area_px=(profile.green_single_area_px, profile.black_single_area_px),
        supply_count_round_up_fraction=profile.supply_count_round_up_fraction,
        targets=(replace(obs.targets[0], visible_area_px=occupied_area, closed_overlap_fraction=1.,
                         instances_resolved=False, quality=("unresolved_contact",)),))
    assert observe_near_cargo(obs).classes == (kind,), (run, frame)
