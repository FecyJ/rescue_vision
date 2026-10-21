from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from test_gripper_width_sequence import sequence, start
from test_near_field_grasp import selector, target
from test_near_gripper_control import G, K, O, near


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('kind', [G, K, O])
@pytest.mark.parametrize('fraction,closes', [(.60, False), (.80, False), (.899999, False), (.90, True)])
def test_formal_single_pickup_keeps_moving_until_ninety_percent(kind, fraction, closes):
    config = load_runtime_config(ROOT / 'configs/runtime.match.yaml')
    pickup = sequence(near_camera_control=True,
        entry_min_inside_fraction=config.near_field_grasp.entry_min_inside_fraction)
    start(pickup, selector().select((target(x=440, cls=kind),)).plan)
    observation = near(200, (kind,))
    observation = replace(observation, targets=tuple(replace(t,
        closed_overlap_fraction=fraction, inside_closed_gripper=False,
        inside_closure=False, instances_resolved=False, quality=('unresolved_contact',))
        for t in observation.targets))
    decision = pickup.step(200_000_000, None, cumulative_distance_m=.01,
                           near_observation=observation)
    assert decision.state is (GripperWidthPickupState.STOPPING if closes else GripperWidthPickupState.FORWARD)
    if closes:
        assert decision.gripper_angles_deg == pickup.closed_angles
    else:
        assert decision.linear_velocity_m_s > 0
        assert decision.gripper_angles_deg is None


@pytest.mark.parametrize('top,inside', [(100, False), (140, True)])
def test_production_near_profile_requires_ninety_percent_for_full_entry(top, inside):
    config = load_near_camera_detector_config(ROOT / 'configs/near_camera.white_board.yaml')
    # A rectangular test corridor makes the two visible occupied-area fractions
    # straddle 90%, independently of the real installation's curved walls.
    config = replace(config, gripper_boundary_margin_px=0,
        left_inner_edge_normalized=((.1, .25), (.1, .6), (.1, .98)),
        right_inner_edge_normalized=((.9, .25), (.9, .6), (.9, .98)))
    image = np.full((616, 820, 3), 245, np.uint8)
    cv2.rectangle(image, (300, top), (500, 500), (0, 245, 0), -1)
    observation = NearCameraDetector(config).detect(CameraFrame(1, 1_000_000, image))
    green, = [t for t in observation.targets if t.appearance_class is G]
    assert .80 < green.closed_overlap_fraction < .99
    assert green.inside_closed_gripper is inside
