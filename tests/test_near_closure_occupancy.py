from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest
import yaml

from rescue_vision.app.near_gripper import closure_ready, observe_near_cargo
from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception.types import TargetClass
from test_gripper_width_sequence import motion_sample, sequence, start
from test_near_field_grasp import selector, target


PROFILE = "configs/near_camera.white_board.yaml"
ORANGE = TargetClass.ORANGE_INJURED


def rectangular_detector() -> NearCameraDetector:
    config = load_near_camera_detector_config(PROFILE)
    return NearCameraDetector(replace(
        config, gripper_boundary_margin_px=0,
        left_inner_edge_normalized=((.1, .4), (.1, .6), (.1, .85)),
        right_inner_edge_normalized=((.9, .4), (.9, .6), (.9, .85)),
    ))


def crossing_frame(bottom_fraction: float, capture_ms: int = 10) -> CameraFrame:
    image = np.full((1232, 1640, 3), 245, np.uint8)
    cv2.rectangle(image, (700, round(.30 * 1232)),
                  (1000, round(bottom_fraction * 1232)), (0, 140, 245), -1)
    return CameraFrame(capture_ms, capture_ms * 1_000_000, image)


@pytest.mark.parametrize("bottom_fraction,expected", [(.53, False), (.58, True)])
def test_tip_crossing_uses_sixty_percent_visible_area(bottom_fraction, expected):
    observation = rectangular_detector().detect(crossing_frame(bottom_fraction))
    assert len(observation.targets) == 1
    item = observation.targets[0]
    assert min(p.v for p in item.contour) < min(p.v for p in observation.closure_polygon)
    assert item.instances_resolved and not item.quality
    assert item.inside_closed_gripper is expected
    assert item.inside_closure is expected
    assert closure_ready(observation, (ORANGE,)) is expected
    assert observe_near_cargo(observation).classes == ((ORANGE,) if expected else ())


def test_majority_inside_does_not_require_centroid_inside():
    config = load_near_camera_detector_config(PROFILE)
    dimensions = np.array((1640, 1232))
    config = replace(
        config, gripper_boundary_margin_px=0,
        left_inner_edge_normalized=tuple(map(tuple, np.array(((200, 200), (900, 600), (200, 1000))) / dimensions)),
        right_inner_edge_normalized=tuple(map(tuple, np.array(((1400, 200), (1400, 600), (1400, 1000))) / dimensions)),
    )
    image = np.full((1232, 1640, 3), 245, np.uint8)
    cv2.rectangle(image, (600, 400), (1000, 800), (0, 140, 245), -1)
    observation = NearCameraDetector(config).detect(CameraFrame(1, 0, image))
    item, = observation.targets
    polygon = np.array([(p.u, p.v) for p in observation.closure_polygon], np.float32)
    assert cv2.pointPolygonTest(polygon, (item.center.u, item.center.v), False) < 0
    assert item.inside_closed_gripper and item.inside_closure
    assert closure_ready(observation, (ORANGE,))


def test_shifted_installation_follows_independent_inner_edges_and_board_front():
    observation = NearCameraDetector(load_near_camera_detector_config(PROFILE)).detect(
        CameraFrame(1, 0, np.full((1232, 1640, 3), 245, np.uint8)))
    # Independent landmarks read from the supplied screenshot, mapped from
    # its camera display rectangle (183,171)-(1484,1149) to raw pixels.
    landmarks = ((817, 412), (699, 459), (569, 529), (474, 623),
                 (411, 739), (385, 869), (382, 1003), (1260, 1006),
                 (1270, 904), (1250, 802), (1190, 670), (1093, 568),
                 (965, 485), (842, 436))
    assert len(observation.closure_polygon) == len(landmarks)
    for point, (screen_u, screen_v) in zip(observation.closure_polygon, landmarks):
        expected = np.array(((screen_u - 183) / 1301 * 1640,
                             (screen_v - 171) / 978 * 1232))
        assert np.linalg.norm(np.array((point.u, point.v)) - expected) < 4
    assert observation.closure_polygon[0].v < observation.closure_polygon[-1].v


@pytest.mark.parametrize("change", ["missing", "outside_image", "unequal_lengths"])
def test_right_inner_edge_profile_requires_explicit_valid_points(tmp_path, change):
    from pathlib import Path

    profile = yaml.safe_load(Path(PROFILE).read_text())
    if change == "missing":
        del profile["right_inner_edge_normalized"]
    elif change == "outside_image":
        profile["right_inner_edge_normalized"][0] = [1.1, .2]
    else:
        profile["right_inner_edge_normalized"].pop()
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(profile))
    with pytest.raises(ValueError, match="right_inner_edge_normalized|equal point counts"):
        load_near_camera_detector_config(path)


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
def test_tip_crossing_occupancy_advances_with_slow_near_and_no_main_frames(poll_ms, delay_ms, period_ms):
    detector = rectangular_detector()
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200)
    plan = selector().select((target(1, cls=ORANGE),)).plan
    start(pickup, plan)
    latest = None
    brake_ms = complete_ms = None
    distance = 0.0
    for ms in range(poll_ms, 4000, poll_ms):
        if ms % 10 == 0:
            pickup.observe_motion(motion_sample(ms * 1_000_000, count=round(distance * 10000)))
        if ms >= delay_ms and (ms - delay_ms) % period_ms == 0:
            capture_ms = ms - delay_ms
            detected = detector.detect(crossing_frame(.58, capture_ms))
            latest = replace(detected, published_timestamp_ns=ms * 1_000_000)
        decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
                               near_observation=latest)
        distance += decision.linear_velocity_m_s * poll_ms / 1000
        if decision.state is GripperWidthPickupState.STOPPING:
            brake_ms = brake_ms or ms
        if decision.state is GripperWidthPickupState.CLOSING:
            assert pickup.motion_evidence.stationary_since(ms * 1_000_000) is not None
        if decision.state is GripperWidthPickupState.COMPLETE:
            complete_ms = ms
            assert pickup.result.capture_confirmed
            break
    assert brake_ms is not None and brake_ms <= delay_ms + period_ms + poll_ms
    assert complete_ms is not None and complete_ms < 3500
