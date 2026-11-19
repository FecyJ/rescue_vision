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
        config, gripper_boundary_margin_px=0, gripper_min_inside_fraction=.60,
        left_inner_edge_normalized=((.1, .4), (.1, .6), (.1, .85)),
        right_inner_edge_normalized=((.9, .4), (.9, .6), (.9, .85)),
    ))


def crossing_frame(bottom_fraction: float, capture_ms: int = 10) -> CameraFrame:
    image = np.full((616, 820, 3), 245, np.uint8)
    cv2.rectangle(image, (350, round(.30 * 616)),
                  (500, round(bottom_fraction * 616)), (0, 140, 245), -1)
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
    assert closure_ready(observation, (ORANGE,)) == (item.closed_overlap_fraction >= .60)
    assert observe_near_cargo(observation).classes == ((ORANGE,) if expected else ())


def test_majority_inside_does_not_require_centroid_inside():
    config = load_near_camera_detector_config(PROFILE)
    dimensions = np.array((820, 616))
    config = replace(
        config, gripper_boundary_margin_px=0, gripper_min_inside_fraction=.60,
        left_inner_edge_normalized=tuple(map(tuple, np.array(((100, 100), (450, 300), (100, 500))) / dimensions)),
        right_inner_edge_normalized=tuple(map(tuple, np.array(((700, 100), (700, 300), (700, 500))) / dimensions)),
    )
    image = np.full((616, 820, 3), 245, np.uint8)
    cv2.rectangle(image, (300, 200), (500, 400), (0, 140, 245), -1)
    observation = NearCameraDetector(config).detect(CameraFrame(1, 0, image))
    item, = observation.targets
    polygon = np.array([(p.u, p.v) for p in observation.closure_polygon], np.float32)
    assert cv2.pointPolygonTest(polygon, (item.center.u, item.center.v), False) < 0
    assert item.inside_closed_gripper and item.inside_closure
    assert closure_ready(observation, (ORANGE,)) == (item.closed_overlap_fraction >= .60)


def test_current_claw_follows_reviewed_independent_inner_edges_to_image_rear():
    observation = NearCameraDetector(load_near_camera_detector_config(PROFILE)).detect(
        CameraFrame(1, 0, np.full((616, 820, 3), 245, np.uint8)))
    # Inner wall trace in the native 820x616 capture at 23:39.
    landmarks = ((351, 144), (298, 165), (251, 190), (214, 215), (178, 245), (148, 275),
                 (124, 305), (110, 325), (94, 350), (79, 380), (64, 415), (51, 455),
                 (43, 495), (37, 540), (35, 580), (34, 615), (722, 615), (718, 580),
                 (704, 540), (681, 495), (652, 455), (618, 415), (583, 380), (543, 350),
                 (500, 325), (459, 305), (417, 275), (391, 245), (375, 215), (365, 190),
                 (360, 165), (358, 144))
    assert len(observation.closure_polygon) == len(landmarks)
    for point, expected in zip(observation.closure_polygon, landmarks):
        assert np.linalg.norm(np.array((point.u, point.v)) - expected) < 1
    rear = len(landmarks) // 2
    assert [point.v for point in observation.closure_polygon[rear-1:rear+1]] == pytest.approx([615, 615])


def test_forward_camera_profile_excludes_black_face_in_front_of_inner_wall():
    # A black face beyond the current right inner wall remains visible,
    # without turning the single green cargo into a mixed load.
    config = load_near_camera_detector_config(PROFILE)
    image = np.full((616, 820, 3), 245, np.uint8)
    cv2.rectangle(image, (350, 340), (500, 510), (0, 245, 0), -1)
    cv2.fillPoly(image, [np.array(((610, 170), (700, 210), (680, 250)), np.int32)],
                 (25, 25, 25))
    observation = NearCameraDetector(config).detect(CameraFrame(1, 0, image))
    black, = (t for t in observation.targets if t.appearance_class is TargetClass.BLACK_CORE)
    assert 0 <= black.closed_overlap_fraction < config.gripper_min_inside_fraction
    assert not black.inside_closed_gripper
    assert observe_near_cargo(observation).classes == (TargetClass.GREEN_SUPPLY,)
    assert closure_ready(observation, (TargetClass.GREEN_SUPPLY,))

    # A black block actually behind the inner wall remains cargo.
    inside = np.full((616, 820, 3), 245, np.uint8)
    cv2.fillPoly(inside, [np.array(((375, 325), (475, 450), (350, 450)), np.int32)],
                 (25, 25, 25))
    loaded = NearCameraDetector(config).detect(CameraFrame(2, 1, inside))
    assert observe_near_cargo(loaded).classes == (TargetClass.BLACK_CORE,)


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
    pickup = sequence(near_camera_control=True, max_observation_age_ms=1200,
                      forward_speed_m_s=.3, deceleration_m_s2=2., terminal_speed_gain_s_inv=4.)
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
            detected = detector.detect(crossing_frame(.82, capture_ms))
            latest = replace(detected, published_timestamp_ns=ms * 1_000_000)
        decision = pickup.step(ms * 1_000_000, None, cumulative_distance_m=distance,
                               near_observation=latest)
        if distance * 1000 < plan.forward_distance_mm and brake_ms is None and decision.state is not GripperWidthPickupState.STOPPING:
            assert decision.state in {GripperWidthPickupState.OPENING, GripperWidthPickupState.FORWARD}
            assert decision.linear_velocity_m_s > 0
        distance += decision.linear_velocity_m_s * poll_ms / 1000
        if decision.state is GripperWidthPickupState.STOPPING:
            brake_ms = brake_ms or ms
        if decision.state is GripperWidthPickupState.CLOSING:
            assert pickup.motion_evidence.stationary_since(ms * 1_000_000) is not None
        if decision.state is GripperWidthPickupState.COMPLETE:
            complete_ms = ms
            assert pickup.result.capture_confirmed
            break
    assert brake_ms is not None and 0 < distance * 1000 <= plan.forward_distance_mm + 1
    assert complete_ms is not None and complete_ms < 3500
