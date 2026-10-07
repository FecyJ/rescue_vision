"""Fixed main-camera jaw masking and removal of K0 distance exclusion."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import UndistortedPixel
from rescue_vision.perception import (
    FakeInferenceBackend, ModelDetection, PoseKeypoint,
    TargetPoseDetector, UndistortedBoundingBox,
)
from test_match_near_field import _sequence
from test_match import snapshot
from test_near_field_grasp import target


def model_target(class_id, centre, image_size=(2304, 1296), *, k0=None, half_size=(40, 40)):
    width, height = image_size
    u, v = centre[0]*width, centre[1]*height
    du, dv = half_size
    return ModelDetection(class_id, .9,
        UndistortedBoundingBox(u-du, v-dv, u+du, v+dv),
        (PoseKeypoint(k0 or UndistortedPixel(u, v+dv), .9),
         PoseKeypoint(None, 0.), PoseKeypoint(None, 0.)))


def detect(detections, image_size=(2304, 1296), *, polygon=None):
    config = load_runtime_config('configs/runtime.match.yaml')
    width, height = image_size
    im = np.full((height, width, 3), 114, dtype=np.uint8)
    with TargetPoseDetector(FakeInferenceBackend([detections]),
            detection_threshold=.25, k0_threshold=.5,
            color_classifier=config.perception.color_classifier,
            max_observation_age_ms=800, clock_ns=lambda: 100,
            main_gripper_exclusion_polygon_normalized=(
                config.perception.main_gripper_exclusion_polygon_normalized
                if polygon is None else polygon)) as detector:
        return detector.detect(CameraFrame(1, 100, im), im, result_timestamp_ns=100)


@pytest.mark.parametrize('class_id', [0, 1, 2, 3])
@pytest.mark.parametrize('image_size', [(2304, 1296), (1152, 648)])
def test_jaw_region_filters_all_four_classes_before_hsv_and_ground(class_id, image_size):
    inside = model_target(class_id, (.52, .86), image_size)
    result = detect([inside], image_size)
    assert result.observations == ()
    # Dataset preannotations preserve original model output for inspection.
    assert result.model_detections == (inside,)


@pytest.mark.parametrize('centre', [(.51, .60), (.20, .86), (.85, .86), (.34, .78)])
@pytest.mark.parametrize('class_id', [0, 3])
def test_front_and_side_targets_survive_even_when_box_or_k0_overlaps(centre, class_id):
    # The bounding box / K0 reaches into the exclusion; its centre is outside.
    item = model_target(class_id, centre, k0=UndistortedPixel(1200, 1200), half_size=(220, 120))
    result = detect([item])
    assert len(result.observations) == 1
    assert result.observations[0].k0 == item.keypoints[0].point


def test_scene_landmarks_inside_jaw_region_are_not_masked():
    items = [model_target(class_id, (.52, .86)) for class_id in (4, 5)]
    result = detect(items)
    assert result.field_features.center_cross is not None
    assert len(result.field_features.safe_zones) == 1


def test_empty_polygon_disables_mask():
    assert len(detect([model_target(0, (.52, .86))], polygon=()).observations) == 1


@pytest.mark.parametrize('x', [100., 174.4, 177.3])
def test_close_new_supply_remains_selectable_in_greedy_seed_group_and_commit(x):
    seq = _sequence(transports=1)
    seq._greedy_active = True
    seq._transport_target_classes = (target().observation.target_class,)
    item = target(x=x, timestamp=100)
    seq._latest_heading_rad = 0.
    seq._last_timestamp_ns = 100
    seq._record_pose_history(100, 0., 0.)
    seq._latest_perception = snapshot(1, 100, item.observation)
    tracked, = seq._tracker.update(100, (item.observation,))
    assert seq.grasp_excluded_observation_indices(seq._latest_perception) == frozenset()
    assert seq._find_approach_seed(100) is tracked
    assert seq._transport_group_size(tracked, 100) == 1
    assert seq._observation_is_selectable(item.observation, seq._latest_perception)


@pytest.mark.parametrize('polygon', [[[.5, .7]], [[.5, .7], [.8, 1], [1.2, 1]],
    [[.5, .7], [.8, 1], [float('nan'), 1]], [[.5, .7], [.8, 1], [True, 1]]])
def test_runtime_rejects_invalid_image_polygon(tmp_path, polygon):
    raw = yaml.safe_load(Path('configs/runtime.match.yaml').read_text())
    raw['perception']['main_gripper_exclusion_polygon_normalized'] = polygon
    p = tmp_path/'runtime.yaml'
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match='main_gripper_exclusion_polygon_normalized'):
        load_runtime_config(p)


@pytest.mark.parametrize('name', ['match', 'match_nb', 'strategy'])
def test_production_configs_share_main_camera_region_and_keep_range_hysteresis(name):
    config = load_runtime_config(f'configs/runtime.{name}.yaml')
    assert len(config.perception.main_gripper_exclusion_polygon_normalized) == 10
    assert config.near_field_grasp.range_hysteresis_mm == 50.


def test_runtime_passes_region_to_production_detector(monkeypatch):
    config = load_runtime_config('configs/runtime.match.yaml')
    backend = FakeInferenceBackend([[model_target(0, (.52, .86))]])
    monkeypatch.setattr(type(config.hailo), 'build_backend', lambda self: backend)
    im = np.full((1296, 2304, 3), 114, dtype=np.uint8)
    with config.build_target_pose_detector() as detector:
        result = detector.detect(CameraFrame(1, 100, im), im, result_timestamp_ns=100)
        assert result.observations == ()
