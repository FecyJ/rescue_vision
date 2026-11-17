"""Same-frame model diagnostics and independent ISP/undistortion preview stages."""
from __future__ import annotations

from contextlib import contextmanager
import importlib
from itertools import chain, repeat
import json
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.camera.tuning_preview import run_tuning_preview
from rescue_vision.config import load_runtime_config
from rescue_vision.perception.backend import FakeInferenceBackend
from rescue_vision.perception.detector import TargetPoseDetector
from rescue_vision.perception import far_camera_preview as module
from rescue_vision.perception.types import ModelDetection, PoseKeypoint, UndistortedBoundingBox
from rescue_vision.geometry.types import UndistortedPixel
from test_pose_input_comparison import camera


def raw_frame():
    image = np.arange(32 * 24 * 3, dtype=np.uint8).reshape(24, 32, 3)
    return CameraFrame(18, monotonic_ns(), image, {"image_coordinate_system": "raw_pixel",
                                               "timestamp_source": "host_frame_received_monotonic"})


def detection(kind=0):
    point = PoseKeypoint(UndistortedPixel(12, 15), .9)
    unused = PoseKeypoint(None, 0)
    slots = (point, PoseKeypoint(UndistortedPixel(4, 15), .2),
             PoseKeypoint(UndistortedPixel(22, 15), .8)) if kind == 5 else (point, unused, unused)
    return ModelDetection(kind, .8, UndistortedBoundingBox(2, 2, 28, 22), slots)


def detector(backend):
    config = load_runtime_config('configs/runtime.match.yaml')
    return TargetPoseDetector(backend, detection_threshold=.25, k0_threshold=.5,
                              color_classifier=config.perception.color_classifier,
                              max_observation_age_ms=1000)


def test_six_class_diagnostics_keep_absent_classes_and_keypoint_semantics():
    rows = {row.model_class.value: row for row in module.detection_quality(
        tuple(detection(kind) for kind in (0, 3, 5)), keypoint_threshold=.5)}
    assert len(rows) == 6
    assert rows['blue_danger'].count == 1
    assert rows['blue_danger'].reliable_keypoints == rows['blue_danger'].expected_keypoints == 1
    assert rows['safe_zone'].reliable_keypoints == 2 and rows['safe_zone'].expected_keypoints == 3
    assert rows['black_core'].count == 0 and rows['black_core'].mean_confidence is None
    assert rows['black_core'].min_confidence is None


def test_processing_publishes_same_frame_before_drawing_and_keeps_original_pixels(monkeypatch):
    model = camera()
    backend = FakeInferenceBackend([[detection(kind) for kind in range(6)]])
    frame = raw_frame()
    unchanged = frame.image_bgr.copy()
    samples, events = [], []
    def publish(sample):
        events.append('publish')
        samples.append(sample)
    original = module.render_target_observations
    def render(*args, **kwargs):
        events.append('draw')
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'render_target_observations', render)
    with detector(backend) as inference:
        process = module.FarCameraProcessor(model, detector=inference, keypoint_threshold=.5,
                                           settings_id='isp-epoch-A', on_result=publish)
        output = process(frame)
    assert events == ['publish', 'draw'] and backend.closed
    assert np.array_equal(frame.image_bgr, unchanged)
    assert output.sequence == frame.sequence and output.timestamp_ns == frame.timestamp_ns
    assert output.metadata['image_coordinate_system'] == 'undistorted_pixel'
    sample = samples[0]
    assert sample.raw_frame is frame
    assert np.array_equal(sample.undistorted_frame.image_bgr, model.undistort_image(unchanged))
    assert sample.result.frame_sequence == frame.sequence
    record = sample.as_record()
    assert record['settings_id'] == 'isp-epoch-A'
    assert record['frame_timestamp_ns'] == record['timing']['capture_timestamp_ns'] == frame.timestamp_ns
    assert record['calibration_id'] == 'synthetic_test'
    assert record['class_quality']['blue_danger']['count'] == 1
    assert len(record['model_detections']) == 6
    json.dumps(record, allow_nan=False)


def test_undistort_only_needs_no_model_and_does_not_publish_detection_quality():
    model = camera()
    publish = Mock()
    frame = raw_frame()
    process = module.FarCameraProcessor(model, keypoint_threshold=.5, settings_id='A', on_result=publish)
    output = process(frame)
    assert np.array_equal(output.image_bgr, model.undistort_image(frame.image_bgr))
    assert output.metadata['visualization_overlay'] is False
    publish.assert_not_called()


def test_raw_and_processed_recordings_keep_matching_identity_and_coordinate_metadata(tmp_path):
    frame = raw_frame()
    source = Mock(image_size=(32, 24))
    source.read.side_effect = chain([frame], repeat(TimeoutError()))
    process = module.FarCameraProcessor(camera(), keypoint_threshold=.5, settings_id='A')
    run_tuning_preview(source, tmp_path, headless=True, duration_s=.05,
                       record_interval_s=0, process=process)
    source.stop.assert_called_once_with()
    raw = json.loads((tmp_path / 'recording/frames.jsonl').read_text())
    prepared = json.loads((tmp_path / 'processed/frames.jsonl').read_text())
    assert (raw['sequence'], raw['timestamp_ns']) == (prepared['sequence'], prepared['timestamp_ns'])
    assert raw['metadata']['image_coordinate_system'] == 'raw_pixel'
    assert prepared['metadata']['image_coordinate_system'] == 'undistorted_pixel'
    assert prepared['metadata']['calibration_id'] == 'synthetic_test'
    session = json.loads((tmp_path / 'processed/session.json').read_text())
    assert session['image_coordinate_system'] == 'undistorted_pixel'
    saved = cv2.imread(str(tmp_path / 'recording' / raw['image_path']))
    assert np.array_equal(saved, frame.image_bgr)


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'manual_tests'))
    return importlib.import_module('far_camera_preview')


def test_new_entry_keeps_all_isp_options_and_dry_run_never_loads_model(cli, monkeypatch, capsys):
    config = load_runtime_config('configs/runtime.match.yaml')
    for method in ('build_geometry', 'build_camera_model', 'build_target_pose_detector'):
        monkeypatch.setattr(type(config), method, Mock(side_effect=AssertionError('hardware/geometry loaded')))
    entry = importlib.import_module('far_camera_perception')
    entry.main(['--dry-run', '--exposure-us', '2000', '--ev', '1', '--tnr', 'off',
                '--isp-modules', 'black-level', 'awb', 'ccm'])
    plan = json.loads(capsys.readouterr().out)
    assert plan['processing']['detect'] is True and plan['processing']['undistort'] is True
    assert plan['isp_modules'] == ['black-level', 'awb', 'ccm']
    assert 'exposuretimerange=2000000 2000000' in plan['command']
    assert plan['settings_id']


def test_settings_id_changes_with_isp_controls_and_stage_selection(cli, capsys):
    cli.main(['--dry-run', '--detect', '--ev', '0'])
    first = json.loads(capsys.readouterr().out)
    cli.main(['--dry-run', '--detect', '--ev', '1'])
    second = json.loads(capsys.readouterr().out)
    assert first['settings_id'] != second['settings_id']
    cli.main(['--dry-run', '--undistort'])
    third = json.loads(capsys.readouterr().out)
    assert third['processing']['detect'] is False and third['processing']['undistort'] is True


def test_failed_camera_start_closes_model_before_restoring_isp(cli, tmp_path, monkeypatch):
    events = []
    config = load_runtime_config('configs/runtime.match.yaml')
    backend = FakeInferenceBackend([])
    inference = detector(backend)
    original_close = backend.close
    def close():
        events.append('model closed')
        original_close()
    backend.close = close
    monkeypatch.setattr(type(config), 'build_geometry', lambda self: SimpleNamespace(
        camera_model=camera(), ground_projector=None))
    monkeypatch.setattr(type(config), 'build_target_pose_detector', lambda self, **kwargs: inference)
    source = Mock(image_size=(32, 24))
    source.command.return_value = ['fake-camera']
    source.start.side_effect = RuntimeError('camera start failed')
    source.stop.side_effect = lambda: events.append('camera closed')
    monkeypatch.setattr(cli, 'build_camera_source', lambda *_, **__: source)
    @contextmanager
    def isp(*_):
        events.append('isp install')
        try:
            yield
        finally:
            events.append('isp restore')
    monkeypatch.setattr(cli, 'temporary_isp', isp)
    with pytest.raises(RuntimeError, match='camera start failed'):
        cli.main(['--detect', '--headless', '--duration-seconds', '1',
                  '--output-dir', str(tmp_path / 'session')])
    assert events == ['isp install', 'camera closed', 'model closed', 'isp restore']
    assert backend.closed
