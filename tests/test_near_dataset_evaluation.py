"""Curated near datasets keep exclusions and class truth separate from counts."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.evaluation.near_camera import evaluate_near_camera_images, score_near_camera_observations
from rescue_vision.perception.near_camera import NearCameraDetector
from rescue_vision.perception.types import TargetClass


@pytest.fixture
def detector():
    return NearCameraDetector(load_near_camera_detector_config(
        Path(__file__).resolve().parents[1] / 'configs/near_camera.white_board.yaml'))


def annotation(frames):
    return {'classes': [kind.value for kind in TargetClass], 'image_size': [820, 616], 'frames': frames}


def test_selected_dataset_uses_both_batches_and_never_decodes_excluded_frame(detector, tmp_path):
    frames = {}
    for batch in ('first', 'second'):
        path = tmp_path / batch / '1_100.jpg'
        path.parent.mkdir()
        cv2.imwrite(str(path), np.full((616, 820, 3), 240, np.uint8))
        frames[f'{batch}/1_100.jpg'] = {'counts': [0]*4, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    frames['excluded/2_200.jpg'] = {'excluded_reason': 'safe_zone'}  # Deliberately absent.
    labels = tmp_path / 'annotations.json'
    labels.write_text(json.dumps(annotation(frames)))
    report = evaluate_near_camera_images(tmp_path, detector, tmp_path / 'report',
                                         annotations_path=labels, selected_only=True)
    assert report['decoded_frames'] == 2
    assert report['validation']['scored_frames'] == 2
    assert report['validation']['excluded_frames'] == {'excluded/2_200.jpg': 'safe_zone'}
    assert report['validation']['annotation_frames_without_result'] == []
    assert report['unreadable_files'] == []
    assert (tmp_path / 'report/overlays/first/1_100.jpg').is_file()
    assert (tmp_path / 'report/overlays/second/1_100.jpg').is_file()


def test_selected_dataset_rejects_modified_source_image(detector, tmp_path):
    cv2.imwrite(str(tmp_path / '1_100.jpg'), np.full((616, 820, 3), 240, np.uint8))
    labels = tmp_path / 'annotations.json'
    labels.write_text(json.dumps(annotation({'1_100.jpg': {'counts': [0]*4, 'sha256': 'incorrect'}})))
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        evaluate_near_camera_images(tmp_path, detector, tmp_path / 'report',
                                    annotations_path=labels, selected_only=True)


@pytest.mark.parametrize('filename,sequence,captured_ns', [
    ('969_1001403333320.jpg', 969, 1001403333320),
    ('000001_969_1001403333320.jpg', 969, 1001403333320),
])
def test_replay_preserves_device_identity_for_automatic_and_manual_captures(
        detector, tmp_path, filename, sequence, captured_ns):
    cv2.imwrite(str(tmp_path / filename), np.full((616, 820, 3), 240, np.uint8))
    report = evaluate_near_camera_images(tmp_path, detector, tmp_path / 'report')
    assert report['decoded_frames'] == 1
    observed = json.loads((tmp_path / 'report/observations.jsonl').read_text())
    assert observed['filename'] == filename
    assert observed['frame_sequence'] == sequence
    assert observed['captured_timestamp_ns'] == captured_ns


def test_missing_selected_frame_remains_missing_evidence(detector, tmp_path):
    labels = tmp_path / 'annotations.json'
    labels.write_text(json.dumps(annotation({'1_100.jpg': {'counts': [0]*4}})))
    report = evaluate_near_camera_images(tmp_path, detector, tmp_path / 'report',
                                         annotations_path=labels, selected_only=True)
    assert report['validation']['scored_frames'] == 0
    assert report['validation']['annotation_frames_without_result'] == ['1_100.jpg']


def test_unknown_blue_quantity_still_scores_danger_presence_and_cargo(detector):
    image = np.full((616, 820, 3), 240, np.uint8)
    hsv = np.uint8([[[105, 240, 200]]])
    color = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
    cv2.rectangle(image, (250, 300), (350, 400), color, -1)
    result = detector.detect(CameraFrame(1, 100, image))
    truth = {'counts': [0, 0, 0, None], 'present_classes': ['blue_danger'],
             'cargo_counts': [0, 0, 0, None], 'cargo_present_classes': ['blue_danger']}
    report = score_near_camera_observations({'f': result}, annotation({'f': truth}))
    assert report['per_class']['blue_danger']['tp'] == 1
    assert report['per_class']['blue_danger']['count_scored_frames'] == 0
    assert report['cargo_per_class']['blue_danger']['tp'] == 1
    assert report['cargo_per_class']['blue_danger']['count_scored_frames'] == 0
    missing = replace(result, targets=())
    report = score_near_camera_observations({'f': missing}, annotation({'f': truth}))
    assert report['per_class']['blue_danger']['fn'] == 1
    assert report['cargo_per_class']['blue_danger']['fn'] == 1
    assert {f['scope'] for f in report['failures']} == {'presence', 'cargo_presence'}


def test_small_black_quantity_does_not_hide_mixed_kind_truth(detector):
    image = np.full((616, 820, 3), 240, np.uint8)
    cv2.fillPoly(image, [np.int32([(350, 380), (430, 380), (390, 300)])], (0, 0, 0))
    result = detector.detect(CameraFrame(1, 100, image))
    truth = {'counts': [0, 1, 0, 0], 'cargo_counts': [0, None, 0, 0],
             'cargo_present_classes': ['black_core']}
    report = score_near_camera_observations({'f': result}, annotation({'f': truth}))
    assert report['cargo_per_class']['black_core']['tp'] == 1
    assert report['cargo_per_class']['black_core']['count_scored_frames'] == 0
