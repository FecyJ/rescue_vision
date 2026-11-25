from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import monotonic, monotonic_ns, sleep
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.ground_projector import GroundProjector
from rescue_vision.geometry.types import RawPixel, UndistortedPixel
from rescue_vision.perception import PerceptionFrameRenderer, TargetPoseDetector
from rescue_vision.perception.backend import FakeInferenceBackend
from rescue_vision.perception.detector import MODEL_GROUND_FORWARD_BIAS_MM
from rescue_vision.perception.types import ModelDetection, PoseKeypoint, UndistortedBoundingBox
from test_pose_input_comparison import camera


def make_detector(model, detections, backend=None):
    config = load_runtime_config('configs/runtime.match.yaml')
    return TargetPoseDetector(
        backend or FakeInferenceBackend([detections]), raw_camera_model=model,
        ground_projector=GroundProjector(np.eye(3)),
        detection_threshold=.25, k0_threshold=.5,
        color_classifier=config.perception.color_classifier,
        max_observation_age_ms=2000,
        safe_zone_color=replace(config.perception.safe_zone_color, enabled=False),
        center_cross_refinement=replace(config.perception.center_cross_refinement, enabled=False),
    )


def model_detection(kind=0, point=UndistortedPixel(8, 12)):
    return ModelDetection(kind, .9, UndistortedBoundingBox(2, 3, 22, 20),
                          (PoseKeypoint(point, .9 if point is not None else 0),
                           PoseKeypoint(None, 0), PoseKeypoint(None, 0)))


@pytest.mark.parametrize("enabled", [False, True])
def test_removed_match_raw_inference_switch_is_rejected(tmp_path, enabled):
    data = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    data["match"]["raw_inference_enabled"] = enabled
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(data))

    with pytest.raises(ValueError, match="Unknown keys.*raw_inference_enabled"):
        load_runtime_config(path)


def test_output_roi_is_identical_to_slice_of_full_undistortion():
    model=camera();image=np.arange(32*24*3,dtype=np.uint8).reshape(24,32,3)
    full=model.undistort_image(image)
    for roi in [(0,0,8,8),(5,7,20,21),(24,16,32,24)]:
        x0,y0,x1,y1=roi
        assert np.array_equal(model.undistort_image(image,output_roi=roi),full[y0:y1,x0:x1])


@pytest.mark.parametrize('missing', [False, True])
def test_raw_model_points_and_hsv_geometry_use_same_undistorted_canvas(monkeypatch, missing):
    model=camera();detection=model_detection(point=None if missing else UndistortedPixel(8,12))
    image=np.zeros((24,32,3),np.uint8);image[3:20,2:22]=(0,255,0)
    frame=CameraFrame(37,1_000_000_000,image,{'image_coordinate_system':'raw_pixel'})
    full=model.undistort_image(image)
    remap=Mock(wraps=model.undistort_image);monkeypatch.setattr(model,'undistort_image',remap)
    backend=FakeInferenceBackend([[detection]])
    infer=Mock(wraps=backend.infer);backend.infer=infer
    detector=make_detector(model,[detection],backend)
    try:
        result=detector.detect(frame,image,result_timestamp_ns=1_010_000_000)
        assert infer.call_args.args[0] is frame.image_bgr
        assert remap.call_count==1 and remap.call_args.kwargs['output_roi'] is not None
        observation=result.observations[0]
        expected=model.undistort_pixel(RawPixel(12,20) if missing else RawPixel(8,12))
        assert observation.k0==expected
        assert observation.ground_point.x==pytest.approx(expected.u+MODEL_GROUND_FORWARD_BIAS_MM)
        assert observation.ground_point.y==pytest.approx(expected.v)
        assert result.model_detections[0].keypoints[0].point == (None if missing else expected)
        reference=make_detector(None,list(result.model_detections))
        try:
            ref=reference.detect(frame,full,result_timestamp_ns=1_010_000_000)
            assert np.array_equal(observation.color_segmentation.mask,
                                  ref.observations[0].color_segmentation.mask)
        finally:
            reference.close()
        assert observation.frame_sequence==37 and observation.capture_timestamp_ns==frame.timestamp_ns
    finally:
        detector.close()
    assert backend.closed


def test_raw_safe_zone_keypoints_are_converted_without_full_frame_remap(monkeypatch):
    model=camera();remap=Mock(wraps=model.undistort_image);monkeypatch.setattr(model,'undistort_image',remap)
    points=[UndistortedPixel(12,16),UndistortedPixel(4,18),UndistortedPixel(20,18)]
    detection=replace(model_detection(5),keypoints=tuple(PoseKeypoint(p,.9) for p in points))
    detector=make_detector(model,[detection]);frame=CameraFrame(2,1_000_000_000,np.zeros((24,32,3),np.uint8))
    try:
        zone=detector.detect(frame,frame.image_bgr,result_timestamp_ns=1_010_000_000).field_features.safe_zones[0]
        assert [zone.ground_anchor.undistorted,zone.image_left_landmark.undistorted,zone.image_right_landmark.undistorted]==model.undistort_pixels([RawPixel(p.u,p.v) for p in points])
        remap.assert_not_called()
    finally:
        detector.close()


def test_raw_near_side_fence_samples_below_target_box():
    model = camera()
    target = replace(model_detection(), box=UndistortedBoundingBox(8, 5, 18, 12))
    zone = replace(model_detection(5), box=UndistortedBoundingBox(2, 2, 26, 20))
    hsv = np.full((24, 32, 3), (130, 150, 140), dtype=np.uint8)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    frame = CameraFrame(2, 1_000_000_000, image, {'image_coordinate_system': 'raw_pixel'})
    detector = make_detector(model, [target, zone])
    try:
        result = detector.detect(frame, image, result_timestamp_ns=1_010_000_000)
        observation = result.observations[0]
        assert observation.near_side_purple_fence_checked
        assert observation.near_side_purple_fence_visible
        full = model.undistort_image(image)
        reference = make_detector(None, list(result.model_detections))
        try:
            expected = reference.detect(frame, full, result_timestamp_ns=1_010_000_000)
            assert expected.observations[0].near_side_purple_fence_visible
        finally:
            reference.close()
    finally:
        detector.close()


@pytest.mark.parametrize('delay_s',[.3,.6])
def test_raw_inference_result_progresses_with_5ms_polling(monkeypatch,delay_s):
    model=camera();remap=Mock(wraps=model.undistort_image);monkeypatch.setattr(model,'undistort_image',remap)
    backend=FakeInferenceBackend([[model_detection(3)]])
    infer=backend.infer
    def slow_infer(image):
        sleep(delay_s);return infer(image)
    backend.infer=slow_infer
    renderer=PerceptionFrameRenderer(lambda:make_detector(model,[],backend),render_enabled=False,report_timing=False)
    renderer.start()
    frame=CameraFrame(9,monotonic_ns(),np.full((24,32,3),(255,0,0),np.uint8))
    try:
        renderer.submit(frame);deadline=monotonic()+delay_s+.5
        snapshot=None;polls=0
        while snapshot is None and monotonic()<deadline:
            snapshot=renderer.latest_snapshot();polls+=1;sleep(.005)
        assert polls>10 and snapshot is not None and snapshot.observations
        assert snapshot.capture_timestamp_ns==frame.timestamp_ns
        assert snapshot.observations[0].k0==model.undistort_pixel(RawPixel(8,12))
        assert all(call.kwargs.get('output_roi') is not None for call in remap.call_args_list)
        assert renderer.latest() is None
    finally:
        renderer.stop()


def test_raw_frame_identity_is_checked_before_backend_inference():
    backend = FakeInferenceBackend([[model_detection()]])
    infer = Mock(wraps=backend.infer)
    backend.infer = infer
    detector = make_detector(camera(), [], backend)
    frame = CameraFrame(1, 1_000_000_000, np.zeros((24, 32, 3), np.uint8),
                        {'image_coordinate_system': 'undistorted_pixel'})
    try:
        with pytest.raises(ValueError, match="raw_pixel.*undistorted_pixel"):
            detector.detect(frame, frame.image_bgr)
        infer.assert_not_called()
    finally:
        detector.close()


def test_converted_point_outside_canvas_is_unavailable_and_box_outside_is_skipped():
    from rescue_vision.geometry.camera_model import CameraModel
    base = camera().calibration
    new_K = base.new_K.copy()
    new_K[0, 2] = 25
    model = CameraModel(replace(base, new_K=new_K))
    visible = model_detection(point=UndistortedPixel(31, 12))
    outside = replace(visible, box=UndistortedBoundingBox(29, 8, 32, 16))
    detector = make_detector(model, [visible, outside])
    frame = CameraFrame(5, 1_000_000_000, np.zeros((24, 32, 3), np.uint8))
    try:
        result = detector.detect(frame, frame.image_bgr, result_timestamp_ns=1_010_000_000)
        assert len(result.model_detections) == len(result.observations) == 1
        assert result.model_detections[0].keypoints[0] == PoseKeypoint(None, 0)
        assert result.observations[0].k0 == model.undistort_pixel(RawPixel(12, 20))
        result.model_detections[0].box.validate_image_size(model.image_size)
    finally:
        detector.close()
