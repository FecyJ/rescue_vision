from __future__ import annotations

import rescue_vision.camera.picamera2_source as pi_source_module
import rescue_vision.camera.rpicam_source as rpi_source_module

import importlib
import json
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.types import GroundPoint, UndistortedPixel
from rescue_vision.perception import FakeInferenceBackend, TargetPoseDetector
from rescue_vision.perception import tensorrt_yolo26_pose
from rescue_vision.perception.types import ModelDetection, PoseKeypoint, UndistortedBoundingBox


@pytest.fixture
def preview_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'manual_tests'))
    return importlib.import_module('dual_camera_preview')


def frame(sequence: int) -> CameraFrame:
    return CameraFrame(sequence, monotonic_ns(), np.zeros((80, 120, 3), dtype=np.uint8),
                       {'image_coordinate_system': 'raw_pixel'})


def test_perception_cli_defaults_to_jetson_and_releases_tensorrt(preview_module, monkeypatch):
    module = importlib.import_module("dual_camera_perception")
    config = load_runtime_config("configs/runtime.match.yaml")
    backend = Mock()
    backend.infer.return_value = []
    build_backend = Mock(return_value=backend)
    monkeypatch.setattr(tensorrt_yolo26_pose, "TensorRTYolo26PoseBackend", build_backend)
    monkeypatch.setattr(type(config), "build_geometry", lambda self: SimpleNamespace(
        camera_model=Mock(undistort_image=lambda image: image), ground_projector=None,
    ))
    monkeypatch.setattr("sys.argv", ["dual_camera_perception.py"])

    def check_preview(args, loaded, process):
        assert args.config == Path("configs/runtime.match.yaml")
        assert (loaded.camera.backend, loaded.camera.sensor_id) == ("jetson", 1)
        assert (loaded.near_camera.backend, loaded.near_camera.sensor_id) == ("jetson", 0)
        assert process(0, frame(1)).metadata["targets"] == 0
        assert process(1, frame(2)).metadata["model_detections"] == 0

    monkeypatch.setattr(module, "run_preview", check_preview)
    module.main()

    build_backend.assert_called_once_with(
        engine_path=config.tensorrt.engine_path,
        manifest_path=config.tensorrt.manifest_path,
        score_threshold=config.tensorrt.backend_score_threshold,
        max_detections=config.tensorrt.max_detections,
        use_cuda_graph=config.tensorrt.use_cuda_graph,
        class_map={},
    )
    assert backend.infer.call_count == 2
    backend.close.assert_called_once_with()


def test_slow_inference_keeps_latest_per_camera_and_serves_both(preview_module) -> None:
    entered = Event()
    release = Event()
    completed = Event()
    calls = []
    def process(stream, sample):
        calls.append((stream, sample.sequence))
        if len(calls) == 1:
            entered.set()
            assert release.wait(2)
        if len(calls) == 3:
            completed.set()
        return sample
    worker = preview_module.PreviewWorker(process)
    worker.start()
    try:
        worker.submit(0, frame(0))
        assert entered.wait(2)
        for seq in range(1, 30):
            worker.submit(0, frame(seq))
            worker.submit(1, frame(seq))
        assert len(worker.pending) == 2
        assert worker.latest() == {}
        release.set()
        assert completed.wait(2)
    finally:
        release.set()
        worker.stop()
    assert calls == [(0, 0), (1, 29), (0, 29)]
    assert {stream: sample.sequence for stream, sample in worker.latest().items()} == {0: 29, 1: 29}
    assert not worker.thread.is_alive()


def test_worker_reports_processing_failure(preview_module) -> None:
    failed = Event()
    def process(stream, sample):
        failed.set()
        raise ValueError('bad model tensor')
    worker = preview_module.PreviewWorker(process)
    worker.start()
    worker.submit(0, frame(0))
    assert failed.wait(2)
    worker.thread.join(2)
    with pytest.raises(RuntimeError, match='perception') as error:
        worker.latest()
    assert isinstance(error.value.__cause__, ValueError)
    worker.stop()


def test_near_preview_keeps_raw_identity_capture_time_and_input(preview_module) -> None:
    module = importlib.import_module('dual_camera_perception')
    sample = frame(7)
    detections = [ModelDetection(3, 0.9, UndistortedBoundingBox(20, 20, 70, 65),
                                (PoseKeypoint(UndistortedPixel(45, 60), 0.9),
                                 PoseKeypoint(None, 0), PoseKeypoint(None, 0)))]
    output = module.render_near_model(sample, detections, detection_threshold=0.5, k0_threshold=0.5)
    assert output.sequence == 7
    assert output.timestamp_ns == sample.timestamp_ns
    assert output.metadata['image_coordinate_system'] == 'raw_pixel'
    assert output.metadata['blue_danger_detections'] == 1
    assert output.metadata['result_timestamp_ns'] >= sample.timestamp_ns
    assert not sample.image_bgr.any()
    assert output.image_bgr.any()


@pytest.mark.parametrize('class_id,confidence', [(0, 0.9), (0, 0.2), (4, 0.9), (5, 0.9)])
def test_main_preview_labels_k0_and_preserves_input(preview_module, monkeypatch, class_id, confidence):
    module = importlib.import_module('dual_camera_perception')
    config = load_runtime_config('configs/runtime.match.yaml')
    sample = CameraFrame(7, monotonic_ns(), np.zeros((480, 640, 3), np.uint8),
                         {'image_coordinate_system': 'undistorted_pixel'})
    detection = ModelDetection(class_id, 0.9, UndistortedBoundingBox(20, 40, 160, 200),
                               (PoseKeypoint(UndistortedPixel(70, 180), confidence),
                                PoseKeypoint(None, 0), PoseKeypoint(None, 0)))
    with TargetPoseDetector(
        FakeInferenceBackend([[detection]]), detection_threshold=0.5, k0_threshold=0.5,
        color_classifier=config.perception.color_classifier, max_observation_age_ms=1000,
    ) as detector:
        result = detector.detect_realtime(sample, sample.image_bgr)
    if result.observations:
        result = replace(result, observations=tuple(
            replace(item, ground_point=GroundPoint(350, -40)) for item in result.observations
        ))
    labels = []
    draw_text = cv2.putText

    def record_text(image, text, *args, **kwargs):
        labels.append(text)
        return draw_text(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, 'putText', record_text)
    preview = module.render_main_perception(sample, result, k0_threshold=0.5)
    expected = ('K0 bbox u=90.0 v=200.0 p=0.20' if confidence < 0.5
                else 'K0 u=70.0 v=180.0 p=0.90')
    assert expected in labels
    if result.observations:
        assert 'x=350 y=-40 mm' in labels
    assert preview.any()
    assert not sample.image_bgr.any()
    labels.clear()
    stale = replace(result, observations=(), field_features=None, dropped_stale_age_ms=1500)
    module.render_main_perception(sample, stale, k0_threshold=0.5)
    assert not any(label.startswith('K0') for label in labels)
    assert any('STALE' in label for label in labels)


def test_near_preview_labels_only_reliable_model_k0(preview_module, monkeypatch):
    module = importlib.import_module('dual_camera_perception')
    sample = CameraFrame(7, monotonic_ns(), np.zeros((616, 820, 3), np.uint8))
    labels = []
    monkeypatch.setattr(cv2, 'putText', lambda image, text, *args, **kwargs: labels.append(text))
    for confidence in (0.9, 0.2):
        detection = ModelDetection(0, 0.9, UndistortedBoundingBox(20, 40, 160, 200),
                                   (PoseKeypoint(UndistortedPixel(70, 180), confidence),
                                    PoseKeypoint(None, 0), PoseKeypoint(None, 0)))
        module.render_near_model(sample, [detection], detection_threshold=0.5, k0_threshold=0.5)
    assert [text for text in labels if text.startswith('K0')] == ['K0 (70,180) p=0.90']
    assert not sample.image_bgr.any()


@pytest.mark.parametrize('override', [False, True])
def test_preview_uses_yaml_ports_and_independent_near_settings(preview_module, monkeypatch, override) -> None:
    config = load_runtime_config('configs/runtime.match.yaml')
    config = replace(config, camera=replace(config.camera, backend='rpicam_vid', csi_port=0, exposure_time_us=1000),
                     near_camera=replace(config.near_camera, backend='picamera2', csi_port=1))
    created = []
    closed = []
    class FakeSource:
        def __init__(self, **settings):
            created.append((self.backend, settings))
            self.delivered = False
        def __enter__(self):
            return self
        def __exit__(self, *_):
            closed.append(self.backend)
        def read(self, timeout):
            if self.delivered:
                raise TimeoutError
            self.delivered = True
            return frame(0)
    class Rpicam(FakeSource):
        backend = 'rpicam_vid'
    class Picamera(FakeSource):
        backend = 'picamera2'
    monkeypatch.setattr(rpi_source_module, 'RpicamSource', Rpicam)
    monkeypatch.setattr(pi_source_module, 'Picamera2Source', Picamera)
    parser = preview_module.preview_parser('test')
    argv = ['--headless', '--duration-seconds', '0.01']
    if override:
        argv += ['--main-csi-port', '1', '--near-csi-port', '0']
    args = parser.parse_args(argv)
    preview_module.validate_args(parser, args)
    preview_module.run_preview(args, config)
    assert created == [
        ('rpicam_vid', dict(image_size=config.camera.image_size, fps=config.camera.fps,
                           exposure_time_us=1000, lens_position=config.camera.lens_position, csi_port=1 if override else 0)),
        ('picamera2', dict(image_size=(820, 616), fps=20,
                          exposure_time_us=config.near_camera.exposure_time_us, lens_position=None, csi_port=0 if override else 1)),
    ]
    assert closed == ['picamera2', 'rpicam_vid']


def test_dual_recording_writes_original_pixels_with_matching_metadata(preview_module, monkeypatch, tmp_path):
    from rescue_vision.camera import build

    config = load_runtime_config("configs/runtime.match.yaml")
    samples = [
        CameraFrame(sequence, monotonic_ns(), np.full((*settings.image_size[::-1], 3), sequence, np.uint8),
                    {"argus_capture_id": sequence + 100})
        for sequence, settings in ((10, config.camera), (20, config.near_camera))
    ]
    sources = []
    for sample in samples:
        source = Mock()
        source.__enter__ = Mock(return_value=source)
        source.__exit__ = Mock(return_value=False)
        source.read.side_effect = [sample] + [TimeoutError()] * 20
        sources.append(source)
    monkeypatch.setattr(build, "build_camera_source", Mock(side_effect=sources))
    args = preview_module.preview_parser("test").parse_args(["--headless", "--duration-seconds", "0.01"])
    recording = tmp_path / "recording"

    preview_module.run_preview(args, config, record_dir=recording)

    assert (recording / "runtime.yaml").read_bytes() == args.config.read_bytes()
    for role, sample in zip(("main", "near"), samples):
        session = recording / role
        row = json.loads((session / "frames.jsonl").read_text())
        assert (row["sequence"], row["timestamp_ns"], row["metadata"]) == (
            sample.sequence, sample.timestamp_ns, dict(sample.metadata),
        )
        np.testing.assert_array_equal(cv2.imread(str(session / row["image_path"])), sample.image_bgr)
        assert json.loads((session / "session.json").read_text())["statistics"]["written_frames"] == 1


def test_near_preview_displays_native_pixels_without_resize(preview_module, monkeypatch):
    image = np.full((616, 820, 3), 180, np.uint8)
    sample = CameraFrame(1, monotonic_ns(), image)
    shown = []
    monkeypatch.setattr(cv2, "resize", lambda *a, **kw: pytest.fail("near preview resized"))
    monkeypatch.setattr(cv2, "imshow", lambda title, pixels: shown.append(pixels))
    preview_module.display_frame("near", sample, None)
    assert shown[0].shape == image.shape
    np.testing.assert_array_equal(image, np.full((616, 820, 3), 180, np.uint8))


def test_gtk_preview_continues_until_window_closes(preview_module, monkeypatch):
    from rescue_vision.camera import build

    source = Mock()
    source.read.return_value = frame(0)
    source.__enter__ = Mock(return_value=source)
    source.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(build, "build_camera_source", lambda settings: source)
    monkeypatch.setattr(cv2, "imshow", Mock())
    wait_key = Mock(side_effect=[-1, -1, ord("q")])
    monkeypatch.setattr(cv2, "waitKey", wait_key)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: -1)
    rectangles = Mock(side_effect=[(0, 0, 120, 80), (0, 0, 120, 80), (-1, -1, -1, -1)])
    monkeypatch.setattr(cv2, "getWindowImageRect", rectangles)
    close_windows = Mock()
    monkeypatch.setattr(cv2, "destroyAllWindows", close_windows)

    args = preview_module.preview_parser("test").parse_args([])
    preview_module.run_preview(args, load_runtime_config("configs/runtime.match.yaml"))

    assert wait_key.call_count == 2
    assert source.read.call_count == 4
    assert source.__exit__.call_count == 2
    close_windows.assert_called_once_with()
