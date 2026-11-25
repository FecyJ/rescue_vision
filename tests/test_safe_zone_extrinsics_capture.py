from __future__ import annotations

from dataclasses import replace
from itertools import count
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rescue_vision.calibration import capture_extrinsics_safe_zone as cli
from rescue_vision.calibration import safe_zone_preview as preview_module
from rescue_vision.calibration.safe_zone_samples import (
    assign_safe_zone_color, average_keypoints, collect_station, frame_record, parse_robot_pose,
)
from rescue_vision.camera.calibration_binding import JetsonCalibrationBinding
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.camera_model import CameraCalibration, CameraModel, CameraModelType
from rescue_vision.geometry.types import UndistortedPixel
from rescue_vision.perception.field_feature_types import (
    FieldFeatureDetectionResult, FieldFeatureQuality, FieldPoseKeypoint, SafeZoneColor, SafeZoneObservation,
)
from rescue_vision.perception.backend import FakeInferenceBackend
from rescue_vision.perception import TargetPoseDetector
from rescue_vision.perception.types import ModelDetection, PoseKeypoint, UndistortedBoundingBox


BINDING = {"camera_model": "imx708_wide", "sensor_pixel_array_size": [80, 60], "scaler_crop": [0, 0, 80, 60]}


@pytest.fixture
def camera_model():
    matrix = np.array([[60., 0, 40], [0, 60, 30], [0, 0, 1]])
    return CameraModel(CameraCalibration("test_intrinsics", CameraModelType.PINHOLE,
        (80, 60), matrix, np.zeros(5), matrix, 1., "imx708_wide", (80, 60), (0, 0, 80, 60)))


def raw_frame(sequence, timestamp_ns):
    return CameraFrame(sequence, timestamp_ns, np.zeros((60, 80, 3), dtype=np.uint8),
                       {"lens_position": 1., "image_coordinate_system": "raw_pixel"})


def zone(color=SafeZoneColor.RED, shift=0., missing=()):
    points = tuple(FieldPoseKeypoint(None, None, 0) if i in missing else
                   FieldPoseKeypoint(UndistortedPixel(u + shift, 40.), None, .8)
                   for i, u in enumerate((40., 10., 70.)))
    quality = frozenset({FieldFeatureQuality.IDENTITY_UNRESOLVED}) if color is SafeZoneColor.UNKNOWN else frozenset()
    return SafeZoneObservation(UndistortedBoundingBox(1, 1, 79, 59), *points, color, .9, quality)


def features(raw, zones):
    return FieldFeatureDetectionResult(raw.sequence, raw.timestamp_ns,
                                       raw.timestamp_ns + 600_000_000, (80, 60), tuple(zones), None)


@pytest.mark.parametrize("color", [SafeZoneColor.RED, SafeZoneColor.BLUE])
def test_operator_color_replaces_all_inferred_identities_without_changing_geometry(color):
    raw = raw_frame(1, 1_000_000_000)
    original = features(raw, [zone(SafeZoneColor.RED), zone(SafeZoneColor.BLUE),
        replace(zone(SafeZoneColor.UNKNOWN, missing=(2,)), quality=frozenset({
            FieldFeatureQuality.IDENTITY_UNRESOLVED, FieldFeatureQuality.KEYPOINT_UNAVAILABLE}))])
    assigned = assign_safe_zone_color(original, color)
    assert [item.physical_color for item in assigned.safe_zones] == [color] * 3
    assert [item.physical_color for item in original.safe_zones] == [SafeZoneColor.RED, SafeZoneColor.BLUE, SafeZoneColor.UNKNOWN]
    assert assigned.safe_zones[-1].quality == frozenset({FieldFeatureQuality.KEYPOINT_UNAVAILABLE})
    assert FieldFeatureQuality.IDENTITY_UNRESOLVED in original.safe_zones[-1].quality
    for before, after in zip(original.safe_zones, assigned.safe_zones):
        assert after == replace(before, physical_color=color,
                                quality=before.quality - {FieldFeatureQuality.IDENTITY_UNRESOLVED})
    assert replace(assigned, safe_zones=original.safe_zones) == original


def test_average_separates_colors_missing_points_and_ambiguous_instances():
    raw = raw_frame(1, 1_000_000_000)
    frames = [frame_record(raw, features(raw, zones)) for zones in (
        [zone(shift=0), zone(SafeZoneColor.BLUE, shift=2)],
        [zone(shift=2, missing=(2,)), zone(SafeZoneColor.BLUE, shift=4)],
        [zone(shift=70), zone(shift=90), zone(SafeZoneColor.UNKNOWN)],
        [],
    )]
    red, blue = average_keypoints(frames, 2)
    assert red["ambiguous_frame_count"] == 1
    assert red["keypoints"]["K0"]["mean_uv"] == [41., 40.]
    assert red["keypoints"]["K0"]["std_uv_px"] == [1., 0.]
    assert red["keypoints"]["K0"]["sample_count"] == 2
    assert red["keypoints"]["K2"]["mean_uv"] is None
    assert red["keypoints"]["K2"]["sample_count"] == 1
    assert blue["keypoints"]["K0"]["mean_uv"] == [43., 40.]


@pytest.mark.parametrize("text", ["nan 0 90", "1 2 inf", "1 2", "a b c"])
def test_pose_rejects_invalid_operator_input(text):
    with pytest.raises(ValueError):
        parse_robot_pose(text)


def test_pose_preserves_field_position_and_degree_heading():
    pose = parse_robot_pose("100, -200, 90")
    assert (pose.position.x, pose.position.y, pose.heading_rad) == pytest.approx((100, -200, np.pi / 2))


@pytest.mark.parametrize("raw_inference", [False, True])
@pytest.mark.parametrize("color", [SafeZoneColor.RED, SafeZoneColor.BLUE])
def test_real_detector_collects_unprojected_keypoints_with_600ms_latency(camera_model, tmp_path, raw_inference, color):
    config = load_runtime_config("configs/runtime.match.yaml")
    image = np.full((60, 80, 3), (0, 0, 255), dtype=np.uint8)
    raw = [CameraFrame(i, 1_100_000_000 + i * 300_000_000, image.copy(),
                       {"lens_position": 1., "image_coordinate_system": "raw_pixel"}) for i in range(2)]
    model_zone = ModelDetection(5, .9, UndistortedBoundingBox(1, 1, 79, 59), tuple(
        PoseKeypoint(UndistortedPixel(u, 40), .9) for u in (40., 10., 70.)))
    backend = FakeInferenceBackend([[model_zone], [model_zone]])
    current_time_ns = raw[0].timestamp_ns

    def read(**kwargs):
        nonlocal current_time_ns
        frame = next(pending)
        current_time_ns = frame.timestamp_ns + 600_000_000
        return frame
    with TargetPoseDetector(backend, detection_threshold=.5, k0_threshold=.5,
            color_classifier=config.perception.color_classifier, max_observation_age_ms=8000,
            safe_zone_color=config.perception.safe_zone_color,
            raw_camera_model=camera_model if raw_inference else None,
            clock_ns=lambda: current_time_ns) as detector:
        pending = iter(raw)
        record = collect_station(SimpleNamespace(read=read), detector,
            camera_model, parse_robot_pose("0 0 90"), tmp_path / "station", binding=BINDING,
            requested_timestamp_ns=1_000_000_000, frame_count=2, minimum_samples=2,
            raw_inference=raw_inference, clock_ns=lambda: 1_500_000_000, safe_zone_color=color)
    assert backend.closed
    assert record["has_averaged_keypoints"]
    assert record["safe_zone_color"] == color.value
    assert record["zones"][0]["physical_color"] == color.value
    assert record["zones"][0]["keypoints"]["K0"]["mean_uv"] == pytest.approx([40., 40.])


@pytest.mark.parametrize("name,value", [("camera_model", "other"), ("scaler_crop", [1, 0, 79, 60]),
                                        ("sensor_pixel_array_size", [160, 120])])
def test_capture_rejects_mismatched_camera_conditions(camera_model, name, value):
    with pytest.raises(ValueError, match=name):
        camera_model.calibration.validate_capture_binding({**BINDING, "lens_position": 1., name: value})


@pytest.mark.parametrize("lens", [None, 1.1])
def test_capture_rejects_unknown_or_mismatched_focus(camera_model, lens):
    with pytest.raises(ValueError, match="lens_position"):
        camera_model.calibration.validate_capture_binding({**BINDING, "lens_position": lens})


def test_jetson_safe_zone_capture_checks_focus_of_the_sampled_frame(camera_model, tmp_path):
    binding = JetsonCalibrationBinding(sensor_id=1, sensor_mode=1, rotation_deg=180, focus_position=410)
    camera_model = CameraModel(replace(camera_model.calibration, jetson_binding=binding))
    pending = iter([
        replace(raw_frame(1, 1_100_000_000), metadata=binding.metadata()),
        replace(raw_frame(2, 1_400_000_000), metadata={**binding.metadata(), "focus_position": 420}),
    ])
    detector = SimpleNamespace(detect=lambda frame, image: SimpleNamespace(field_features=features(frame, [zone()])))
    directory = tmp_path / "station"
    with pytest.raises(ValueError, match="focus_position=420"):
        collect_station(SimpleNamespace(read=lambda **kwargs: next(pending)), detector,
            camera_model, parse_robot_pose("0 0 90"), directory, binding=binding.metadata(),
            requested_timestamp_ns=1_000_000_000, frame_count=2, minimum_samples=2,
            clock_ns=lambda: 1_500_000_000, raw_inference=False)

    saved = [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]
    assert len(saved) == 1
    assert saved[0]["metadata"]["focus_position"] == 410
    assert json.loads((directory / "station.json").read_text())["status"] == "error"


@pytest.mark.parametrize("raw_inference", [False, True])
def test_collect_uses_post_request_distinct_frames_and_keeps_slow_results(camera_model, tmp_path, raw_inference):
    pending = iter([raw_frame(0, 900_000_000), raw_frame(1, 1_100_000_000),
                    raw_frame(1, 1_100_000_000), raw_frame(2, 1_400_000_000)])
    source = SimpleNamespace(read=lambda **kwargs: next(pending))
    calls = []

    def detect(frame, image):
        calls.append(frame)
        return SimpleNamespace(field_features=features(frame, [zone(shift=frame.sequence)]))

    directory = tmp_path / "station_001"
    record = collect_station(source, SimpleNamespace(detect=detect), camera_model,
        parse_robot_pose("100 -200 90"), directory, binding=BINDING,
        requested_timestamp_ns=1_000_000_000, frame_count=2, minimum_samples=2,
        clock_ns=lambda: 1_500_000_000, raw_inference=raw_inference, save_images=True)
    assert record["status"] == "complete"
    assert record["skipped"] == {"old_or_duplicate_frame": 2}
    assert [frame.sequence for frame in calls] == [1, 2]
    assert {frame.metadata["image_coordinate_system"] for frame in calls} == {
        "raw_pixel" if raw_inference else "undistorted_pixel"}
    assert record["robot_pose"] == {"x_mm": 100., "y_mm": -200., "heading_deg": 90.}
    assert record["zones"][0]["keypoints"]["K0"]["mean_uv"] == [41.5, 40.]
    saved = [json.loads(line) for line in (directory / "frames.jsonl").read_text().splitlines()]
    assert saved[0]["capture_timestamp_ns"] == 1_100_000_000
    assert saved[0]["result_timestamp_ns"] == 1_700_000_000
    assert (directory / saved[0]["raw_image"]).is_file()
    assert "ground" not in json.dumps(saved)
    assert json.loads((directory / "station.json").read_text()) == record


@pytest.mark.parametrize("failure", ["timeout", "interrupt", "disk"])
def test_partial_station_is_preserved_on_timeout_interrupt_or_write_failure(camera_model, tmp_path, monkeypatch, failure):
    frames = iter([raw_frame(1, 1_100_000_000), raw_frame(2, 1_400_000_000)])
    times = count(1_000_000_000, 100_000_000)
    detections = 0

    def read(**kwargs):
        if detections:
            if failure == "interrupt":
                raise KeyboardInterrupt
            if failure == "disk":
                monkeypatch.setattr("rescue_vision.calibration.safe_zone_samples.cv2.imwrite", lambda *args: False)
            if failure == "timeout":
                raise TimeoutError
        return next(frames)

    def detect(frame, image):
        nonlocal detections
        detections += 1
        return SimpleNamespace(field_features=features(frame, [zone()]))

    kwargs = dict(binding=BINDING, requested_timestamp_ns=1_000_000_000, frame_count=2,
                  minimum_samples=2, timeout_s=.5, clock_ns=lambda: next(times), save_images=True)
    directory = tmp_path / "station"
    if failure == "timeout":
        result = collect_station(SimpleNamespace(read=read), SimpleNamespace(detect=detect), camera_model,
            parse_robot_pose("0 0 0"), directory, **kwargs)
        assert result["status"] == "timeout"
    else:
        with pytest.raises(KeyboardInterrupt if failure == "interrupt" else OSError):
            collect_station(SimpleNamespace(read=read), SimpleNamespace(detect=detect), camera_model,
                parse_robot_pose("0 0 0"), directory, **kwargs)
    result = json.loads((directory / "station.json").read_text())
    assert result["frame_count"] == 1
    assert not result["has_averaged_keypoints"]
    assert result["zones"][0]["keypoints"]["K0"]["mean_uv"] is None


@pytest.mark.parametrize("display", [False, True])
@pytest.mark.parametrize("color_arg", [None, "blue"])
@pytest.mark.parametrize("exit_path", ["quit", "interrupt", "error", "binding"])
def test_cli_uses_intrinsics_only_and_releases_resources(camera_model, tmp_path, monkeypatch, exit_path, display, color_arg):
    config = load_runtime_config("configs/runtime.match.yaml")
    original_path = tmp_path / "intrinsics.json"
    original_path.write_text("{}")
    selected_path = tmp_path / "selected.json"
    selected_path.write_text("{\"selected\": true}")
    config = replace(config, geometry=replace(config.geometry, intrinsics_path=original_path),
                     camera=replace(config.camera, backend="picamera2", lens_position=1.))
    monkeypatch.setattr(cli, "load_runtime_config", lambda path: config)
    def build_camera_model(self):
        assert self.geometry.intrinsics_path == selected_path
        return camera_model

    monkeypatch.setattr(type(config), "build_camera_model", build_camera_model)
    monkeypatch.setattr(type(config), "build_geometry", lambda self: pytest.fail("must not load ground mapping"))
    closed = []
    build_arguments = []

    def detector_builder(self, **kwargs):
        build_arguments.append((self.processing.max_observation_age_ms, kwargs))
        return SimpleNamespace(close=lambda: closed.append("detector"))

    monkeypatch.setattr(type(config), "build_target_pose_detector", detector_builder)
    source = SimpleNamespace(start=lambda: None, stop=lambda: closed.append("source"),
        read=lambda: raw_frame(0, 0))
    binding = {**BINDING, "lens_position": 1.}
    if exit_path == "binding":
        binding["camera_model"] = "bad"
    monkeypatch.setattr(cli, "capture_binding", lambda source, frame: binding)
    monkeypatch.setattr(cli, "build_camera_source", lambda settings: source)
    inputs = iter(["0 0 90", "q"] if exit_path != "quit" else ["q"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    preview = SimpleNamespace(prompt=lambda prompt: next(inputs), show_sample=lambda *args: None,
                              close=lambda: closed.append("preview"))
    color = SafeZoneColor(color_arg or "red")
    raw_inference = color_arg is not None

    def build_preview(*args, **kwargs):
        assert kwargs["safe_zone_color"] is color
        assert kwargs["raw_inference"] is raw_inference
        return preview

    monkeypatch.setattr(cli, "SafeZoneCapturePreview", build_preview)

    def collect(*args, **kwargs):
        assert kwargs["on_sample"] == (preview.show_sample if display else None)
        assert kwargs["safe_zone_color"] is color
        assert kwargs["raw_inference"] is raw_inference
        if exit_path == "interrupt":
            raise KeyboardInterrupt
        raise OSError("disk full")

    monkeypatch.setattr(cli, "collect_station", collect)
    args = ["--session", str(tmp_path / "session"), "--intrinsics", str(selected_path)]
    if display:
        args.append("--display")
    if raw_inference:
        args.append("--raw-inference")
    if color_arg is not None:
        args.extend(["--safe-zone-color", color_arg])
    if exit_path in {"error", "binding"}:
        with pytest.raises(OSError if exit_path == "error" else ValueError):
            cli.main(args)
    else:
        cli.main(args)
    assert closed == (["preview"] if display and exit_path != "binding" else []) + ["source", "detector"]
    assert build_arguments[0][0] == 8000
    assert "ground_projector" not in build_arguments[0][1]
    assert build_arguments[0][1]["raw_camera_model"] is (camera_model if raw_inference else None)
    if exit_path != "binding":
        saved = json.loads((tmp_path / "session/session.json").read_text())
        assert saved["safe_zone_color"] == color.value
        assert saved["inference_input"] == ("raw_pixel" if raw_inference else "undistorted_pixel")
        assert saved["intrinsics_source_path"] == str(selected_path)
        assert (tmp_path / "session/intrinsics.json").read_text() == selected_path.read_text()


@pytest.fixture
def preview_gui(monkeypatch):
    state = SimpleNamespace(images=[], key=-1, visible=-1, width=100, destroyed=[])
    cv = preview_module.cv2
    monkeypatch.setattr(cv, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv, "resizeWindow", lambda *args: None)
    monkeypatch.setattr(cv, "imshow", lambda title, image: state.images.append(image.copy()))
    monkeypatch.setattr(cv, "waitKey", lambda *args: state.key)
    monkeypatch.setattr(cv, "getWindowProperty", lambda *args: state.visible)
    monkeypatch.setattr(cv, "getWindowImageRect", lambda *args: (0, 0, state.width, 100))
    monkeypatch.setattr(cv, "destroyWindow", lambda title: state.destroyed.append(title))
    return state


@pytest.mark.parametrize("raw_inference", [False, True])
@pytest.mark.parametrize("color", [SafeZoneColor.RED, SafeZoneColor.BLUE])
def test_sample_preview_matches_saved_frame_and_undistorted_canvas(camera_model, tmp_path, monkeypatch, preview_gui, raw_inference, color):
    camera_model = CameraModel(replace(camera_model.calibration, D=np.array([.3, -.1, 0., 0., 0.])))
    image = np.arange(60 * 80 * 3, dtype=np.uint8).reshape(60, 80, 3)
    frames = [replace(raw_frame(i, 1_100_000_000 + i * 300_000_000), image_bgr=image.copy()) for i in range(2)]
    pending = iter(frames)
    source = SimpleNamespace(read=lambda **kwargs: next(pending))
    calls = []

    def detect(frame, image):
        calls.append(frame.sequence)
        return SimpleNamespace(field_features=features(frame, [zone()]))

    detector = SimpleNamespace(detect=detect)
    preview = preview_module.SafeZoneCapturePreview(source, detector, camera_model,
        binding=BINDING, raw_inference=raw_inference, frame_count=2, safe_zone_color=color)
    render = preview_module.render_target_observations
    displayed = []

    def render_spy(image, observations, **kwargs):
        assert kwargs["field_features"].safe_zones[0].physical_color is color
        displayed.append(image.copy())
        return render(image, observations, **kwargs)

    monkeypatch.setattr(preview_module, "render_target_observations", render_spy)
    directory = tmp_path / "station"

    def on_sample(frame, found, count):
        saved = (directory / "frames.jsonl").read_text().splitlines()
        assert len(saved) == count
        assert json.loads(saved[-1])["frame_sequence"] == frame.sequence == found.frame_sequence
        assert json.loads(saved[-1])["zones"][0]["physical_color"] == color.value
        preview.show_sample(frame, found, count)

    try:
        result = collect_station(source, detector, camera_model, parse_robot_pose("0 0 90"), directory,
            binding=BINDING, requested_timestamp_ns=1_000_000_000, frame_count=2, minimum_samples=2,
            clock_ns=lambda: 1_500_000_000, raw_inference=raw_inference, on_sample=on_sample,
            safe_zone_color=color)
    finally:
        preview.close()
    assert result["status"] == "complete"
    assert calls == [0, 1]  # Display consumes the same result, without another inference.
    assert len(preview_gui.images) == 2
    for canvas in displayed:
        np.testing.assert_array_equal(canvas, camera_model.undistort_image(image))
    np.testing.assert_array_equal(frames[0].image_bgr, image)
    assert preview_gui.destroyed == [preview.viewer.title]


@pytest.mark.parametrize("quit_action", ["q", "escape", "close"])
def test_preview_exit_preserves_current_sample(camera_model, tmp_path, preview_gui, quit_action):
    preview_gui.key = ord("q") if quit_action == "q" else 27 if quit_action == "escape" else -1
    if quit_action == "close":
        preview_gui.width = -1
    source = SimpleNamespace(read=lambda **kwargs: raw_frame(1, 1_100_000_000))
    detector = SimpleNamespace(detect=lambda frame, image: SimpleNamespace(field_features=features(frame, [zone()])))
    preview = preview_module.SafeZoneCapturePreview(source, detector, camera_model,
        binding=BINDING, raw_inference=False, frame_count=2)
    directory = tmp_path / "station"
    try:
        with pytest.raises(KeyboardInterrupt):
            collect_station(source, detector, camera_model, parse_robot_pose("0 0 90"), directory,
                binding=BINDING, requested_timestamp_ns=1_000_000_000, frame_count=2,
                minimum_samples=2, clock_ns=lambda: 1_500_000_000, on_sample=preview.show_sample)
    finally:
        preview.close()
    saved = json.loads((directory / "station.json").read_text())
    assert saved["status"] == "interrupted"
    assert saved["frame_count"] == 1
    assert len((directory / "frames.jsonl").read_text().splitlines()) == 1
    assert preview_gui.destroyed


@pytest.mark.parametrize("raw_inference", [False, True])
def test_pose_input_keeps_preview_live_without_creating_samples(camera_model, tmp_path, monkeypatch, preview_gui, raw_inference):
    pending = iter([raw_frame(i, 1_100_000_000 + i * 300_000_000) for i in range(2)])
    source = SimpleNamespace(read=lambda **kwargs: next(pending))
    calls = []

    def detect(frame, image):
        calls.append(frame.metadata["image_coordinate_system"])
        return SimpleNamespace(field_features=features(frame, [zone()]))

    preview = preview_module.SafeZoneCapturePreview(source, SimpleNamespace(detect=detect), camera_model,
        binding=BINDING, raw_inference=raw_inference, frame_count=10)
    readiness = iter([([], [], []), ([], [], []), ([True], [], [])])
    monkeypatch.setattr(preview_module.select, "select", lambda *args: next(readiness))
    monkeypatch.setattr(preview_module.sys, "stdin", io.StringIO("100 -200 90\n"))
    try:
        assert preview.prompt("pose > ") == "100 -200 90"
    finally:
        preview.close()
    assert len(preview_gui.images) == 2
    assert calls == ["raw_pixel" if raw_inference else "undistorted_pixel"] * 2
    assert not list(tmp_path.iterdir())
