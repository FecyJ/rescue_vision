from __future__ import annotations

from pathlib import Path
import json

import cv2
import numpy as np
import pytest
import yaml

from manual_tests import update_near_gripper_envelope as cli
from rescue_vision.calibration.near_gripper_envelope import (
    collect_near_frames,
    envelope_profile_text,
    extract_gripper_envelope,
    median_near_image,
)
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector


PROFILE = Path(__file__).resolve().parents[1] / "configs/near_camera.white_board.yaml"


@pytest.fixture
def config():
    return load_near_camera_detector_config(PROFILE)


def purple_scene(config, *, shadow=False, noise=False):
    """合成紫地、灰爪和白挡板；测试不依赖设备或本地采集资产。"""
    width, height = config.image_size
    image = np.full((height, width, 3), (160, 70, 150), np.uint8)
    left = np.asarray([(350, 122), (270, 175), (170, 270), (90, 400), (65, 520), (75, 615)])
    right = np.asarray([(362, 122), (390, 175), (460, 270), (630, 400), (720, 520), (740, 615)])
    interior = np.zeros((height, width), np.uint8)
    cv2.fillPoly(interior, [np.vstack((left, right[::-1]))], 255)
    # 爪的外侧也有同色地面，不能取整幅图的紫色最左/最右像素。
    cv2.fillPoly(image, [np.vstack((left + (-28, 0), left[::-1]))], (115, 115, 115))
    cv2.fillPoly(image, [np.vstack((right, right[::-1] + (35, 0)))], (135, 135, 135))
    cv2.line(image, (320, 121), (395, 121), (120, 120, 120), 8)
    if shadow:
        # 阴影覆盖左内壁和中央地面，只有亮度变化，色调/饱和度保持。
        shade = np.zeros(interior.shape, np.uint8)
        cv2.ellipse(shade, (250, 360), (220, 270), 0, 0, 360, 255, -1)
        affected = (shade != 0) & (interior != 0)
        image[affected] = np.rint(image[affected] * 0.22).astype(np.uint8)
        cv2.line(image, (170, 390), (620, 480), (15, 15, 15), 9)
    cv2.rectangle(image, (130, 550), (660, 615), (240, 240, 240), -1)
    if noise:
        random = np.random.default_rng(42)
        for x, y in random.integers((0, 140), (width, height), (200, 2)):
            cv2.circle(image, (int(x), int(y)), 1, (160, 70, 150), -1)
    return image, left, right


@pytest.mark.parametrize("shadow,noise", [(False, False), (True, False), (True, True)])
def test_purple_floor_follows_inner_walls_through_shadow_and_board(config, shadow, noise):
    image, expected_left, expected_right = purple_scene(config, shadow=shadow, noise=noise)
    result = extract_gripper_envelope(image, config)

    assert len(result.left_edge) == len(result.right_edge) == 24
    assert result.left_edge[0].v == result.right_edge[0].v
    assert result.left_edge[-1].v == result.right_edge[-1].v == 615
    for actual, expected in ((result.left_edge, expected_left), (result.right_edge, expected_right)):
        # 开口顶部有5px形态学开运算与抗锯齿余量；其余轮廓应贴实际内壁。
        for point in actual[1:]:
            expected_u = np.interp(point.v, expected[:, 1], expected[:, 0])
            assert point.u == pytest.approx(expected_u, abs=4)
    assert result.purple_mask[350, 200] != 0  # 阴影内的紫地仍保留。
    assert result.purple_mask[580, 400] == 0  # 白挡板不属于地面，但不截断内缘。
    assert result.purple_mask[30, 750] == 0  # 爪外紫地不是爪内地面。


def test_shadow_does_not_shrink_envelope(config):
    plain = extract_gripper_envelope(purple_scene(config)[0], config)
    shaded = extract_gripper_envelope(purple_scene(config, shadow=True)[0], config)
    for a, b in zip(plain.left_edge + plain.right_edge, shaded.left_edge + shaded.right_edge):
        assert a.u == pytest.approx(b.u, abs=2)
        assert a.v == b.v


def test_purple_reflection_on_gray_arm_is_not_floor(config):
    image, left, _ = purple_scene(config)
    reflection = np.zeros(image.shape[:2], np.uint8)
    cv2.polylines(reflection, [left], False, 255, 16)
    floor = np.zeros_like(reflection)
    _, _, right = purple_scene(config)
    cv2.fillPoly(floor, [np.vstack((left, right[::-1]))], 255)
    # 低饱和度的紫色反光贴着真正紫地，不能只靠连通域除噪。
    image[(reflection != 0) & (floor == 0)] = (120, 94, 118)
    result = extract_gripper_envelope(image, config)
    for point in result.left_edge[1:]:
        assert point.u == pytest.approx(np.interp(point.v, left[:, 1], left[:, 0]), abs=4)


@pytest.mark.parametrize("scene", ["white", "open", "wrong_size"])
def test_missing_purple_or_open_claw_does_not_produce_an_envelope(config, scene):
    image = np.full((616, 820, 3), (245, 245, 245), np.uint8)
    if scene == "open":
        image[:] = (160, 70, 150)
    elif scene == "wrong_size":
        image = image[:300]
    with pytest.raises(ValueError):
        extract_gripper_envelope(image, config)


def test_median_removes_one_frame_interference_and_validates_native_size(config):
    image = purple_scene(config)[0]
    noisy = image.copy()
    noisy[100:400] = 0
    np.testing.assert_array_equal(median_near_image([image, noisy, image], config.image_size), image)
    with pytest.raises(ValueError, match="实际"):
        median_near_image([image[:300]], config.image_size)
    with pytest.raises(ValueError, match="没有"):
        median_near_image([], config.image_size)


@pytest.mark.parametrize("inline", [False, True])
def test_profile_update_changes_only_inner_edges_and_keeps_comments(config, inline):
    original = PROFILE.read_text(encoding="utf-8")
    if inline:
        original = yaml.safe_dump(yaml.safe_load(original), sort_keys=False, default_flow_style=True, width=10000)
    original += "\n# user's other tuning stays here\n"
    result = extract_gripper_envelope(purple_scene(config)[0], config)
    text = envelope_profile_text(original, result, config.image_size)
    before, after = yaml.safe_load(original), yaml.safe_load(text)
    changed = {key for key in before if before[key] != after[key]}
    assert changed == {"left_inner_edge_normalized", "right_inner_edge_normalized"}
    assert "# user's other tuning stays here" in text
    if not inline:
        for line in original.splitlines():
            if line.startswith("#"):
                assert line in text
    # 正式检测器使用 width/height 恢复 RawPixel，末行必须还是615。
    assert after["left_inner_edge_normalized"][-1][1] * 616 == pytest.approx(615, abs=1e-5)


class FakeSource:
    def __init__(self, events):
        self.events = iter(events)
        self.stopped = False

    def start(self):
        pass

    def read(self, timeout):
        item = next(self.events)
        if isinstance(item, BaseException):
            raise item
        return item

    def stop(self):
        self.stopped = True


def test_capture_waits_through_gaps_and_does_not_count_duplicate_samples():
    image = np.zeros((10, 10, 3), np.uint8)
    a, b = CameraFrame(1, 100, image), CameraFrame(2, 200, image)
    same_timestamp = CameraFrame(3, 100, image)
    source = FakeSource([TimeoutError(), a, a, same_timestamp, TimeoutError(), b])
    progress = []
    assert collect_near_frames(source, 2, progress=progress.append) == [a, b]
    assert source.stopped
    assert sum("等待" in line for line in progress) == 2


@pytest.mark.parametrize("failure", [OSError("camera error"), KeyboardInterrupt()])
def test_capture_releases_source_after_error_or_interrupt(failure):
    source = FakeSource([failure])
    with pytest.raises(type(failure)):
        collect_near_frames(source, 1)
    assert source.stopped


@pytest.mark.parametrize("preview_only", [False, True])
def test_offline_cli_saves_evidence_and_updates_only_requested_profile(
    config, tmp_path, monkeypatch, preview_only,
):
    profile = tmp_path / "near.yaml"
    original = PROFILE.read_text(encoding="utf-8")
    profile.write_text(original, encoding="utf-8")
    image_path = tmp_path / "raw.png"
    assert cv2.imwrite(str(image_path), purple_scene(config, shadow=True)[0])
    output = tmp_path / "result"
    argv = ["update_near_gripper_envelope.py", "--image", str(image_path),
            "--profile", str(profile), "--output-dir", str(output)]
    if preview_only:
        argv += ["--preview-only"]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(cli, "build_camera_source", lambda *_: pytest.fail("offline opened camera"))

    cli.main()

    assert (output / "profile.before.yaml").read_text(encoding="utf-8") == original
    candidate = (output / "profile.after.yaml").read_text(encoding="utf-8")
    assert profile.read_text(encoding="utf-8") == (original if preview_only else candidate)
    updated = load_near_camera_detector_config(output / "profile.after.yaml")
    result = NearCameraDetector(updated).detect(CameraFrame(12, 34, cv2.imread(str(image_path))))
    assert len(result.closure_polygon) == 48
    assert result.closure_polygon[23].v == pytest.approx(615, abs=1e-5)
    assert {"median.png", "purple_mask.png", "before_after.png", "report.json"} <= {p.name for p in output.iterdir()}


def test_invalid_image_leaves_profile_untouched(config, tmp_path, monkeypatch):
    profile = tmp_path / "near.yaml"
    original = PROFILE.read_text(encoding="utf-8")
    profile.write_text(original, encoding="utf-8")
    path = tmp_path / "white.png"
    cv2.imwrite(str(path), np.full((616, 820, 3), 240, np.uint8))
    monkeypatch.setattr("sys.argv", ["script", "--image", str(path), "--profile", str(profile),
                                    "--output-dir", str(tmp_path / "output")])
    with pytest.raises(ValueError, match="紫色"):
        cli.main()
    assert profile.read_text(encoding="utf-8") == original


def test_live_cli_uses_only_near_camera_and_preserves_capture_metadata(config, tmp_path, monkeypatch):
    profile = tmp_path / "near.yaml"
    profile.write_text(PROFILE.read_text(encoding="utf-8"), encoding="utf-8")
    runtime = load_runtime_config("configs/runtime.match.yaml")
    image = purple_scene(config)[0]
    frames = [CameraFrame(3, 500, image, {"timestamp_source": "sensor"}),
              CameraFrame(4, 600, image, {"timestamp_source": "sensor"})]
    source = FakeSource(frames)
    settings = []
    monkeypatch.setattr(cli, "build_camera_source", lambda camera: settings.append(camera) or source)
    output = tmp_path / "live"
    monkeypatch.setattr("sys.argv", ["script", "--frames", "2", "--profile", str(profile),
                                    "--output-dir", str(output), "--preview-only"])
    cli.main()

    assert settings == [runtime.near_camera]
    assert source.stopped
    assert (output / "3_500.png").exists() and (output / "4_600.png").exists()
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert [row["captured_timestamp_ns"] for row in report["inputs"]] == [500, 600]
    assert report["inputs"][0]["metadata"] == {"timestamp_source": "sensor"}
