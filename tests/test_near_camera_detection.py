from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from time import monotonic_ns

import cv2
import numpy as np
import pytest
import yaml

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.evaluation.near_camera import evaluate_near_camera_images, score_near_camera_observations
from rescue_vision.geometry.types import RawPixel
from rescue_vision.perception.near_camera import NearCameraDetector, render_near_camera_observation
from rescue_vision.perception.types import HsvRange, TargetClass


PROFILE = Path(__file__).resolve().parents[1] / "configs/near_camera.white_board.yaml"


@pytest.fixture
def detector():
    return NearCameraDetector(load_near_camera_detector_config(PROFILE))


def color(h, s=230, v=245):
    return tuple(int(c) for c in cv2.cvtColor(np.array([[[h, s, v]]], np.uint8), cv2.COLOR_HSV2BGR)[0, 0])


def blank():
    return np.full((616, 820, 3), 245, np.uint8)


def observe(detector, image, **metadata):
    return detector.detect(CameraFrame(7, 1_000_000, image, metadata))


def test_four_appearances_raw_geometry_and_capture_time(detector):
    image = blank()
    cv2.rectangle(image, (150, 150), (285, 280), color(55), -1)
    cv2.rectangle(image, (410, 150), (645, 270), color(15), -1)
    cv2.rectangle(image, (525, 380), (660, 515), color(105), -1)
    cv2.fillPoly(image, [np.array(((190, 410), (120, 530), (255, 530)))], (40, 40, 40))
    before = image.copy()
    started_ns = monotonic_ns()
    result = observe(detector, image)
    assert {t.appearance_class for t in result.targets} == set(TargetClass)
    assert len(result.targets) == 4
    green = next(t for t in result.targets if t.appearance_class is TargetClass.GREEN_SUPPLY)
    assert isinstance(green.center, RawPixel)
    assert green.center.u == pytest.approx(217.5, abs=4)
    assert green.center.v == pytest.approx(215.0, abs=4)
    assert 16_250 < green.visible_area_px < 20_000
    assert result.coordinate_system == "raw_pixel"
    assert result.frame_sequence == 7
    assert result.captured_timestamp_ns == 1_000_000
    assert result.published_timestamp_ns >= started_ns
    assert result.processing_ms > 0
    preview = render_near_camera_observation(image, result)
    assert not np.array_equal(preview, before)
    np.testing.assert_array_equal(image, before)


def test_touching_green_blocks_split_at_observed_seam(detector):
    image = blank()
    cv2.rectangle(image, (150, 300), (300, 450), color(55, 230, 245), -1)
    # Offset the second face enough to exceed the current reflection-notch
    # threshold; a shallow step alone no longer establishes two objects.
    cv2.rectangle(image, (300, 370), (450, 520), color(55, 220, 220), -1)
    result = observe(detector, image)
    greens = sorted((t for t in result.targets if t.appearance_class is TargetClass.GREEN_SUPPLY), key=lambda t: t.center.u)
    assert len(greens) == 2
    assert all(t.instances_resolved for t in greens)
    assert greens[0].center.u == pytest.approx(225.0, abs=12)
    assert greens[1].center.u == pytest.approx(375.0, abs=12)


def test_no_seam_does_not_invent_two_instances(detector):
    image = blank()
    cv2.rectangle(image, (175, 300), (450, 450), color(55), -1)
    result = observe(detector, image)
    assert len(result.targets) == 1
    assert not result.targets[0].instances_resolved
    assert "unresolved_contact" in result.targets[0].quality


def test_top_clipped_color_is_evidence_not_complete_instance(detector):
    image = blank()
    cv2.rectangle(image, (200, 0), (450, 35), color(55), -1)
    cv2.rectangle(image, (0, 85), (820, 125), color(105), -1)
    result = observe(detector, image)
    assert len(result.targets) == 2
    assert result.danger_present  # Wide blue evidence is retained even without an instance count.
    target = next(t for t in result.targets if t.appearance_class is TargetClass.GREEN_SUPPLY)
    assert not target.instances_resolved
    assert "partial_shape" in target.quality and "roi_clipped" in target.quality


def test_lines_and_crossings_do_not_hide_black_entity(detector):
    image = blank()
    cv2.line(image, (0, 150), (820, 425), (20, 20, 20), 7)
    cv2.line(image, (100, 50), (600, 575), (20, 20, 20), 7)
    empty_result = observe(detector, image.copy())
    assert not empty_result.targets
    cv2.fillPoly(image, [np.array(((400, 350), (330, 490), (475, 490)))], (40, 40, 40))
    result = observe(detector, image)
    blacks = [t for t in result.targets if t.appearance_class is TargetClass.BLACK_CORE]
    assert len(blacks) == 1
    assert blacks[0].center.u == pytest.approx(402.5, abs=12)


def test_bright_black_triangle_uses_shape_without_accepting_gray_arm(detector):
    image = blank()
    cv2.fillPoly(image, [np.array(((400, 225), (320, 375), (480, 375)))], (40, 40, 40))
    cv2.rectangle(image, (55, 300), (82, 535), (100, 100, 100), -1)
    result = observe(detector, image)
    assert len(result.targets) == 1
    assert result.targets[0].appearance_class is TargetClass.BLACK_CORE


@pytest.mark.parametrize("value", [20, 40])
def test_black_shape_triangle_uses_float_coordinates(detector, monkeypatch, value):
    min_enclosing_triangle = cv2.minEnclosingTriangle
    calls = []

    def measure(contour):
        # OpenCV 4.5.4 can raise a type assertion for valid integer contours.
        assert contour.dtype == np.float32
        calls.append(contour)
        return min_enclosing_triangle(contour)

    monkeypatch.setattr(cv2, "minEnclosingTriangle", measure)
    image = blank()
    cv2.fillPoly(image, [np.array(((400, 225), (320, 375), (480, 375)))], (value,) * 3)
    target, = observe(detector, image).targets
    assert target.appearance_class is TargetClass.BLACK_CORE
    assert len(calls) == (1 if value == 20 else 2)


def test_dark_blue_side_and_red_background_are_not_black(detector):
    image = blank()
    cv2.rectangle(image, (50, 50), (350, 225), color(0, 255, 60), -1)
    cv2.rectangle(image, (475, 325), (625, 475), color(105), -1)
    cv2.rectangle(image, (625, 325), (660, 475), color(105, 245, 55), -1)
    result = observe(detector, image)
    assert [t.appearance_class for t in result.targets] == [TargetClass.BLUE_DANGER]


@pytest.mark.parametrize('hue', [0, 178, 179])
def test_dark_red_carpet_rejected_but_deep_black_reflections_preserved(detector, hue):
    image = blank()
    cv2.rectangle(image, (300, 410), (500, 525), color(hue, 245, 60), -1)
    # Fixed-shutter black faces remain deep black when a reflection raises S.
    cv2.fillPoly(image, [np.array(((500, 250), (425, 390), (575, 390)))], color(hue, 245, 25))
    result = observe(detector, image)
    blacks = [t for t in result.targets if t.appearance_class is TargetClass.BLACK_CORE]
    assert len(blacks) == 1
    assert blacks[0].center.v < 400.0


def test_gripper_cap_inner_corner_and_open_pose(detector):
    config = detector.config
    # The current cap is higher in the image; 0.02 rad keeps both opened
    # synthetic caps inside the detector's visible-tip region.
    for angle in (0.0, -0.02):
        image = blank()
        expected = []
        for side in range(2):
            outline = np.array((config.left_arm_outline_normalized, config.right_arm_outline_normalized)[side]) * (820, 616)
            pivot = np.array(config.arm_pivots_normalized[side]) * (820, 616)
            theta = -angle if side else angle
            rotation = np.array(((np.cos(theta), -np.sin(theta)), (np.sin(theta), np.cos(theta))))
            outline = (outline - pivot) @ rotation.T + pivot
            face = color(110, 60, 100)
            cv2.fillPoly(image, [np.rint(outline).astype(np.int32)], face)
            expected.append(outline[1])
        result = observe(detector, image)
        assert not result.targets
        for tip, point in zip((result.left_tip, result.right_tip), expected):
            assert tip is not None
            # Native-resolution rasterization of the slanted gray cap can shift its vertex.
            assert np.hypot(tip.point.u-point[0], tip.point.v-point[1]) < 10


@pytest.mark.parametrize("angle_deg", [0.0, 8.0])
def test_right_inner_edge_recovers_tip_from_the_visible_arm(detector, angle_deg):
    config = detector.config
    image = np.full_like(blank(), 140)
    # A broad low-contrast background region passes the old right-arm HSV
    # mask. The arm itself is warm gray under the current light.
    cv2.rectangle(image, (410, 330), (819, 615), color(105, 5, 140), -1)
    edge = np.asarray(config.right_inner_edge_normalized) * config.image_size
    pivot = np.asarray(config.arm_pivots_normalized[1]) * config.image_size
    angle = np.deg2rad(angle_deg)
    rotation = np.array(((np.cos(angle), np.sin(angle)), (-np.sin(angle), np.cos(angle))))
    # The cap extends ahead of the stored inner-edge start. The narrow strip
    # at the cap widens farther back along the arm.
    inner = np.vstack((edge[0] - (0, 16), edge[:17]))
    widths = np.clip((inner[:, 1] - inner[0, 1] - 28) * .3 + 6, 6, 35)
    outer = inner + np.column_stack((widths, np.zeros(len(widths))))
    wall = np.concatenate((inner, outer[::-1]))
    wall = (wall - pivot) @ rotation + pivot
    cv2.fillPoly(image, [np.rint(wall).astype(np.int32)], color(25, 20, 110))

    assert config.right_tip_inner_edge_enabled is False
    legacy = observe(detector, image)
    assert legacy.right_tip is None
    assert "right_tip_weak_edge" in legacy.quality

    enabled = NearCameraDetector(replace(config, right_tip_inner_edge_enabled=True))
    # In model mode keep using the supplied segmentation as the object mask.
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    seam = np.zeros_like(labels)
    model = NearCameraDetector(enabled.config, segment=lambda _: (labels, seam))
    for active in (enabled, model):
        result = observe(active, image)
        assert "right_inner_edge_tip_used" in result.quality
        assert result.right_tip is not None
        assert (result.right_tip.point.u, result.right_tip.point.v) == pytest.approx(tuple(wall[0]), abs=6)

    # Cargo at the mouth covers the rear arc while the actual cap is visible.
    rear_wall = np.rint(wall[8:18]).astype(np.int32)
    cv2.polylines(labels, [rear_wall], False, 1, 22)
    partly_covered = observe(model, image)
    assert partly_covered.right_tip is not None
    assert (partly_covered.right_tip.point.u, partly_covered.right_tip.point.v) == pytest.approx(tuple(wall[0]), abs=6)

    # The target covers the real cap while leaving the inner arm visible.
    labels.fill(0)
    u, v = np.rint(wall[0]).astype(np.int32)
    cv2.rectangle(labels, (u - 9, v - 15), (u + 16, v + 12), 3, -1)
    covered = observe(model, image)
    assert covered.right_tip is None
    assert "right_inner_edge_tip_used" not in covered.quality


def test_right_inner_edge_requires_visible_arm_support(detector):
    enabled = NearCameraDetector(replace(detector.config, right_tip_inner_edge_enabled=True))
    image = np.full_like(blank(), 140)
    cv2.rectangle(image, (410, 290), (819, 615), color(105, 5, 140), -1)
    result = observe(enabled, image)
    assert result.right_tip is None
    assert "right_tip_weak_edge" in result.quality


def test_right_inner_edge_rejects_the_single_edge_of_an_unsegmented_block(detector):
    config = replace(detector.config, right_tip_inner_edge_enabled=True)
    image = np.full_like(blank(), 140)
    edge = np.asarray(config.right_inner_edge_normalized)[:17] * config.image_size
    # A block boundary can fit the arm arc but lacks the visible narrow cap.
    block = np.concatenate((edge, edge[::-1] + (45, 0)))
    cv2.fillPoly(image, [np.rint(block).astype(np.int32)], color(25, 20, 110))
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    result = observe(NearCameraDetector(config, segment=lambda _: (labels, labels)), image)
    assert result.right_tip is None
    assert "right_inner_edge_tip_used" not in result.quality


def test_tip_covered_by_target_is_not_reported_as_visible(detector):
    image = blank()
    outline = np.array(detector.config.left_arm_outline_normalized) * (820, 616)
    cv2.fillPoly(image, [np.rint(outline).astype(np.int32)], color(110, 60, 100))
    tip_u, tip_v = np.rint(np.array(detector.config.arm_reference_tips_normalized[0]) * (820, 616)).astype(int)
    cv2.rectangle(image, (tip_u-45, tip_v-35), (tip_u+40, tip_v+38), color(105), -1)
    result = observe(detector, image)
    assert result.left_tip is None
    assert "left_tip_target_occluded" in result.quality
    assert any(t.appearance_class is TargetClass.BLUE_DANGER for t in result.targets)


def test_explicit_reference_removes_body_shadow_but_retains_new_black(detector):
    # Test reference darkening with two dark arms; production white-right-arm
    # brightness is independently exercised by the deployed real reference.
    arm_range = HsvRange((0, 0, 70), (179, 150, 180))
    detector = NearCameraDetector(replace(detector.config, arm_range=arm_range, right_arm_range=arm_range))
    image = blank()
    for side in range(2):
        outline = np.array((detector.config.left_arm_outline_normalized, detector.config.right_arm_outline_normalized)[side]) * (820, 616)
        shade = 70
        cv2.fillPoly(image, [np.rint(outline).astype(np.int32)], (shade,) * 3)
    reference = CameraFrame(1, 12345, image.copy())
    with_reference = NearCameraDetector(detector.config, empty_reference=reference)
    cv2.rectangle(image, (700, 495), (750, 545), (30, 30, 30), -1)
    assert any(t.appearance_class is TargetClass.BLACK_CORE for t in observe(detector, image).targets)
    result = observe(with_reference, image)
    assert not result.targets
    assert "body_reference_used" in result.quality
    assert result.reference_frame_sequence == 1
    assert result.reference_captured_timestamp_ns == 12345
    assert result.captured_timestamp_ns == 1_000_000
    # A newly introduced, much darker entity must survive the same comparison.
    image = image.copy()
    cv2.rectangle(image, (700, 495), (750, 545), (15, 15, 15), -1)
    for _ in range(2):
        assert any(t.appearance_class is TargetClass.BLACK_CORE for t in observe(with_reference, image).targets)
    # Occlusion and changed opening must not disable the fixed body reference.
    image = image.copy()
    tip_u, tip_v = np.rint(np.array(detector.config.arm_reference_tips_normalized[0]) * (820, 616)).astype(int)
    cv2.rectangle(image, (tip_u-45, tip_v-35), (tip_u+40, tip_v+38), color(105), -1)
    assert "body_reference_used" in observe(with_reference, image).quality
    opened = blank()
    for side in range(2):
        outline = np.array((detector.config.left_arm_outline_normalized, detector.config.right_arm_outline_normalized)[side]) * (820, 616)
        pivot = np.array(detector.config.arm_pivots_normalized[side]) * (820, 616)
        angle = 0.02 if side else -0.02
        rotation = np.array(((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))))
        outline = (outline - pivot) @ rotation.T + pivot
        cv2.fillPoly(opened, [np.rint(outline).astype(np.int32)], (140, 140, 140))
    changed_pose = observe(with_reference, opened)
    assert changed_pose.left_tip is not None and changed_pose.right_tip is not None
    assert "body_reference_used" in changed_pose.quality


@pytest.mark.parametrize("mirror", [False, True])
def test_body_cutout_shadow_does_not_become_cargo_without_reference(detector, mirror):
    image = blank()
    for side in range(2):
        outline = np.array((detector.config.left_arm_outline_normalized, detector.config.right_arm_outline_normalized)[side]) * (820, 616)
        cv2.fillPoly(image, [np.rint(outline).astype(np.int32)], color(110, 60, 140))
    # L-shaped shadow beside the white board, based on 17:02 frame 273.
    shadow = np.array(((632, 535), (662, 525), (682, 540),
                       (686, 580), (700, 605), (665, 605),
                       (660, 555), (632, 550)))
    if mirror:
        shadow[:, 0] = 820 - shadow[:, 0]
    cv2.fillPoly(image, [shadow], (40, 40, 40))
    cv2.rectangle(image, (300, 325), (450, 475), color(55), -1)
    result = observe(detector, image.copy())
    assert [t.appearance_class for t in result.targets] == [TargetClass.GREEN_SUPPLY]
    # A real compact black entity at the same root is still visible.
    cv2.fillPoly(image, [np.array(((615, 495), (580, 570), (665, 570)))], (25, 25, 25))
    result = observe(detector, image)
    assert any(t.appearance_class is TargetClass.BLACK_CORE for t in result.targets)


@pytest.mark.parametrize("mirror", [False, True])
def test_root_shadow_filtered_when_tips_are_not_visible(detector, mirror):
    image = blank()
    shadow = np.array(((125, 545), (155, 530), (195, 540),
                       (200, 560), (165, 565), (165, 605), (125, 605)))
    if mirror:
        shadow[:, 0] = 820 - shadow[:, 0]
    cv2.fillPoly(image, [shadow], (40, 40, 40))
    cv2.rectangle(image, (325, 125), (525, 250), color(15), -1)
    result = observe(detector, image)
    assert result.left_tip is None and result.right_tip is None
    assert [t.appearance_class for t in result.targets] == [TargetClass.ORANGE_INJURED]
    # The root band must not discard a compact real triangle beside the shadow.
    triangle = np.array(((215, 485), (170, 565), (260, 565)))
    if mirror:
        triangle[:, 0] = 820 - triangle[:, 0]
    image = image.copy()
    cv2.fillPoly(image, [triangle], (25, 25, 25))
    assert any(t.appearance_class is TargetClass.BLACK_CORE for t in observe(detector, image).targets)


@pytest.mark.parametrize("value", [32, 40, 45])
def test_gray_shadow_does_not_use_strong_black_branch(detector, value):
    image = blank()
    cv2.rectangle(image, (150, 350), (250, 500), (value,) * 3, -1)
    cv2.fillPoly(image, [np.array(((450, 225), (370, 375), (530, 375)))], (value,) * 3)
    result = observe(detector, image)
    black, = result.targets
    assert black.appearance_class is TargetClass.BLACK_CORE
    assert black.center.u > 350.0


@pytest.mark.parametrize("hue", [0, 15, 55, 105, 145, 179])
@pytest.mark.parametrize("value", [45, 55, 85])
def test_saturated_dark_triangles_never_bypass_strict_black_color(detector, hue, value):
    image = blank()
    cv2.fillPoly(image, [np.array(((400, 225), (320, 375), (480, 375)))], color(hue, 130, value))
    assert not any(t.appearance_class is TargetClass.BLACK_CORE for t in observe(detector, image).targets)


@pytest.mark.parametrize("hue", [0, 15, 55, 105, 145, 179])
def test_deep_black_color_cast_is_not_confused_with_brighter_gray_shadow(detector, hue):
    image = blank()
    cv2.fillPoly(image, [np.array(((400, 225), (320, 375), (480, 375)))], color(hue, 245, 25))
    cv2.rectangle(image, (150, 350), (250, 500), (75, 75, 75), -1)
    black, = observe(detector, image).targets
    assert black.appearance_class is TargetClass.BLACK_CORE
    assert black.center.u > 350.0


@pytest.mark.parametrize("value,expected_count", [(40, 1), (45, 1), (55, 1), (65, 1), (66, 0), (85, 0), (100, 0)])
def test_black_brightness_limit_applies_to_both_shape_branches(detector, value, expected_count):
    image = blank()
    cv2.fillPoly(image, [np.array(((400, 225), (320, 375), (480, 375)))], (value,) * 3)
    assert len(observe(detector, image).targets) == expected_count


@pytest.mark.parametrize("mirror", [False, True])
def test_black_side_roi_preserves_chromatic_objects(detector, mirror):
    image = blank()
    # Dark arm fragments at the extreme side stay outside the black ROI.
    triangle = np.array(((5, 280), (45, 380), (5, 380)))
    green_box = np.array(((22, 425), (130, 425), (130, 540), (22, 540)))
    if mirror:
        triangle[:, 0] = 820 - triangle[:, 0]
        green_box[:, 0] = 820 - green_box[:, 0]
    cv2.fillPoly(image, [triangle], (25, 25, 25))
    cv2.fillPoly(image, [green_box], color(55))
    assert [t.appearance_class for t in observe(detector, image).targets] == [TargetClass.GREEN_SUPPLY]


@pytest.mark.parametrize("key,value", [("color_close_diameter_px", 8),
                                      ("right_tip_inner_edge_enabled", True),
                                      ("reference_body_max_value_ratio", 2),
                                      ("black_strong_max_value", 300),
                                      ("black_roi_normalized", [[0, 0], [1, 1]]),
                                      ("arm_pivots_normalized", [[-1, 0], [1, 1]])])
def test_reject_invalid_profile_geometry_and_thresholds(tmp_path, key, value):
    profile = yaml.safe_load(PROFILE.read_text())
    profile[key] = value
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(profile))
    with pytest.raises(ValueError, match=key):
        load_near_camera_detector_config(path)


@pytest.mark.parametrize("metadata", [{"image_coordinate_system": "undistorted_pixel"}, {"image_coordinate_system": "bev_pixel"}])
def test_reject_other_camera_coordinates(detector, metadata):
    with pytest.raises(ValueError, match="requires raw_pixel"):
        observe(detector, blank(), **metadata)


def test_reject_resolution_change_and_unknown_profile_fields(detector, tmp_path):
    with pytest.raises(ValueError, match="820, 616"):
        observe(detector, np.zeros((600, 800, 3), np.uint8))
    profile = yaml.safe_load(PROFILE.read_text())
    profile["imaginary_option"] = True
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(profile))
    with pytest.raises(ValueError, match="imaginary_option"):
        load_near_camera_detector_config(path)


def test_replay_reports_empty_jpeg_and_unannotated_results(detector, tmp_path):
    source = tmp_path / "images"
    source.mkdir()
    cv2.imwrite(str(source / "7_1000000.jpg"), blank())
    (source / "8_2000000.jpg").write_bytes(b"")
    annotation = {"classes": [kind.value for kind in TargetClass], "image_size": [820, 616],
                  "frames": {"7_1000000.jpg": {"counts": [1, 0, 0, 1]}, "9_3000000.jpg": {"counts": [0, 0, 0, 0]}}}
    annotation_path = tmp_path / "truth.json"
    annotation_path.write_text(json.dumps(annotation))
    report = evaluate_near_camera_images(source, detector, tmp_path / "report", annotations_path=annotation_path)
    assert report["decoded_frames"] == 1
    assert report["unreadable_files"] == [{"filename": "8_2000000.jpg", "size_bytes": 0}]
    assert report["validation"]["per_class"]["blue_danger"]["fn"] == 1
    assert report["validation"]["annotation_frames_without_result"] == ["9_3000000.jpg"]


def test_validation_distinguishes_presence_from_unresolved_count(detector):
    image = blank()
    cv2.rectangle(image, (175, 300), (450, 450), color(55), -1)
    result = observe(detector, image)
    annotation = {"classes": [kind.value for kind in TargetClass], "image_size": [820, 616],
                  "frames": {"frame.jpg": {"counts": [2, 0, 0, 0]}}}
    metrics = score_near_camera_observations({"frame.jpg": result}, annotation)["per_class"]["green_supply"]
    assert metrics["tp"] == 1
    assert metrics["component_count_match_frames"] == 0
    assert metrics["confirmed_instance_count_frames"] == 0
    assert metrics["unresolved_frames"] == 1
