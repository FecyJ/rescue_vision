from __future__ import annotations

import numpy as np
import pytest

from rescue_vision.geometry.camera_model import IMAGE_BORDER_FILL_VALUE
from rescue_vision.perception.pose_postprocess import letterbox_bgr_to_rgb, parse_yolo26_pose_output


def test_letterbox_and_coordinate_round_trip() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[:, :] = (11, 22, 33)
    padded, transform = letterbox_bgr_to_rgb(image, (640, 640))
    assert padded.shape == (640, 640, 3)
    assert np.all(padded[: transform.y_offset] == IMAGE_BORDER_FILL_VALUE)
    assert transform.scale == pytest.approx(3.2)
    assert tuple(padded[transform.y_offset, transform.x_offset]) == (33, 22, 11)
    point = transform.point_to_original(
        50 * transform.scale + transform.x_offset,
        25 * transform.scale + transform.y_offset,
    )
    assert point.u == pytest.approx(50)
    assert point.v == pytest.approx(25)


def test_pose_parser_uses_v3_class_id_and_three_keypoints() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    _, transform = letterbox_bgr_to_rgb(image, (640, 640))
    output = np.zeros((1, 2, 15), dtype=np.float32)
    output[0, 0] = [32, 192, 320, 352, 0.9, 5, 160, 320, 0.8, 120, 300, 0.7, 200, 300, 0.6]
    parsed = parse_yolo26_pose_output(
        output,
        kpt_shape=(3, 3),
        transform=transform,
        score_threshold=0.25,
        max_detections=10,
    )
    assert len(parsed) == 1
    assert parsed[0].model_class_id == 5
    assert parsed[0].keypoints[0].point.u == pytest.approx(50)
    assert parsed[0].keypoints[0].point.v == pytest.approx(50)
    assert all(item.point is not None for item in parsed[0].keypoints)


def test_pose_parser_rejects_old_single_keypoint_layout() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    _, transform = letterbox_bgr_to_rgb(image, (640, 640))
    with pytest.raises(ValueError, match=r"\[3, 3\]"):
        parse_yolo26_pose_output(
            np.zeros((1, 1, 9), dtype=np.float32),
            kpt_shape=(1, 3),
            transform=transform,
            score_threshold=0.25,
            max_detections=10,
        )


def test_pose_parser_normalizes_reversed_safe_zone_image_landmarks() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    _, transform = letterbox_bgr_to_rgb(image, (640, 640))
    output = np.zeros((1, 1, 15), dtype=np.float32)
    output[0, 0] = [32, 192, 320, 352, 0.9, 5, 160, 320, 0.8, 220, 320, 0.8, 120, 320, 0.8]
    parsed = parse_yolo26_pose_output(
        output,
        kpt_shape=(3, 3),
        transform=transform,
        score_threshold=0.25,
        max_detections=10,
    )
    left = parsed[0].keypoints[1]
    right = parsed[0].keypoints[2]
    assert left.point is not None and right.point is not None
    assert left.point.u < right.point.u
    assert left.point.u == pytest.approx(37.5)
    assert right.point.u == pytest.approx(68.75)


def test_pose_parser_skips_padding_boxes_and_sanitizes_nan_k0() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    _, transform = letterbox_bgr_to_rgb(image, (640, 640))
    output = np.zeros((1, 2, 15), dtype=np.float32)
    output[0, 0, :9] = [10, 10, 20, 20, 0.9, 0, 15, 15, 0.8]
    output[0, 1, :9] = [32, 192, 320, 352, 0.8, 1, 160, 320, np.nan]
    parsed = parse_yolo26_pose_output(
        output,
        kpt_shape=(3, 3),
        transform=transform,
        score_threshold=0.25,
        max_detections=10,
    )
    assert len(parsed) == 1
    assert parsed[0].model_class_id == 1
    assert parsed[0].keypoints[0].point is None
    assert parsed[0].keypoints[0].confidence == 0.0


def test_batched_decode_preserves_ties_clipping_and_invalid_keypoints() -> None:
    _, transform = letterbox_bgr_to_rgb(np.zeros((100, 200, 3), dtype=np.uint8), (640, 640))
    rows = np.array([
        [0, 0, 50, 100, .95, 0, 10, 12, .8, 0, 0, 0, 0, 0, 0],
        [-2, 160, 700, 480, .9, 0, np.nan, 320, .8, 0, 0, 1, 0, 0, 1],
        [0, 160, 700, 480, .9, 1, 700, 480, .9, 0, 0, 1, 0, 0, 1],
    ], dtype=np.float32)

    parsed = parse_yolo26_pose_output(
        rows, kpt_shape=(3, 3), transform=transform, score_threshold=.25, max_detections=3,
    )

    assert [item.model_class_id for item in parsed] == [0, 1]
    assert parsed[0].box == transform.box_to_original(-2, 160, 700, 480)
    assert all(point.point is None for point in parsed[0].keypoints)
    assert parsed[1].keypoints[0].point == transform.point_to_original(700, 480)
    assert all(point.point is None for point in parsed[1].keypoints[1:])
