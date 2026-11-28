"""Shared YOLO26 Pose pixel preprocessing and end-to-end decoding."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from rescue_vision.geometry.camera_model import IMAGE_BORDER_FILL_VALUE
from rescue_vision.geometry.types import UndistortedPixel
from .types import ModelDetection, POSE_MODEL_CLASSES, PoseKeypoint, PoseModelClass, UndistortedBoundingBox

@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    original_size: tuple[int, int]
    model_size: tuple[int, int]
    scale: float
    x_offset: int
    y_offset: int

    def point_to_original(self, u: float, v: float) -> UndistortedPixel:
        width, height = self.original_size
        return UndistortedPixel(
            float(np.clip((u - self.x_offset) / self.scale, 0.0, width - 1.0)),
            float(np.clip((v - self.y_offset) / self.scale, 0.0, height - 1.0)),
        )

    def box_to_original(
        self, x_min: float, y_min: float, x_max: float, y_max: float
    ) -> UndistortedBoundingBox:
        width, height = self.original_size
        left = float(np.clip((x_min - self.x_offset) / self.scale, 0.0, width))
        top = float(np.clip((y_min - self.y_offset) / self.scale, 0.0, height))
        right = float(np.clip((x_max - self.x_offset) / self.scale, 0.0, width))
        bottom = float(np.clip((y_max - self.y_offset) / self.scale, 0.0, height))
        return UndistortedBoundingBox(left, top, right, bottom)


def letterbox_bgr_to_rgb(
    image_bgr: np.ndarray,
    model_size: tuple[int, int],
) -> tuple[np.ndarray, LetterboxTransform]:
    """将 BGR 原图转换为模型所需的 RGB letterbox uint8 输入。"""

    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            f"image_bgr must have shape (height, width, 3), got {image_bgr.shape}."
        )

    model_width, model_height = model_size
    if model_width <= 0 or model_height <= 0:
        raise ValueError(f"model_size must be positive, got {model_size!r}.")

    original_height, original_width = image_bgr.shape[:2]
    scale = min(
        model_width / original_width,
        model_height / original_height,
    )

    # 使用 round，而不是直接 int 截断。
    resized_width = int(round(original_width * scale))
    resized_height = int(round(original_height * scale))

    resized_bgr = cv2.resize(
        image_bgr,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

    horizontal_padding = model_width - resized_width
    vertical_padding = model_height - resized_height

    # 与 Ultralytics 居中 LetterBox 的取整方式保持一致。
    x_offset = int(round(horizontal_padding / 2 - 0.1))
    y_offset = int(round(vertical_padding / 2 - 0.1))

    output_rgb = np.full(
        (model_height, model_width, 3),
        IMAGE_BORDER_FILL_VALUE,
        dtype=np.uint8,
    )
    output_rgb[
        y_offset : y_offset + resized_height,
        x_offset : x_offset + resized_width,
    ] = resized_rgb

    return output_rgb, LetterboxTransform(
        original_size=(original_width, original_height),
        model_size=model_size,
        scale=scale,
        x_offset=x_offset,
        y_offset=y_offset,
    )

def parse_yolo26_pose_output(
    output: np.ndarray,
    *,
    kpt_shape: tuple[int, int],
    transform: LetterboxTransform,
    score_threshold: float,
    max_detections: int,
    class_ids_by_model_id: tuple[int, ...] = tuple(range(len(POSE_MODEL_CLASSES))),
) -> list[ModelDetection]:
    """解析 YOLO Pose v3 end-to-end 输出的三个固定关键点。"""

    if kpt_shape != (3, 3):
        raise ValueError(
            f"Pose v3 kpt_shape must be [3, 3], got {kpt_shape!r}."
        )
    detections = np.asarray(output)
    if detections.ndim == 3:
        if detections.shape[0] != 1:
            raise ValueError(f"Only batch size 1 is supported, got {detections.shape}.")
        detections = detections[0]
    expected_width = 6 + kpt_shape[0] * 3
    if detections.ndim != 2 or detections.shape[1] != expected_width:
        raise ValueError(
            f"Pose output must have shape (N, {expected_width}), got "
            f"{detections.shape}."
        )
    scores = detections[:, 4]
    valid = detections[np.isfinite(scores) & (scores >= score_threshold)]
    if valid.size:
        valid = valid[np.argsort(-valid[:, 4], kind="stable")[:max_detections]]

    if not len(valid):
        return []
    width, height = transform.original_size
    offsets = (transform.x_offset, transform.y_offset)
    boxes = (valid[:, :4].astype(np.float64) - (*offsets, *offsets)) / transform.scale
    np.clip(boxes, 0, (width, height, width, height), out=boxes)
    keypoint_values = valid[:, 6:].reshape(-1, 3, 3)
    keypoint_valid = np.isfinite(keypoint_values).all(axis=-1) & (keypoint_values[..., 2] > 0)
    points = (keypoint_values[..., :2].astype(np.float64) - offsets) / transform.scale
    np.clip(points, 0, (width - 1, height - 1), out=points)

    parsed: list[ModelDetection] = []
    absent = PoseKeypoint(None, 0.0)
    for index, row in enumerate(valid):
        class_value = float(row[5])
        if not np.isfinite(class_value):
            raise ValueError(f"Invalid model class ID {class_value!r}.")
        model_id = int(class_value)
        if class_value != model_id or model_id < 0:
            raise ValueError(f"Invalid model class ID {class_value!r}.")
        if model_id >= len(class_ids_by_model_id):
            raise ValueError(f"Invalid YOLO Pose v3 class ID {model_id}.")
        class_id = class_ids_by_model_id[model_id]
        try:
            box = UndistortedBoundingBox(*map(float, boxes[index]))
        except ValueError:
            # Padding and invalid rows can yield a degenerate box.
            continue
        model_class = POSE_MODEL_CLASSES[class_id]
        keypoints = [absent, absent, absent]
        for slot in range(3 if model_class is PoseModelClass.SAFE_ZONE else 1):
            if keypoint_valid[index, slot]:
                u, v = map(float, points[index, slot])
                keypoints[slot] = PoseKeypoint(
                    UndistortedPixel(u, v), float(keypoint_values[index, slot, 2]),
                )
        if (
            model_class is PoseModelClass.SAFE_ZONE
            and keypoints[1].point is not None
            and keypoints[2].point is not None
            and keypoints[1].point.u > keypoints[2].point.u
        ):
            # 模型可能交换两个几何上相同的角点；它们连同置信度作为一组
            # 交换，规范化后的 K1/K2 仍对应当前图像的左右语义。
            keypoints[1], keypoints[2] = keypoints[2], keypoints[1]
        parsed.append(
            ModelDetection(
                model_class_id=class_id,
                confidence=float(row[4]),
                box=box,
                keypoints=(keypoints[0], keypoints[1], keypoints[2]),
            )
        )
    return parsed
