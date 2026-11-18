"""按模型类别提取检测框 ROI 内的 HSV 几何掩码。"""

from __future__ import annotations

import math

import cv2
import numpy as np

from rescue_vision.perception.types import (
    ColorSegmentationStatus,
    HsvColorClassifierConfig,
    RoiColorSegmentation,
    TargetClass,
    UndistortedBoundingBox,
)


def _clean_mask(
    mask: np.ndarray,
    config: HsvColorClassifierConfig,
) -> np.ndarray:
    kernel = np.ones(
        (config.morphology_kernel_size, config.morphology_kernel_size),
        dtype=np.uint8,
    )
    cleaned = mask
    if config.open_iterations:
        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_OPEN,
            kernel,
            iterations=config.open_iterations,
        )
    if config.close_iterations:
        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=config.close_iterations,
        )

    minimum_area = max(
        1,
        math.ceil(config.min_component_area_fraction * cleaned.size),
    )
    if minimum_area <= 1:
        return cleaned
    x, y, width, height = cv2.boundingRect(cleaned)
    if not width:
        return cleaned
    # Zero padding cannot connect foreground components. Keep the original
    # ROI area threshold and only label the occupied rectangle.
    bounds = (slice(y, y + height), slice(x, x + width))
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cleaned[bounds],
        connectivity=8,
    )
    keep = np.zeros(component_count, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= minimum_area) * 255
    result = np.zeros_like(cleaned)
    result[bounds] = keep[labels]
    return result


def _class_mask(
    roi_hsv: np.ndarray,
    target_class: TargetClass,
    config: HsvColorClassifierConfig,
    *,
    shadow_min_value: int | None = None,
) -> np.ndarray:
    mask = None
    for hsv_range in config.ranges_for(target_class):
        lower = hsv_range.lower
        if shadow_min_value is not None:
            lower = (lower[0], lower[1], min(lower[2], shadow_min_value))
        current = cv2.inRange(roi_hsv, lower, hsv_range.upper)
        if mask is None:
            mask = current
        else:
            cv2.bitwise_or(mask, current, dst=mask)
    assert mask is not None  # A configured class has at least one range.
    return _clean_mask(mask, config)


def segment_roi_colors(
    image_hsv: np.ndarray,
    box: UndistortedBoundingBox,
    config: HsvColorClassifierConfig,
    *,
    target_class: TargetClass,
) -> RoiColorSegmentation:
    """只清理模型指定类别的掩码，覆盖率不足也保留实际可见像素。"""

    if (
        image_hsv.dtype != np.uint8
        or image_hsv.ndim != 3
        or image_hsv.shape[2] != 3
    ):
        raise ValueError(
            "image_hsv must be a uint8 array with shape (height, width, 3), "
            f"got dtype={image_hsv.dtype}, shape={image_hsv.shape}."
        )
    image_size = (int(image_hsv.shape[1]), int(image_hsv.shape[0]))
    box.validate_image_size(image_size)
    x_min = math.floor(box.x_min)
    y_min = math.floor(box.y_min)
    x_max = min(image_size[0], math.ceil(box.x_max))
    y_max = min(image_size[1], math.ceil(box.y_max))
    roi_box = UndistortedBoundingBox(
        float(x_min),
        float(y_min),
        float(x_max),
        float(y_max),
    )
    roi_hsv = image_hsv[y_min:y_max, x_min:x_max]
    mask = _class_mask(roi_hsv, target_class, config)
    candidate_count = int(cv2.countNonZero(mask))
    roi_area = roi_hsv.shape[0] * roi_hsv.shape[1]
    color_fraction = candidate_count / roi_area
    if candidate_count == 0 or color_fraction < config.min_color_fraction:
        status = ColorSegmentationStatus.INSUFFICIENT
    else:
        status = ColorSegmentationStatus.ACCEPTED

    return RoiColorSegmentation(
        candidate_class=target_class if candidate_count else None,
        status=status,
        roi_box=roi_box,
        mask=mask,
        color_fraction=color_fraction,
    )


def segment_bgr_roi_colors(
    image_bgr: np.ndarray,
    box: UndistortedBoundingBox,
    config: HsvColorClassifierConfig,
    *,
    target_class: TargetClass,
) -> RoiColorSegmentation:
    """只把一个检测 ROI 转换到 HSV 后提取模型指定类别的几何。

    检测器通常只收到少量目标；避免先把整张高分辨率图像转换成 HSV，
    同时保留 ``segment_roi_colors`` 的绝对 ROI 坐标和掩码契约。
    """

    if (
        image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
    ):
        raise ValueError(
            "image_bgr must be a uint8 array with shape (height, width, 3), "
            f"got dtype={image_bgr.dtype}, shape={image_bgr.shape}."
        )
    image_size = (int(image_bgr.shape[1]), int(image_bgr.shape[0]))
    box.validate_image_size(image_size)
    x_min = math.floor(box.x_min)
    y_min = math.floor(box.y_min)
    x_max = min(image_size[0], math.ceil(box.x_max))
    y_max = min(image_size[1], math.ceil(box.y_max))
    roi_bgr = image_bgr[y_min:y_max, x_min:x_max]
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    local_box = UndistortedBoundingBox(
        0.0,
        0.0,
        float(x_max - x_min),
        float(y_max - y_min),
    )
    segmentation = segment_roi_colors(
        roi_hsv, local_box, config, target_class=target_class,
    )
    return RoiColorSegmentation(
        candidate_class=segmentation.candidate_class,
        status=segmentation.status,
        roi_box=UndistortedBoundingBox(
            float(x_min),
            float(y_min),
            float(x_max),
            float(y_max),
        ),
        mask=segmentation.mask,
        color_fraction=segmentation.color_fraction,
    )
