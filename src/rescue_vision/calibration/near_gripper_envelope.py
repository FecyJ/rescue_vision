"""在紫色出发区提取空爪闭合内缘；只使用近场原图像素。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
import yaml

from rescue_vision.camera.frame import CameraFrame, FrameSource
from rescue_vision.geometry.types import RawPixel
from rescue_vision.perception.near_camera import NearCameraDetectorConfig


@dataclass(frozen=True, slots=True)
class GripperEnvelopeCalibration:
    left_edge: tuple[RawPixel, ...]
    right_edge: tuple[RawPixel, ...]
    purple_mask: np.ndarray
    purple_hue: float
    minimum_saturation: float

    def normalized_edges(self, image_size: tuple[int, int]) -> tuple[
        tuple[tuple[float, float], ...], tuple[tuple[float, float], ...],
    ]:
        width, height = image_size
        return (
            tuple((p.u / width, p.v / height) for p in self.left_edge),
            tuple((p.u / width, p.v / height) for p in self.right_edge),
        )


def collect_near_frames(
    source: FrameSource, count: int, *, progress: Callable[[str], None] = print,
) -> list[CameraFrame]:
    """独占注入的相机并回收；短时断帧继续等，重复图不计入采样数。"""
    frames: list[CameraFrame] = []
    last_sequence: int | None = None
    last_timestamp_ns: int | None = None
    try:
        source.start()
        while len(frames) < count:
            try:
                frame = source.read(timeout=1.0)
            except TimeoutError:
                progress(f"近场采图 {len(frames)}/{count}，等待相机新帧；Ctrl+C 退出。")
                continue
            if frame.sequence == last_sequence or frame.timestamp_ns == last_timestamp_ns:
                continue
            frames.append(frame)
            last_sequence, last_timestamp_ns = frame.sequence, frame.timestamp_ns
            progress(f"近场采图 {len(frames)}/{count}，帧号={frame.sequence}，采集时间ns={frame.timestamp_ns}")
    finally:
        source.stop()
    return frames


def median_near_image(images: list[np.ndarray], image_size: tuple[int, int]) -> np.ndarray:
    """同安装静止原图取中位数，压制噪点和短暂干扰；不缩放或去畸变。"""
    width, height = image_size
    if not images:
        raise ValueError("没有可用近场原图")
    for image in images:
        if image.shape != (height, width, 3) or image.dtype != np.uint8:
            raise ValueError(f"近场原图要求 uint8 {(height, width, 3)}，实际 {image.dtype} {image.shape}")
    return np.median(np.stack(images), axis=0).astype(np.uint8)


def extract_gripper_envelope(
    image_bgr: np.ndarray, config: NearCameraDetectorConfig,
) -> GripperEnvelopeCalibration:
    """选取旧包络内的紫色地面连通域，沿左右外沿描线。

    明暗变化不参与分割，只有近黑像素被排除。紫色阴影和亮地面一起保留；
    灰爪、白挡板与黑胶带不属于紫色。旧包络仅用于选中爪内连通域，不作为新线。
    """
    width, height = config.image_size
    if image_bgr.shape != (height, width, 3):
        raise ValueError(f"近场原图尺寸应为 {(height, width, 3)}，实际 {image_bgr.shape}")
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    # 紫色出发区的色调为候选；从实拍估计中心，容纳阴影下的色偏。
    purple_samples = (hue >= 120) & (hue <= 175) & (saturation >= 50) & (value >= 12)
    if np.count_nonzero(purple_samples) < width * height * 0.10:
        raise ValueError("近场图中紫色地面不足：请将空爪闭合的小车放在紫色出发区")
    purple_hue = float(np.median(hue[purple_samples]))
    # 按实拍区分灰爪和紫地，限制上限以保留阴影；不按亮度切掉暗地面。
    saturation_cut, _ = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # 灰色夹臂会反射少量紫光；以地面本身的饱和度补足 Otsu 下限，
    # 避免把这些贴着内壁的反光斑也并入地面。
    floor_saturation = float(np.median(saturation[purple_samples]))
    minimum_saturation = float(np.clip(max(saturation_cut, floor_saturation * 0.70), 35, 85))
    purple = np.uint8(
        (np.abs(hue.astype(np.float32) - purple_hue) <= 18)
        & (saturation >= minimum_saturation) & (value >= 8)
    ) * 255
    purple = cv2.morphologyEx(purple, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # 去掉爪尖小缝、细线和孤立噪点，分开爪内/爪外地面。
    purple = cv2.morphologyEx(purple, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(purple)
    prior = np.zeros((height, width), np.uint8)
    points = np.asarray(config.left_inner_edge_normalized + config.right_inner_edge_normalized[::-1])
    cv2.fillPoly(prior, [np.rint(points * (width, height)).astype(np.int32)], 255)
    overlap = np.bincount(labels[prior != 0], minlength=count)
    overlap[0] = 0
    selected = int(np.argmax(overlap))
    if selected == 0 or stats[selected, cv2.CC_STAT_AREA] < width * height * 0.12:
        raise ValueError("没有找到完整爪内紫色地面，请清空夹爪并使紫色背景铺满爪内视野")
    if stats[selected, cv2.CC_STAT_TOP] == 0:
        raise ValueError("爪内紫色地面连到了画面顶部，请先闭爪再采图")
    mask = np.uint8(labels == selected) * 255
    rows = np.flatnonzero(np.count_nonzero(mask, axis=1) >= 5)
    if len(rows) < height * 0.40 or height - 1 - rows[-1] > height * 0.05:
        raise ValueError(f"内壁可见范围不足：有效行数={len(rows)}，末行={rows[-1] if len(rows) else None}")
    # 挡板把同一行的紫地分成两段，仍取整个连通域两端，避免描到挡板边。
    left = np.argmax(mask[rows] != 0, axis=1).astype(np.float32)
    right = (width - 1 - np.argmax(mask[rows, ::-1] != 0, axis=1)).astype(np.float32)
    dense_rows = np.arange(rows[0], height)
    edges = []
    sample_rows = np.rint(np.linspace(rows[0], height - 1, 24)).astype(int)
    for values in (left, right):
        dense = np.interp(dense_rows, rows, values).astype(np.float32)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(dense, (5, 5), mode="edge"), 11)
        smooth = np.median(windows, axis=1).astype(np.float32)
        smooth = cv2.GaussianBlur(smooth[:, None], (1, 9), 1.5).ravel()
        # 顶端保留实际窄口，不让平滑把左右线抹到一起。
        smooth[0] = values[0]
        edges.append(tuple(RawPixel(float(smooth[v - rows[0]]), float(v)) for v in sample_rows))
    return GripperEnvelopeCalibration(edges[0], edges[1], mask, purple_hue, minimum_saturation)


def envelope_profile_text(
    original: str, result: GripperEnvelopeCalibration, image_size: tuple[int, int],
) -> str:
    """仅替换现有两条内缘；保留用户其余配置、注释和路径。

    与 near_camera._inner_polygon 一致，归一化除以 width/height，而非末像素坐标。
    """
    left, right = result.normalized_edges(image_size)
    replacements = []
    root = yaml.compose(original)
    for key, value in root.value:
        if key.value not in ("left_inner_edge_normalized", "right_inner_edge_normalized"):
            continue
        edge = left if key.value.startswith("left") else right
        # 最后一点之后的空行/注释属于下一节；同时支持 YAML 行内点列。
        pairs = [f"[{u:.9f}, {v:.9f}]" for u, v in edge]
        if value.flow_style:
            start, end = value.start_mark.index, value.end_mark.index
            text = "[" + ", ".join(pairs) + "]"
        else:
            start, end = key.end_mark.index + 1, value.value[-1].end_mark.index
            text = "\n" + "\n".join(f"  - {pair}" for pair in pairs)
        replacements.append((start, end, text))
    for start, end, text in sorted(replacements, reverse=True):
        original = original[:start] + text + original[end:]
    return original


def render_envelope_calibration(
    image_bgr: np.ndarray, config: NearCameraDetectorConfig, result: GripperEnvelopeCalibration,
) -> np.ndarray:
    preview = image_bgr.copy()
    width, height = config.image_size
    old = np.asarray(config.left_inner_edge_normalized + config.right_inner_edge_normalized[::-1])
    new = np.asarray([(p.u, p.v) for p in result.left_edge + result.right_edge[::-1]])
    cv2.polylines(preview, [np.rint(old * (width, height)).astype(np.int32)], True, (0, 150, 255), 2)
    cv2.polylines(preview, [np.rint(new).astype(np.int32)], True, (0, 255, 0), 2)
    cv2.putText(preview, "OLD: orange   NEW: green   raw_pixel", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
    cv2.putText(preview, "OLD: orange   NEW: green   raw_pixel", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return preview
