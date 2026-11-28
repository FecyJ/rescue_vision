"""近场原图四类外观与夹爪端面观测；不投影、不改变任务或运动状态。"""
from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, replace
import math
from pathlib import Path
from time import monotonic_ns, perf_counter_ns

import cv2
import numpy as np

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.geometry.types import RawPixel
from rescue_vision.perception.color_segmentation import _class_mask
from rescue_vision.perception.near_seam import decode_near_seam
from rescue_vision.perception.types import COLOR_TARGET_CLASSES, HsvColorClassifierConfig, HsvRange, TargetClass


DEFAULT_BLACK_RECOVERY_MIN_CLOSED_AREA_PX = 1500.0


@dataclass(frozen=True, slots=True)
class NearCameraDetectorConfig:
    image_size: tuple[int, int]
    empty_reference_path: Path | None
    green_single_area_px: float
    black_single_area_px: float
    supply_count_round_up_fraction: float
    roi_normalized: tuple[tuple[float, float], ...]
    black_roi_normalized: tuple[tuple[float, float], ...]
    colors: HsvColorClassifierConfig
    min_area_fraction: float
    growth_radius_px: int
    color_close_diameter_px: int
    black_open_diameter_px: int
    black_min_triangle_fill: float
    black_strong_max_value: int
    black_reflection_max_saturation: int
    black_min_area_fraction: float
    black_weak_min_area_fraction: float
    black_weak_min_triangle_fill: float
    black_min_solidity: float
    black_max_aspect_ratio: float
    black_weak_min_solidity: float
    black_weak_max_arm_overlap: float
    cube_contact_min_aspect_ratio: float
    cube_contact_min_concavity_fraction: float
    cube_split_min_fill: float
    cube_max_aspect_ratio: float
    orange_max_aspect_ratio: float
    orange_min_rect_fill: float
    orange_contact_min_concavity_fraction: float
    shadow_min_value: int
    split_edge_threshold: float
    split_min_seed_fraction: float
    split_min_seed_diameter_fraction: float
    arm_range: HsvRange
    right_arm_range: HsvRange
    arm_bottom_fraction: float
    arm_min_height_fraction: float
    tip_end_band_px: int
    tip_min_edge_strength: float
    tip_end_cap_max_u_delta_px: int
    tip_occlusion_fraction: float
    arm_pivots_normalized: tuple[tuple[float, float], tuple[float, float]]
    arm_reference_tips_normalized: tuple[tuple[float, float], tuple[float, float]]
    left_arm_outline_normalized: tuple[tuple[float, float], ...]
    right_arm_outline_normalized: tuple[tuple[float, float], ...]
    left_inner_edge_normalized: tuple[tuple[float, float], ...]
    right_inner_edge_normalized: tuple[tuple[float, float], ...]
    gripper_boundary_margin_px: float
    gripper_min_inside_fraction: float
    supply_min_count_overlap_fraction: float
    blue_min_closed_overlap_fraction: float
    orange_min_closed_overlap_fraction: float
    half_clamped_min_side_fraction: float
    half_clamped_inner_offset_px: float
    body_exclusions_normalized: tuple[tuple[tuple[float, float], ...], ...]
    reference_white_polygon_normalized: tuple[tuple[float, float], ...]
    reference_body_min_v_fraction: float
    reference_shadow_margin_px: int
    reference_body_max_value_ratio: float
    black_recovery_min_closed_area_px: float | None = DEFAULT_BLACK_RECOVERY_MIN_CLOSED_AREA_PX
    safe_zone_border_hsv_range: HsvRange = HsvRange((120, 80, 35), (135, 255, 255))
    safe_zone_border_min_fraction: float = 0.005
    start_zone_hsv_range: HsvRange = HsvRange((140, 55, 18), (169, 255, 255))
    start_zone_min_fraction: float = 0.60
    half_clamp_endpoint_tolerance_px: float = 4.0
    half_clamp_template_min_rear_fraction: float = 0.20
    right_tip_inner_edge_enabled: bool = False


@dataclass(frozen=True, slots=True)
class NearTargetEvidence:
    """外观标签不是主相机任务类别；center 是可见轮廓中心，不是底面 K0。"""

    appearance_class: TargetClass
    center: RawPixel
    contour: tuple[RawPixel, ...]
    rotated_box: tuple[RawPixel, ...]
    visible_area_px: float
    confidence: float  # 几何支持分数，未标定为概率。
    instances_resolved: bool
    quality: tuple[str, ...]
    inside_gripper: bool = False
    inside_closed_gripper: bool = False
    inside_closure: bool = False
    gripper_overlap_fraction: float = 0.0
    closed_overlap_fraction: float = 0.0
    half_clamped: bool = False  # One contour crosses the tip boundary, with enough area on both sides.
    tip_front_fraction: float | None = None
    tip_rear_fraction: float | None = None
    half_clamp_boundary_source: str | None = None
    component_id: int | None = None  # Frame-local color component before any face splitting; not a track ID.
    inside_supply_count_region: bool = False  # Supply-count occupancy; independent of full entry.
    near_half_clamp_endpoint: bool = False  # Both sides supported, but only an extended endpoint touches.

    template_half_clamp_recheck: bool = False  # Shallow crossing on the closed template only.

    @property
    def closed_visible_area_px(self) -> float:
        # Remove floating-point round-off when recovering the integer mask area.
        return round(self.visible_area_px * self.closed_overlap_fraction, 9)


@dataclass(frozen=True, slots=True)
class NearGripperTip:
    """夹臂深色内侧面的远端内角；只输出图像中实测的端点。"""

    point: RawPixel
    confidence: float
    quality: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NearCameraObservation:
    camera_id: str
    frame_sequence: int
    captured_timestamp_ns: int
    published_timestamp_ns: int
    image_size: tuple[int, int]
    targets: tuple[NearTargetEvidence, ...]
    left_tip: NearGripperTip | None
    right_tip: NearGripperTip | None
    quality: tuple[str, ...]
    processing_ms: float
    single_supply_area_px: tuple[float, float]  # Green / black reference areas, raw px².
    supply_count_round_up_fraction: float = 0.80
    blue_min_closed_overlap_fraction: float = 0.05
    orange_min_closed_overlap_fraction: float = 0.05
    reference_frame_sequence: int | None = None
    reference_captured_timestamp_ns: int | None = None
    coordinate_system: str = "raw_pixel"
    gripper_polygon: tuple[RawPixel, ...] = ()
    closure_polygon: tuple[RawPixel, ...] = ()
    half_clamp_boundary: tuple[RawPixel, RawPixel] | None = None
    black_recovery_min_closed_area_px: float | None = DEFAULT_BLACK_RECOVERY_MIN_CLOSED_AREA_PX
    safe_zone_border_visible: bool = False
    start_zone_purple_fraction: float | None = None  # Closed-envelope fraction when the floor is detected.
    # None when disabled or the fence edge is unavailable. Empty means no objects in the claw below it.
    d2_in_gripper_below_fence_classes: tuple[TargetClass, ...] | None = None

    @property
    def present_classes(self) -> frozenset[TargetClass]:
        return frozenset(t.appearance_class for t in self.targets)

    @property
    def danger_present(self) -> bool:
        """Visible blue evidence, including outside the closed cargo envelope."""
        return TargetClass.BLUE_DANGER in self.present_classes


def _contours(mask: np.ndarray, *, offset: tuple[int, int] = (0, 0)) -> list[np.ndarray]:
    return list(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset)[0])


def _has_contact_notch(contour: np.ndarray, short_side_px: float, minimum_fraction: float) -> bool:
    hull = cv2.convexHull(contour, returnPoints=False)
    # Self-touching color boundaries can put hull vertices out of contour
    # traversal order. convexityDefects requires monotonic contour indices.
    hull = np.sort(hull, axis=0)
    defects = cv2.convexityDefects(contour, hull) if len(hull) >= 3 else None
    return (defects is not None
            and float(defects[:, 0, 3].max()) / 256 > minimum_fraction * short_side_px)


def _split_touching(
    image: np.ndarray, mask: np.ndarray, contour: np.ndarray,
    config: NearCameraDetectorConfig, *, retain_color_area: bool = False,
    single_area_px: float | None = None,
) -> tuple[list[np.ndarray], bool]:
    """仅在实际接缝产生多个厚实种子时分水岭，不按宽度强行切成固定数量。"""
    x, y, w, h = cv2.boundingRect(contour)
    local = mask[y:y+h, x:x+w]
    support_area = cv2.countNonZero(local)
    short = min(cv2.minAreaRect(contour)[1])
    if single_area_px is not None:
        # A five-cube group still has single-cube seeds. Scaling both seed
        # gates by the whole group discards its actual contact boundaries.
        support_area = min(support_area, single_area_px)
        short = min(short, math.sqrt(single_area_px))
    minimum = support_area * config.split_min_seed_fraction
    seam_kernel = np.ones((3, 3), np.uint8)
    # Closing may bridge a narrow floor gap. Erode seed support once for both
    # seam passes, keeping the full color area for watershed assignment.
    interior = cv2.erode(local, seam_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # Smooth printed texture first; retain the unblurred seam when smoothing
    # would erase the actual contact boundary.
    for source in (cv2.GaussianBlur(image[y:y+h, x:x+w], (3, 3), 0), image[y:y+h, x:x+w]):
        edges = cv2.Canny(source, config.split_edge_threshold, 2 * config.split_edge_threshold)
        edges = cv2.dilate(edges, seam_kernel)
        seeds = cv2.bitwise_and(interior, cv2.bitwise_not(edges))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds)
        keep = []
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] < minimum:
                continue
            seed_mask = cv2.compare(labels, i, cv2.CMP_EQ)
            radius = float(cv2.distanceTransform(seed_mask, cv2.DIST_L2, 5).max())
            if 2 * radius >= short * config.split_min_seed_diameter_fraction:
                keep.append(i)
        if len(keep) >= 2:
            break
    if len(keep) < 2:
        return [contour], False
    markers = np.zeros(local.shape, np.int32)
    markers[local == 0] = 1
    for label, source_label in enumerate(keep, 2):
        markers[labels == source_label] = label
    # Pad to provide known background even when the component fills its bbox.
    markers = np.pad(markers, 1, constant_values=1)
    padded = cv2.copyMakeBorder(image[y:y+h, x:x+w], 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    cv2.watershed(padded, markers)
    markers = markers[1:-1, 1:-1]
    # Watershed background can consume visible face pixels around seams. Those
    # pixels remain color evidence: assign them to the nearest surviving face
    # instead of discarding their area from the whole-load count.
    unassigned = (local != 0) & (markers < 2)
    if retain_color_area and np.any(unassigned):
        distances = np.stack([cv2.distanceTransform(
            np.where(markers == label, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
            for label in range(2, len(keep) + 2)])
        markers[unassigned] = np.argmin(distances[:, unassigned], axis=0) + 2
    parts = []
    for label in range(2, len(keep) + 2):
        part = np.where((markers == label) & (local != 0), 255, 0).astype(np.uint8)
        cs = _contours(part)
        if cs:
            parts.append(max(cs, key=cv2.contourArea) + (x, y))
    return parts, len(parts) >= 2


def _gripper_tip(
    image: np.ndarray, hsv: np.ndarray, occlusion_mask: np.ndarray, *, left: bool,
    config: NearCameraDetectorConfig,
) -> tuple[NearGripperTip | None, str | None, RawPixel | None]:
    height, width = image.shape[:2]
    # The closed tips may meet away from the image centre after a claw change.
    split_u = round(width * np.mean(np.asarray(config.arm_reference_tips_normalized)[:, 0]))
    start, end = (0, split_u) if left else (split_u, width)
    region = hsv[:round(height * config.arm_bottom_fraction), start:end]
    hsv_range = config.arm_range if left else config.right_arm_range
    contours = (
        _contours(cv2.inRange(region, hsv_range.lower, hsv_range.upper), offset=(start, 0))
        if region.size else ()
    )
    candidates = []
    for contour in contours:
        _, y, _, h = cv2.boundingRect(contour)
        if h >= height * config.arm_min_height_fraction and 0.02 * height < y < 0.60 * height:
            candidates.append(contour)
    if not candidates:
        # Full occlusion can remove the entire distal arm candidate. Check
        # color evidence at the configured closed tip before declaring it
        # merely invisible; only post-close consumers use this template.
        side = 0 if left else 1
        u, v = np.rint(np.asarray(config.arm_reference_tips_normalized[side]) * (width, height)).astype(int)
        patch = occlusion_mask[max(0, v-6):v+7, max(0, u-6):u+7]
        if cv2.countNonZero(patch) / patch.size >= config.tip_occlusion_fraction:
            return None, "target_occluded", None
        return None, "not_visible", None
    contour = max(candidates, key=cv2.contourArea)
    vertices = cv2.approxPolyDP(contour, 1.5, True).reshape(-1, 2)
    # Locate the distal edge first. Searching the entire cap-height band for
    # the innermost u can select the new white claw's curving side wall.
    near = np.flatnonzero(vertices[:, 1] <= vertices[:, 1].min() + 3)
    extreme = int(near[np.argmax(vertices[near, 0]) if left else np.argmin(vertices[near, 0])])
    endpoint = vertices[extreme]
    cap_top = endpoint.copy()
    # The distal cap has an upper and an inner/lower corner. Choose the latter,
    # rather than whichever gray pixel happened to pass the threshold first.
    for neighbor in ((extreme-1) % len(vertices), (extreme+1) % len(vertices)):
        candidate = vertices[neighbor]
        if (0 < candidate[1] - cap_top[1] <= config.tip_end_band_px
                and abs(candidate[0] - cap_top[0]) <= config.tip_end_cap_max_u_delta_px
                and candidate[1] > endpoint[1]):
            endpoint = candidate
    u, v = map(int, endpoint)
    if u <= 2 or u >= width - 3:
        return None, "frame_clipped", None
    patch = occlusion_mask[max(0, v-6):v+7, max(0, u-6):u+7]
    if cv2.countNonZero(patch) / patch.size >= config.tip_occlusion_fraction:
        # This is the visible arm's contact with the occluder, not a measured
        # distal tip. It can bound an approximate half-clamp chord separately.
        return None, "target_occluded", RawPixel(float(u), float(v))
    gray = cv2.cvtColor(image[max(0, v-6):v+7, max(0, u-6):u+7], cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    strength = float(np.percentile(cv2.magnitude(gx, gy), 90))
    if strength < config.tip_min_edge_strength:
        return None, "weak_edge", None
    tip = NearGripperTip(RawPixel(float(u), float(v)), min(1.0, strength / 200), ())
    return tip, None, None


class _RightTipInnerEdge:
    """Fit the distal inner wall and locate its visible end in raw pixels."""

    def __init__(self, config: NearCameraDetectorConfig) -> None:
        size = np.asarray(config.image_size)
        pivot = np.asarray(config.arm_pivots_normalized[1]) * size
        edge = np.asarray(config.right_inner_edge_normalized) * size
        length = np.r_[0.0, np.linalg.norm(np.diff(edge, axis=0), axis=1).cumsum()]
        distances = np.linspace(5.0, 105.0, 20) * min(1.0, length[-1] / 105.0)
        points = np.column_stack([np.interp(distances, length, axis) for axis in edge.T])
        tangent = np.diff(points, axis=0, prepend=edge[:1])
        normals = tangent[:, ::-1] * (1, -1)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)

        angles = np.radians(np.arange(-3.0, 15.01, 0.5))
        cosine, sine = np.cos(angles), np.sin(angles)
        rotation = np.stack((cosine, sine, -sine, cosine), axis=1).reshape(-1, 2, 2)
        horizontal = np.arange(-12, 13, 3)
        shifts = np.column_stack((horizontal, np.zeros_like(horizontal)))
        rotated_edge = (points - pivot) @ rotation + pivot
        centers = (rotated_edge[:, None] + shifts[None, :, None]).reshape(-1, len(points), 2)
        rotated_normals = np.repeat(normals @ rotation, len(shifts), axis=0)
        self._tips = np.rint(((edge[:1] - pivot) @ rotation + pivot + shifts).reshape(-1, 2)).astype(np.intp)
        self._end_normal = np.repeat(np.column_stack((cosine, sine)), len(shifts), axis=0)

        sample_pairs = np.rint(np.stack((centers + 4 * rotated_normals, centers - 4 * rotated_normals))).astype(np.intp)
        self._visible = ((sample_pairs >= 0) & (sample_pairs < size)).all(axis=(0, 3))
        self._tips_visible = ((self._tips >= 6) & (self._tips < size - 6)).all(axis=1)
        self._sample_u, self._sample_v = np.moveaxis(np.clip(sample_pairs, 0, size - 1), -1, 0)

    def detect(self, image: np.ndarray, object_mask: np.ndarray) -> NearGripperTip | None:
        gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        arm, mouth = gray[self._sample_v, self._sample_u].astype(np.int16)
        covered = (object_mask[self._sample_v, self._sample_u] != 0).any(axis=0)
        visible = self._visible & ~covered
        contrast = np.clip(mouth - arm, 0, 16) * visible
        halves = contrast.reshape(len(contrast), 2, -1)
        support = (halves >= 4).sum(axis=2)
        scores = np.where((support >= 3).all(axis=1), contrast.mean(axis=1), 0)
        # Cargo beside a visible cap can cover the rear arc. Its distal half
        # still provides a pose when the independent cap test also succeeds.
        rear_covered = covered.reshape(len(contrast), 2, -1)[:, 1].sum(axis=1) >= 5
        distal_scores = np.where(rear_covered & (support[:, 0] >= 5), halves[:, 0].mean(axis=1) * .75, 0)
        scores = np.maximum(scores, distal_scores) * self._tips_visible
        examined: list[int] = []
        best_tip = None
        best_score = 0.0
        for pose in np.argsort(-scores):
            if scores[pose] < 3.8 or len(examined) == 16:
                break
            if examined and (np.linalg.norm(self._tips[examined] - self._tips[pose], axis=1) < 5).any():
                continue
            examined.append(pose)
            endpoint = self._find_endpoint(gray, object_mask, int(pose))
            if endpoint is not None:
                tip, end_score = endpoint
                score = float(scores[pose] + end_score)
                if score > best_score:
                    best_tip = NearGripperTip(tip, min(1.0, score / 42.0), ())
                    best_score = score
        return best_tip

    def _find_endpoint(self, gray: np.ndarray, object_mask: np.ndarray,
                       pose: int) -> tuple[RawPixel, float] | None:
        normal = self._end_normal[pose]
        along = np.array((-normal[1], normal[0]))
        # The template tip initializes the search. Locate where the thin arm
        # actually starts, including when the visible tip extends past it.
        depth = np.arange(-54, 16)
        across = np.arange(-8, 9, 2)
        centers = self._tips[pose] + depth[:, None, None] * along + across[None, :, None] * normal
        offsets = np.array((-6, -3, 0, 2, 4, 6, 9, 12))
        pixels = np.rint(centers[:, :, None] + offsets[None, None, :, None] * normal).astype(np.intp)
        bounds = np.array(gray.shape[::-1])
        in_image = ((pixels >= 0) & (pixels < bounds)).all(axis=-1)
        u, v = np.moveaxis(np.clip(pixels, 0, bounds - 1), -1, 0)
        samples = gray[v, u].astype(np.float32)
        body = samples[..., 3:6].min(axis=2)
        mouth_contrast = samples[..., :2].mean(axis=2) - body
        outside_contrast = samples[..., 6:].mean(axis=2) - body
        strip = np.clip(np.minimum(mouth_contrast, outside_contrast), 0, 24)
        occluded = (object_mask[v, u][..., 2:7] != 0).any(axis=2) | ~in_image.all(axis=2)
        candidates = np.flatnonzero((depth >= -33) & (depth <= 2))

        def mean_between(values: np.ndarray, start: int, stop: int) -> np.ndarray:
            sums = np.vstack((np.zeros((1, len(across))), values.cumsum(axis=0)))
            return (sums[candidates + stop] - sums[candidates + start]) / (stop - start)

        # The cap has background ahead and a continuous narrow dark strip
        # immediately behind. A single strong boundary on a block is insufficient.
        behind = mean_between(strip, 2, 13)
        ahead = mean_between(strip, -7, -2)
        strip_onset = behind - ahead
        darkening = mean_between(body, -6, -1) - mean_between(body, 2, 8)
        strip_support = mean_between(strip >= 4, 1, 13)
        # An occluding object can hide the real cap and make the first exposed
        # section of arm look like a new end. Check the strip ahead as well.
        blocked = (mean_between(occluded, -2, 12) > 0) | (mean_between(occluded, -21, -2) >= .25)
        supported = ((behind >= 5.5) & (ahead <= .45 * behind) & (strip_onset >= 3)
                     & (darkening >= 3) & (strip_support >= .67) & ~blocked)
        quality = strip_onset + .35 * np.clip(darkening, 0, 16) + .25 * behind
        quality -= .35 * depth[candidates, None]
        quality[~supported] = 0
        row, column = np.unravel_index(quality.argmax(), quality.shape)
        if quality[row, column] <= 0:
            return None
        point = np.rint(centers[candidates[row], column] + 3 * normal)
        return RawPixel(float(point[0]), float(point[1])), float(quality[row, column])


def _arm_outline_mask(
    shape: tuple[int, int], tips: tuple[NearGripperTip | None, NearGripperTip | None],
    config: NearCameraDetectorConfig,
) -> np.ndarray:
    """由实测端点旋转参考夹臂轮廓；仅用于排除机构，不输出预测端点。"""
    height, width = shape
    dimensions = np.asarray((width, height), np.float64)
    mask = np.zeros(shape, np.uint8)
    for side, tip in enumerate(tips):
        if tip is None:
            continue
        pivot = np.asarray(config.arm_pivots_normalized[side]) * dimensions
        reference = np.asarray(config.arm_reference_tips_normalized[side]) * dimensions - pivot
        measured = np.asarray((tip.point.u, tip.point.v)) - pivot
        angle = np.arctan2(measured[1], measured[0]) - np.arctan2(reference[1], reference[0])
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.asarray(((cosine, -sine), (sine, cosine)))
        outline = np.asarray((config.left_arm_outline_normalized,
                              config.right_arm_outline_normalized)[side], np.float64)
        points = (outline * dimensions - pivot) @ rotation.T + pivot
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255)
    return mask


def _inner_polygon(config: NearCameraDetectorConfig, image_size: tuple[int, int],
                   tips: tuple[NearGripperTip | None, NearGripperTip | None] | None = None,
                   ) -> tuple[RawPixel, ...]:
    """闭合内边界，或由本帧实测尖端旋转的当前内边界；不输出伪造尖端。"""
    if tips is not None and any(tip is None for tip in tips):
        return ()
    dimensions = np.asarray(image_size, np.float64)
    edges = []
    for side in range(2):
        edge = np.asarray((config.left_inner_edge_normalized,
                           config.right_inner_edge_normalized)[side], np.float64)
        points = edge * dimensions
        if tips is not None:
            pivot = np.asarray(config.arm_pivots_normalized[side]) * dimensions
            reference = np.asarray(config.arm_reference_tips_normalized[side]) * dimensions - pivot
            tip = tips[side]
            assert tip is not None
            measured = np.asarray((tip.point.u, tip.point.v)) - pivot
            angle = np.arctan2(measured[1], measured[0]) - np.arctan2(reference[1], reference[0])
            c, si = np.cos(angle), np.sin(angle)
            points = (points - pivot) @ np.asarray(((c, si), (-si, c))) + pivot
        edges.append(points)
    polygon = np.concatenate((edges[0], edges[1][::-1]))
    return tuple(RawPixel(float(u), float(v)) for u, v in polygon)


def _polygon_mask(shape: tuple[int, int], polygon: tuple[RawPixel, ...],
                  margin_px: float) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    if polygon:
        points = np.rint([(p.u, p.v) for p in polygon]).astype(np.int32)
        cv2.fillPoly(mask, [points], 255)
        radius = round(margin_px)
        if radius:
            mask = cv2.erode(mask, np.ones((2*radius+1, 2*radius+1), np.uint8))
    return mask


def _mask_bounds(mask: np.ndarray, margin: int) -> tuple[slice, slice]:
    """Nonzero bounds plus the full dependency halo of the following operations."""
    x, y, width, height = cv2.boundingRect(mask)
    if not width:
        return slice(0, 0), slice(0, 0)
    return (slice(max(0, y-margin), min(mask.shape[0], y+height+margin)),
            slice(max(0, x-margin), min(mask.shape[1], x+width+margin)))


def _grow_color_mask(hsv: np.ndarray, kind: TargetClass, core: np.ndarray, roi: np.ndarray,
                     config: NearCameraDetectorConfig, growth_kernel: np.ndarray,
                     close_kernel: np.ndarray) -> np.ndarray:
    # Growth can only reach pixels near an existing core. Keep enough halo for
    # weak-mask cleanup (open), growth, and both steps of the closing operation.
    cleanup_radius = config.colors.morphology_kernel_size // 2
    halo = (2*cleanup_radius*(config.colors.open_iterations + config.colors.close_iterations)
            + config.growth_radius_px + 2*(config.color_close_diameter_px//2))
    bounds = _mask_bounds(core, halo)
    result = np.zeros_like(core)
    if not core[bounds].size:
        return result
    weak = _class_mask(hsv[bounds], kind, config.colors, shadow_min_value=config.shadow_min_value)
    grown = cv2.bitwise_and(weak, cv2.dilate(core[bounds], growth_kernel))
    grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, close_kernel)
    result[bounds] = cv2.bitwise_and(grown, roi[bounds])
    return result


def _ellipse_rectangles(diameter: int) -> tuple[np.ndarray, ...]:
    """Exact union of centred rectangles for OpenCV's discrete ellipse."""
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    widths = np.count_nonzero(ellipse, axis=1)
    return tuple(cv2.getStructuringElement(cv2.MORPH_RECT,
        (int(width), int(np.count_nonzero(widths >= width)))) for width in np.unique(widths))


def _open_mask(mask: np.ndarray, rectangles: tuple[np.ndarray, ...]) -> np.ndarray:
    bounds = _mask_bounds(mask, max(kernel.shape[0] for kernel in rectangles)-1)
    result = np.zeros_like(mask)
    if mask[bounds].size:
        # Erosion by a union is the intersection of its erosions; dilation is
        # their union. Rectangles use OpenCV's fast separable filters without
        # changing a single pixel of the original elliptical opening.
        local = mask[bounds]
        eroded = cv2.erode(local, rectangles[0])
        for kernel in rectangles[1:]:
            cv2.bitwise_and(eroded, cv2.erode(local, kernel), dst=eroded)
        opened = cv2.dilate(eroded, rectangles[0])
        for kernel in rectangles[1:]:
            cv2.bitwise_or(opened, cv2.dilate(eroded, kernel), dst=opened)
        result[bounds] = opened
    return result


def _tip_partition_masks(shape: tuple[int, int], left: NearGripperTip | None,
                         right: NearGripperTip | None,
                         inner_offset_px: float,
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """原图实测尖端连线分前/后；仅有限线段参与同物块跨线判定。"""
    if left is None or right is None or left.quality or right.quality:
        return None
    return _segment_partition_masks(shape, left.point, right.point, inner_offset_px)


def _segment_partition_masks(shape: tuple[int, int], left: RawPixel, right: RawPixel,
                             inner_offset_px: float,
                             ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    lu, lv = left.u, left.v
    ru, rv = right.u, right.v
    if lu == ru and lv == rv:
        return None
    rows, columns = np.ogrid[:shape[0], :shape[1]]
    cross = (ru - lu) * (rows - lv) - (rv - lv) * (columns - lu)
    # Move only the inner edge of the exterior evidence outward along the
    # line normal. Small top-face overhangs no longer count as half clamping;
    # the outer extent, rear evidence and finite tip segment stay unchanged.
    offset_cross = inner_offset_px * np.hypot(ru - lu, rv - lv)
    front = cv2.compare(cross, -offset_cross, cv2.CMP_LT)
    rear = cv2.compare(cross, 0, cv2.CMP_GT)
    segment = np.zeros(shape, np.uint8)
    cv2.line(segment, (round(lu), round(lv)), (round(ru), round(rv)), 255, 1)
    return front, rear, segment


def _touches_extended_tip_segment(
    component: np.ndarray, x: int, y: int, boundary: tuple[RawPixel, RawPixel], tolerance_px: float,
) -> bool:
    left, right = boundary
    du, dv = right.u - left.u, right.v - left.v
    scale = tolerance_px / math.hypot(du, dv)
    extension = np.zeros_like(component)
    for point, direction in ((left, -1), (right, 1)):
        cv2.line(extension, (round(point.u) - x, round(point.v) - y),
                 (round(point.u + direction * scale * du) - x,
                  round(point.v + direction * scale * dv) - y), 255, 1)
    return bool(cv2.countNonZero(component & extension))


def _safe_zone_border_lower_edge(mask: np.ndarray) -> np.ndarray | None:
    """Estimate the fence's robot-side edge per image column, bridging claw and object occlusion."""
    height, width = mask.shape
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    supported = ((stats[:, cv2.CC_STAT_WIDTH] >= .05 * width)
                 & (stats[:, cv2.CC_STAT_AREA] >= .001 * width * height))
    supported[0] = False
    fence = supported[labels]
    visible = fence.any(axis=0)
    step = max(1, round(.02 * width))
    bottom = height - 1 - np.argmax(fence[::-1], axis=0)
    samples = []
    for left in range(0, width, step):
        columns = np.flatnonzero(visible[left:left + step]) + left
        if len(columns) >= step / 4:
            samples.append((float(np.median(columns)), float(np.median(bottom[columns]))))
    if len(samples) < 2:
        return None
    u, v = np.asarray(samples).T
    # Use the local edge instead of a horizontal split; the ramp can be diagonal in the raw image.
    # Restrict evidence well beyond either end when only part of the fence is in view.
    columns = np.arange(width)
    edge = np.interp(columns, u, v)
    edge[(columns < u[0] - .15 * width) | (columns > u[-1] + .15 * width)] = height
    return edge + .01 * height


class NearCameraDetector:
    """在同一原图上组装目标实例和夹爪几何，由最新帧工作线程调用。"""

    def __init__(self, config: NearCameraDetectorConfig, *, camera_id: str = "near",
                 empty_reference: CameraFrame | None = None,
                 segment: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
                 d2_delivery_check: bool = False) -> None:
        self.config = config
        self.camera_id = camera_id
        self._segment = segment
        self._d2_delivery_check = d2_delivery_check
        self._shape = config.image_size[::-1]
        height, width = self._shape
        self._roi = np.zeros(self._shape, np.uint8)
        polygon = np.rint(np.asarray(config.roi_normalized) * (width-1, height-1)).astype(np.int32)
        cv2.fillPoly(self._roi, [polygon], 255)
        self._body_mask = np.zeros(self._shape, np.uint8)
        for exclusion in config.body_exclusions_normalized:
            points = np.rint(np.asarray(exclusion) * (width-1, height-1)).astype(np.int32)
            cv2.fillPoly(self._roi, [points], 0)
            cv2.fillPoly(self._body_mask, [points], 255)
        self._black_roi = np.zeros(self._shape, np.uint8)
        polygon = np.rint(np.asarray(config.black_roi_normalized) * (width-1, height-1)).astype(np.int32)
        cv2.fillPoly(self._black_roi, [polygon], 255)
        self._black_roi &= self._roi
        boundary_kernel = np.ones((3, 3), np.uint8)
        self._roi_boundary = cv2.morphologyEx(self._roi, cv2.MORPH_GRADIENT, boundary_kernel)
        cv2.rectangle(self._roi_boundary, (0, 0), (width-1, height-1), 255, 1)
        self._black_roi_boundary = cv2.morphologyEx(self._black_roi, cv2.MORPH_GRADIENT, boundary_kernel)
        self._configure_closed_gripper()
        white = np.zeros(self._shape, np.uint8)
        polygon = np.rint(np.asarray(config.reference_white_polygon_normalized) * (width-1, height-1)).astype(np.int32)
        cv2.fillPoly(white, [polygon], 255)
        self._white_bounds = _mask_bounds(white, 0)
        self._white_region = white[self._white_bounds] != 0
        self._growth_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*config.growth_radius_px+1,) * 2)
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.color_close_diameter_px,) * 2)
        self._black_rectangles = _ellipse_rectangles(config.black_open_diameter_px)
        self._shadow_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2*config.reference_shadow_margin_px+1,) * 2)
        self._root_start = round(height * config.reference_body_min_v_fraction)
        self._root_source_start = max(0, self._root_start-config.reference_shadow_margin_px)
        self._reference = None
        self._reference_hsv = None
        if empty_reference is not None:
            # Explicit empty-gripper evidence supplied by the caller. Never
            # silently absorb the first frame or update the reference online.
            self.detect(empty_reference)  # Validate raw reference size, dtype and coordinates.
            self._reference = empty_reference
            self._reference_hsv = cv2.cvtColor(empty_reference.image_bgr, cv2.COLOR_BGR2HSV)

    def with_gripper_envelope(
        self, left: tuple[tuple[float, float], ...], right: tuple[tuple[float, float], ...],
    ) -> NearCameraDetector:
        """Prepare new envelope geometry while sharing the loaded backend and reference."""
        detector = copy(self)
        detector.config = replace(self.config, left_inner_edge_normalized=left,
                                  right_inner_edge_normalized=right)
        detector._configure_closed_gripper()
        return detector

    def _configure_closed_gripper(self) -> None:
        config = self.config
        self._right_tip_inner_edge = _RightTipInnerEdge(config) if config.right_tip_inner_edge_enabled else None
        self._closure_polygon = _inner_polygon(config, config.image_size)
        self._closure_region = _polygon_mask(self._shape, self._closure_polygon,
                                             config.gripper_boundary_margin_px)
        start_zone_region = self._closure_region & self._roi
        self._start_zone_bounds = _mask_bounds(start_zone_region, 0)
        self._start_zone_region = start_zone_region[self._start_zone_bounds].copy()
        self._start_zone_area_px = cv2.countNonZero(self._start_zone_region)

    def detect(self, frame: CameraFrame) -> NearCameraObservation:
        started_ns = perf_counter_ns()
        config = self.config
        raw = frame.image_bgr
        image_size = (raw.shape[1], raw.shape[0])
        if image_size != config.image_size or raw.dtype != np.uint8:
            raise ValueError(f"near image must be uint8 {config.image_size}, got {raw.dtype} {image_size}")
        coordinate_system = frame.metadata.get("image_coordinate_system", "raw_pixel")
        if coordinate_system != "raw_pixel":
            raise ValueError(f"near detector requires raw_pixel, got {coordinate_system!r}")
        image = raw
        height, width = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        border_range = config.safe_zone_border_hsv_range
        border = cv2.inRange(hsv, border_range.lower, border_range.upper)
        border_pixels = cv2.countNonZero(border)
        safe_zone_border_visible = border_pixels >= width * height * config.safe_zone_border_min_fraction
        fence_edge = (_safe_zone_border_lower_edge(border)
                      if self._d2_delivery_check and safe_zone_border_visible else None)
        start_zone_fraction = None
        if self._start_zone_area_px:
            hsv_range = config.start_zone_hsv_range
            purple = cv2.inRange(hsv[self._start_zone_bounds], hsv_range.lower, hsv_range.upper)
            purple &= self._start_zone_region
            fraction = cv2.countNonZero(purple) / self._start_zone_area_px
            if fraction >= config.start_zone_min_fraction:
                start_zone_fraction = fraction
        if self._segment is None:
            roi = self._roi
            cores = {kind: cv2.bitwise_and(_class_mask(hsv, kind, config.colors), roi)
                     for kind in COLOR_TARGET_CLASSES}
            cores[TargetClass.BLACK_CORE] &= self._black_roi
            occlusion_mask = (cores[TargetClass.GREEN_SUPPLY] | cores[TargetClass.ORANGE_INJURED]
                              | cores[TargetClass.BLUE_DANGER])
        else:
            labels, seam = self._segment(image)
            # Black pixels can be part of the claw face and do not mark tip occlusion.
            occlusion_mask = ((labels != 0) & (labels != 2)).astype(np.uint8)
        left_tip, left_reason, left_contact = _gripper_tip(image, hsv, occlusion_mask, left=True, config=config)
        right_tip, right_reason, right_contact = _gripper_tip(image, hsv, occlusion_mask, left=False, config=config)
        recovered_right_tip = False
        if self._right_tip_inner_edge is not None and right_reason in {"weak_edge", "not_visible"}:
            # All recognized objects can contribute a long edge in the fit.
            object_mask = (occlusion_mask | cores[TargetClass.BLACK_CORE] if self._segment is None
                           else labels != 0)
            right_tip = self._right_tip_inner_edge.detect(image, object_mask)
            if right_tip is not None:
                recovered_right_tip = True
                right_reason = None
        gripper_polygon = _inner_polygon(config, image_size, (left_tip, right_tip))
        closure_polygon = self._closure_polygon
        gripper_region = _polygon_mask((height, width), gripper_polygon, config.gripper_boundary_margin_px)
        closure_region = self._closure_region
        tip_partitions = _tip_partition_masks((height, width), left_tip, right_tip,
                                             config.half_clamped_inner_offset_px)
        half_boundary_source = "measured_tips" if tip_partitions is not None else None
        half_boundary = ((left_tip.point, right_tip.point)
                         if left_tip is not None and right_tip is not None else None)
        if tip_partitions is None and (left_contact is not None or right_contact is not None):
            left_end = left_tip.point if left_tip is not None else left_contact
            right_end = right_tip.point if right_tip is not None else right_contact
            if left_end is not None and right_end is not None:
                tip_partitions = _segment_partition_masks(
                    (height, width), left_end, right_end, config.half_clamped_inner_offset_px)
                half_boundary_source = "occluded_arm_ends"
                half_boundary = (left_end, right_end)
        # A straddling object often hides the tips themselves. Reuse the
        # calibrated closed boundary for this approximate post-close check;
        # never report its endpoints as visible measured tips.
        if tip_partitions is None and "target_occluded" in (left_reason, right_reason):
            tip_partitions = _segment_partition_masks(
                (height, width), closure_polygon[0], closure_polygon[-1],
                config.half_clamped_inner_offset_px)
            half_boundary_source = "closed_profile_occluded"
            half_boundary = (closure_polygon[0], closure_polygon[-1])
        if self._segment is None:
            instances, root_shadow_region, reference_used = self._hsv_instances(
                image, hsv, cores, left_tip, right_tip)
        else:
            instances = ((kind, component_id, contour, True, mask)
                         for kind, component_id, contour, mask in decode_near_seam(labels, seam))
            reference_used = False
        targets = []
        delivery_gripper_region = gripper_region if gripper_polygon else closure_region
        in_gripper_below_fence: set[TargetClass] = set()
        aspect_limits = {
            TargetClass.BLACK_CORE: config.black_max_aspect_ratio,
            TargetClass.ORANGE_INJURED: config.orange_max_aspect_ratio,
        }
        for kind, component_id, part, resolved, model_mask in instances:
            part_resolved = resolved
            area = cv2.contourArea(part)
            rect = cv2.minAreaRect(part)
            short, long = sorted(rect[1])
            quality = []
            x, y, w, h = cv2.boundingRect(part)
            if model_mask is None:
                # Leave a halo for the width-2 stroke before intersecting the ROI.
                x0, y0 = max(0, x-2), max(0, y-2)
                x1, y1 = min(width, x+w+2), min(height, y+h+2)
                boundary = np.zeros((y1-y0, x1-x0), np.uint8)
                cv2.drawContours(boundary, [part], -1, 255, 2, offset=(-x0, -y0))
                roi_edges = self._black_roi_boundary if kind is TargetClass.BLACK_CORE else self._roi_boundary
                clipped = bool(cv2.countNonZero(boundary & roi_edges[y0:y1, x0:x1]))
            else:
                clipped = x == 0 or y == 0 or x + w == width or y + h == height
            if clipped:
                quality.append("roi_clipped")
            if not resolved:
                quality.append("unresolved_contact")
            solidity = area / max(1.0, cv2.contourArea(cv2.convexHull(part)))
            fill = area / max(1.0, short * long)
            if (model_mask is None and kind is TargetClass.ORANGE_INJURED and not clipped
                    and fill < config.orange_min_rect_fill):
                # The broader orange hue also admits tiny red-floor
                # gaps between cargo. An unclipped cuboid needs a
                # compact visible face; clipped side slivers stay.
                continue
            if kind is TargetClass.BLACK_CORE and model_mask is None:
                triangle_area, _ = cv2.minEnclosingTriangle(part.astype(np.float32))
                fill = area / max(1.0, triangle_area)
                if (fill < config.black_min_triangle_fill or solidity < config.black_min_solidity
                        or long / max(1.0, short) > config.black_max_aspect_ratio):
                    continue
                if (fill < config.black_weak_min_triangle_fill
                        or solidity < config.black_weak_min_solidity):
                    quality.append("occluded_or_irregular")
                    part_resolved = False
                    if clipped and np.all(root_shadow_region[part[:, 0, 1], part[:, 0, 0]]):
                        continue
            elif long / max(1.0, short) > aspect_limits.get(kind, config.cube_max_aspect_ratio):
                # Single-object geometry cannot disprove a color
                # group or clipped face. Preserve presence, with
                # unresolved count.
                quality.append("partial_shape")
                part_resolved = False
            moments = cv2.moments(part)
            if moments["m00"] == 0:
                continue
            center = RawPixel(moments["m10"] / moments["m00"],
                              moments["m01"] / moments["m00"])
            # Rasterize once, inside this component's own bounds, for
            # both occupancies and all three half-clamp partitions.
            bounds = (slice(y, y+h), slice(x, x+w))
            component = model_mask
            if component is None:
                component = np.zeros((h, w), np.uint8)
                cv2.drawContours(component, [part], -1, 255, -1, offset=(-x, -y))
            visible_pixels = cv2.countNonZero(component)
            if fence_edge is not None and kind not in in_gripper_below_fence:
                below = np.arange(y, y + h)[:, None] > fence_edge[x:x + w]
                if np.count_nonzero(component & delivery_gripper_region[bounds] & below) >= .20 * visible_pixels:
                    in_gripper_below_fence.add(kind)
            overlap = cv2.countNonZero(component & gripper_region[bounds]) / visible_pixels
            closed_overlap = cv2.countNonZero(component & closure_region[bounds]) / visible_pixels
            u, v = round(moments["m10"]/moments["m00"]), round(moments["m01"]/moments["m00"])
            center_inside = bool(gripper_region[v, u])
            # Visible top/side projections may cross the tips or put
            # their centroid outside a curved inner wall. Occupied
            # area alone determines the geometric entry condition.
            inside_closed = closed_overlap >= config.gripper_min_inside_fraction
            front_fraction = rear_fraction = None
            half_clamped = False
            near_endpoint = False
            template_recheck = False
            if tip_partitions is not None:
                front, rear, tip_segment = tip_partitions
                front_fraction = cv2.countNonZero(component & front[bounds]) / visible_pixels
                rear_fraction = cv2.countNonZero(component & rear[bounds]) / visible_pixels
                if min(front_fraction, rear_fraction) > config.half_clamped_min_side_fraction:
                    half_clamped = bool(cv2.countNonZero(component & tip_segment[bounds]))
                    if (half_clamped and half_boundary_source == "closed_profile_occluded"
                            and rear_fraction < config.half_clamp_template_min_rear_fraction):
                        half_clamped = False
                        template_recheck = True
                    if (not half_clamped and kind is not TargetClass.BLACK_CORE
                            and config.half_clamp_endpoint_tolerance_px > 0
                            and half_boundary_source != "closed_profile_occluded"):
                        assert half_boundary is not None
                        near_endpoint = _touches_extended_tip_segment(
                            component, x, y, half_boundary, config.half_clamp_endpoint_tolerance_px)
            entered = bool(inside_closed
                       and part_resolved and not (set(quality)-{"roi_clipped"}))
            targets.append(NearTargetEvidence(
                kind, center,
                tuple(RawPixel(float(u), float(v)) for u, v in part.reshape(-1, 2)),
                tuple(RawPixel(float(u), float(v)) for u, v in cv2.boxPoints(rect)),
                area if model_mask is None else float(visible_pixels),
                min(1.0, solidity * fill), part_resolved, tuple(quality),
                center_inside and overlap >= config.gripper_min_inside_fraction,
                inside_closed,
                entered,
                overlap, closed_overlap, half_clamped, front_fraction, rear_fraction,
                half_boundary_source,
                component_id,
                kind in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE}
                and closed_overlap >= config.supply_min_count_overlap_fraction,
                near_half_clamp_endpoint=near_endpoint, template_half_clamp_recheck=template_recheck,
            ))
        quality = tuple(f"{side}_tip_{reason}" for side, reason in (("left", left_reason), ("right", right_reason)) if reason is not None)
        if recovered_right_tip:
            quality += ("right_inner_edge_tip_used",)
        if reference_used:
            quality += ("body_reference_used",)
        if half_boundary_source == "closed_profile_occluded":
            quality += ("half_clamp_closed_profile_used",)
        return NearCameraObservation(
            self.camera_id, frame.sequence, frame.timestamp_ns, monotonic_ns(), image_size,
            tuple(targets), left_tip, right_tip, quality, (perf_counter_ns()-started_ns)/1e6,
            reference_frame_sequence=None if self._reference is None else self._reference.sequence,
            reference_captured_timestamp_ns=None if self._reference is None else self._reference.timestamp_ns,
            gripper_polygon=gripper_polygon, closure_polygon=closure_polygon,
            half_clamp_boundary=half_boundary,
            single_supply_area_px=(config.green_single_area_px, config.black_single_area_px),
            supply_count_round_up_fraction=config.supply_count_round_up_fraction,
            blue_min_closed_overlap_fraction=config.blue_min_closed_overlap_fraction,
            orange_min_closed_overlap_fraction=config.orange_min_closed_overlap_fraction,
            black_recovery_min_closed_area_px=config.black_recovery_min_closed_area_px,
            safe_zone_border_visible=safe_zone_border_visible,
            start_zone_purple_fraction=start_zone_fraction,
            d2_in_gripper_below_fence_classes=(None if fence_edge is None else
                                              tuple(kind for kind in TargetClass if kind in in_gripper_below_fence)),
        )

    def _hsv_instances(
        self, image: np.ndarray, hsv: np.ndarray, cores: dict[TargetClass, np.ndarray],
        left_tip: NearGripperTip | None, right_tip: NearGripperTip | None,
    ) -> tuple[list[tuple[TargetClass, int, np.ndarray, bool, None]], np.ndarray, bool]:
        config = self.config
        height, width = image.shape[:2]
        roi, black_roi = self._roi, self._black_roi
        minimum_area = width * height * config.min_area_fraction
        arm_outline = _arm_outline_mask((height, width), (left_tip, right_tip), config)
        # Fixed body cutouts remain known when open/occluded tips cannot be
        # measured. Include their shadow band, rather than losing all root
        # filtering together with the tip observations.
        root_shadow_region = np.zeros_like(roi)
        root_source = (arm_outline[self._root_source_start:] | self._body_mask[self._root_source_start:])
        root_shadow_region[self._root_start:] = cv2.dilate(root_source, self._shadow_kernel)[
            self._root_start-self._root_source_start:]
        masks = {}
        for kind, core in cores.items():
            if kind is TargetClass.BLACK_CORE:
                continue
            masks[kind] = _grow_color_mask(hsv, kind, core, roi, config,
                self._growth_kernel, self._close_kernel)
        chromatic = np.zeros_like(roi)
        for mask in masks.values():
            chromatic |= mask
        non_chromatic = cv2.bitwise_not(chromatic)
        black_weak = cv2.bitwise_and(cores[TargetClass.BLACK_CORE], non_chromatic)
        # A green/blue neighbor can tint part of a black face. Only connected
        # dark regions supported by an actual neutral/deep-black face may use
        # the broader saturation range; a tinted dark object alone has no seed.
        black_min_area = width * height * config.black_min_area_fraction
        if cv2.countNonZero(black_weak) >= black_min_area:
            max_black_value = max(hsv_range.upper[2] for hsv_range in config.colors.black_core)
            reflected = cv2.inRange(hsv, np.uint8((0, 0, 0)),
                np.uint8((179, config.black_reflection_max_saturation, max_black_value)))
            reflected &= black_roi & non_chromatic
            if cv2.countNonZero(reflected & cv2.bitwise_not(black_weak)):
                bounds = _mask_bounds(reflected, 0)
                black_region = black_weak[bounds]
                count, labels = cv2.connectedComponents(reflected[bounds])
                support = np.bincount(labels[black_region != 0], minlength=count)
                supported = support >= black_min_area
                supported[0] = False
                black_region |= np.where(supported[labels], 255, 0).astype(np.uint8)
        reference_used = False
        if self._reference_hsv is not None:
            white_hsv = hsv[self._white_bounds]
            reference_white = self._reference_hsv[self._white_bounds]
            available = (self._white_region & (white_hsv[:, :, 1] < 60)
                         & (white_hsv[:, :, 2] > config.black_strong_max_value))
            # If cargo covers the white board, compare the fixed reference at
            # its recorded brightness; missing tips never disable filtering.
            exposure_ratio = (float(np.percentile(white_hsv[:, :, 2][available], 90)
                                    / np.percentile(reference_white[:, :, 2][available], 90))
                              if np.any(available) else 1.0)
            mechanism = root_shadow_region[self._root_start:] != 0
            unchanged_body = (hsv[self._root_start:, :, 2] > self._reference_hsv[self._root_start:, :, 2]
                              * exposure_ratio * config.reference_body_max_value_ratio)
            black_weak[self._root_start:][mechanism & unchanged_body] = 0
            reference_used = True
        black = black_weak.copy()
        black[hsv[:, :, 2] > config.black_strong_max_value] = 0
        black = _open_mask(black, self._black_rectangles)
        black_weak = _open_mask(black_weak, self._black_rectangles)
        black_contours = _contours(black)
        for contour in _contours(black_weak):
            area = cv2.contourArea(contour)
            if area < width * height * config.black_weak_min_area_fraction:
                continue
            component = np.zeros_like(roi)
            cv2.drawContours(component, [contour], -1, 255, -1)
            if cv2.countNonZero(black & component) >= black_min_area:
                continue
            # Touching tetrahedra are not one triangle. Validate the actual
            # seam-separated faces, preserving their boundaries for counting.
            short = min(cv2.minAreaRect(contour)[1])
            parts = [contour]
            if _has_contact_notch(contour, short, config.cube_contact_min_concavity_fraction):
                parts, _ = _split_touching(image, black_weak & component, contour, config,
                    retain_color_area=True, single_area_px=config.black_single_area_px)
            for part in parts:
                part_area = cv2.contourArea(part)
                if part_area < width * height * config.black_weak_min_area_fraction:
                    continue
                # OpenCV 4.5.4 can reject int32 contours with collinear hull edges.
                triangle_area, _ = cv2.minEnclosingTriangle(part.astype(np.float32))
                solidity = part_area / max(1.0, cv2.contourArea(cv2.convexHull(part)))
                component.fill(0)
                cv2.drawContours(component, [part], -1, 255, -1)
                arm_overlap = cv2.countNonZero(component & arm_outline) / max(1, cv2.countNonZero(component))
                if (part_area / triangle_area >= config.black_weak_min_triangle_fill
                        and solidity >= config.black_weak_min_solidity
                        and arm_overlap < config.black_weak_max_arm_overlap):
                    black_contours.append(part)
                    black |= component & black_weak
        masks[TargetClass.BLACK_CORE] = black
        instances = []
        component_id = 0
        for kind in COLOR_TARGET_CLASSES:
            for contour in (black_contours if kind is TargetClass.BLACK_CORE else _contours(masks[kind])):
                component_id += 1
                kind_minimum_area = (black_min_area
                                     if kind is TargetClass.BLACK_CORE else minimum_area)
                if cv2.contourArea(contour) < kind_minimum_area:
                    continue
                rect = cv2.minAreaRect(contour)
                short, long = sorted(rect[1])
                if short <= 0:
                    continue
                ratio = long / short
                parts, resolved = [contour], True
                if kind is TargetClass.ORANGE_INJURED:
                    # A cuboid's visible silhouette is convex. A deep inward
                    # notch is contact/occlusion evidence even when the seam
                    # cannot separate two sufficiently thick seeds.
                    contact = _has_contact_notch(contour, short, config.orange_contact_min_concavity_fraction)
                    component = np.zeros_like(roi)
                    cv2.drawContours(component, [contour], -1, 255, -1)
                    component &= masks[kind]
                    seam_parts, seam_resolved = _split_touching(image, component, contour, config,
                        retain_color_area=True)
                    if contact:
                        parts, resolved = seam_parts, seam_resolved
                    elif seam_resolved:
                        # A convex silhouette with two thick faces could be
                        # touching blocks or one cuboid's top and side. Keep
                        # its kind without claiming either an exact one or two.
                        resolved = False
                elongated_contact = ratio > config.cube_contact_min_aspect_ratio
                if kind in (TargetClass.GREEN_SUPPLY, TargetClass.BLUE_DANGER) and (
                    elongated_contact
                    or _has_contact_notch(contour, short, config.cube_contact_min_concavity_fraction)
                ):
                    component = np.zeros_like(roi)
                    cv2.drawContours(component, [contour], -1, 255, -1)
                    component &= masks[kind]
                    fill = cv2.contourArea(contour) / (short * long)
                    if fill >= config.cube_split_min_fill:
                        parts, split_resolved = _split_touching(image, component, contour, config,
                            retain_color_area=True, single_area_px=config.green_single_area_px)
                        # A notch can also be a shaded/clipped single face.
                        # For compact shapes require actual separate seeds to
                        # change the previous instance-quality judgement.
                        if split_resolved and not _has_contact_notch(
                                contour, short, config.cube_contact_min_concavity_fraction):
                            parts, resolved = [contour], False
                        else:
                            resolved = split_resolved
                    else:
                        resolved = False
                invalid_cube_face = (kind in (TargetClass.GREEN_SUPPLY, TargetClass.BLUE_DANGER)
                    and any(max(cv2.minAreaRect(p)[1]) / max(1., min(cv2.minAreaRect(p)[1]))
                            > config.cube_max_aspect_ratio for p in parts))
                if len(parts) > 1 and (invalid_cube_face or any(cv2.contourArea(p) < kind_minimum_area for p in parts)):
                    # Reject the split, not the original class evidence.
                    parts, resolved = [contour], False
                for part in parts:
                    if cv2.contourArea(part) >= kind_minimum_area:
                        instances.append((kind, component_id, part, resolved, None))
        return instances, root_shadow_region, reference_used


def render_near_camera_observation(image_bgr: np.ndarray, result: NearCameraObservation) -> np.ndarray:
    """旁路叠加；不修改输入原图。"""
    preview = image_bgr.copy()
    colors = {TargetClass.GREEN_SUPPLY: (0, 180, 0), TargetClass.BLACK_CORE: (255, 0, 255),
              TargetClass.ORANGE_INJURED: (0, 100, 255), TargetClass.BLUE_DANGER: (0, 0, 255)}
    # Draw current arms as separate open arcs, without the artificial chord
    # between their tips. Only the fixed closed-area outline is a control zone.
    if result.gripper_polygon:
        half = len(result.gripper_polygon)//2
        for edge in (result.gripper_polygon[:half], result.gripper_polygon[half:]):
            cv2.polylines(preview, [np.rint([(p.u,p.v) for p in edge]).astype(np.int32)], False, (180,180,0), 2)
    if result.closure_polygon:
        cv2.polylines(preview, [np.rint([(p.u,p.v) for p in result.closure_polygon]).astype(np.int32)], True, (0,160,255), 2)
    for target in result.targets:
        contour = np.rint([(p.u, p.v) for p in target.contour]).astype(np.int32)
        color = colors[target.appearance_class]
        cv2.drawContours(preview, [contour], -1, color, 3)
        cv2.putText(preview, f"{target.appearance_class.value} {target.confidence:.2f} {'ZONE' if target.inside_closed_gripper else 'OUT'} {'ENTRY' if target.inside_closure else ''} {'/'.join(target.quality)}",
                    (int(contour[:, 0].min()), max(30, int(contour[:, 1].min())-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    for side, tip in (("L", result.left_tip), ("R", result.right_tip)):
        if tip is not None:
            p = (round(tip.point.u), round(tip.point.v))
            cv2.drawMarker(preview, p, (255, 50, 0), cv2.MARKER_CROSS, 24, 3)
            cv2.putText(preview, side, p, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 50, 0), 2)
    half_classes = tuple(f"{t.appearance_class.value}:{t.half_clamp_boundary_source}"
                         for t in result.targets if t.half_clamped)
    if result.half_clamp_boundary is not None and any(
            t.half_clamped and t.half_clamp_boundary_source != "measured_tips" for t in result.targets):
        left, right = result.half_clamp_boundary
        cv2.line(preview, (round(left.u), round(left.v)), (round(right.u), round(right.v)), (255, 0, 255), 2)
    cv2.putText(preview, f"HALF ON TIPS={half_classes}",
                (12, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(preview, f"NEAR raw_pixel seq={result.frame_sequence} CPU={result.processing_ms:.1f}ms",
                (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    return preview
