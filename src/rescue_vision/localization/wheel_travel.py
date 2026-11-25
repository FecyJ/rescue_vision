"""Use a static landmark to bound wheel travel during a measured disturbance."""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization.types import CenterCrossLocalizerConfig, FieldPose2D
from rescue_vision.perception.field_feature_types import FieldFeatureDetectionResult


@dataclass(frozen=True, slots=True)
class WheelTravelReduction:
    start_ns: int
    end_ns: int
    result_ns: int
    start: FieldPoint
    end: FieldPoint
    wheel_mm: float
    landmark_along_mm: float
    removed_mm: float

    def position_at(self, timestamp_ns: int, position: FieldPoint) -> FieldPoint:
        if timestamp_ns <= self.start_ns:
            return position
        # Discount the recorded arc inside the measured interval. Later
        # translation keeps its original increments and carries only the offset.
        point = position if timestamp_ns < self.end_ns else self.end
        ratio = self.removed_mm / self.wheel_mm
        return FieldPoint(position.x - ratio * (point.x - self.start.x),
                          position.y - ratio * (point.y - self.start.y))


class WheelTravelTrust:
    """A local comparison of relative displacements, without an absolute pose update."""

    def __init__(self, center_cross: CenterCrossLocalizerConfig, *, max_observation_age_ms: float) -> None:
        self._min_confidence = center_cross.min_anchor_confidence
        self._measurement_margin_mm = 2 * center_cross.position_uncertainty_floor_mm
        self._max_age_ns = round(max_observation_age_ms * 1e6)
        self._disturbances: deque[tuple[int, int]] = deque()
        self._missing_gyro: deque[tuple[int, int]] = deque()
        self.uncertain_since_ns: int | None = None
        self.last_reduction: WheelTravelReduction | None = None
        self._last_capture_ns = -1
        self._capture_floor_ns = 0
        self._reference: tuple[int, GroundPoint] | None = None

    def discard_visual_before(self, timestamp_ns: int) -> None:
        self._capture_floor_ns = timestamp_ns
        self._reference = None

    def reset(self, timestamp_ns: int) -> None:
        self.discard_visual_before(timestamp_ns)
        self._disturbances.clear()
        self._missing_gyro.clear()
        self.uncertain_since_ns = None
        self.last_reduction = None

    def observe_motion(
        self, timestamp_ns: int, *, yaw_since_ns: int | None, gyro_gap_start_ns: int | None,
    ) -> None:
        cutoff_ns = timestamp_ns - 2 * self._max_age_ns
        while self._disturbances and self._disturbances[0][1] < cutoff_ns:
            self._disturbances.popleft()
        while self._missing_gyro and self._missing_gyro[0][1] < cutoff_ns:
            self._missing_gyro.popleft()
        if gyro_gap_start_ns is not None:
            self._missing_gyro.append((gyro_gap_start_ns, timestamp_ns))
        if yaw_since_ns is None or yaw_since_ns < self._capture_floor_ns:
            return
        since_ns = yaw_since_ns
        if self.uncertain_since_ns is None:
            self.uncertain_since_ns = since_ns
        if self._disturbances and since_ns <= self._disturbances[-1][1]:
            since_ns = min(since_ns, self._disturbances.pop()[0])
        self._disturbances.append((since_ns, timestamp_ns))

    def observe_cross(
        self, features: FieldFeatureDetectionResult, now_ns: int,
        pose_at: Callable[[int], FieldPose2D | None],
    ) -> WheelTravelReduction | None:
        capture_ns = features.capture_timestamp_ns
        if (capture_ns <= self._last_capture_ns or capture_ns < self._capture_floor_ns
                or features.result_timestamp_ns > now_ns or now_ns - capture_ns > self._max_age_ns):
            return None
        self._last_capture_ns = capture_ns
        cross = features.center_cross
        if (cross is None or cross.intersection_ground is None
                or min(cross.confidence, cross.intersection.confidence) < self._min_confidence):
            return None
        point = cross.intersection_ground
        reference = self._reference
        if reference is None or capture_ns - reference[0] > self._max_age_ns:
            self._reference = capture_ns, point
            return None
        start_ns, start_point = reference
        if any(start_ns < end and start < capture_ns for start, end in self._missing_gyro):
            self._reference = capture_ns, point
            return None
        if not any(start_ns < end and start < capture_ns for start, end in self._disturbances):
            # Keep the most recent ordinary frame as the baseline before a disturbance.
            self._reference = capture_ns, point
            return None
        start, end = pose_at(start_ns), pose_at(capture_ns)
        if start is None or end is None:
            self._reference = capture_ns, point
            return None
        dx, dy = end.position.x - start.position.x, end.position.y - start.position.y
        wheel_mm = math.hypot(dx, dy)
        if wheel_mm <= self._measurement_margin_mm:
            return None
        # A fixed point's rotated ground vector changes by minus the car's displacement.
        cosine_a, sine_a = math.cos(start.heading_rad), math.sin(start.heading_rad)
        cosine_b, sine_b = math.cos(end.heading_rad), math.sin(end.heading_rad)
        landmark_dx = cosine_a * start_point.x - sine_a * start_point.y - (cosine_b * point.x - sine_b * point.y)
        landmark_dy = sine_a * start_point.x + cosine_a * start_point.y - (sine_b * point.x + cosine_b * point.y)
        along_mm = (dx * landmark_dx + dy * landmark_dy) / wheel_mm
        removed_mm = wheel_mm - max(0.0, along_mm + self._measurement_margin_mm)
        if removed_mm <= 0.0:
            return None
        self._reference = capture_ns, point
        self.last_reduction = WheelTravelReduction(
            start_ns, capture_ns, features.result_timestamp_ns, start.position, end.position,
            wheel_mm, along_mm, removed_mm,
        )
        return self.last_reduction
