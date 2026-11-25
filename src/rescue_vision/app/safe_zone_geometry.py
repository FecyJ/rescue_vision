"""Metric coordinates along and across a visible safe-zone entrance."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from rescue_vision.geometry.types import GroundPoint

if TYPE_CHECKING:
    from rescue_vision.geometry.types import FieldPoint
    from rescue_vision.localization.static_landmarks import SafeZoneCornerLocalizerConfig
    from rescue_vision.world.static_map import StaticSafeZoneLandmarks


@dataclass(frozen=True, slots=True)
class EntrancePoint:
    along_mm: float
    depth_mm: float  # Positive into the zone.


@dataclass(frozen=True, slots=True)
class SafeZoneEntrance:
    """Observed from the field, with the material half on the image left."""

    left: GroundPoint
    tangent_x: float
    tangent_y: float
    width_mm: float
    divider_mm: float
    depth_mm: float

    @classmethod
    def from_points(
        cls, left: GroundPoint, right: GroundPoint, divider: GroundPoint,
        landmarks: StaticSafeZoneLandmarks, polygon: tuple[FieldPoint, ...],
        config: SafeZoneCornerLocalizerConfig,
    ) -> SafeZoneEntrance | None:
        dx, dy = right.x - left.x, right.y - left.y
        width = math.hypot(dx, dy)
        if width < config.min_baseline_mm:
            return None
        tx, ty = dx / width, dy / width
        divider_x, divider_y = divider.x - left.x, divider.y - left.y
        along = tx * divider_x + ty * divider_y
        if not 0.0 < along < width or abs(tx * divider_y - ty * divider_x) > config.max_fit_residual_mm:
            return None
        if ty * left.x - tx * left.y >= 0.0:
            return None  # The robot is not on the field side of this entrance.

        a, b, anchor = (landmarks.near_field_corner_a, landmarks.near_field_corner_b,
                        landmarks.ground_anchor_field)
        anchor_distances = tuple(sorted(math.hypot(p.x - anchor.x, p.y - anchor.y) for p in (a, b)))
        measured = sorted((math.hypot(divider_x, divider_y), math.hypot(divider.x-right.x, divider.y-right.y)))
        tolerance = config.max_k0_corner_distance_error_mm
        world_width = math.hypot(b.x - a.x, b.y - a.y)
        if (abs(width - world_width) > tolerance
                or any(abs(actual - expected) > tolerance for actual, expected in zip(measured, anchor_distances))):
            return None
        depth = max(abs((b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x))
                    for p in polygon) / world_width
        return cls(left, tx, ty, width, along, depth)

    def coordinates(self, point: GroundPoint) -> EntrancePoint:
        dx, dy = point.x - self.left.x, point.y - self.left.y
        return EntrancePoint(self.tangent_x * dx + self.tangent_y * dy,
                             self.tangent_x * dy - self.tangent_y * dx)
