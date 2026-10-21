"""Physical static-map facts shared by localization and world semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math

from rescue_vision.geometry.types import FieldPoint


class TeamColor(str, Enum):
    RED = "red"
    BLUE = "blue"
    UNKNOWN = "unknown"


class PhysicalRegionKind(str, Enum):
    FIELD = "field"
    RED_MATERIAL = "red_material"
    RED_INJURED = "red_injured"
    BLUE_MATERIAL = "blue_material"
    BLUE_INJURED = "blue_injured"
    START_ZONE = "start_zone"


class CenterCrossRay(str, Enum):
    POSITIVE_X = "positive_x"
    NEGATIVE_X = "negative_x"
    POSITIVE_Y = "positive_y"
    NEGATIVE_Y = "negative_y"

    @property
    def angle_rad(self) -> float:
        return {
            CenterCrossRay.POSITIVE_X: 0.0,
            CenterCrossRay.NEGATIVE_X: math.pi,
            CenterCrossRay.POSITIVE_Y: math.pi / 2.0,
            CenterCrossRay.NEGATIVE_Y: -math.pi / 2.0,
        }[self]


class CenterLineTerminalKind(str, Enum):
    RED_SAFE_ZONE = "red_safe_zone"
    BLUE_SAFE_ZONE = "blue_safe_zone"
    PLAIN_BOUNDARY = "plain_boundary"
    UNKNOWN = "unknown"


def _finite(value: float, location: str) -> float:
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{location} must be finite, got {value!r}.")
    return converted


def _validate_polygon(
    polygon: tuple[FieldPoint, ...],
    location: str,
) -> None:
    if len(polygon) < 3:
        raise ValueError(f"{location} must contain at least three FieldPoint values.")
    for index, point in enumerate(polygon):
        if not isinstance(point, FieldPoint):
            raise ValueError(f"{location}[{index}] must be a FieldPoint.")
        _finite(point.x, f"{location}[{index}].x")
        _finite(point.y, f"{location}[{index}].y")
    area_twice = sum(
        first.x * second.y - second.x * first.y
        for first, second in zip(polygon, polygon[1:] + polygon[:1])
    )
    if math.isclose(area_twice, 0.0, abs_tol=1e-9):
        raise ValueError(f"{location} must have non-zero area.")


@dataclass(frozen=True, slots=True)
class PhysicalStaticRegion:
    region_id: str
    kind: PhysicalRegionKind
    polygon_field: tuple[FieldPoint, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.region_id, str) or not self.region_id.strip():
            raise ValueError("region_id must be a non-empty string.")
        if not isinstance(self.kind, PhysicalRegionKind):
            raise ValueError("kind must be a PhysicalRegionKind.")
        _validate_polygon(self.polygon_field, "polygon_field")


@dataclass(frozen=True, slots=True)
class CenterCrossTerminal:
    ray: CenterCrossRay
    kind: CenterLineTerminalKind

    def __post_init__(self) -> None:
        if not isinstance(self.ray, CenterCrossRay):
            raise ValueError("ray must be a CenterCrossRay.")
        if not isinstance(self.kind, CenterLineTerminalKind):
            raise ValueError("kind must be a CenterLineTerminalKind.")


@dataclass(frozen=True, slots=True)
class StaticCenterCross:
    intersection_field: FieldPoint
    terminals: tuple[CenterCrossTerminal, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.intersection_field, FieldPoint):
            raise ValueError("intersection_field must be a FieldPoint.")
        _finite(self.intersection_field.x, "intersection_field.x")
        _finite(self.intersection_field.y, "intersection_field.y")
        if self.intersection_field != FieldPoint(0.0, 0.0):
            raise ValueError(
                "intersection_field must be [0, 0] because the field frame "
                "origin is the center-cross intersection."
            )
        if len(self.terminals) != len(CenterCrossRay):
            raise ValueError("terminals must contain all four center-cross rays.")
        if not all(isinstance(item, CenterCrossTerminal) for item in self.terminals):
            raise ValueError("terminals must contain CenterCrossTerminal values.")
        rays = {item.ray for item in self.terminals}
        if rays != set(CenterCrossRay):
            raise ValueError("terminals must contain each CenterCrossRay exactly once.")

    def rays_for_terminal(
        self,
        kind: CenterLineTerminalKind,
    ) -> tuple[CenterCrossRay, ...]:
        if not isinstance(kind, CenterLineTerminalKind):
            raise ValueError("kind must be a CenterLineTerminalKind.")
        return tuple(item.ray for item in self.terminals if item.kind is kind)


@dataclass(frozen=True, slots=True)
class StaticSafeZoneLandmarks:
    """一个安全区 v3 K0 与两个近场角点的场地坐标权威。"""

    color: TeamColor
    ground_anchor_field: FieldPoint
    near_field_corner_a: FieldPoint
    near_field_corner_b: FieldPoint
    measured: bool
    usable: bool

    def __post_init__(self) -> None:
        if self.color is TeamColor.UNKNOWN:
            raise ValueError("safe-zone landmarks require red or blue color.")
        for name in ("ground_anchor_field", "near_field_corner_a", "near_field_corner_b"):
            point = getattr(self, name)
            if not isinstance(point, FieldPoint):
                raise ValueError(f"{name} must be a FieldPoint.")
            _finite(point.x, f"{name}.x")
            _finite(point.y, f"{name}.y")
        if self.near_field_corner_a == self.near_field_corner_b:
            raise ValueError("safe-zone near-field corners must be distinct.")
        ax = self.ground_anchor_field.x - self.near_field_corner_a.x
        ay = self.ground_anchor_field.y - self.near_field_corner_a.y
        bx = self.near_field_corner_b.x - self.near_field_corner_a.x
        by = self.near_field_corner_b.y - self.near_field_corner_a.y
        if not math.isclose(ax * by - ay * bx, 0.0, abs_tol=1e-6):
            raise ValueError("safe-zone K0 and near-field corners must be collinear.")
        projection = (ax * bx + ay * by) / (bx * bx + by * by)
        if not 0.0 <= projection <= 1.0:
            raise ValueError("safe-zone K0 must lie between the near-field corners.")
        if not isinstance(self.measured, bool) or not isinstance(self.usable, bool):
            raise ValueError("measured and usable must be booleans.")
        if self.usable and not self.measured:
            raise ValueError("usable safe-zone landmarks must be measured.")


def _clip_region(
    polygon: tuple[FieldPoint, ...], origin: FieldPoint, normal: tuple[float, float],
) -> tuple[FieldPoint, ...]:
    """Keep the half-plane facing normal, including its boundary."""

    def distance(point: FieldPoint) -> float:
        return (point.x - origin.x) * normal[0] + (point.y - origin.y) * normal[1]

    result: list[FieldPoint] = []
    for previous, current in zip(polygon[-1:] + polygon[:-1], polygon):
        before, after = distance(previous), distance(current)
        if (before < 0.0) != (after < 0.0):
            ratio = before / (before - after)
            result.append(FieldPoint(
                previous.x + ratio * (current.x - previous.x),
                previous.y + ratio * (current.y - previous.y),
            ))
        if after >= 0.0:
            result.append(current)
    # A vertex exactly on a clipping line can be emitted as both intersection
    # and endpoint. Keep each polygon edge nonzero.
    return tuple(point for index, point in enumerate(result)
                 if point != result[index - 1])


def _landmark_safe_regions(
    landmarks: StaticSafeZoneLandmarks, field: PhysicalStaticRegion, center: FieldPoint,
) -> tuple[PhysicalStaticRegion, PhysicalStaticRegion]:
    """Extrude the measured entrance outwards to the configured field boundary."""

    a, b = landmarks.near_field_corner_a, landmarks.near_field_corner_b
    length = math.hypot(b.x - a.x, b.y - a.y)
    tangent = ((b.x - a.x) / length, (b.y - a.y) / length)
    outward = (-tangent[1], tangent[0])
    if (a.x - center.x) * outward[0] + (a.y - center.y) * outward[1] < 0.0:
        outward = (-outward[0], -outward[1])
    polygon = _clip_region(field.polygon_field, a, outward)
    polygon = _clip_region(polygon, a, tangent)
    polygon = _clip_region(polygon, b, (-tangent[0], -tangent[1]))
    left = (-outward[1], outward[0])
    # From the field facing either entrance, supplies occupy the left half.
    material = _clip_region(polygon, landmarks.ground_anchor_field, left)
    injured = _clip_region(polygon, landmarks.ground_anchor_field, (-left[0], -left[1]))
    color = landmarks.color.value
    return (
        PhysicalStaticRegion(f"{color}-material", PhysicalRegionKind(f"{color}_material"), material),
        PhysicalStaticRegion(f"{color}-injured", PhysicalRegionKind(f"{color}_injured"), injured),
    )


@dataclass(frozen=True, slots=True)
class StaticFieldMap:
    center_cross: StaticCenterCross
    configured_regions: tuple[PhysicalStaticRegion, ...]
    safe_zone_landmarks: tuple[StaticSafeZoneLandmarks, ...] = ()
    regions: tuple[PhysicalStaticRegion, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.center_cross, StaticCenterCross):
            raise ValueError("center_cross must be a StaticCenterCross.")
        if not all(isinstance(item, PhysicalStaticRegion) for item in self.configured_regions):
            raise ValueError("configured_regions must contain PhysicalStaticRegion values.")
        ids = [item.region_id for item in self.configured_regions]
        if len(ids) != len(set(ids)):
            raise ValueError("physical static region IDs must be unique.")
        field_count = sum(
            item.kind is PhysicalRegionKind.FIELD for item in self.configured_regions
        )
        if field_count > 1:
            raise ValueError("static_map may contain at most one field region.")
        if not all(
            isinstance(item, StaticSafeZoneLandmarks)
            for item in self.safe_zone_landmarks
        ):
            raise ValueError("safe_zone_landmarks must contain StaticSafeZoneLandmarks.")
        colors = [item.color for item in self.safe_zone_landmarks]
        if len(colors) != len(set(colors)):
            raise ValueError("safe-zone landmark colors must be unique.")
        object.__setattr__(self, "regions", self.configured_regions)
        measured = tuple(item for item in self.safe_zone_landmarks if item.usable)
        if measured:
            kinds = {PhysicalRegionKind(f"{item.color.value}_{half}")
                     for item in measured for half in ("material", "injured")}
            duplicates = tuple(region.region_id for region in self.regions if region.kind in kinds)
            if duplicates:
                raise ValueError(
                    "safe-zone regions are derived from measured landmarks; "
                    f"remove duplicate polygons: {duplicates!r}."
                )
            field = next((region for region in self.regions
                          if region.kind is PhysicalRegionKind.FIELD), None)
            if field is None:
                # Landmark-only localization has no rear boundary and therefore
                # supplies no area evidence to region/path consumers.
                return
            generated = tuple(region for item in measured for region in _landmark_safe_regions(
                item, field, self.center_cross.intersection_field))
            if set(ids).intersection(region.region_id for region in generated):
                raise ValueError(f"derived safe-zone region IDs conflict with configured region IDs: {ids!r}.")
            object.__setattr__(self, "regions", self.regions + generated)

    def safe_zone_landmarks_for(self, color: TeamColor) -> StaticSafeZoneLandmarks | None:
        return next((item for item in self.safe_zone_landmarks if item.color is color), None)

    @staticmethod
    def _bounds(
        regions: tuple[PhysicalStaticRegion, ...],
    ) -> tuple[float, float, float, float] | None:
        if not regions:
            return None
        points = tuple(
            point for region in regions for point in region.polygon_field
        )
        return (
            min(point.x for point in points),
            max(point.x for point in points),
            min(point.y for point in points),
            max(point.y for point in points),
        )

    def safe_zone_dimensions_mm(
        self,
        color: TeamColor,
    ) -> tuple[float, float] | None:
        """Return safe-zone bounds from the two physical halves."""

        if color is TeamColor.UNKNOWN:
            raise ValueError("safe-zone dimensions require red or blue color.")
        kinds = (
            {PhysicalRegionKind.RED_MATERIAL, PhysicalRegionKind.RED_INJURED}
            if color is TeamColor.RED
            else {
                PhysicalRegionKind.BLUE_MATERIAL,
                PhysicalRegionKind.BLUE_INJURED,
            }
        )
        selected = tuple(region for region in self.regions if region.kind in kinds)
        if len(selected) != 2 or {region.kind for region in selected} != kinds:
            return None
        bounds = self._bounds(selected)
        if bounds is None:
            return None
        min_x, max_x, min_y, max_y = bounds
        return max_x - min_x, max_y - min_y

    def safe_zone_polygon_field(
        self,
        color: TeamColor,
    ) -> tuple[FieldPoint, ...] | None:
        """Return the union bounds of one physical safe zone."""

        if color is TeamColor.UNKNOWN:
            raise ValueError("safe-zone polygon requires red or blue color.")
        kinds = (
            {PhysicalRegionKind.RED_MATERIAL, PhysicalRegionKind.RED_INJURED}
            if color is TeamColor.RED
            else {
                PhysicalRegionKind.BLUE_MATERIAL,
                PhysicalRegionKind.BLUE_INJURED,
            }
        )
        selected = tuple(region for region in self.regions if region.kind in kinds)
        if len(selected) != 2 or {region.kind for region in selected} != kinds:
            return None
        bounds = self._bounds(selected)
        if bounds is None:
            return None
        min_x, max_x, min_y, max_y = bounds
        return (
            FieldPoint(min_x, min_y),
            FieldPoint(max_x, min_y),
            FieldPoint(max_x, max_y),
            FieldPoint(min_x, max_y),
        )

    def start_zone_dimensions_mm(self) -> tuple[tuple[float, float], ...]:
        """Return bounding-box width/depth for every configured start zone."""

        dimensions: list[tuple[float, float]] = []
        for region in self.regions:
            if region.kind is not PhysicalRegionKind.START_ZONE:
                continue
            bounds = self._bounds((region,))
            assert bounds is not None
            min_x, max_x, min_y, max_y = bounds
            dimensions.append((max_x - min_x, max_y - min_y))
        return tuple(dimensions)


def default_static_field_map() -> StaticFieldMap:
    """Return coordinate-defining landmarks without claiming measured regions."""

    return StaticFieldMap(
        center_cross=StaticCenterCross(
            intersection_field=FieldPoint(0.0, 0.0),
            terminals=(
                CenterCrossTerminal(
                    CenterCrossRay.POSITIVE_X,
                    CenterLineTerminalKind.PLAIN_BOUNDARY,
                ),
                CenterCrossTerminal(
                    CenterCrossRay.NEGATIVE_X,
                    CenterLineTerminalKind.PLAIN_BOUNDARY,
                ),
                CenterCrossTerminal(
                    CenterCrossRay.POSITIVE_Y,
                    CenterLineTerminalKind.RED_SAFE_ZONE,
                ),
                CenterCrossTerminal(
                    CenterCrossRay.NEGATIVE_Y,
                    CenterLineTerminalKind.BLUE_SAFE_ZONE,
                ),
            ),
        ),
        configured_regions=(),
    )
