"""Local contact-based breakup plans. Geometry is in mm; no hardware or tracking state."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rescue_vision.app.safe_zone_geometry import SafeZoneEntrance
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization.types import FieldPose2D
from rescue_vision.perception import TargetClass
from rescue_vision.perception.target_ground_geometry import (
    BoxTargetGeometry, CylinderTargetGeometry, LPrismTargetGeometry, TargetGeometry, WedgeTargetGeometry,
)
from rescue_vision.world.static_map import StaticFieldMap, TeamColor

if TYPE_CHECKING:
    from rescue_vision.config import MatchRuntimeConfig


@dataclass(frozen=True, slots=True)
class BreakupTarget:
    track_id: int
    capture_timestamp_ns: int
    target_class: TargetClass
    center: GroundPoint
    contact_radius_mm: float
    safety_radius_mm: float

    def __post_init__(self) -> None:
        for name in ('track_id', 'capture_timestamp_ns'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < (1 if name == 'track_id' else 0):
                raise ValueError(f'{name} has invalid value {value!r}')
        if not isinstance(self.target_class, TargetClass) or not isinstance(self.center, GroundPoint):
            raise ValueError(f'Invalid breakup target: {self!r}')
        if not all(math.isfinite(v) for v in (self.center.x, self.center.y)):
            raise ValueError(f'Invalid center: {self.center!r}')
        for name in ("contact_radius_mm", "safety_radius_mm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not 0 < self.contact_radius_mm <= self.safety_radius_mm:
            raise ValueError(f'Invalid radii: {self.contact_radius_mm!r}, {self.safety_radius_mm!r}')


@dataclass(frozen=True, slots=True)
class BreakupSceneContext:
    """Immutable control-side inputs for a stopped scene's recovery decision."""

    config: MatchRuntimeConfig
    origin: FieldPoint
    heading_rad: float
    static_map: StaticFieldMap
    field_bounds: tuple[float, float, float, float]
    front_mm: float
    previous_plan: BreakupPlan | None = None
    attempt: int = 1
    objective_field: FieldPoint | None = None
    observed_zone: ObservedSafeZone | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.origin, FieldPoint) or not isinstance(self.static_map, StaticFieldMap):
            raise ValueError(f"Invalid recovery pose/map: {self.origin!r}, {self.static_map!r}")
        if (not math.isfinite(self.heading_rad) or not math.isfinite(self.front_mm)
                or self.front_mm <= 0 or not all(math.isfinite(v) for v in self.field_bounds)
                or len(self.field_bounds) != 4 or self.field_bounds[0] >= self.field_bounds[1]
                or self.field_bounds[2] >= self.field_bounds[3]):
            raise ValueError(f"Invalid recovery geometry: {self!r}")
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise ValueError(f"Invalid recovery attempt: {self.attempt!r}")
        if self.objective_field is not None and not isinstance(self.objective_field, FieldPoint):
            raise ValueError(f"Invalid objective_field={self.objective_field!r}")


def physical_radii(geometry: TargetGeometry) -> tuple[float, float]:
    """Inscribed contact disk and circumscribed safety disk, independent of yaw."""
    if isinstance(geometry, CylinderTargetGeometry):
        radius = geometry.diameter_mm / 2
        return radius, radius
    if isinstance(geometry, LPrismTargetGeometry):
        cx, cy = geometry.base_centroid_mm
        arm = geometry.arm_width_mm
        notch_distance = math.hypot(max(0.0, arm - cx), max(0.0, arm - cy))
        contact = min(cx, cy, geometry.length_mm - cx, geometry.width_mm - cy, notch_distance)
        return contact, max(math.hypot(x, y) for x, y in geometry.footprint_xy_mm)
    if isinstance(geometry, (BoxTargetGeometry, WedgeTargetGeometry)):
        return min(geometry.length_mm, geometry.width_mm) / 2, math.hypot(geometry.length_mm, geometry.width_mm) / 2
    return geometry.edge_mm / math.sqrt(12), geometry.edge_mm / math.sqrt(3)


@dataclass(frozen=True, slots=True)
class BreakupPlan:
    member_ids: tuple[int, ...]
    contact_ids: tuple[int, ...]
    aim_id: int
    aim: GroundPoint
    heading_rad: float
    approach_distance_mm: float
    forward_distance_mm: float
    backward_distance_mm: float
    penetration_mm: float
    capture_timestamp_ns: int
    attempt: int
    member_field_points: tuple[FieldPoint, ...]
    aim_field: FieldPoint
    sweep_half_width_mm: float
    rejection_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.member_ids, tuple) or not isinstance(self.contact_ids, tuple):
            raise ValueError("member_ids and contact_ids must be tuples.")
        if (not self.member_ids or any(
            isinstance(member_id, bool) or not isinstance(member_id, int) or member_id <= 0
            for member_id in self.member_ids
        ) or len(set(self.member_ids)) != len(self.member_ids)):
            raise ValueError("member_ids must contain unique members.")
        if (not self.contact_ids or any(
            isinstance(member_id, bool) or not isinstance(member_id, int) or member_id <= 0
            for member_id in self.contact_ids
        ) or not set(self.contact_ids).issubset(self.member_ids)):
            raise ValueError("contact_ids must be a non-empty subset of member_ids.")
        if self.aim_id not in self.member_ids or self.aim_id not in self.contact_ids:
            raise ValueError("aim_id must identify a contact member.")
        if not isinstance(self.aim, GroundPoint) or not isinstance(self.aim_field, FieldPoint):
            raise ValueError("aim and aim_field must use explicit coordinate types.")
        if not isinstance(self.member_field_points, tuple) or not isinstance(self.rejection_reasons, tuple):
            raise ValueError("member_field_points and rejection_reasons must be tuples.")
        if len(self.member_field_points) != len(self.member_ids):
            raise ValueError("member_field_points must align with member_ids.")
        if not all(isinstance(point, FieldPoint) for point in self.member_field_points):
            raise ValueError("member_field_points must contain FieldPoint values.")
        for name in (
            "heading_rad", "approach_distance_mm", "forward_distance_mm",
            "backward_distance_mm", "penetration_mm", "sweep_half_width_mm",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or (name != "heading_rad" and value < 0.0):
                raise ValueError(f"{name} must be finite and non-negative.")
        if isinstance(self.capture_timestamp_ns, bool) or not isinstance(self.capture_timestamp_ns, int) or self.capture_timestamp_ns < 0:
            raise ValueError("capture_timestamp_ns must be a non-negative integer.")
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise ValueError("attempt must be a positive integer.")
        if any(not isinstance(reason, str) or not reason.strip() for reason in self.rejection_reasons):
            raise ValueError("rejection_reasons must contain non-empty strings.")


def field_point(point: GroundPoint, origin: FieldPoint, heading: float) -> FieldPoint:
    c, s = math.cos(heading), math.sin(heading)
    return FieldPoint(origin.x + c * point.x - s * point.y, origin.y + s * point.x + c * point.y)


def segment_intersects_box(start: FieldPoint, end: FieldPoint, bounds: tuple[float, float, float, float]) -> bool:
    return _segment_intersects_box((start.x, start.y), (end.x, end.y), bounds)


def _segment_intersects_box(start: tuple[float, float], end: tuple[float, float],
                            bounds: tuple[float, float, float, float]) -> bool:
    low, high = 0.0, 1.0
    xmin, xmax, ymin, ymax = bounds
    for origin, destination, lower, upper in zip(start, end, (xmin, ymin), (xmax, ymax)):
        delta = destination - origin
        if abs(delta) < 1e-9:
            if origin < lower or origin > upper:
                return False
        else:
            entry, leave = sorted(((lower-origin)/delta, (upper-origin)/delta))
            low, high = max(low, entry), min(high, leave)
            if low > high:
                return False
    return True


def safe_zone_intersection(static_map: StaticFieldMap, start: FieldPoint, end: FieldPoint, margin_mm: float,
                           *, observed_zone: ObservedSafeZone | None = None,
                           margin_y_mm: float | None = None) -> bool | None:
    """Expand both axes by margin_mm, with an optional separate Y/depth margin."""

    margin_x_mm = margin_mm
    margin_y_mm = margin_mm if margin_y_mm is None else margin_y_mm
    if observed_zone is not None and observed_zone.intersects(start, end, margin_x_mm, margin_y_mm=margin_y_mm):
        return True
    for color in (TeamColor.RED, TeamColor.BLUE):
        if observed_zone is not None and observed_zone.entrance is not None and color is observed_zone.color:
            continue
        polygon = static_map.safe_zone_polygon_field(color)
        if polygon is None:
            return None
        bounds = (min(p.x for p in polygon)-margin_x_mm, max(p.x for p in polygon)+margin_x_mm,
                  min(p.y for p in polygon)-margin_y_mm, max(p.y for p in polygon)+margin_y_mm)
        if segment_intersects_box(start, end, bounds):
            return True
    return False


@dataclass(frozen=True, slots=True)
class ObservedSafeZone:
    """Compare paths with a captured local entrance or the existing partial fit."""

    odometry_pose: FieldPose2D
    color: TeamColor
    entrance: SafeZoneEntrance | None = None
    visual_pose: FieldPose2D | None = None
    polygon: tuple[FieldPoint, ...] = ()

    def entrance_coordinates(self, point: FieldPoint) -> tuple[float, float]:
        entrance = self.entrance
        assert entrance is not None
        pose = self.odometry_pose
        x, y = point.x - pose.position.x, point.y - pose.position.y
        c, s = math.cos(pose.heading_rad), math.sin(pose.heading_rad)
        relative = entrance.coordinates(GroundPoint(c * x + s * y, -s * x + c * y))
        return relative.along_mm, relative.depth_mm

    def _entrance_bounds(self, margin_x_mm: float, margin_y_mm: float) -> tuple[float, float, float, float]:
        entrance = self.entrance
        assert entrance is not None
        return (-margin_x_mm, entrance.width_mm + margin_x_mm, -margin_y_mm, entrance.depth_mm + margin_y_mm)

    def intersects(self, start: FieldPoint, end: FieldPoint, margin_mm: float,
                   *, margin_y_mm: float | None = None) -> bool:
        margin_x_mm = margin_mm
        margin_y_mm = margin_mm if margin_y_mm is None else margin_y_mm
        if self.entrance is not None:
            return _segment_intersects_box(self.entrance_coordinates(start), self.entrance_coordinates(end),
                                           self._entrance_bounds(margin_x_mm, margin_y_mm))
        visual_pose = self.visual_pose
        assert visual_pose is not None
        delta = visual_pose.heading_rad - self.odometry_pose.heading_rad
        cosine, sine = math.cos(delta), math.sin(delta)
        origin, destination = self.odometry_pose.position, visual_pose.position

        def to_visual(point: FieldPoint) -> FieldPoint:
            x, y = point.x - origin.x, point.y - origin.y
            return FieldPoint(destination.x + cosine * x - sine * y,
                              destination.y + sine * x + cosine * y)

        bounds = (min(p.x for p in self.polygon) - margin_x_mm,
                  max(p.x for p in self.polygon) + margin_x_mm,
                  min(p.y for p in self.polygon) - margin_y_mm,
                  max(p.y for p in self.polygon) + margin_y_mm)
        return segment_intersects_box(to_visual(start), to_visual(end), bounds)

    def allows_relocation(self, start: FieldPoint, end: FieldPoint, margin_mm: float) -> bool:
        return _box_allows_relocation(self.entrance_coordinates(start), self.entrance_coordinates(end),
                                     self._entrance_bounds(margin_mm, margin_mm))


def breakup_origin_near_safe_zone(
    origin: FieldPoint, static_map: StaticFieldMap, margin_mm: float,
    observed_zone: ObservedSafeZone | None,
) -> bool:
    return safe_zone_intersection(static_map, origin, origin, margin_mm, observed_zone=observed_zone) is True


def forward_shift_for_reverse_path_mm(
    static_map: StaticFieldMap, start: FieldPoint, heading_rad: float,
    reverse_distance_mm: float, field_bounds: tuple[float, float, float, float],
    field_margin_mm: float, zone_margin_mm: float, extra_mm: float,
) -> float | None:
    """Minimum forward translation that makes the whole reverse segment legal.

    The forward escape must itself fit the field and avoid both safe zones.
    Distances are along the actual heading, including oblique boundary crossings.
    """
    direction = (math.cos(heading_rad), math.sin(heading_rad))
    xmin, xmax, ymin, ymax = field_bounds
    allowed_low, allowed_high = 0.0, math.inf
    for origin, delta, lower, upper in (
        (start.x, direction[0], xmin + field_margin_mm, xmax - field_margin_mm),
        (start.y, direction[1], ymin + field_margin_mm, ymax - field_margin_mm),
    ):
        if abs(delta) < 1e-9:
            if not lower <= origin <= upper:
                return None
        else:
            entry, leave = sorted(((lower-origin)/delta, (upper-origin)/delta))
            allowed_low = max(allowed_low, entry + reverse_distance_mm)
            allowed_high = min(allowed_high, leave)
    forbidden = []
    for color in (TeamColor.RED, TeamColor.BLUE):
        polygon = static_map.safe_zone_polygon_field(color)
        if polygon is None:
            return None
        bounds = (min(p.x for p in polygon)-zone_margin_mm, max(p.x for p in polygon)+zone_margin_mm,
                  min(p.y for p in polygon)-zone_margin_mm, max(p.y for p in polygon)+zone_margin_mm)
        entry, leave = -math.inf, math.inf
        for origin, delta, lower, upper in (
            (start.x, direction[0], bounds[0], bounds[1]),
            (start.y, direction[1], bounds[2], bounds[3]),
        ):
            if abs(delta) < 1e-9:
                if not lower <= origin <= upper:
                    entry, leave = math.inf, -math.inf
                    break
            else:
                a, b = sorted(((lower-origin)/delta, (upper-origin)/delta))
                entry, leave = max(entry, a), min(leave, b)
        if entry <= leave:
            forbidden.append((entry, leave + reverse_distance_mm))
    shift = allowed_low + extra_mm
    for lower, upper in sorted(forbidden):
        if lower <= shift <= upper:
            shift = upper + extra_mm
    if shift > allowed_high:
        return None
    end = FieldPoint(start.x + shift * direction[0], start.y + shift * direction[1])
    if not (xmin + field_margin_mm <= start.x <= xmax - field_margin_mm
            and ymin + field_margin_mm <= start.y <= ymax - field_margin_mm
            and safe_zone_intersection(static_map, start, end, zone_margin_mm) is False):
        return None
    return shift


@dataclass(frozen=True, slots=True)
class StaticPathCheck:
    safe_zone: bool | None
    field_boundary: bool

    @property
    def clear(self) -> bool | None:
        return None if self.safe_zone is None else not (self.safe_zone or self.field_boundary)


def check_static_path(
    static_map: StaticFieldMap | None, start: FieldPoint, end: FieldPoint,
    bounds: tuple[float, float, float, float], field_margin_mm: float,
    zone_margin_mm: float, *, observed_zone: ObservedSafeZone | None = None,
    check_safe_zone: bool = True,
) -> StaticPathCheck:
    """Evaluate both static constraints for an arbitrary field segment."""
    xmin, xmax, ymin, ymax = bounds
    outside = any(
        not (xmin + field_margin_mm <= point.x <= xmax - field_margin_mm
             and ymin + field_margin_mm <= point.y <= ymax - field_margin_mm)
        for point in (start, end)
    )
    if not check_safe_zone and observed_zone is None:
        zone = False
    elif static_map is None:
        zone = None
    else:
        zone = safe_zone_intersection(
            static_map, start, end, zone_margin_mm, observed_zone=observed_zone)
    return StaticPathCheck(zone, outside)


def segment_clear(static_map: StaticFieldMap, start: FieldPoint, end: FieldPoint,
                  bounds: tuple[float, float, float, float], margin_mm: float,
                  *, observed_zone: ObservedSafeZone | None = None) -> bool:
    xmin, xmax, ymin, ymax = bounds
    return all(xmin+margin_mm < p.x < xmax-margin_mm and ymin+margin_mm < p.y < ymax-margin_mm
               for p in (start, end)) and safe_zone_intersection(
                   static_map, start, end, margin_mm, observed_zone=observed_zone) is False


def _box_allows_relocation(start: tuple[float, float], end: tuple[float, float],
                           box: tuple[float, float, float, float]) -> bool:
    left, right, bottom, top = box
    x, y = start
    if left <= x <= right and bottom <= y <= top:
        exits = ((x-left, x-end[0]), (right-x, end[0]-x),
                 (y-bottom, y-end[1]), (top-y, end[1]-y))
        nearest = min(depth for depth, _ in exits)
        return any(depth <= nearest + 1e-6 and progress > 1e-6 for depth, progress in exits)
    return not _segment_intersects_box(start, end, box)


def relocation_segment_clear(static_map: StaticFieldMap, start: FieldPoint, end: FieldPoint,
                             bounds: tuple[float, float, float, float], margin_mm: float,
                             *, zone_margin_mm: float | None = None,
                             observed_zone: ObservedSafeZone | None = None) -> bool:
    """Escape existing overlap; zone margin defaults to the field margin."""
    if zone_margin_mm is None:
        zone_margin_mm = margin_mm
    xmin, xmax, ymin, ymax = bounds
    for origin, destination, lower, upper in (
        (start.x, end.x, xmin + margin_mm, xmax - margin_mm),
        (start.y, end.y, ymin + margin_mm, ymax - margin_mm),
    ):
        if origin < lower:
            if not origin < destination <= upper:
                return False
        elif origin > upper:
            if not lower <= destination < origin:
                return False
        elif not lower <= destination <= upper:
            return False
    for color in (TeamColor.RED, TeamColor.BLUE):
        if observed_zone is not None and observed_zone.entrance is not None and color is observed_zone.color:
            if not observed_zone.allows_relocation(start, end, zone_margin_mm):
                return False
            continue
        polygon = static_map.safe_zone_polygon_field(color)
        if polygon is None:
            return False
        box = (min(p.x for p in polygon)-zone_margin_mm, max(p.x for p in polygon)+zone_margin_mm,
               min(p.y for p in polygon)-zone_margin_mm, max(p.y for p in polygon)+zone_margin_mm)
        if not _box_allows_relocation((start.x, start.y), (end.x, end.y), box):
            return False
    return True


def robot_clearance_mm(config: MatchRuntimeConfig, front_mm: float) -> float:
    """Radius enclosing the body and jaw reach, plus one safety allowance."""
    return max(config.robot_footprint_radius_mm, config.breakup_gripper_offset_mm, front_mm) + config.safety_margin_mm


def connected_groups(targets: tuple[BreakupTarget, ...], distance_mm: float) -> tuple[tuple[BreakupTarget, ...], ...]:
    remaining = {t.track_id: t for t in targets}
    groups = []
    while remaining:
        seed = remaining.pop(min(remaining))
        group, pending = [seed], [seed]
        while pending:
            current = pending.pop()
            neighbors = [t for t in remaining.values() if math.hypot(t.center.x-current.center.x, t.center.y-current.center.y) <= distance_mm]
            for item in neighbors:
                remaining.pop(item.track_id)
                pending.append(item)
                group.append(item)
        groups.append(tuple(sorted(group, key=lambda t: t.track_id)))
    return tuple(groups)


def same_local_group(a: tuple[FieldPoint, ...], b: tuple[FieldPoint, ...], tolerance_mm: float) -> bool:
    """Spatial majority match survives tracker resets, but not a different distant group."""
    if not a or not b:
        return False
    def matched(source: tuple[FieldPoint, ...], dest: tuple[FieldPoint, ...]) -> int:
        return sum(any(math.hypot(p.x-q.x, p.y-q.y) <= tolerance_mm for q in dest) for p in source)
    return matched(a, b) >= math.ceil(len(a)/2) and matched(b, a) >= math.ceil(len(b)/2)


def plan_breakup(
    targets: tuple[BreakupTarget, ...], *, config: MatchRuntimeConfig,
    origin: FieldPoint, heading_rad: float, static_map: StaticFieldMap,
    field_bounds: tuple[float, float, float, float], front_mm: float,
    allowed_classes: frozenset[TargetClass], attempt: int = 1,
    previous_aim: FieldPoint | None = None, previous_penetration_mm: float = 0.0,
    required_ids: frozenset[int] | None = None, approach: bool = True,
    rejection_reasons: tuple[str, ...] = (),
    priority_ids: frozenset[int] = frozenset(),
    required_aim_id: int | None = None,
    excluded_aim_classes: frozenset[TargetClass] = frozenset(),
    non_contact_ids: frozenset[int] = frozenset(),
    rejections: list[str] | None = None,
    shorten_to_safe: bool = False,
    backward_distance_mm: float = 0.0,
    compensate_contact_gap: bool = False,
    observed_zone: ObservedSafeZone | None = None,
) -> tuple[BreakupPlan, ...]:
    """Rank real K0 contact rays. Check entire group displacement, including blue.

    Conservative disk/swept-segment checks are predictions, not a physical sliding bound.
    Unknown objects may belong to a group and its safety checks, never define a contact ray.
    field_bounds are physical field edges, without prior jaw/body insets.
    Callers supply backward_distance_mm for the ordinary or short-recovery
    retreat so the entire push and retreat share the same path checks.

    Ordinary pushes can reserve travel after contact. Stopped grasp recovery
    can compensate for minimum contact. Add the configured extra distance to
    the resulting stroke before checking its full path and shorter candidates.

    ``rejections`` 是可选的诊断收集器：每个被淘汰的候选按组/瞄准点追加一行
    具体原因和当时的关键数值。没有它，现场只能看到"选不出计划"这一个结论，
    无法判断是接触半径、最小推进深度还是路径净空拦掉的。
    """
    if not math.isfinite(heading_rad) or not math.isfinite(front_mm) or front_mm <= 0:
        raise ValueError(f'Invalid heading/front: {heading_rad!r}, {front_mm!r}')
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError(f'Invalid attempt: {attempt!r}')

    def skip(reason: str, aim_id: int | None = None, **facts: object) -> None:
        if rejections is None:
            return
        detail = " ".join(f"{name}={value}" for name, value in facts.items())
        rejections.append(
            f"aim={aim_id if aim_id is not None else 'none'} reason={reason}"
            + (f" {detail}" if detail else "")
        )

    start_margin_mm = config.breakup_safe_zone_start_margin_mm
    if breakup_origin_near_safe_zone(origin, static_map, start_margin_mm, observed_zone):
        skip("breakup_origin_in_safe_zone_margin", origin=origin, margin_mm=start_margin_mm)
        return ()

    ranked = []
    nominal_forward = config.breakup_forward_distance_m * 1000
    contact_push = config.breakup_contact_push_distance_mm
    forward_extra = config.breakup_forward_extra_mm
    field_centers = {
        target.track_id: field_point(target.center, origin, heading_rad)
        for target in targets
    }
    xmin, xmax, ymin, ymax = field_bounds
    field_margin_mm = config.breakup_gripper_offset_mm
    zone_margin_mm = config.safe_zone_path_margin_mm
    if zone_margin_mm is None:
        zone_margin_mm = config.robot_footprint_radius_mm + config.safety_margin_mm
    edge_targets = {}
    for track_id, point in field_centers.items():
        if not (xmin + field_margin_mm < point.x < xmax - field_margin_mm
                and ymin + field_margin_mm < point.y < ymax - field_margin_mm):
            edge_targets[track_id] = "field_boundary"
        elif safe_zone_intersection(static_map, point, point, zone_margin_mm, observed_zone=observed_zone) is True:
            edge_targets[track_id] = "safe_zone_edge"
    # 已交付（安全区内）成员不再作为成组和瞄准点候选，但仍留在 ``targets``
    # 里参加下面的推移净空检查——不能被碰撞，也不能被忽略。
    contact_targets = tuple(
        target for target in targets if target.track_id not in non_contact_ids
    )
    for group in connected_groups(contact_targets, config.cluster_group_ground_mm):
        ids = tuple(t.track_id for t in group)
        if len(group) < config.cluster_min_detections or not any(t.target_class in allowed_classes for t in group):
            skip("group_too_small_or_no_allowed_class",
                 size=len(group), ids=ids,
                 min_detections=config.cluster_min_detections)
            continue
        if required_ids is not None and frozenset(ids) != required_ids:
            skip("group_not_required_ids", ids=ids, required=sorted(required_ids))
            continue
        edge_members = tuple(
            (target.track_id, target.target_class.value, edge_targets[target.track_id],
             field_centers[target.track_id])
            for target in group if target.track_id in edge_targets
        )
        if edge_members:
            # 接触力可能传到同团其他成员，贴边块在团内时不能对整团发起前推。
            skip("edge_target_requires_direct_grasp",
                 targets=edge_members,
                 field_margin_mm=field_margin_mm, zone_margin_mm=zone_margin_mm)
            continue
        points = tuple(field_centers[i] for i in ids)
        for aim in group:
            if aim.target_class in excluded_aim_classes:
                continue
            if required_aim_id is not None and aim.track_id != required_aim_id:
                continue
            if aim.center.x <= 0:
                skip("aim_behind_robot", aim.track_id, x=f"{aim.center.x:.1f}")
                continue
            bearing = math.atan2(aim.center.y, aim.center.x)
            c, s = math.cos(bearing), math.sin(bearing)
            # Only inscribed disks establish contact; inflated uncertainty never invents a hit.
            contact = []
            for item in group:
                x, y = c*item.center.x+s*item.center.y, -s*item.center.x+c*item.center.y
                if x > front_mm and abs(y) < item.contact_radius_mm:
                    half = math.sqrt(max(0.0, item.contact_radius_mm**2-y*y))
                    contact.append((item, x-half, x+half))
            if not contact:
                skip("no_contact_disk_crosses_jaw_line", aim.track_id,
                     front_mm=f"{front_mm:.1f}",
                     nearest_x=f"{min(c*t.center.x+s*t.center.y for t in group):.1f}",
                     max_contact_radius=f"{max(t.contact_radius_mm for t in group):.1f}")
                continue
            near = min(x0 for _, x0, _ in contact)
            approach_mm = max(0.0, near-config.cluster_breakup_standoff_mm) if approach else 0.0
            gap = max(0.0, near-approach_mm-front_mm)
            penetration = max(x1 for _, _, x1 in contact) - near
            minimum_depth = min(config.breakup_min_penetration_mm
                                + config.breakup_braking_margin_mm, penetration)
            forward = nominal_forward
            backward = backward_distance_mm
            depth = forward - gap
            if contact_push > 0 or compensate_contact_gap:
                desired_depth = max(contact_push, minimum_depth)
                if depth < desired_depth:
                    depth = desired_depth
                    forward = gap + depth
            forward += forward_extra
            depth += forward_extra
            aim_field = field_centers[aim.track_id]
            repeated = previous_aim is not None and math.hypot(aim_field.x-previous_aim.x, aim_field.y-previous_aim.y) <= aim.contact_radius_mm
            direction = heading_rad + bearing
            def endpoint(start: FieldPoint, distance: float) -> FieldPoint:
                return FieldPoint(start.x+distance*math.cos(direction), start.y+distance*math.sin(direction))
            blocked_path = "none"
            def path_clear(start: FieldPoint, end: FieldPoint, margin: float, label: str) -> bool:
                nonlocal blocked_path
                if segment_clear(static_map, start, end, field_bounds, margin, observed_zone=observed_zone):
                    return True
                xmin, xmax, ymin, ymax = field_bounds
                boundary = any(not (xmin+margin < p.x < xmax-margin
                                    and ymin+margin < p.y < ymax-margin) for p in (start, end))
                observed = observed_zone is not None and observed_zone.intersects(start, end, margin)
                reason = 'field_boundary' if boundary else 'observed_safe_zone' if observed else 'safe_zone_or_missing_map'
                blocked_path = (f"{label}:{reason}"
                                f":start=({start.x:.1f},{start.y:.1f})"
                                f":end=({end.x:.1f},{end.y:.1f}):margin_mm={margin:.1f}")
                return False
            def clear() -> bool:
                nonlocal blocked_path
                end = endpoint(origin, approach_mm+forward+config.breakup_braking_margin_mm)
                retreat_end = endpoint(origin, approach_mm+forward-backward-config.breakup_braking_margin_mm)
                margin = robot_clearance_mm(config, front_mm)
                if (not path_clear(origin, end, margin, "robot_forward")
                        or (backward > 0 and not path_clear(end, retreat_end, margin, "robot_retreat"))):
                    return False
                # All members may transmit a push. Do not discard blue/unknown or peripheral members.
                displacement = depth+config.breakup_push_margin_mm+config.breakup_braking_margin_mm
                affected = [(t, field_centers[t.track_id]) for t in targets
                            if t.track_id in ids or (
                                0 < c*t.center.x+s*t.center.y <= near+depth+t.safety_radius_mm
                                and abs(-s*t.center.x+c*t.center.y) <= config.robot_footprint_radius_mm+t.safety_radius_mm)]
                for target, point in affected:
                    if target.track_id in edge_targets:
                        blocked_path = (f"target_{target.track_id}_{target.target_class.value}"
                                        f":edge_target_requires_direct_grasp:{edge_targets[target.track_id]}"
                                        f":field=({point.x:.1f},{point.y:.1f})")
                        return False
                return all(path_clear(p, endpoint(p, max(displacement,
                               near+depth-(c*t.center.x+s*t.center.y)+t.safety_radius_mm)),
                               t.safety_radius_mm+config.breakup_push_margin_mm,
                               f"target_{t.track_id}_{t.target_class.value}")
                           for t, p in affected)
            retry_depth = previous_penetration_mm + 1e-6
            if depth < minimum_depth or (repeated and depth <= retry_depth):
                skip("penetration_below_minimum", aim.track_id,
                     depth_mm=f"{depth:.1f}", minimum_mm=f"{minimum_depth:.1f}",
                     repeated=repeated, blocked_path=blocked_path)
                continue
            if 0 < backward < config.breakup_retreat_clearance_mm:
                skip("retreat_below_clearance", aim.track_id, backward_mm=backward,
                     minimum_mm=config.breakup_retreat_clearance_mm)
                continue
            preferred_forward = forward
            path_is_clear = clear()
            if not path_is_clear and (contact_push > 0 or forward_extra > 0 or shorten_to_safe):
                aim_contact = min((x0 for t, x0, _ in contact if t.track_id == aim.track_id),
                                  default=near)
                shortest_depth = max(minimum_depth, aim_contact - near)
                if shorten_to_safe:
                    # A release stroke must still cross the contact disks.
                    shortest_depth = max(shortest_depth, penetration + config.breakup_braking_margin_mm)
                if repeated:
                    shortest_depth = max(shortest_depth, retry_depth)
                # The field diagonal bounds travel even with a long configured stroke.
                field_depth_limit = math.hypot(xmax - xmin, ymax - ymin) - approach_mm - gap
                while depth > shortest_depth:
                    depth = max(shortest_depth, min(depth - 10.0, field_depth_limit))
                    if repeated and depth <= retry_depth:
                        break
                    forward = gap + depth
                    blocked_path = "none"
                    if clear():
                        path_is_clear = True
                        break
            if not path_is_clear:
                skip("fixed_push_path_blocked", aim.track_id, blocked_path=blocked_path,
                     nominal_forward_mm=nominal_forward,
                     forward_mm=preferred_forward,
                     shortest_checked_mm=forward, backward_mm=backward)
                continue
            hit_ids = tuple(t.track_id for t, x0, _ in contact if x0 <= near+depth)
            if aim.track_id not in hit_ids:
                # An aim member that would remain beyond the selected local
                # penetration is not a real impact point; skip it instead of
                # falling back to an empty-space ray.
                skip("aim_outside_local_penetration", aim.track_id,
                     hit_ids=hit_ids, depth_mm=f"{depth:.1f}")
                continue
            density = sum(math.hypot(t.center.x-aim.center.x, t.center.y-aim.center.y) <= config.cluster_group_ground_mm for t in group)
            plan = BreakupPlan(ids, hit_ids, aim.track_id, aim.center, direction, approach_mm,
                               forward, backward, depth,
                               min(t.capture_timestamp_ns for t in group), attempt, points, aim_field,
                               config.robot_footprint_radius_mm, rejection_reasons)
            blocked_priority = not bool(priority_ids.intersection(ids))
            ranked.append(((blocked_priority, repeated, -len(hit_ids), -density,
                            approach_mm+forward, abs(bearing), ids, aim.track_id), plan))
    return tuple(plan for _, plan in sorted(ranked, key=lambda item: item[0]))
