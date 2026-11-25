"""Fixed field-axis approach and clearance checks for side-on grasps."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

from rescue_vision.app.breakup_planner import (
    ObservedSafeZone, check_static_path, physical_radii, relocation_segment_clear,
)
from rescue_vision.app.near_field_grasp import (
    GraspTarget, NearFieldGraspPolicy, NearFieldGraspSelector,
)
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.perception import TargetObservation
from rescue_vision.perception.gripper_width import TargetGroundEnvelope
from rescue_vision.world.static_map import StaticFieldMap, TeamColor


def advance(point: FieldPoint, heading_rad: float, distance_mm: float) -> FieldPoint:
    return FieldPoint(point.x + distance_mm * math.cos(heading_rad),
                      point.y + distance_mm * math.sin(heading_rad))


def distance(a: FieldPoint, b: FieldPoint) -> float:
    return math.hypot(b.x - a.x, b.y - a.y)


def bearing(a: FieldPoint, b: FieldPoint) -> float:
    return math.atan2(b.y - a.y, b.x - a.x)


def local(point: FieldPoint, origin: FieldPoint, heading: float) -> GroundPoint:
    x, y = point.x - origin.x, point.y - origin.y
    c, s = math.cos(heading), math.sin(heading)
    return GroundPoint(c*x + s*y, -s*x + c*y)


@dataclass(frozen=True, slots=True)
class SideGraspScene:
    static_map: StaticFieldMap
    bounds: tuple[float, float, float, float]
    observed_zone: ObservedSafeZone | None
    field_clearance_mm: float
    tolerance_mm: float
    danger: tuple[tuple[FieldPoint, float], ...]
    danger_clearance_mm: float

    def side_target(self, point: FieldPoint, reach_mm: float) -> bool:
        """Only consider targets alongside either entrance or just past its corner."""
        for color in (TeamColor.RED, TeamColor.BLUE):
            zone = self.observed_zone
            if zone is not None and zone.entrance is not None and zone.color is color:
                x, depth = zone.entrance_coordinates(point)
                width = zone.entrance.width_mm
            else:
                polygon = self.static_map.safe_zone_polygon_field(color)
                if polygon is None:
                    continue
                left, right = min(p.x for p in polygon), max(p.x for p in polygon)
                x, width = point.x-left, right-left
                depth = (point.y-min(p.y for p in polygon) if color is TeamColor.RED
                         else max(p.y for p in polygon)-point.y)
            if depth >= -reach_mm and min(abs(x), abs(x-width)) <= reach_mm:
                return x < 0 or x > width or depth < 0
        return False

    def travel_blocker(
        self, start: FieldPoint, end: FieldPoint, *, allow_exit: bool = False,
    ) -> str | None:
        margin = 0.0 if start == end else self.field_clearance_mm
        path = check_static_path(self.static_map, start, end, self.bounds, margin, 0.0,
                                 observed_zone=self.observed_zone)
        if path.safe_zone is None:
            return "zone_geometry_unavailable"
        if path.field_boundary or path.safe_zone:
            # The preceding direct attempt can leave the car inside the inflated
            # margin. Allow only an outward exit along the existing relocation rule.
            uninflated = check_static_path(
                self.static_map, start, end, self.bounds, 0.0, 0.0, observed_zone=self.observed_zone)
            if (not allow_exit or uninflated.clear is not True
                    or not relocation_segment_clear(
                        self.static_map, start, end, self.bounds, margin,
                        zone_margin_mm=0.0, observed_zone=self.observed_zone)):
                return "field_boundary" if path.field_boundary else "safe_zone"
        if self.danger:
            heading = bearing(start, end)
            length = distance(start, end)
            for point, extent in self.danger:
                relative = local(point, start, heading)
                if math.hypot(relative.x - min(length, max(0.0, relative.x)),
                              relative.y) <= self.danger_clearance_mm + extent:
                    return "danger_sweep"
        return None


@dataclass(frozen=True, slots=True)
class SideGraspRoute:
    waypoint: FieldPoint
    handoff: FieldPoint


def axis_side_grasp_route(
    scene: SideGraspScene, start: FieldPoint, target: FieldPoint, handoff_range_mm: float,
) -> SideGraspRoute:
    """First align field x with K0, then approach along field y to the near range."""
    xmin, xmax, ymin, ymax = scene.bounds
    margin = scene.field_clearance_mm
    x = min(xmax-margin, max(xmin+margin, target.x))
    if abs(x-start.x) <= scene.tolerance_mm:
        x = start.x
    waypoint = FieldPoint(x, start.y)
    dy = target.y - start.y
    remaining_y = math.sqrt(max(0.0, handoff_range_mm**2 - (target.x-x)**2))
    y = start.y + math.copysign(max(0.0, abs(dy)-remaining_y), dy)
    y = min(ymax-margin, max(ymin+margin, y))
    return SideGraspRoute(waypoint, FieldPoint(x, y))


def direct_grasp_stroke_mm(
    selector: NearFieldGraspSelector, observation: TargetObservation,
    policy: NearFieldGraspPolicy, range_mm: float,
) -> float | None:
    """Use the existing single-target geometry to classify the straight grasp."""
    _, extent = physical_radii(selector.target_geometry.geometry_for(observation.target_class))
    point = GroundPoint(range_mm, 0.0)
    envelope = TargetGroundEnvelope(
        observation.frame_sequence, observation.capture_timestamp_ns, observation.target_class, point,
        (GroundPoint(range_mm-extent, -extent), GroundPoint(range_mm+extent, -extent),
         GroundPoint(range_mm+extent, extent), GroundPoint(range_mm-extent, extent)),
    )
    target = GraspTarget(1, replace(observation, ground_point=point), envelope, True, True)
    plan = selector.select((target,), policy=policy, align=False).plan
    return None if plan is None else plan.forward_distance_mm
