"""Plan a single closed-gripper waypoint before a side-on grasp."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

import numpy as np

from rescue_vision.app.breakup_planner import (
    ObservedSafeZone, check_static_path, physical_radii, relocation_segment_clear,
)
from rescue_vision.app.near_field_grasp import (
    GraspTarget, NearFieldGraspPolicy, NearFieldGraspSelector,
)
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import FieldPose2D, normalize_angle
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
    clearance_mm: float
    tolerance_mm: float
    heading_tolerance_rad: float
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
        self, start: FieldPoint, end: FieldPoint, *, extra_mm: float = 0.0,
        allow_exit: bool = False,
    ) -> str | None:
        margin = self.clearance_mm + extra_mm
        path = check_static_path(self.static_map, start, end, self.bounds, margin, margin,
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
                        observed_zone=self.observed_zone)):
                return "field_boundary" if path.field_boundary else "safe_zone"
        if self.danger:
            heading = bearing(start, end)
            length = distance(start, end)
            for point, extent in self.danger:
                relative = local(point, start, heading)
                if math.hypot(relative.x - min(length, max(0.0, relative.x)),
                              relative.y) <= self.danger_clearance_mm + extra_mm + extent:
                    return "danger_sweep"
        return None

@dataclass(frozen=True, slots=True)
class SideGraspRoute:
    waypoint: FieldPoint
    handoff: FieldPoint
    end: FieldPoint
    distance_mm: float
    clearance_mm: float


@dataclass(frozen=True, slots=True)
class SideGraspResult:
    route: SideGraspRoute | None
    reason: str
    elapsed_ms: float


def terminal_stroke_mm(
    selector: NearFieldGraspSelector, observation: TargetObservation,
    policy: NearFieldGraspPolicy, range_mm: float,
) -> float | None:
    """Predict the forward stroke from K0 and the configured physical extent."""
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


def _intersects_box(sx, sy, ex, ey, left, right, bottom, top):
    low, high = 0.0, 1.0
    for origin, end, lower, upper in ((sx, ex, left, right), (sy, ey, bottom, top)):
        delta = end-origin
        moves = np.abs(delta) > 1e-9
        scale = np.where(moves, delta, 1.0)
        a, b = (lower-origin)/scale, (upper-origin)/scale
        low = np.maximum(low, np.where(moves, np.minimum(a, b), 0.0))
        high = np.minimum(high, np.where(moves, np.maximum(a, b),
                                         np.where((lower <= origin) & (origin <= upper), 1.0, -1.0)))
    return low <= high


def _zone_candidates(scene, origin, wx, wy, hx, hy, ex, ey, extra):
    """Batch the static segment tests before validating the remaining candidates."""
    accepts = np.ones(wx.shape, dtype=bool)
    first_drift = np.minimum(scene.tolerance_mm/2,
                            np.hypot(wx-origin.x, wy-origin.y)*math.sin(scene.heading_tolerance_rad))
    for color in (TeamColor.RED, TeamColor.BLUE):
        zone = scene.observed_zone
        if zone is not None and zone.entrance is not None and zone.color is color:
            base = zone.entrance_coordinates(FieldPoint(0, 0))
            x_axis = zone.entrance_coordinates(FieldPoint(1, 0))
            y_axis = zone.entrance_coordinates(FieldPoint(0, 1))

            def coords(x, y):
                return tuple(base[i]+(x_axis[i]-base[i])*x+(y_axis[i]-base[i])*y for i in (0, 1))

            left, right, bottom, top = 0.0, zone.entrance.width_mm, 0.0, zone.entrance.depth_mm
        else:
            points = scene.static_map.safe_zone_polygon_field(color)
            if points is None:
                return np.zeros(wx.shape, dtype=bool)
            left, right = min(p.x for p in points), max(p.x for p in points)
            bottom, top = min(p.y for p in points), max(p.y for p in points)

            def coords(x, y):
                return x, y

        sx, sy = coords(origin.x, origin.y)
        x, y = coords(wx, wy)
        h_x, h_y = coords(hx, hy)
        e_x, e_y = coords(ex, ey)
        margin = scene.clearance_mm+extra
        edges = (left-margin, right+margin, bottom-margin, top+margin)
        first_hit = _intersects_box(sx, sy, x, y, *edges)
        depths = (sx-edges[0], edges[1]-sx, sy-edges[2], edges[3]-sy)
        nearest = np.minimum.reduce(depths)
        progress = (sx-x, x-sx, sy-y, y-sy)
        exits = np.logical_or.reduce(tuple((d <= nearest+1e-6) & (p > first_drift)
                                            for d, p in zip(depths, progress)))
        accepts &= (~first_hit | ((nearest >= 0.0) & exits))
        accepts &= ~_intersects_box(x, y, h_x, h_y, *edges)
        accepts &= ~_intersects_box(h_x, h_y, e_x, e_y, *edges)
    return accepts


def plan_side_grasp(
    scene: SideGraspScene, start: FieldPose2D, target: FieldPoint,
    forward_mm: float, *, handoff_range_mm: float,
    budget_s: float, minimum_opening_range_mm: float = 0.0,
) -> SideGraspResult:
    """Search the two continuous parameters at resolution below tracking tolerance.

    At a given approach angle every waypoint lies on the ray behind the
    target. Order the finite candidates by a lower bound on total travel, so
    the search can finish as soon as all potentially shorter paths are checked.
    """
    started = time.monotonic()
    deadline = started + budget_s
    depth = handoff_range_mm - forward_mm
    tolerance = scene.tolerance_mm
    origin = start.position
    xmin, xmax, ymin, ymax = scene.bounds
    reach = max(distance(target, FieldPoint(x, y))
                for x in (xmin, xmax) for y in (ymin, ymax))
    step = tolerance / 2
    heading_count = math.ceil(math.tau / (scene.heading_tolerance_rad / 2))
    interval = math.tau/heading_count
    axes = np.arange(4)*math.pi/2
    headings = np.concatenate((bearing(origin, target)+np.arange(heading_count)*interval,
                               axes, axes-interval/2, axes+interval/2))
    minimum_range = max(depth+tolerance, minimum_opening_range_mm)
    if minimum_range > handoff_range_mm:
        return SideGraspResult(None, "no_opening_range", (time.monotonic()-started)*1000)
    ranges = np.arange(minimum_range, reach, step)
    vx, vy = np.cos(headings)[:, None], np.sin(headings)[:, None]
    wx, wy = target.x - vx*ranges, target.y - vy*ranges
    offset = scene.clearance_mm
    ex, ey = target.x - vx*depth, target.y - vy*depth
    terminal_inside = ((xmin+offset <= ex) & (ex <= xmax-offset)
                       & (ymin+offset <= ey) & (ey <= ymax-offset))
    inside = terminal_inside & ((xmin+offset <= wx) & (wx <= xmax-offset) & (ymin+offset <= wy) & (wy <= ymax-offset))
    handoff_ranges = np.minimum(handoff_range_mm, ranges)
    hx, hy = target.x-vx*handoff_ranges, target.y-vy*handoff_ranges
    extra = (ranges-handoff_ranges)*math.sin(scene.heading_tolerance_rad)
    field_candidate_exists = np.any(inside)
    inside &= _zone_candidates(scene, origin, wx, wy, hx, hy, ex, ey, extra)
    first = np.hypot(wx-origin.x, wy-origin.y)
    indices = np.flatnonzero(inside & (first > tolerance))
    lengths = (first + ranges - depth).ravel()
    ordered = indices[np.argsort(lengths[indices], kind="stable")]
    shortest = math.inf
    best = None
    best_rank = None
    last_blocker = "no_waypoint_around_safe_zone" if field_candidate_exists else "no_waypoint_in_field"
    for idx in ordered:
        if time.monotonic() >= deadline:
            return SideGraspResult(best, "search_budget", (time.monotonic()-started)*1000)
        length = float(lengths[idx])
        if length > shortest+tolerance:
            break
        row, col = divmod(int(idx), len(ranges))
        second = normalize_angle(float(headings[row]))
        waypoint = FieldPoint(float(wx[row, col]), float(wy[row, col]))
        handoff = advance(target, second, -min(handoff_range_mm, float(ranges[col])))
        end = advance(target, second, -depth)
        extra = distance(waypoint, handoff)*math.sin(scene.heading_tolerance_rad)

        def blocker(clearance_mm: float) -> str | None:
            # Check both limits of the first turn's heading tolerance before
            # comparing routes that may start inside a clearance band.
            first_heading = bearing(origin, waypoint)
            first_distance = distance(origin, waypoint)
            turn_tolerance = min(scene.heading_tolerance_rad,
                                 math.atan2(tolerance/2, first_distance))
            tracking_limits = (
                advance(origin, first_heading-turn_tolerance, first_distance),
                advance(origin, first_heading+turn_tolerance, first_distance),
            )
            return (scene.travel_blocker(origin, waypoint, extra_mm=clearance_mm, allow_exit=True)
                    or next((risk for corner in tracking_limits
                             if (risk := scene.travel_blocker(origin, corner, allow_exit=True)) is not None), None)
                    or scene.travel_blocker(waypoint, handoff, extra_mm=clearance_mm)
                    or scene.travel_blocker(handoff, end, extra_mm=clearance_mm))

        rejected = blocker(extra)
        if rejected is not None:
            last_blocker = rejected
            continue
        shortest = min(shortest, length)
        lo, hi = extra, extra + tolerance
        while hi-lo > 1.0:
            middle = (lo+hi)/2
            if blocker(middle) is None:
                lo = middle
            else:
                hi = middle
        first_heading = bearing(origin, waypoint)
        turn = abs(normalize_angle(first_heading-start.heading_rad)) + abs(normalize_angle(second-first_heading))
        rank = (-round(lo), round(turn/scene.heading_tolerance_rad), length, waypoint.x, waypoint.y)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best = SideGraspRoute(waypoint, handoff, end, length, scene.clearance_mm+lo)
    return SideGraspResult(best, "ready" if best is not None else last_blocker,
                           (time.monotonic()-started)*1000)
