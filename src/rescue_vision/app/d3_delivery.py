"""D1 按载荷分区触发侧面投递，复用正式 D2 推入和运动反馈。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING

from rescue_vision.app.safe_zone_geometry import SafeZoneEntrance
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.localization import normalize_angle
from rescue_vision.perception import TargetClass
from rescue_vision.world import TeamColor
from rescue_vision.world.static_map import PhysicalRegionKind, StaticFieldMap

if TYPE_CHECKING:
    from rescue_vision.app.match import MatchDecision, MatchSequence
    from rescue_vision.perception.visualization import PerceptionSnapshot


@dataclass(frozen=True, slots=True)
class GateObject:
    target_class: TargetClass
    point: FieldPoint
    radius_mm: float


@dataclass(slots=True)
class D3DeliverySession:
    point: FieldPoint
    push_heading_rad: float
    trigger_capture_ns: int
    approach_point: FieldPoint | None = None
    return_heading_rad: float | None = None
    endpoint_reached: bool = False
    centering_capture_floor_ns: int | None = None
    centering_deadline_ns: int | None = None


def _objects(sequence: MatchSequence, now_ns: int) -> tuple[GateObject, ...]:
    from rescue_vision.app.breakup_planner import physical_radii

    snapshot = sequence._latest_perception
    geometry = sequence._breakup_target_geometry
    if snapshot is None or geometry is None or not sequence._fresh_perception(snapshot, now_ns):
        return ()
    result = []
    for target in sequence._tracker.tracks:
        if (target.frame_sequence != snapshot.frame_sequence
                or target.last_seen_timestamp_ns != snapshot.capture_timestamp_ns):
            continue
        point = sequence._field_point_for_target(target)
        if point is not None:
            radius = physical_radii(geometry.geometry_for(target.target_class))[1]
            result.append(GateObject(target.target_class, point, radius))
    return tuple(result)


def delivery_gate_obstructions(
    objects: tuple[GateObject, ...], static_map: StaticFieldMap,
    team: TeamColor, depth_mm: float, *, injured: bool, half_width_mm: float,
) -> tuple[GateObject, ...]:
    """检查本趟目的分区入口外、以分区中点为中心的条带。"""
    if injured:
        kind = PhysicalRegionKind.BLUE_INJURED if team is TeamColor.BLUE else PhysicalRegionKind.RED_INJURED
    else:
        kind = PhysicalRegionKind.BLUE_MATERIAL if team is TeamColor.BLUE else PhysicalRegionKind.RED_MATERIAL
    sign = -1 if team is TeamColor.BLUE else 1
    region = next((item for item in static_map.regions if item.kind is kind), None)
    if region is None:
        return ()
    x_min = min(p.x for p in region.polygon_field)
    x_max = max(p.x for p in region.polygon_field)
    center_x = (x_min + x_max) / 2
    side = sign if injured else -sign
    divider_x = x_min if side > 0 else x_max
    x_min = max(x_min, center_x - half_width_mm)
    x_max = min(x_max, center_x + half_width_mm)
    front = min(sign * p.y for p in region.polygon_field)
    trigger_classes = _gate_classes(injured)
    return tuple(
        obj for obj in objects
        if obj.target_class in trigger_classes
        and x_min <= obj.point.x <= x_max
        and obj.point.x != divider_x
        and 0 < front - sign * obj.point.y <= depth_mm
    )


def _gate_classes(injured: bool) -> tuple[TargetClass, ...]:
    return (TargetClass.BLUE_DANGER, TargetClass.ORANGE_INJURED) if injured else (TargetClass.BLUE_DANGER,)


def _entrance_obstructions(
    sequence: MatchSequence, snapshot: PerceptionSnapshot, entrance: SafeZoneEntrance, *, injured: bool,
) -> tuple[str, ...]:
    cfg = sequence.config.d3_delivery
    low, high = (entrance.divider_mm, entrance.width_mm) if injured else (0.0, entrance.divider_mm)
    center = (low + high) / 2.0
    low = max(low, center - cfg.trigger_half_width_mm)
    high = min(high, center + cfg.trigger_half_width_mm)
    classes = _gate_classes(injured)
    edge_epsilon_mm = 1e-6  # Projection onto a rotated entrance rounds at exact edges.
    evidence = []
    for target in sequence._tracker.tracks:
        if (target.frame_sequence != snapshot.frame_sequence
                or target.last_seen_timestamp_ns != snapshot.capture_timestamp_ns
                or target.ground_point is None or target.target_class not in classes):
            continue
        point = entrance.coordinates(target.ground_point)
        if (low - edge_epsilon_mm <= point.along_mm <= high + edge_epsilon_mm
                and abs(point.along_mm - entrance.divider_mm) > edge_epsilon_mm
                and edge_epsilon_mm < -point.depth_mm <= cfg.front_depth_mm + edge_epsilon_mm):
            evidence.append(f"{target.target_class.value}@({point.along_mm:.1f},{-point.depth_mm:.1f})")
    return tuple(evidence)


def maybe_begin_d3_delivery(sequence: MatchSequence, now_ns: int) -> MatchDecision | None:
    from rescue_vision.app.match import GripperPosture, MatchState

    cfg = sequence.config.d3_delivery
    classes = sequence._transport_target_classes
    injured = classes == (TargetClass.ORANGE_INJURED,)
    supplies = bool(classes) and all(cls in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE}
                                   for cls in classes)
    if (not cfg.enabled or sequence._d3_attempted or sequence._d3_delivery is not None
            or sequence.state is not MatchState.TRANSPORT_ALIGN_RED_ZONE
            or sequence._safe_zone_phase != "align_d2_line"
            or sequence._safe_zone_calibration_pose is None
            or not (supplies or injured)
            or sequence._breakup_static_map is None):
        return None
    snapshot = sequence._latest_perception
    entrance = sequence._delivery_entrance(now_ns)
    if entrance is not None and snapshot is not None:
        evidence = _entrance_obstructions(sequence, snapshot, entrance, injured=injured)
        coordinates = "entrance"
    else:
        obstructions = delivery_gate_obstructions(
            _objects(sequence, now_ns), sequence._breakup_static_map,
            sequence._team_color, cfg.front_depth_mm, injured=injured,
            half_width_mm=cfg.trigger_half_width_mm,
        )
        evidence = tuple(f"{obj.target_class.value}@({obj.point.x:.1f},{obj.point.y:.1f})" for obj in obstructions)
        coordinates = "field"
    if not evidence:
        return None
    sign = -1 if sequence._team_color is TeamColor.BLUE else 1
    base = cfg.red_material_point_field
    point = FieldPoint(-base.x if injured else base.x, base.y)
    assert snapshot is not None
    sequence._d3_delivery = D3DeliverySession(
        FieldPoint(sign * point.x, sign * point.y),
        normalize_angle((math.pi if injured else 0.0) + (math.pi if sign < 0 else 0.0)),
        snapshot.capture_timestamp_ns,
    )
    position = sequence.estimated_field_position
    observed_zone = sequence._observed_grasp_zone(snapshot, now_ns)
    if position is not None and not sequence._transport_path_clear(
            sequence._d3_delivery.point, observed_zone=observed_zone):
        # 直线会切过安全区的净空时，先沿 D1 的 y 到安全区侧面。
        base = cfg.red_material_dogleg_point_field or cfg.red_material_point_field
        sequence._d3_delivery.point = FieldPoint(sign * (-base.x if injured else base.x), sign * base.y)
        sequence._d3_delivery.approach_point = FieldPoint(sequence._d3_delivery.point.x, position.y)
    sequence._d3_attempted = True
    sequence._finish_noncontact()
    session = sequence._d3_delivery
    return sequence._decision(now_ns, 0.0, 0.0,
        f"d3_delivery_triggered:trigger={';'.join(evidence)},capture_ns={snapshot.capture_timestamp_ns},"
        f"trigger_coordinates={coordinates},"
        f"route={'dogleg' if session.approach_point is not None else 'direct'},"
        f"target=({session.point.x:.1f},{session.point.y:.1f}),cargo={'injured' if injured else 'material'},"
        f"depth_mm={cfg.front_depth_mm:g}",
        posture=GripperPosture.CLOSED, soft_brake=True)


def step_d3_push_centering(sequence: MatchSequence, now_ns: int) -> MatchDecision | None:
    """Use one stationary view after the nominal turn to set the final heading."""
    from rescue_vision.app.match import GripperPosture

    session, camera = sequence._d3_delivery, sequence._d3_camera_model
    if session is None or camera is None or session.centering_capture_floor_ns is None:
        return None
    floor_ns = session.centering_capture_floor_ns
    stationary_since_ns = sequence._safe_zone_stop_since_ns
    assert stationary_since_ns is not None
    if session.centering_deadline_ns is None:
        session.centering_deadline_ns = (
            max(floor_ns, stationary_since_ns) + sequence._safe_zone_observation_window_ns()
        )
    deadline_ns = session.centering_deadline_ns
    snapshot = sequence._latest_perception
    reason = "d3_centering_wait:awaiting_frame_after_nominal_turn"
    if now_ns >= deadline_ns:
        session.centering_capture_floor_ns = None
        reason = "d3_centering_timeout_use_nominal_heading"
    elif (snapshot is not None and floor_ns <= snapshot.capture_timestamp_ns
            <= snapshot.result_timestamp_ns <= now_ns
            and sequence._safe_zone_snapshot_recent(snapshot, now_ns)
            and sequence._safe_zone_capture_valid(snapshot.capture_timestamp_ns, now_ns)):
        zone = sequence._own_safe_zone_observation()
        pose = sequence._pose_at(snapshot.capture_timestamp_ns)
        reason = ("d3_centering_wait:awaiting_own_zone_box_with_visible_sides" if pose is not None
                  else "d3_centering_wait:awaiting_capture_heading")
        if pose is not None and zone is not None:
            assert snapshot.field_features is not None
            width = snapshot.field_features.image_size[0]
            margin = sequence.config.safe_zone_bbox_edge_margin_px
            box = zone.box
            if margin <= box.x_min < box.x_max <= width - margin:
                offset_px = (width - box.x_min - box.x_max) / 2
                correction = math.atan2(offset_px, float(camera.new_K[0, 0]))
                session.centering_capture_floor_ns = None
                if abs(correction) > sequence.config.safe_zone_fallback_heading_tolerance_rad:
                    session.push_heading_rad = normalize_angle(pose.heading_rad + correction)
                    sequence._safe_zone_phase = "align_d3_visual_heading"
                    reason = "d3_centering_start_correction"
                else:
                    reason = "d3_centering_box_already_centered"
                return sequence._decision(now_ns, 0.0, 0.0,
                    f"{reason},offset_px={offset_px:.1f},correction_deg={math.degrees(correction):.2f},"
                    f"heading_deg={math.degrees(session.push_heading_rad):.2f},"
                    f"capture_ns={snapshot.capture_timestamp_ns}", posture=GripperPosture.CLOSED)
    capture_age_ms = None if snapshot is None else (now_ns - snapshot.capture_timestamp_ns) / 1e6
    ready_age_ms = None if snapshot is None else (now_ns - snapshot.result_timestamp_ns) / 1e6
    return sequence._decision(now_ns, 0.0, 0.0,
        f"{reason},progress=0/1,capture_age_ms={capture_age_ms},ready_age_ms={ready_age_ms},"
        f"stationary_since_ns={stationary_since_ns},capture_floor_ns={floor_ns},deadline_ns={deadline_ns}",
        posture=GripperPosture.CLOSED)


def d3_route_risk(sequence: MatchSequence, now_ns: int) -> MatchDecision | None:
    """检查接近和退区路径；到点后的投递直接由共用 D2 状态机接管。"""
    from rescue_vision.app.match import MatchState

    session = sequence._d3_delivery
    position = sequence.estimated_field_position
    if session is None or position is None:
        return None
    exiting = sequence.state is MatchState.RETURN_BACKUP
    if exiting:
        if (sequence._return_phase != "exit_reverse"
                or sequence.config.return_backup_speed_m_s <= 0.0):
            return None
        remaining_s = sequence.config.d3_delivery.exit_distance_m / sequence.config.return_backup_speed_m_s
        if sequence._safe_zone_exit_open_loop_until_ns is not None:
            remaining_s = max(0.0, (sequence._safe_zone_exit_open_loop_until_ns - now_ns) / 1e9)
        distance_mm = remaining_s * sequence.config.return_backup_speed_m_s * 1000
        end = FieldPoint(position.x - distance_mm * math.cos(session.push_heading_rad),
                         position.y - distance_mm * math.sin(session.push_heading_rad))
    elif sequence._safe_zone_phase in {"align_d2_line", "forward_d2_line"}:
        end = session.approach_point or session.point
    else:
        # D3 到点、闭爪转向后共用 D2 的闭爪/半开/定时前推/停稳流程。
        # 不能再用 D3 独有的未来推入线检查把这段交付撤销并退回 D1。
        return None
    bounds = sequence._physical_field_bounds()
    radius = sequence.config.robot_footprint_radius_mm
    min_y, max_y = bounds[2] + radius, bounds[3] - radius
    if exiting:
        # 允许贴近 y 场边的落点沿原边或向内退离；斜退不能让越界加深。
        min_y, max_y = min(min_y, position.y), max(max_y, position.y)
    if (
        bounds[0] + radius <= end.x <= bounds[1] - radius
        and min_y <= end.y <= max_y
    ):
        return None
    if exiting:
        return _finish_return(sequence, now_ns, "d3_reverse_aborted:d3_robot_out_of_field,")
    return abort_d3_delivery(sequence, now_ns, "d3_robot_out_of_field")


def abort_d3_delivery(sequence: MatchSequence, now_ns: int, reason: str) -> MatchDecision:
    from rescue_vision.app.match import GripperPosture

    sequence._d3_delivery = None
    sequence._finish_noncontact()
    decision = sequence._start_safe_zone_transport(now_ns, transport_opened=False,
        posture=GripperPosture.CLOSED, reason="d3_resume_transport")
    return replace(decision, reason=f"d3_aborted_resume_transport:{reason}," + decision.reason)


def step_d3_return(sequence: MatchSequence, now_ns: int) -> MatchDecision:
    """开环退出停稳并闭爪后，转向场地中间，定距前进并交回搜索。"""
    from rescue_vision.app.match import GripperPosture

    session = sequence._d3_delivery
    assert session is not None and session.return_heading_rad is not None
    cfg = sequence.config.d3_delivery
    turning = sequence._return_phase == "d3_return_turn"
    heading = sequence._latest_heading_rad
    if not turning and sequence._latest_cumulative_distance_m is not None:
        position = sequence.estimated_field_position
        if position is not None:
            # 已启动的定距动作只检查剩余行程，不重复叠加整个配置距离。
            travelled = (0.0 if sequence._noncontact_key != "d3_return_forward" else
                         sequence._latest_cumulative_distance_m - sequence._noncontact_base_distance)
            distance_mm = max(0.0, cfg.return_forward_distance_m - travelled) * 1000
            end = FieldPoint(position.x + distance_mm * math.cos(session.return_heading_rad),
                             position.y + distance_mm * math.sin(session.return_heading_rad))
            bounds = sequence._physical_field_bounds()
            radius = sequence.config.robot_footprint_radius_mm
            if not (
                bounds[0] + radius <= end.x <= bounds[1] - radius
                and bounds[2] + radius <= end.y <= bounds[3] - radius
            ):
                return _finish_return(sequence, now_ns, "d3_return_forward_aborted:d3_robot_out_of_field,")
    # 目标减实际IMU航向归一化至 ±π，按较小转角决定顺/逆时针。
    command = sequence._noncontact_motion(now_ns,
        "d3_return_turn" if turning else "d3_return_forward",
        target=(normalize_angle(session.return_heading_rad - heading) if turning and heading is not None
                else 0.0 if turning
                else cfg.return_forward_distance_m),
        speed=(sequence.config.safe_zone_fallback_max_angular_velocity_rad_s if turning
               else sequence.config.safe_zone_d1_to_d2_speed_m_s),
        turn=turning, target_heading_rad=session.return_heading_rad)
    if command.complete or command.timed_out:
        sequence._finish_noncontact()
        if turning and not command.timed_out:
            sequence._return_phase = "d3_forward_search"
            return sequence._decision(now_ns, 0.0, 0.0,
                "d3_return_turn_complete_start_forward,"
                f"heading_deg={math.degrees(session.return_heading_rad):g},distance_m={cfg.return_forward_distance_m:g}",
                posture=GripperPosture.CLOSED)
        return _finish_return(sequence, now_ns, "d3_return_timeout," if command.timed_out else
                              "d3_return_forward_complete,")
    return sequence._noncontact_decision(now_ns, command, posture=GripperPosture.CLOSED)


def _finish_return(sequence: MatchSequence, now_ns: int, reason: str) -> MatchDecision:
    sequence._finish_noncontact()
    sequence._d3_delivery = None
    sequence._return_phase = "stopping_after_exit"
    decision = sequence._step_return_backup(now_ns, sequence._latest_cumulative_distance_m)
    return replace(decision, reason=reason + decision.reason)
