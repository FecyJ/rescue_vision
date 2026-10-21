"""D1 的一次轮级 twist：左轮 1 rad、右轮 2 rad、左轮 1 rad。"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from rescue_vision.app.breakup_planner import physical_radii, safe_zone_intersection
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.motion.relative_action import RelativeActionController, RelativeActionKind
from rescue_vision.perception import TargetClass

if TYPE_CHECKING:
    from rescue_vision.app.match import MatchDecision, MatchSequence

_STEPS = ((0, 1.0), (1, 2.0), (0, 1.0))
_FRONT_DEPTH_MM = 200.0
_WHEEL_ANGLE_TOLERANCE_RAD = 0.05


@dataclass(slots=True)
class TwistSession:
    started_ns: int
    capture_ns: int
    published_ns: int
    index: int = 0
    origin_m: float | None = None
    controller: RelativeActionController | None = None


def maybe_begin_twist(sequence: MatchSequence, now_ns: int) -> MatchDecision | None:
    from rescue_vision.app.match import MatchState

    if (not sequence.config.twist_enabled or sequence._twist_attempted
            or not sequence._transport_target_classes
            or sequence.state not in {MatchState.TRANSPORT_RELEASE, MatchState.TRANSPORT_ALIGN_RED_ZONE}
            or sequence._safe_zone_phase not in {
                "stopping_before_calibration", "searching_safe_zone_keypoints",
                "stopping_after_bbox_keypoints", "collecting_safe_zone_keys_closed",
                "reobserving_safe_zone_keypoints", "align_d2_line"}):
        return None
    snapshot = sequence._latest_perception
    if snapshot is None or not sequence._fresh_perception(snapshot, now_ns):
        return None
    # 主相机爪内固定区域已经排除载荷。只消费当前帧，补偿采集到当前的实测运动。
    for target in sequence._tracker.tracks:
        if (target.frame_sequence != snapshot.frame_sequence
                or target.last_seen_timestamp_ns != snapshot.capture_timestamp_ns
                or target.ground_point is None):
            continue
        point = sequence._ground_point_at_now(target.ground_point, snapshot.capture_timestamp_ns, now_ns)
        if (point is not None and 0 < point.x <= _FRONT_DEPTH_MM
                and abs(point.y) <= sequence.config.robot_footprint_radius_mm):
            sequence._twist = TwistSession(now_ns, snapshot.capture_timestamp_ns, snapshot.result_timestamp_ns)
            sequence._twist_attempted = True
            # 本趟只执行这一门前动作，随后恢复原校准/投递，避免再叠加横移路线。
            sequence._gate_clearance_attempted = True
            sequence._grasp_task = None
            sequence._finish_noncontact()
            sequence.state = MatchState.TWIST
            return sequence._decision(now_ns, 0, 0,
                f"twist_triggered:track_id={target.track_id},ground_mm=({point.x:.1f},{point.y:.1f}),"
                f"capture_ns={snapshot.capture_timestamp_ns}", soft_brake=True)
    return None


def _remaining_path(sequence: MatchSequence) -> tuple[FieldPoint, ...]:
    """按实际轮半径采样剩余三段单轮圆弧，场地点单位 mm。"""
    session = sequence._twist
    assert session is not None and sequence._twist_wheel_radii_m is not None
    position = sequence.estimated_field_position
    heading = sequence._latest_heading_rad
    assert position is not None and heading is not None
    points = [position]
    track_mm = sequence._motion_wheel_track_m * 1000
    for index in range(session.index, len(_STEPS)):
        wheel, angle = _STEPS[index]
        distance_mm = angle * sequence._twist_wheel_radii_m[wheel] * 1000
        if index == session.index and session.origin_m is not None:
            assert sequence._wheel_distances_m is not None
            distance_mm = max(0, distance_mm -
                (sequence._wheel_distances_m[wheel] - session.origin_m) * 1000)
        count = max(1, math.ceil(distance_mm / 5))
        yaw = (1 if wheel == 1 else -1) * distance_mm / track_mm / count
        radius = (1 if wheel == 1 else -1) * track_mm / 2
        for _ in range(count):
            position = FieldPoint(position.x + radius * (math.sin(heading + yaw) - math.sin(heading)),
                                  position.y - radius * (math.cos(heading + yaw) - math.cos(heading)))
            heading += yaw
            points.append(position)
    return tuple(points)


def _path_risk(sequence: MatchSequence, now_ns: int) -> str | None:
    points = _remaining_path(sequence)
    bounds = sequence._physical_field_bounds()
    reach = max(sequence.config.robot_footprint_radius_mm, sequence.config.breakup_gripper_offset_mm)
    for point in points:
        if not (bounds[0] + reach <= point.x <= bounds[1] - reach
                and bounds[2] + reach <= point.y <= bounds[3] - reach):
            return "field_boundary"
    static_map = sequence._breakup_static_map
    if static_map is not None:
        for start, end in zip(points, points[1:]):
            if safe_zone_intersection(static_map, start, end, reach):
                return "vehicle_enters_safe_zone"
    snapshot = sequence._latest_perception
    geometry = sequence._breakup_target_geometry
    if snapshot is None or geometry is None or not sequence._fresh_perception(snapshot, now_ns):
        return None
    for target in sequence._tracker.tracks:
        if (target.target_class is not TargetClass.BLUE_DANGER
                or target.frame_sequence != snapshot.frame_sequence
                or target.last_seen_timestamp_ns != snapshot.capture_timestamp_ns):
            continue
        danger = sequence._field_point_for_target(target)
        if danger is None:
            continue
        radius = physical_radii(geometry.geometry_for(target.target_class))[1]
        for start, end in zip(points, points[1:]):
            if math.hypot(danger.x - start.x, danger.y - start.y) > reach + radius + 5:
                continue
            # 接触后允许的推移包络包含夹爪实体前伸。
            dx, dy = end.x - start.x, end.y - start.y
            norm = math.hypot(dx, dy)
            if norm == 0:
                continue
            pushed = FieldPoint(danger.x + dx / norm * reach, danger.y + dy / norm * reach)
            if not (bounds[0] + radius <= pushed.x <= bounds[1] - radius
                    and bounds[2] + radius <= pushed.y <= bounds[3] - radius):
                return "danger_out_of_field"
            if static_map is not None and safe_zone_intersection(static_map, danger, pushed, radius):
                return "danger_enters_safe_zone"
    return None


def _resume(sequence: MatchSequence, now_ns: int, reason: str) -> MatchDecision:
    from rescue_vision.app.match import MatchState

    sequence._twist = None
    sequence._safe_zone_phase = "stopping_before_calibration"
    sequence._safe_zone_stop_since_ns = None
    sequence._safe_zone_key_samples = []
    sequence._safe_zone_key_last_frame = None
    sequence._safe_zone_calibration_pose = None
    sequence._safe_zone_calibration_snapshot = None
    sequence._safe_zone_calibration_zone = None
    sequence._safe_zone_keys = None
    sequence._safe_zone_observation_deadline_ns = None
    sequence._safe_zone_confirmation_deadline_ns = None
    sequence._action_settle_phase = None
    sequence._action_settle_until_ns = None
    sequence.state = MatchState.TRANSPORT_RELEASE
    return sequence._decision(now_ns, 0, 0, f"twist_{reason}:resume_d1_calibration", soft_brake=True)


def step_twist(sequence: MatchSequence, now_ns: int) -> MatchDecision:
    session = sequence._twist
    assert session is not None
    deadline_ns = session.started_ns + round(sequence._motion_profile.action_timeout_s * 1e9)
    if now_ns >= deadline_ns:
        return _resume(sequence, now_ns, "timeout")
    wheel, angle = _STEPS[session.index]
    feedback = sequence._noncontact_feedback(now_ns, 0)
    diagnostic = (f"step={session.index + 1}/3,wheel={'left' if wheel == 0 else 'right'},"
        f"target_rad={angle},capture_age_ms={(now_ns-session.capture_ns)/1e6:.1f},"
        f"stationary_since_ns={feedback.stationary_since_ns},"
        f"ready_age_ms={(now_ns-session.published_ns)/1e6:.1f},"
        f"action_age_ms={(now_ns-session.started_ns)/1e6:.1f},deadline_ns={deadline_ns}")
    latest = sequence._stationary_motion.latest
    if (sequence._wheel_distances_m is None or sequence._twist_wheel_radii_m is None
            or sequence._twist_speed_m_s is None or sequence.estimated_field_position is None
            or sequence._latest_heading_rad is None or latest is None
            or not sequence._stationary_motion._data_valid(latest)
            or sequence._stationary_motion.invalid_reason in {"duplicate_sample_pending", "duplicate_or_reversed_device_sample"}
            or feedback.telemetry_age_s is None
            or feedback.telemetry_age_s > sequence._motion_profile.max_telemetry_age_s):
        return sequence._decision(now_ns, 0, 0, f"twist_wait:critical_control_state_unavailable,{diagnostic}",
                                  soft_brake=True)
    if session.controller is None and not sequence._safe_zone_vehicle_stopped(now_ns):
        return sequence._decision(now_ns, 0, 0, f"twist_wait:initial_stationary_evidence,{diagnostic}",
                                  soft_brake=True)
    risk = _path_risk(sequence, now_ns)
    if risk is not None:
        return _resume(sequence, now_ns, f"rejected_{risk}")
    radius = sequence._twist_wheel_radii_m[wheel]
    if session.controller is None:
        session.origin_m = sequence._wheel_distances_m[wheel]
        # 复用相对动作的定距制动和真实停稳；距离域是主动轮里程，不是车体中心里程。
        profile = replace(sequence._motion_profile, linear_deceleration_m_s2=min(
            sequence._motion_profile.linear_deceleration_m_s2 * 2,
            sequence._motion_profile.angular_deceleration_rad_s2 * sequence._motion_wheel_track_m))
        session.controller = RelativeActionController(profile)
        session.controller.set_tolerances(position_tolerance=radius * _WHEEL_ANGLE_TOLERANCE_RAD,
                                          heading_tolerance=0.03)
        session.controller.begin(RelativeActionKind.STRAIGHT, angle * radius,
            start_heading_rad=0, target_heading_rad=0, timestamp_ns=now_ns,
            cruise_speed=sequence._twist_speed_m_s)
    assert session.origin_m is not None
    progress = sequence._wheel_distances_m[wheel] - session.origin_m
    # 不进行车体航向纠偏；单轮转动本身就是要求的动作。保留真实 gyro/停稳证据。
    active_speed = sequence._latest_speed_feedback[wheel]
    inactive_speed = sequence._latest_speed_feedback[1-wheel]
    measured_speed = (None if active_speed is None or inactive_speed is None else
                      max(abs(active_speed), abs(inactive_speed)))
    command = session.controller.update(replace(feedback, progress=progress, heading_rad=0,
        left_wheel_velocity_m_s=measured_speed, right_wheel_velocity_m_s=measured_speed))
    if command.complete:
        session.index += 1
        session.controller = None
        session.origin_m = None
        if session.index == len(_STEPS):
            return _resume(sequence, now_ns, "complete")
    if command.timed_out:
        return _resume(sequence, now_ns, "timeout")
    speed = command.linear_velocity_m_s
    left, right = (speed, 0.0) if wheel == 0 else (0.0, speed)
    return sequence._decision(now_ns, speed / 2, (right-left) / sequence._motion_wheel_track_m,
        f"twist:{diagnostic},progress_rad={progress/radius:.4f},phase={command.phase.value},"
        f"reason={command.reason}", wheel_speeds_m_s=(left, right), min_wheel_velocity_m_s=0)
