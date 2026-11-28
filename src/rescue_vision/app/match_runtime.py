"""正式 match 和运输联调共用的硬件生命周期与控制循环。"""
from __future__ import annotations

from rescue_vision.camera.build import build_camera_source
import argparse
import math
import select
import sys
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Callable, TYPE_CHECKING
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.app.launch_gripper_calibration import LaunchGripperCalibration
from rescue_vision.app.match import (
    MatchDecision,
    MatchPreflight,
    MatchStartArea,
    MatchSequence,
    MatchState,
    _print_state_banner,
    configure_match_start_area,
    configure_match_team_color,
)
from rescue_vision.app.match_observers import _LocalPreview, _publish_remote_match_state
from rescue_vision.app.opponent_avoidance import projected_candidates
from rescue_vision.app.session_log import _begin_time_named_log, _end_time_named_log
from rescue_vision.exception_notes import add_exception_note
from rescue_vision.geometry.types import FieldPoint
from rescue_vision.localization import normalize_angle
from rescue_vision.motion.wheel_feedback import WheelFeedbackWindow
from rescue_vision.motion.collision import CollisionDetector
from rescue_vision.motion.contact import ContactHeadingTracker, ContactYaw, VehicleContactMonitor
from rescue_vision.motion.heading import HeadingIncrement, HeadingTracker
from rescue_vision.motion.protocol import OdometryImu, SensorFlags, StartRequest
from rescue_vision.perception.types import TargetClass, UndistortedBoundingBox
from rescue_vision.world import TeamColor
if TYPE_CHECKING:
    from rescue_vision.app.cluster_breakup import RemotePerceptionTransport
    from rescue_vision.perception.visualization import PerceptionFrameRenderer
    from rescue_vision.motion import MotionController
    from rescue_vision.config import AppConfig
    from rescue_vision.app.gripper_width_sequence import GraspPreparation
    from rescue_vision.app.near_field_grasp import NearFieldGraspSelector
_PREFLIGHT_RETRY_WINDOW_NS = 5_000_000_000
_START_GATE_POLL_S = 0.005
_STARTUP_UART_RECOVERY_ATTEMPTS = 3
_STARTUP_UART_RECOVERY_DELAY_S = 0.1
_STALL_RETRY_INTERVAL_NS = 1_000_000_000
_MOTION_SYNC_RETRY_INTERVAL_NS = 100_000_000


def _update_match_render_demand(
    renderer: PerceptionFrameRenderer, *, local_preview: bool,
    remote_transport: RemotePerceptionTransport | None,
) -> None:
    """主路图像只供本地预览或已连接的 perception 图传客户端。"""
    renderer.set_render_enabled(
        local_preview or (remote_transport is not None and remote_transport.connected)
    )


def _is_serial_write_timeout(error: BaseException) -> bool:
    """判断异常链是否包含 PySerial 的写超时。"""

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ == "SerialTimeoutException":
            return True
        current = current.__cause__ or current.__context__
    return False


def _stdin_enter_pressed(*, report: bool = True) -> bool:
    """非阻塞读取交互终端；无终端时仍由 PA11 发车。"""

    if not sys.stdin.isatty():
        return False
    readable, _, _ = select.select((sys.stdin,), (), (), 0.0)
    if not readable:
        return False
    line = sys.stdin.readline()
    if line in {"\n", "\r\n"}:
        return True
    if line and report:
        print("启动未放行：请直接按 Enter，不要输入其他字符。", flush=True)
    return False


def _wait_for_start_request(
    *,
    service: Callable[[], None],
    should_stop: Callable[[], bool],
    start_request: Callable[[], int | None],
    release_ready: Callable[[int], bool] | None = None,
    report: bool = True,
) -> int | None:
    """锁存 PA11 或 Enter 请求，等待允许发车；取消和硬件异常优先。"""

    if report:
        print("start_gate=ready", flush=True)
        print("准备完成，车辆保持制动；按 PA11 开关或 Enter 出发，Ctrl+C 手动结束。", flush=True)
    request_sequence: int | None = None
    enter_pressed = False
    while not should_stop():
        service()
        if should_stop():
            break
        if request_sequence is None:
            request_sequence = start_request()
        if not enter_pressed:
            enter_pressed = _stdin_enter_pressed() if report else _stdin_enter_pressed(report=False)
        if request_sequence is not None or enter_pressed:
            timestamp_ns = time.monotonic_ns()
            if release_ready is None or release_ready(timestamp_ns):
                if report:
                    source = "enter" if request_sequence is None else "pa11"
                    sequence_text = "" if request_sequence is None else f" sequence={request_sequence}"
                    print(
                        f"start_gate=released timestamp_ns={timestamp_ns} source={source}{sequence_text}",
                        flush=True,
                    )
                return timestamp_ns
        time.sleep(_START_GATE_POLL_S)
    if report:
        print("start_gate=cancelled", flush=True)
    return None


def _apply_match_motion(
    controller: MotionController,
    decision: MatchDecision,
    *,
    braking: bool,
) -> bool:
    """Apply one intent; diagnostics/state changes do not restart an ongoing brake.

    The caller keeps servicing controller.update() and UART while braking, so
    zero wheel-speed heartbeats continue after the initial SOFT_BRAKE.
    """
    should_brake = decision.soft_brake or decision.state in {
        MatchState.FINISH_STOP, MatchState.TERMINAL_STOP,
    }
    if should_brake:
        if not braking:
            controller.soft_brake()
    else:
        controller.drive_wheel_limited(
            decision.linear_velocity_m_s,
            decision.angular_velocity_rad_s,
            min_wheel_velocity_m_s=decision.min_wheel_velocity_m_s,
        )
    return should_brake


def _observe_match_heading(
    sequence: MatchSequence, tracker: HeadingTracker, contact_heading: ContactHeadingTracker,
    sample: OdometryImu, yaw: ContactYaw | None, *, contact_enabled: bool,
) -> HeadingIncrement:
    previous = tracker.previous
    contact_heading.anchor(sequence.heading_anchor_ns)
    increment = contact_heading.observe(sample, tracker.observe(sample), yaw, enabled=contact_enabled)
    if increment.requires_visual_correction:
        sequence.observe_heading_gap(sample.received_timestamp_ns)
    gap_ns = sequence.safe_zone_final_feedback_gap_ns
    if gap_ns is not None and (increment.source != "gyro" or previous is None
            or previous.received_timestamp_ns <= gap_ns
            or not previous.sensor_flags & SensorFlags.IMU_VALID
            or previous.sensor_flags & SensorFlags.GYRO_SATURATED):
        # The tracker advances its device-time baseline. Do not integrate
        # wheel yaw across the gap or stretch gyro data back over it.
        return replace(increment, delta_rad=0.0)
    return increment


def _age_ms_text(age_ns: int | None, *, digits: int = 1) -> str:
    if age_ns is None:
        return "none"
    return f"{age_ns / 1_000_000.0:.{digits}f}"


def _overlay_near_field_corridor(
    frame: CameraFrame | None,
    preparation: GraspPreparation | None,
    selector: NearFieldGraspSelector | None,
) -> CameraFrame | None:
    """在同一采集帧上显示近场对准预览或真实规划走廊。"""

    if frame is None or preparation is None or selector is None:
        return frame
    selection = preparation.selection
    plan = selection.plan or selection.preview_plan
    if (
        plan is None
        or preparation.capture_timestamp_ns != frame.timestamp_ns
        or plan.frame_sequence != frame.sequence
        or plan.capture_timestamp_ns != frame.timestamp_ns
    ):
        return frame

    import cv2
    import numpy as np

    from rescue_vision.camera.frame import CameraFrame
    from rescue_vision.geometry.types import GroundPoint
    from rescue_vision.perception.detector import MODEL_GROUND_FORWARD_BIAS_MM

    image = frame.image_bgr.copy()
    overlay = image.copy()
    if plan.alignment_angle_rad != 0.0:
        color = (0, 220, 255)
        label = "ALIGN PREVIEW"
    elif selection.plan is None:
        color = (0, 0, 255)
        label = "CORRIDOR BLOCKED"
    elif preparation.ready:
        color = (0, 200, 0)
        label = "CORRIDOR READY"
    else:
        color = (255, 220, 0)
        label = "CORRIDOR VERIFY"
    label_origin: tuple[int, int] | None = None
    for region in plan.regions:
        try:
            pixels = selector.region_pixels(region)
        except ValueError:
            continue
        polygon = np.asarray(
            [(round(point.u), round(point.v)) for point in pixels],
            dtype=np.int32,
        )
        if polygon.shape != (len(region), 2) or len(polygon) < 3:
            continue
        cv2.fillPoly(overlay, [polygon], color)
        cv2.polylines(image, [polygon], True, color, 3, cv2.LINE_AA)
        if label_origin is None:
            label_origin = tuple(int(value) for value in polygon[0])
    # 计划成员的观测框在同一采集帧内仍保留 track_id；用粗线高亮，避免只看
    # 走廊时无法判断究竟是哪些物块被纳入本次动作。
    selected_color = (0, 165, 255)
    for member in plan.members:
        box = member.observation.box
        cv2.rectangle(
            image,
            (round(box.x_min), round(box.y_min)),
            (round(box.x_max), round(box.y_max)),
            selected_color,
            5,
        )
        cv2.putText(
            image,
            f"SEL#{member.track_id}",
            (max(0, round(box.x_min)), max(20, round(box.y_min) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            selected_color,
            2,
            cv2.LINE_AA,
        )
    try:
        center_pixel = selector.projector.ground_to_pixels((
            GroundPoint(
                plan.alignment_point.x - MODEL_GROUND_FORWARD_BIAS_MM,
                plan.alignment_point.y,
            ),
        ))[0]
        center_xy = (round(center_pixel.u), round(center_pixel.v))
        cv2.drawMarker(
            image,
            center_xy,
            selected_color,
            cv2.MARKER_CROSS,
            22,
            3,
        )
        angle_length_mm = 180.0
        heading_pixel = selector.projector.ground_to_pixels((
            GroundPoint(
                plan.alignment_point.x - MODEL_GROUND_FORWARD_BIAS_MM
                + angle_length_mm * math.cos(plan.alignment_angle_rad),
                plan.alignment_point.y
                + angle_length_mm * math.sin(plan.alignment_angle_rad),
            ),
        ))[0]
        cv2.arrowedLine(
            image,
            center_xy,
            (round(heading_pixel.u), round(heading_pixel.v)),
            selected_color,
            3,
            cv2.LINE_AA,
            tipLength=0.2,
        )
    except (IndexError, ValueError):
        pass
    cv2.addWeighted(overlay, 0.22, image, 0.78, 0.0, image)
    if label_origin is not None:
        cv2.putText(
            image,
            f"{label} ids={plan.member_ids} width={plan.opening_width_mm:.0f}mm",
            (max(0, label_origin[0]), max(24, label_origin[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
    return CameraFrame(
        sequence=frame.sequence,
        timestamp_ns=frame.timestamp_ns,
        image_bgr=image,
        metadata={
            **frame.metadata,
            "near_field_corridor": label,
            "near_field_selected_ids": ",".join(
                str(track_id) for track_id in plan.member_ids
            ),
        },
    )


def _overlay_breakup_plan(frame, sequence, projector):
    """Draw only on the plan's capture frame; never project stale robot coordinates."""
    plan = sequence.breakup_preview_plan
    if frame is None or plan is None or projector is None or frame.timestamp_ns != plan.capture_timestamp_ns:
        return frame
    import cv2
    from rescue_vision.camera.frame import CameraFrame
    from rescue_vision.geometry.types import GroundPoint
    from rescue_vision.perception.detector import MODEL_GROUND_FORWARD_BIAS_MM

    image = frame.image_bgr.copy()
    bearing = math.atan2(plan.aim.y, plan.aim.x)
    c, s = math.cos(bearing), math.sin(bearing)
    length = plan.approach_distance_mm + plan.forward_distance_mm
    width = plan.sweep_half_width_mm
    points = [GroundPoint(c*x-s*y-MODEL_GROUND_FORWARD_BIAS_MM, s*x+c*y)
              for x,y in ((0,-width),(length,-width),(length,width),(0,width))]
    points.append(GroundPoint(plan.aim.x-MODEL_GROUND_FORWARD_BIAS_MM,plan.aim.y))
    try:
        pixels = projector.ground_to_pixels(tuple(points))
        if not all(math.isfinite(p.u) and math.isfinite(p.v) and max(abs(p.u),abs(p.v)) < 1e7 for p in pixels):
            return frame
        xy = [(round(p.u),round(p.v)) for p in pixels]
        for i in range(4):
            cv2.line(image,xy[i],xy[(i+1)%4],(255,0,255),2)
        cv2.drawMarker(image,xy[4],(255,0,255),cv2.MARKER_CROSS,24,3)
        cv2.putText(image,f"BREAK #{plan.aim_id} try={plan.attempt} F={plan.forward_distance_mm:.0f} R={plan.backward_distance_mm:.0f}mm",
                    (12,32),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,0,255),2,cv2.LINE_AA)
    except (ValueError, IndexError):
        return frame
    return CameraFrame(frame.sequence,frame.timestamp_ns,image,
                       metadata={**frame.metadata,"breakup_aim_id":str(plan.aim_id),"breakup_attempt":str(plan.attempt)})


def _overlay_match_selected_targets(
    frame: CameraFrame | None,
    sequence: MatchSequence,
    preparation: GraspPreparation | None = None,
) -> CameraFrame | None:
    """用统一样式高亮 match 当前选中的远场目标或近场目标组。

    ``MatchSequence`` 只返回与当前显示帧同一 ``frame_sequence`` 的轨迹；近场
    尚未锁定到 sequence 的候选则直接使用同帧准备计划中的成员框。这样不会把
    选中状态从旧帧错误地投影到最新图像。
    """

    if frame is None:
        return frame
    if not isinstance(sequence, MatchSequence):
        raise TypeError("sequence must be a MatchSequence.")

    plan = None
    if preparation is not None:
        plan = preparation.selection.plan or preparation.selection.preview_plan
    if plan is None:
        plan = sequence.near_field_active_plan
    plan_ids = frozenset(() if plan is None else plan.member_ids)
    boxes: dict[int, UndistortedBoundingBox] = {
        target.track_id: target.box
        for target in sequence.preview_selected_targets(
            frame.sequence,
            frame.timestamp_ns,
        )
        if target.track_id not in plan_ids
    }
    if preparation is not None and plan is not None:
        for target in preparation.targets:
            observation = target.observation
            if (
                target.track_id in plan_ids
                and observation.frame_sequence == frame.sequence
                and observation.capture_timestamp_ns == frame.timestamp_ns
            ):
                boxes[target.track_id] = observation.box
    if (
        plan is not None
        and preparation is not None
        and preparation.capture_timestamp_ns == frame.timestamp_ns
        and plan.frame_sequence == frame.sequence
        and plan.capture_timestamp_ns == frame.timestamp_ns
    ):
        for member in plan.members:
            boxes[member.track_id] = member.observation.box
    if not boxes:
        return frame

    import cv2
    from rescue_vision.camera.frame import CameraFrame

    selected_color = (0, 165, 255)
    image = frame.image_bgr.copy()
    for track_id, box in sorted(boxes.items()):
        cv2.rectangle(
            image,
            (round(box.x_min), round(box.y_min)),
            (round(box.x_max), round(box.y_max)),
            selected_color,
            5,
        )
        cv2.putText(
            image,
            f"SEL#{track_id}",
            (max(0, round(box.x_min)), max(20, round(box.y_min) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            selected_color,
            2,
            cv2.LINE_AA,
        )
    return CameraFrame(
        sequence=frame.sequence,
        timestamp_ns=frame.timestamp_ns,
        image_bgr=image,
        metadata={
            **frame.metadata,
            "match_selected_ids": ",".join(str(track_id) for track_id in sorted(boxes)),
        },
    )


def _format_match_preview_localization(
    sequence: MatchSequence,
    heading_rad: float | None,
) -> tuple[str, ...]:
    """格式化 正式入口可用的受限航位信息。"""

    position = sequence.estimated_field_position
    visual_calibration = getattr(sequence, "safe_zone_calibration_pose", None)
    position_text = (
        "position=unavailable"
        if position is None
        else f"position=({position.x:+.0f},{position.y:+.0f})mm"
    )
    heading_text = (
        "heading=unavailable"
        if heading_rad is None
        else f"heading={math.degrees(normalize_angle(heading_rad)):+.1f}deg"
    )
    travel_lines = ()
    if sequence.wheel_travel_uncertain_since_ns is not None:
        reduction = sequence.wheel_travel_last_reduction
        travel_lines = (
            "wheel_odom=uncertain" if reduction is None
            else f"wheel_odom=uncertain reduced={reduction.removed_mm:.0f}mm",
        )
    return (
        position_text,
        heading_text,
        "error=not_estimated",
        (
            "source=odometry+gyro+safe_zone_visual"
            if visual_calibration is not None
            else "source=odometry+gyro"
        ),
        *travel_lines,
    )


def _add_pre_match_feature_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("赛前功能开关", "省略时沿用所选 YAML。")
    group.add_argument("--finals-single-pickup", action="store_true",
                       help="决赛单绿/单黄抓取，启用精简近场策略和普通 D2 补推。")
    group.add_argument(
        "--right-tip-inner-edge", action=argparse.BooleanOptionalAction,
        help="用右爪可见内缘补测爪尖。",
    )
    group.add_argument(
        "--d2-heading-hold", action=argparse.BooleanOptionalAction,
        help="普通 D2 末段推进时保持入区航向。",
    )
    group.add_argument(
        "--d2-retry", action=argparse.BooleanOptionalAction,
        help="普通 D2 推入后用近场复核并按需重试。",
    )


def _run_hardware(
    config_path: Path,
    *,
    local_preview: bool = False,
    capture_dataset: bool = False,
    capture_raw_dataset: bool = False,
    capture_near_dataset: bool = False,
    record_misgrasp: bool = False,
    near_preview: bool = False,
    near_preview_profile: Path = Path("configs/near_camera.white_board.yaml"),
    near_empty_reference: Path | None = None,
    log_dir: Path | None = Path("logs"),
    start_area: MatchStartArea | str | int | None = None,
    team_color: str | None = None,
    right_tip_inner_edge: bool | None = None,
    d2_heading_hold: bool | None = None,
    d2_retry: bool | None = None,
    finals_single_pickup: bool = False,
    sequence_factory: Callable[[AppConfig], MatchSequence]
    | None = None,
    initial_field_position: FieldPoint | None = None,
    initial_heading_rad: float | None = None,
    mode_name: str = "match",
    log_file_prefix: str = "match_",
    preview_title: str = "Match perception",
    observers_enabled: bool = True,
    safe_zone_d2: bool = False,
    safe_zone_d2_exit_distance_m: float | None = None,
) -> None:
    """装配正式流程的相对视觉、编码器和陀螺仪控制循环。

    ``sequence_factory`` 和初始位姿参数供绿色夹取—运输联调入口复用。
    ``safe_zone_d2`` 启用单次安全区标定、D2 投递与短退联调，退距可用米数覆盖。
    ``observers_enabled=False`` 强制关闭采集、预览、图传、日志和性能统计，
    不改变感知、任务规则、运动提交或资源清理。
    """

    import signal
    import time
    from threading import Thread

    import cv2

    if not observers_enabled:
        local_preview = near_preview = False
        capture_dataset = capture_raw_dataset = capture_near_dataset = False
        record_misgrasp = False
        log_dir = None
    log_stream = None
    original_stdout, original_stderr = sys.stdout, sys.stderr
    if observers_enabled:
        log_stream, original_stdout, original_stderr = _begin_time_named_log(
            log_dir, file_prefix=log_file_prefix, line_prefix="",
        )
    camera_pump = None
    camera_start_thread: Thread | None = None
    camera_started = False
    remote_transport = None
    near_field_worker = None
    near_field_selector = None
    preview = None
    d2_telemetry_logger = None
    dataset_capture = None
    raw_dataset_capture = None
    raw_capture_error_reported = None
    capture_error_reported = None
    near_camera_capture = None
    near_detection_worker = None
    launch_gripper_calibration = None
    near_resources = ExitStack()
    misgrasp_recorder = None
    near_capture_error_reported = None
    near_detection_error_reported = None
    preview_error_reported = None
    opponent_remote = None
    opponent_disabled_reason = None
    opponent_disable_reported = False
    next_opponent_report_ns = 0
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    stop_requested = False
    runtime_phase = "assembly"
    previous_opencv_threads = cv2.getNumThreads()

    try:
        # Two camera pipelines share this pool. Four workers increased near
        # latency on Pi 5; two retained main throughput in the paired test.
        cv2.setNumThreads(min(previous_opencv_threads, 2))
        from rescue_vision.app.cluster_breakup import (
            CameraPerceptionPump,
            EncoderTravelTracker,
            GripperPosture,
            RemotePerceptionTransport,
        )
        from rescue_vision.app.manual_capture import build_camera_pipeline
        from rescue_vision.app.gripper_width_sequence import (
            GraspPreparationSession,
            GraspPreparationWorker,
        )
        from rescue_vision.app.near_field_grasp import (
            GraspTargetTracker,
            NearFieldGraspSelector,
        )
        from rescue_vision.geometry.ground_projector import GroundProjector
        from rescue_vision.config import load_runtime_config
        from rescue_vision.communication import (
            RemoteAccessMode,
            RemoteRole,
            TeamColor as RemoteTeamColor,
            UartError,
        )
        from rescue_vision.motion import (
            CarCommandReply,
            CarSystemStatus,
            CommandResult,
            MotionSynchronizationError,
            MotionControlTimingError,
            MotionStallError,
            D2TelemetryLogger,
            GripperKinematics,
        )
        from rescue_vision.perception import PerceptionFrameRenderer, PerceptionSnapshot
        from rescue_vision.mission import SafetySignals

        config = load_runtime_config(config_path)
        if finals_single_pickup:
            config = config.for_finals_single_pickup()
        if right_tip_inner_edge is not None:
            config = replace(config, near_detection=replace(
                config.near_detection, right_tip_inner_edge_enabled=right_tip_inner_edge,
            ))
        if d2_heading_hold is not None:
            config = replace(config, match=replace(
                config.match, safe_zone_d2_final_heading_hold_enabled=d2_heading_hold,
            ))
        if d2_retry is not None:
            config = replace(config, match=replace(
                config.match, safe_zone_d2_retry=replace(config.match.safe_zone_d2_retry, enabled=d2_retry),
            ))
        if team_color is not None:
            config = configure_match_team_color(config, TeamColor(team_color))
        selected_start_area = (
            None
            if start_area is None
            else MatchStartArea.parse(start_area)
        )
        if selected_start_area is not None:
            config = configure_match_start_area(config, selected_start_area)
        if safe_zone_d2:
            sequence, prior = MatchSequence.for_safe_zone_d2(
                config, exit_distance_m=safe_zone_d2_exit_distance_m,
            )
            config = replace(config, match=sequence.config)
            initial_field_position = prior.position
            initial_heading_rad = prior.heading_rad
        elif sequence_factory is not None and config.match.safe_zone_d2_retry.enabled:
            # The standalone grab-transport entry deliberately pushes with its claws open.
            config = replace(config, match=replace(
                config.match, safe_zone_d2_retry=replace(config.match.safe_zone_d2_retry, enabled=False),
            ))
        formal_match = sequence_factory is None and not safe_zone_d2
        if sequence_factory is None:
            sequence_factory = MatchSequence.from_app_config
        if initial_field_position is not None and not isinstance(
            initial_field_position,
            FieldPoint,
        ):
            raise TypeError("initial_field_position must be a FieldPoint or None.")
        effective_initial_heading_rad = (
            config.match.start_pose(config.match.start_area).pose.heading_rad
            if initial_heading_rad is None
            else float(initial_heading_rad)
        )
        if not math.isfinite(effective_initial_heading_rad):
            raise ValueError("initial_heading_rad must be finite when present.")
        effective_initial_position = (
            config.match.start_pose(config.match.start_area).pose.position
            if initial_field_position is None
            else initial_field_position
        )
        initial_position_text = (
            f"({effective_initial_position.x:g},{effective_initial_position.y:g})mm"
        )
        start_area_text = (
            "config"
            if selected_start_area is None
            else selected_start_area.value
        )
        if not config.match.enabled:
            raise RuntimeError("match.enabled must be true.")
        if capture_near_dataset and config.near_camera is None:
            raise RuntimeError("--capture-near-dataset requires YAML near_camera configuration.")
        if config.near_camera is None:
            if near_preview:
                raise RuntimeError("--near-preview requires YAML near_camera configuration.")
            raise RuntimeError("match requires YAML near_camera for cargo and closure observations.")
        near_detector = near_resources.enter_context(config.near_detection.detector(
            near_preview_profile, config.near_camera.image_size, near_empty_reference,
            d2_delivery_check=config.match.safe_zone_d2_retry.enabled,
        ))
        near_model_manifest = config.near_detection.model_manifest_path if config.near_detection.mode == "model" else None
        if observers_enabled:
            print(f"match_near_detection_mode={config.near_detection.mode} model_manifest={near_model_manifest}",
                  flush=True)
        if observers_enabled and config.remote.enabled and (
            config.remote.role is not RemoteRole.SERVER
            or config.remote.access_mode is not RemoteAccessMode.OBSERVE_ONLY
        ):
            raise RuntimeError(
                "Match remote access must be server/observe_only."
            )

        channel = config.uart.build_channel()
        assert channel is not None
        controller = config.motion.build_controller(channel)
        assert controller is not None
        gripper = config.motion.gripper.build_calibration()
        if gripper is None or gripper.transport_angles_deg is None:
            raise RuntimeError(
                "Match requires gripper calibration."
            )
        if not safe_zone_d2:
            sequence = sequence_factory(config)
        if record_misgrasp or capture_near_dataset:
            from rescue_vision.app.misgrasp_recording import MisgraspRecorder

            recording_root = (Path(log_stream.name).with_suffix("") if log_stream is not None and log_stream.name is not None
                              else Path("output") / f"{log_file_prefix}{time.monotonic_ns()}")
            misgrasp_recorder = MisgraspRecorder(recording_root / "misgrasp")
            misgrasp_recorder.start()
            if observers_enabled:
                print(f"misgrasp_record_output={misgrasp_recorder.output_dir}", flush=True)
        if observers_enabled:
            print(
                "config="
                f"path={config_path.resolve()} mode={mode_name} "
                f"start_area={start_area_text} "
                f"start_position_field={initial_position_text} "
                f"start_heading_rad={effective_initial_heading_rad:g} "
                f"team_color={config.world.team_color.value} "
                f"required_transports={config.match.required_transports} "
                "motion_min_wheel_velocity_m_s="
                f"{config.motion.min_wheel_velocity_m_s:g} "
                "green_alignment_min_wheel_velocity_m_s="
                f"{config.match.green_alignment_min_wheel_velocity_m_s:g} "
                "green_alignment_tolerance_mm="
                f"{config.match.green_alignment_tolerance_mm:g} "
                "safe_zone_target_overlap_min_ratio="
                f"{config.match.safe_zone_target_overlap_min_ratio:g} "
                "orange_alignment_tolerance_mm="
                f"{config.match.orange_alignment_tolerance_mm:g} "
                "green_alignment_hysteresis_mm="
                f"{config.match.green_alignment_hysteresis_mm:g} "
                "green_alignment_timeout_ms="
                f"{config.match.green_alignment_timeout_ms:g} "
                "green_alignment_stable_frames="
                f"{config.match.green_alignment_stable_frames} "
                f"green_path_half_width_mm={config.match.green_path_half_width_mm:g} "
                "opportunistic_single_green="
                f"{config.match.opportunistic_single_green_enabled} "
                "opportunistic_single_green_clearance_mm="
                f"{config.match.opportunistic_single_green_clearance_mm:g} "
                f"grasp_field_clearance_mm={config.match.grasp_field_clearance_mm:g} "
                f"grasp_safe_zone_margin_mm={config.match.grasp_safe_zone_margin_mm:g} "
                f"side_grasp_clearance_mm={config.match.side_grasp_clearance_mm:g} "
                f"side_grasp_safe_zone_margin_mm={config.match.side_grasp_safe_zone_margin_mm:g} "
                f"side_grasp_max_field_trim_mm={config.match.side_grasp_max_field_trim_mm:g} "
                f"edge_grasp_retreat_field_clearance_mm={config.match.edge_grasp_retreat_field_clearance_mm:g} "
                f"edge_grasp_retreat_safe_zone_margin_mm={config.match.edge_grasp_retreat_safe_zone_margin_mm:g} "
                "grasp_observed_safe_zone_forward_extension_mm="
                f"{config.match.grasp_observed_safe_zone_forward_extension_mm:g} "
                f"grasp_observed_safe_zone_margin_mm={config.match.grasp_observed_safe_zone_margin_mm:g} "
                "near_field_handoff_range_mm="
                f"{config.near_field_grasp.max_range_mm:g} "
                "near_field_max_targets="
                f"{config.near_field_grasp.max_targets} "
                "near_field_target_final_x_mm="
                f"{config.near_field_grasp.target_final_x_mm:g} "
                "near_field_greedy_target_final_x_mm="
                f"{config.near_field_grasp.greedy_target_final_x_mm:g} "
                "near_field_side_turn_opening_margin_deg="
                f"{config.near_field_grasp.side_turn_opening_margin_deg:g} "
                "near_field_commit_timeout_ms="
                f"{config.near_field_grasp.alignment_timeout_ms:g} "
                "near_field_no_plan_wait_ms="
                f"{config.near_field_grasp.no_plan_wait_ms:g} "
                "near_field_grasp_commit_max_observation_age_ms="
                f"{config.near_field_grasp.grasp_commit_max_observation_age_ms:g} "
                "near_field_stationary_gyro_thresholds_rad_s="
                f"({config.near_field_grasp.stationary_max_gyro_rad_s:g},"
                f"{config.near_field_grasp.stationary_exit_gyro_rad_s:g}) "
                "near_field_stationary_motion_confirm_ms="
                f"{config.near_field_grasp.stationary_motion_confirm_ms:g} "
                "near_field_stationary_encoder_tolerance_counts="
                f"{config.near_field_grasp.stationary_encoder_tolerance_counts} "
                "near_field_stationary_max_telemetry_gap_ms="
                f"{config.near_field_grasp.stationary_max_telemetry_gap_ms:g} "
                "near_field_confirmation_frames="
                f"{config.near_field_grasp.confirmation_frames} "
                "orange_isolation_radius_mm="
                f"{config.near_field_grasp.orange_isolation_radius_mm:g} "
                "transport_corridor_half_width_mm="
                f"{sequence.transport_corridor_half_width_mm:g} "
                "transport_corridor_effective_half_width_mm="
                f"{sequence.transport_corridor_effective_half_width_mm:g} "
                "safe_zone_d1_offset_bounds_mm="
                f"({config.match.safe_zone_calibration_min_offset_mm:g},"
                f"{config.match.safe_zone_calibration_start_offset_mm:g}) "
                f"safe_zone_d2_mm={config.match.safe_zone_open_offset_mm:g} "
                "safe_zone_d2_to_final_acceleration_limits="
                f"({config.match.safe_zone_d2_to_final_max_linear_acceleration_m_s2},"
                f"{config.match.safe_zone_d2_to_final_max_linear_deceleration_m_s2},"
                f"{config.match.safe_zone_d2_to_final_max_angular_acceleration_rad_s2},"
                f"{config.match.safe_zone_d2_to_final_max_angular_deceleration_rad_s2}) "
                f"motion_action_profile={config.motion.action_profile} "
                f"action_settle_time_s={config.match.action_settle_time_s:g} "
                f"close_gripper_spin_angle_rad={config.match.spin_angle_rad:g} "
                f"breakup_confirmation_frames={config.match.breakup_confirmation_frames} "
                f"breakup_forward_distance_m={config.match.breakup_forward_distance_m:g} "
                f"breakup_contact_push_distance_mm={config.match.breakup_contact_push_distance_mm:g} "
                f"breakup_field_half_extent_mm={config.match.breakup_field_half_extent_mm:g} "
                f"breakup_gripper_offset_mm={config.match.breakup_gripper_offset_mm:g}",
                flush=True,
            )
        if observers_enabled:
            print(
                "gripper_config="
                f"open=({gripper.open_left_angle_deg:g},{gripper.open_right_angle_deg:g}) "
                f"transport=({gripper.transport_angles_deg[0]:g},"
                f"{gripper.transport_angles_deg[1]:g}) "
                f"closed=({gripper.closed_left_angle_deg:g},"
                f"{gripper.closed_right_angle_deg:g}) "
                f"max_inward_angle_deg={gripper.max_inward_angle_deg:g} "
                f"full_travel_s={gripper.full_travel_time_s:g}",
                flush=True,
            )

        odometry_calibration = config.motion.odometry.build_calibration()
        if odometry_calibration is None:
            raise RuntimeError("Match requires odometry calibration.")
        encoder_tracker = EncoderTravelTracker(
            odometry_calibration,
            max_wheel_velocity_m_s=config.motion.max_wheel_velocity_m_s,
            max_consecutive_overrun_samples=(
                config.motion.odometry.max_consecutive_overrun_samples
            ),
        )
        pipeline = build_camera_pipeline(config)
        if config.match.d3_delivery.enabled:
            sequence.set_d3_camera_model(pipeline.camera_model)
        if (
            pipeline.ground_projector is None
            or not pipeline.ground_projector.supports_robot_projection
        ):
            raise RuntimeError(
                "Match visual calibration requires a ground mapping "
                "with full physical camera extrinsics."
            )
        full_frame_backend = config.match.full_frame_undistort_backend
        if observers_enabled:
            camera_position_text = ",".join(
                f"{value:.6f}"
                for value in pipeline.ground_projector.camera_position_robot_mm
            )
            print(
                f"ground_mapping=path={config.geometry.ground_mapping_path} "
                f"calibration_id={pipeline.calibration_id} "
                f"camera_position_robot_mm=({camera_position_text})",
                flush=True,
            )
            print("match_inference_input=undistorted_pixel", flush=True)
            print(f"match_full_frame_undistort_backend={full_frame_backend}", flush=True)
        if capture_dataset:
            from rescue_vision.data.match_capture import MatchDatasetCapture

            dataset_capture = MatchDatasetCapture(
                config.match_capture, odometry_calibration,
                keypoint_threshold=config.perception.k0_threshold,
            )
            dataset_capture.start()
            if observers_enabled:
                print(
                    f"match_capture_output={dataset_capture.output_dir} "
                    f"frequency_hz={config.match_capture.frequency_hz:g}", flush=True,
                )
        if capture_raw_dataset:
            from datetime import datetime
            from rescue_vision.data.match_capture import MatchDatasetCapture

            capture_dir = config.match_capture.output_dir
            raw_output_dir = (
                capture_dir.with_name(capture_dir.name + "_raw") if capture_dir is not None
                else Path("data") / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_raw")
            )
            raw_dataset_capture = MatchDatasetCapture(
                replace(config.match_capture, output_dir=raw_output_dir), odometry_calibration,
                keypoint_threshold=config.perception.k0_threshold,
            )
            raw_dataset_capture.start()
            if observers_enabled:
                print(
                    f"match_raw_capture_output={raw_dataset_capture.output_dir} "
                    f"frequency_hz={config.match_capture.frequency_hz:g} "
                    f"csi_port={config.camera.csi_port} image_size={config.camera.image_size} "
                    f"lens_position={config.camera.lens_position} calibration_id={pipeline.calibration_id} "
                    "coordinate_system=raw_pixel", flush=True,
                )
        renderer = PerceptionFrameRenderer(
            lambda: config.build_target_pose_detector(
                ground_projector=pipeline.ground_projector,
            ),
            render_enabled=local_preview,
            report_timing=observers_enabled,
            retain_detection_sample=dataset_capture is not None,
        )
        if config.opponent_remote.enabled:
            try:
                from rescue_vision.perception.opponent_remote import RemoteOpponent, opponent_status_line

                if pipeline.camera_model is None or config.geometry.intrinsics_path is None:
                    raise RuntimeError("opponent_remote requires the calibrated main camera")
                opponent_remote = RemoteOpponent(config.opponent_remote,
                    calibration_path=config.geometry.intrinsics_path, camera_model=pipeline.camera_model,
                    reconnect=False)
                opponent_remote.start()
            except Exception as exc:
                opponent_disabled_reason = f"startup_failed: {exc!r}"
                if opponent_remote is not None:
                    opponent_remote.request_stop()

        def poll_opponent():
            nonlocal opponent_disabled_reason
            if opponent_remote is None or opponent_disabled_reason is not None:
                return None
            state = opponent_remote.poll()
            if state.disabled:
                opponent_disabled_reason = state.reason
                return None
            return state

        def prepare_main_frame(frame: CameraFrame) -> CameraFrame:
            nonlocal opponent_disabled_reason
            prepared = pipeline.prepare(frame)
            if opponent_remote is not None and opponent_disabled_reason is None:
                try:
                    opponent_remote.submit(prepared, rectified=True)
                except Exception as exc:
                    opponent_disabled_reason = f"input_failed: {exc!r}"
                    opponent_remote.request_stop()
            return prepared

        camera_pump = CameraPerceptionPump(
            pipeline.source,
            prepare_main_frame,
            renderer, retain_raw_frame=capture_raw_dataset, report_timing=observers_enabled,
            prepare_context=lambda: pipeline.prepare_context(full_frame_backend),
        )
        if capture_near_dataset or near_detector is not None:
            from datetime import datetime
            from rescue_vision.data.match_capture import MatchDatasetCapture
            from rescue_vision.data.near_camera_capture import NearCameraCapture

            near_camera = config.near_camera
            assert near_camera is not None
            near_source = build_camera_source(near_camera)
            near_dataset = None
            if capture_near_dataset:
                capture_dir = config.match_capture.output_dir
                near_output_dir = (
                    capture_dir.with_name(capture_dir.name + "_near") if capture_dir is not None
                    else Path("data") / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_near")
                )
                near_dataset = MatchDatasetCapture(
                    replace(config.match_capture, output_dir=near_output_dir, frequency_hz=0.5), odometry_calibration,
                    keypoint_threshold=config.perception.k0_threshold,
                    filter_motion=False,
                )
            near_camera_capture = NearCameraCapture(near_source, near_dataset)
            near_camera_capture.start()
            if near_detector is not None:
                from rescue_vision.perception.near_camera_worker import NearCameraWorker
                sequence.near_detection_gate.observe_speed(time.monotonic_ns(), (None, None),
                    config.match.near_detection_max_wheel_speed_m_s)
                near_detection_worker = NearCameraWorker(near_camera_capture.latest_frame, near_detector,
                    sequence.near_detection_gate)
                near_detection_worker.start()
            if near_dataset is not None:
                if observers_enabled:
                    print(
                        f"match_near_capture_output={near_dataset.output_dir} "
                        "frequency_hz=0.5 interval_seconds=2 motion_filter=false "
                        f"csi_port={near_camera.csi_port} coordinate_system=raw_pixel", flush=True,
                    )
            if near_preview:
                if observers_enabled:
                    reference_path = None if near_model_manifest else near_empty_reference or near_detector.config.empty_reference_path
                    print(f"match_near_preview_profile={near_preview_profile} backend={near_camera.backend} csi_port={near_camera.csi_port} sensor_id={near_camera.sensor_id} sensor_mode={near_camera.sensor_mode} "
                          f"empty_reference={reference_path} coordinate_system=raw_pixel", flush=True)
        if local_preview or near_preview:
            preview = _LocalPreview(title=preview_title, near_preview=near_preview)
        if observers_enabled and config.remote.enabled:
            server = config.remote.build_server()
            assert server is not None
            remote_transport = RemotePerceptionTransport(
                server,
                pipeline,
                config,
                jpeg_quality=config.remote.jpeg_quality,
                min_publish_interval_s=config.remote.observer_image_interval_s,
                map_team_color=RemoteTeamColor(config.world.team_color.value),
            )
        latest_status: CarSystemStatus | None = None
        latest_snapshot: PerceptionSnapshot | None = None
        previous_odometry: OdometryImu | None = None
        latest_speed_feedback: tuple[float | None, float | None] = (None, None)
        wheel_feedback = WheelFeedbackWindow(
            2 * math.pi * odometry_calibration.left_wheel_radius_mm / 1000
            / odometry_calibration.encoder_counts_per_revolution,
            2 * math.pi * odometry_calibration.right_wheel_radius_mm / 1000
            / odometry_calibration.encoder_counts_per_revolution,
            round(config.motion.action_profile.max_telemetry_age_s * 1e9),
            gyro_calibration=config.motion.odometry.gyro_calibration,
        )
        heading_tracker = HeadingTracker(
            wheel_feedback.left_m_per_count, wheel_feedback.right_m_per_count,
            controller.limits.wheel_track_m, odometry_calibration.gyro_z_sign,
            config.motion.action_profile.max_telemetry_age_s,
            gyro_calibration=config.motion.odometry.gyro_calibration,
        )
        if observers_enabled:
            print(
                f"match_gyro_calibration=bias_rad_s:{config.motion.odometry.gyro_calibration.bias_rad_s:g} "
                f"noise_std_rad_s:{config.motion.odometry.gyro_calibration.noise_std_rad_s:g} "
                f"gyro_z_sign:{odometry_calibration.gyro_z_sign} source:motion.odometry",
                flush=True,
            )
        collision_detector = CollisionDetector(config.match.collision_recovery,
            max_sample_gap_s=config.motion.action_profile.max_telemetry_age_s)
        contact_monitor = VehicleContactMonitor(
            left_m_per_count=wheel_feedback.left_m_per_count,
            right_m_per_count=wheel_feedback.right_m_per_count,
            wheel_track_m=controller.limits.wheel_track_m,
            gyro_z_sign=odometry_calibration.gyro_z_sign,
            gyro_calibration=config.motion.odometry.gyro_calibration,
            gyro_history_ns=round(2 * config.processing.max_observation_age_ms * 1e6),
        )
        contact_heading = ContactHeadingTracker(odometry_calibration.gyro_z_sign,
                                              config.motion.odometry.gyro_calibration)
        sequence.use_wheel_travel_gyro(contact_monitor.gyro_turn_between)
        contact_lines: tuple[str, ...] = ()
        last_contact_report = None
        last_severe_yaw_report = None
        last_contact_opponent_capture_ns = -1
        last_wheel_travel_report = (None, None)
        gyro_heading_rad = effective_initial_heading_rad
        d2_telemetry_active = False
        process_started_timestamp_ns: int | None = None
        pending_start_request: StartRequest | None = None
        calibration_deadline_ns: int | None = None
        encoder_valid_flags = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID

        def startup_feedback_ready(timestamp_ns: int) -> bool:
            return previous_odometry is wheel_feedback.latest and wheel_feedback.usable(timestamp_ns)

        def startup_feedback_diagnostic(timestamp_ns: int) -> str:
            sample = previous_odometry
            return (
                f"telemetry_sequence={None if sample is None else sample.telemetry_sequence} "
                f"sample_timestamp_us={None if sample is None else sample.sample_timestamp_us} "
                f"sensor_flags={None if sample is None else int(sample.sensor_flags)} "
                f"last_sample_accepted={sample is not None and sample is wheel_feedback.latest} "
                f"{wheel_feedback.diagnostic(timestamp_ns)}"
            )

        def submit_local_preview(
            rendered: CameraFrame | None, *, state_text: str, reason_text: str,
            localization_lines: tuple[str, ...], process_timestamp_ms: float | None = None,
        ) -> None:
            nonlocal stop_requested, preview_error_reported, near_capture_error_reported
            nonlocal next_opponent_report_ns
            opponent_line = None
            if config.opponent_remote.enabled:
                now_ns = time.monotonic_ns()
                opponent_state = poll_opponent()
                opponent_line = (f"opponent=disabled reason={opponent_disabled_reason}" if opponent_state is None
                                 else opponent_status_line(opponent_state, now_ns))
                if opponent_state is not None and observers_enabled and now_ns >= next_opponent_report_ns:
                    print(opponent_line, flush=True)
                    next_opponent_report_ns = now_ns + 2_000_000_000
            if near_camera_capture is not None:
                error = near_camera_capture.worker_error
                if error != near_capture_error_reported:
                    near_capture_error_reported = error
                    if observers_enabled:
                        print("match_near_capture_resumed" if error is None
                              else f"match_near_camera_error={error}", flush=True)
            if preview is None:
                return
            try:
                preview.check_health()
                near_sample = (
                    near_detection_worker.latest() if near_preview and near_detection_worker is not None else None
                )
                if (near_sample is not None
                        and time.monotonic_ns() - near_sample[0].timestamp_ns > config.match.green_max_age_ms * 1e6):
                    near_sample = None
                target_count_lines = None
                if local_preview and rendered is not None:
                    counts = sequence.preview_remaining_target_counts
                    target_count_lines = (
                        f"remaining green={counts[TargetClass.GREEN_SUPPLY]} "
                        f"black={counts[TargetClass.BLACK_CORE]}",
                        f"injured={counts[TargetClass.ORANGE_INJURED]} "
                        f"danger={counts[TargetClass.BLUE_DANGER]}",
                    )
                    if opponent_line is not None:
                        target_count_lines += (opponent_line,)
                preview.submit(
                    rendered if local_preview else None,
                    state_text=state_text, reason_text=reason_text,
                    localization_lines=localization_lines,
                    target_count_lines=target_count_lines,
                    contact_lines=contact_lines,
                    process_timestamp_ms=process_timestamp_ms,
                    near_frame=None if near_sample is None else near_sample[0],
                    near_observation=None if near_sample is None else near_sample[1],
                    near_match_cargo=sequence.carried_target_classes if near_preview else None,
                )
                stop_requested = stop_requested or preview.user_requested_stop
            except Exception as exc:
                error = repr(exc)
                if error != preview_error_reported:
                    preview_error_reported = error
                    if observers_enabled:
                        print(f"match_local_preview_error={error}", flush=True)

        def ensure_near_field_worker() -> None:
            nonlocal near_field_worker, near_field_selector
            if near_field_worker is not None:
                return
            if not sequence.near_field_enabled:
                return
            if not isinstance(pipeline.ground_projector, GroundProjector):
                raise RuntimeError(
                    "Near-field match requires a GroundProjector instance."
                )
            selector = NearFieldGraspSelector(
                config.near_field_grasp,
                pipeline.ground_projector,
                GripperKinematics(max_inward_angle_deg=gripper.max_inward_angle_deg),
            target_geometry=config.perception.target_ground_geometry,
                open_servo_angles_deg=(
                    gripper.open_left_angle_deg,
                    gripper.open_right_angle_deg,
                ),
                closed_servo_angles_deg=(
                    gripper.closed_left_angle_deg,
                    gripper.closed_right_angle_deg,
                ),
            )
            target_tracker = GraspTargetTracker(
                config.tracking.build_tracker(),
                pipeline.ground_projector,
                config.near_field_grasp,
                max_relative_speed_mm_s=(
                    config.motion.max_wheel_velocity_m_s * 1000.0
                    + config.match.green_alignment_max_angular_velocity_rad_s
                    * config.near_field_grasp.max_range_mm
                ),
            )

            def log_near_field_diagnostics(diagnostics) -> None:
                for item in diagnostics:
                    if observers_enabled:
                        print(item.as_log_line(), flush=True)

            near_field_worker = GraspPreparationWorker(
                GraspPreparationSession(target_tracker, selector),
                selector,
                diagnostics_callback=log_near_field_diagnostics if observers_enabled else None,
            )
            near_field_selector = selector
            near_field_worker.__enter__()
            sequence.configure_side_grasp(selector)

        def preview_heading_rad() -> float:
            calibrated = sequence.estimated_field_heading_rad
            return gyro_heading_rad if calibrated is None else calibrated

        def request_stop(_signum: int, _frame: object) -> None:
            nonlocal stop_requested
            stop_requested = True

        def process_timestamp_ms(timestamp_ns: int) -> float | None:
            started = process_started_timestamp_ns
            if started is None:
                return None
            return max(0.0, (timestamp_ns - started) / 1_000_000.0)

        def frame_process_timestamp_ms(frame: CameraFrame | None) -> float | None:
            if frame is None:
                return None
            return process_timestamp_ms(frame.timestamp_ns)

        def update_contact_observer(now_ns: int) -> None:
            nonlocal last_contact_report, last_contact_opponent_capture_ns, contact_lines
            event = contact_monitor.latest(now_ns)
            if event is None:
                contact_lines = ()
                return
            opponent = poll_opponent() if event.opponent_capture_ns is None else None
            if opponent is not None and opponent.available:
                observation = opponent.observation
                if observation.captured_timestamp_ns > last_contact_opponent_capture_ns:
                    last_contact_opponent_capture_ns = observation.captured_timestamp_ns
                    radius_mm = config.opponent_remote.opponent_radius_mm
                    reach_mm = max(config.match.robot_footprint_radius_mm, config.match.breakup_gripper_offset_mm)
                    clearance_mm = radius_mm + reach_mm + config.match.safety_margin_mm
                    candidates = projected_candidates(
                        observation, pipeline.ground_projector, config.camera.image_size, radius_mm,
                    )
                    if any(math.hypot(point.x, point.y) <= clearance_mm for point, _ in candidates):
                        contact_monitor.observe_near_opponent(
                            captured_ns=observation.captured_timestamp_ns,
                            published_ns=observation.published_timestamp_ns,
                        )
                        event = contact_monitor.latest(now_ns)
                        assert event is not None
            contact_lines = event.preview_lines() if local_preview else ()
            report = event.event_ns, event.level, event.yaw is not None, event.blockage is not None
            if report != last_contact_report:
                last_contact_report = report
                print(f"match_contact {event.diagnostic()} state={sequence.state.value}"
                      f" route_phase={sequence.safe_zone_route_phase}"
                      f" process_timestamp_ms={process_timestamp_ms(event.event_ns)} observed_ns={now_ns}", flush=True)

        def update_d2_telemetry_phase(
            decision: MatchDecision,
            timestamp_ns: int,
        ) -> None:
            nonlocal d2_telemetry_active
            logger = d2_telemetry_logger
            if logger is None:
                return
            if (
                not d2_telemetry_active
                and decision.state is MatchState.TRANSPORT_RELEASE
                and decision.reason.startswith("safe_zone_d2_")
            ):
                logger.begin_phase(
                    timestamp_ns=timestamp_ns,
                    state=decision.state.value,
                    route_phase=sequence.safe_zone_route_phase,
                    reason=decision.reason,
                )
                d2_telemetry_active = True
                if observers_enabled:
                    print(
                        "d2_telemetry_phase=started "
                        f"state={decision.state.value} "
                        f"route_phase={sequence.safe_zone_route_phase} "
                        f"reason={decision.reason}",
                        flush=True,
                    )
                return
            if not d2_telemetry_active:
                return
            if (
                decision.reason.startswith(
                    "safe_zone_reached_transport_endpoint_"
                )
                or decision.state is MatchState.TERMINAL_STOP
            ):
                logger.end_phase(
                    timestamp_ns=timestamp_ns,
                    state=decision.state.value,
                    route_phase=sequence.safe_zone_route_phase,
                    reason=decision.reason,
                )
                d2_telemetry_active = False
                if observers_enabled:
                    print(
                        "d2_telemetry_phase=finished "
                        f"state={decision.state.value} "
                        f"route_phase={sequence.safe_zone_route_phase} "
                        f"reason={decision.reason}",
                        flush=True,
                    )

        def consume(message: object) -> None:
            nonlocal latest_status, previous_odometry
            nonlocal latest_speed_feedback, gyro_heading_rad
            nonlocal pending_start_request
            if isinstance(message, StartRequest):
                if process_started_timestamp_ns is None:
                    if pending_start_request is None:
                        pending_start_request = message
                    action = "pending"
                else:
                    action = "ignored_already_started"
                if observers_enabled:
                    print(
                        f"START_REQUEST sequence={message.request_sequence} action={action} "
                        f"received_timestamp_ns={message.received_timestamp_ns}",
                        flush=True,
                    )
            elif isinstance(message, OdometryImu):
                if dataset_capture is not None:
                    dataset_capture.observe_motion(message)
                if raw_dataset_capture is not None:
                    raw_dataset_capture.observe_motion(message)
                if near_camera_capture is not None and near_camera_capture.dataset is not None:
                    near_camera_capture.dataset.observe_motion(message)
                if d2_telemetry_logger is not None:
                    d2_telemetry_logger.record_odometry(
                        message,
                        active=d2_telemetry_active,
                        state=sequence.state.value,
                        route_phase=sequence.safe_zone_route_phase,
                        target_wheel_speeds_m_s=controller.target_wheel_speeds_m_s,
                        commanded_wheel_speeds_m_s=(
                            controller.commanded_wheel_speeds_m_s
                        ),
                    )
                sequence.observe_grasp_motion(message)
                if process_started_timestamp_ns is None:
                    last_accepted = wheel_feedback.latest
                    previous_odometry = message
                    if (last_accepted is not None
                            and message.sample_timestamp_us < last_accepted.sample_timestamp_us):
                        raise RuntimeError(
                            "Startup odometry sample timestamp moved backwards: "
                            f"{last_accepted.sample_timestamp_us} -> {message.sample_timestamp_us} us "
                            f"(telemetry_sequence={message.telemetry_sequence})."
                        )
                    if (message.sensor_flags & SensorFlags.SAMPLE_OVERRUN
                            or message.sensor_flags & encoder_valid_flags != encoder_valid_flags
                            or (last_accepted is not None
                                and message.sample_timestamp_us == last_accepted.sample_timestamp_us)):
                        # A rejected packet must not refresh wheel or IMU feedback.
                        return
                # Overrun packets can repeat the device clock and carry
                # mismatched counts. Keep the last usable feedback until it
                # expires, while stationary and collision see the raw fault.
                if not message.sensor_flags & SensorFlags.SAMPLE_OVERRUN:
                    encoder_tracker.submit(message)
                    wheel_feedback.observe(message)
                    latest_speed_feedback = wheel_feedback.speeds_m_s
                collision = collision_detector.observe(message,
                    commanded_speeds_m_s=controller.commanded_wheel_speeds_m_s,
                    target_speeds_m_s=controller.target_wheel_speeds_m_s,
                    measured_speeds_m_s=latest_speed_feedback,
                    enabled=sequence.collision_detection_enabled and controller.motion_synchronized
                        and not controller.emergency_stop_latched)
                if collision is not None:
                    sequence.observe_collision(collision)
                sequence.near_detection_gate.observe_speed(message.received_timestamp_ns,
                    latest_speed_feedback if wheel_feedback.usable(message.received_timestamp_ns) else (None, None),
                    config.match.near_detection_max_wheel_speed_m_s)
                contact_enabled = process_started_timestamp_ns is not None and not sequence.collision_ramp_exempt
                yaw = None
                if process_started_timestamp_ns is not None:
                    yaw = contact_monitor.observe(message, blockage=collision, enabled=contact_enabled)
                    if yaw is not None:
                        sequence.observe_wheel_travel_yaw(message.received_timestamp_ns, start_ns=yaw.start_ns)
                increment = _observe_match_heading(
                    sequence, heading_tracker, contact_heading, message, yaw, contact_enabled=contact_enabled,
                )
                gyro_heading_rad += increment.delta_rad
                if process_started_timestamp_ns is not None:
                    sequence.observe_contact_heading(message, gyro_heading_rad, increment)
                if increment.requires_visual_correction:
                    if observers_enabled:
                        print(f"match_heading_recovery source={increment.source} "
                              f"sample_gap_s={increment.elapsed_s:.6f} "
                              f"recovered_yaw_deg={math.degrees(increment.delta_rad):.3f} "
                              "requires_visual_correction=True "
                              f"discarded_for_final_push={sequence.safe_zone_final_feedback_gap_ns is not None}",
                              flush=True)
                previous_odometry = message
            elif isinstance(message, CarSystemStatus):
                latest_status = message

        def recover_startup_uart(error: UartError) -> None:
            """重开串口并重新同步一次启动期写超时。"""

            if not _is_serial_write_timeout(error):
                raise error
            for attempt in range(1, _STARTUP_UART_RECOVERY_ATTEMPTS + 1):
                if observers_enabled:
                    print(
                        "uart_startup_recovery="
                        f"attempt_{attempt}/{_STARTUP_UART_RECOVERY_ATTEMPTS} "
                        f"reason={type(error).__name__}: {error}",
                        flush=True,
                    )
                try:
                    # 写超时后不复用当前 fd；关闭后台读线程并重开串口，
                    # 再以 SOFT_BRAKE + ACK 重新建立运动同步。
                    channel.stop()
                    time.sleep(_STARTUP_UART_RECOVERY_DELAY_S)
                    channel.start()
                    controller.synchronize(
                        timeout_s=config.motion.synchronization_timeout_s,
                        on_message=consume,
                    )
                except Exception as recovery_error:
                    add_exception_note(
                        error,
                        "startup UART recovery "
                        f"attempt {attempt} failed: {type(recovery_error).__name__}: "
                        f"{recovery_error}",
                    )
                    continue
                if observers_enabled:
                    print(
                        f"uart_startup_recovery=success attempt={attempt}",
                        flush=True,
                    )
                return
            raise error

        def service_uart_during_startup() -> None:
            try:
                controller.update(now_ns=time.monotonic_ns())
            except UartError as error:
                recover_startup_uart(error)
            for message in controller.drain_messages():
                consume(message)
            if controller.emergency_stop_latched or (
                latest_status is not None and latest_status.emergency_stop_latched
            ):
                raise RuntimeError("STM32 emergency stop is latched during startup.")

        def service_launch_gripper_calibration(now_ns: int) -> None:
            nonlocal launch_gripper_calibration
            calibration = launch_gripper_calibration
            if calibration is None or (calibration_deadline_ns is not None and now_ns >= calibration_deadline_ns):
                return
            assert near_camera_capture is not None and near_detection_worker is not None
            old_reason = calibration.reason
            near_sample = near_detection_worker.latest()
            detector = calibration.poll(
                now_ns,
                stationary_since_ns=sequence.grasp_stationary_since_ns(now_ns),
                telemetry_ns=0 if previous_odometry is None else previous_odometry.received_timestamp_ns,
                frame=near_camera_capture.latest_frame(),
                observation=None if near_sample is None else near_sample[1],
            )
            if detector is not None:
                near_detection_worker.replace_detector(detector)
                calibration.close()
                launch_gripper_calibration = None
            if observers_enabled and calibration.finished and old_reason != calibration.reason:
                status = "applied" if detector is not None else "fallback"
                print(f"match_gripper_calibration={status} "
                      + calibration.diagnostic(time.monotonic_ns(), calibration_deadline_ns), flush=True)

        def apply_motion_acceleration_limits() -> None:
            # Do not let the old 300 ms zero-count guard preempt a collision
            # window that includes motor startup grace. It still owns low
            # wheel speeds below the new detector's command threshold.
            commanded = controller.commanded_wheel_speeds_m_s
            collision_owns_stall = (sequence.collision_detection_enabled and all(
                abs(speed) >= config.match.collision_recovery.min_command_speed_m_s
                for speed in commanded
                if abs(speed) >= config.motion.stall_guard_min_command_speed_m_s))
            controller.encoder_stall_guard_suspended = (
                sequence.collision_ramp_exempt or sequence.state is MatchState.COLLISION_RETREAT
                or collision_owns_stall)
            overrides = sequence.motion_acceleration_limits
            controller.set_acceleration_limits(
                linear_acceleration_m_s2=(
                    None if overrides is None
                    else overrides.linear_acceleration_m_s2
                ),
                linear_deceleration_m_s2=(
                    None if overrides is None
                    else overrides.linear_deceleration_m_s2
                ),
                angular_acceleration_rad_s2=(
                    None if overrides is None
                    else overrides.angular_acceleration_rad_s2
                ),
                angular_deceleration_rad_s2=(
                    None if overrides is None
                    else overrides.angular_deceleration_rad_s2
                ),
            )
            controller.set_wheel_acceleration_limits(sequence.wheel_acceleration_limits)

        class _MotionChannelContext:
            def __enter__(self):
                channel.start()
                return channel

            def __exit__(self, exc_type, exc_value, traceback):
                error = exc_value
                for name, cleanup in (
                    ("soft_brake", controller.soft_brake),
                    ("uart_stop", channel.stop),
                ):
                    try:
                        cleanup()
                    except BaseException as cleanup_error:
                        if error is None:
                            error = cleanup_error
                        else:
                            add_exception_note(
                                error, f"{name} also failed: {cleanup_error!r}"
                            )
                if exc_value is None and error is not None:
                    raise error
                return False

        signal.signal(signal.SIGTERM, request_stop)
        if log_dir is not None:
            telemetry_path = log_dir / (
                f"{log_file_prefix}d2_safe_zone_telemetry_"
                f"{time.strftime('%Y%m%d_%H%M%S')}_{time.monotonic_ns()}.jsonl"
            )
            d2_telemetry_logger = D2TelemetryLogger(
                telemetry_path,
                odometry_calibration,
            )
            d2_telemetry_logger.start(timestamp_ns=time.monotonic_ns())
            if observers_enabled:
                print(
                    "d2_telemetry_log="
                    f"{d2_telemetry_logger.path} sampling=every_odometry_imu "
                    "target_period_ms=10 writer=background_bounded_queue",
                    flush=True,
                )
        else:
            if observers_enabled:
                print("d2_telemetry_log=disabled", flush=True)
        try:
            if remote_transport is not None:
                remote_transport.start()
            runtime_phase = "uart_open"
            with _MotionChannelContext():
                runtime_phase = "camera_start"
                camera_start_thread = camera_pump.start_in_background()
                if preview is not None:
                    preview.start()
                runtime_phase = "uart_synchronize"
                sync_deadline_ns = time.monotonic_ns() + 5_000_000_000
                sync_attempt = 0
                while True:
                    sync_attempt += 1
                    try:
                        controller.synchronize(
                            timeout_s=config.motion.synchronization_timeout_s,
                            on_message=consume,
                        )
                        break
                    except UartError as error:
                        recover_startup_uart(error)
                        break
                    except MotionSynchronizationError as exc:
                        if observers_enabled:
                            print(
                                f"uart_sync_attempt={sync_attempt} error={exc} "
                                f"deadline_ns={sync_deadline_ns}",
                                flush=True,
                            )
                        if latest_status is not None and latest_status.emergency_stop_latched:
                            raise RuntimeError(
                                "STM32 emergency stop is latched during startup."
                            )
                        if time.monotonic_ns() >= sync_deadline_ns:
                            raise
                        time.sleep(0.02)
                startup_closed_angles = None
                startup_gripper_ready_ns: int | None = None
                if formal_match:
                    runtime_phase = "startup_gripper_close"
                    service_uart_during_startup()
                    startup_closed_angles = (gripper.closed_left_angle_deg, gripper.closed_right_angle_deg)
                    try:
                        controller.set_gripper_angles(*startup_closed_angles)
                    except UartError as error:
                        recover_startup_uart(error)
                        service_uart_during_startup()
                        controller.set_gripper_angles(*startup_closed_angles)
                    startup_gripper_ready_ns = (
                        time.monotonic_ns() + round(gripper.full_travel_time_s * 1e9)
                    )
                    if observers_enabled:
                        print(
                            f"gripper_command=posture=closed left={startup_closed_angles[0]:g} "
                            f"right={startup_closed_angles[1]:g} phase=startup "
                            f"closed_after_ns={startup_gripper_ready_ns}",
                            flush=True,
                        )
                    if config.near_detection.startup_gripper_calibration:
                        launch_gripper_calibration = LaunchGripperCalibration(
                            near_detector,
                            closed_after_ns=startup_gripper_ready_ns,
                            max_frame_age_ns=round(config.processing.max_observation_age_ms * 1e6),
                        )
                runtime_phase = "camera_wait"
                camera_pump.wait_until_started(
                    camera_start_thread,
                    on_wait=service_uart_during_startup,
                )
                camera_started = True
                try:
                    controller.query_state()
                except UartError as error:
                    recover_startup_uart(error)
                runtime_phase = "first_perception"
                while latest_snapshot is None and not stop_requested:
                    service_uart_during_startup()
                    service_launch_gripper_calibration(time.monotonic_ns())
                    camera_pump.check_health()
                    latest_snapshot = renderer.latest_fresh_snapshot(
                        time.monotonic_ns(),
                        config.processing.max_observation_age_ms,
                    )
                    time.sleep(0.005)
                if latest_snapshot is None:
                    raise RuntimeError("No fresh perception snapshot before start.")
                runtime_phase = "preflight"
                preflight_deadline_ns = time.monotonic_ns() + _PREFLIGHT_RETRY_WINDOW_NS
                while True:
                    checks = MatchPreflight(
                        telemetry_fresh=startup_feedback_ready(time.monotonic_ns()),
                        controller_status_received=latest_status is not None,
                        emergency_stop_clear=not (
                            latest_status is not None
                            and latest_status.emergency_stop_latched
                        ),
                        zero_speed_command_accepted=controller.motion_synchronized,
                        camera_observation_fresh=True,
                        ground_mapping_enabled=config.geometry.ground_mapping_enabled,
                    )
                    if checks.ready or not checks.emergency_stop_clear:
                        break
                    if time.monotonic_ns() >= preflight_deadline_ns:
                        break
                    service_uart_during_startup()
                    service_launch_gripper_calibration(time.monotonic_ns())
                    time.sleep(0.005)
                if observers_enabled:
                    print(
                        f"preflight_checks failed={checks.failed_checks} "
                        f"watchdog_timeout_ms={None if latest_status is None else latest_status.watchdog_timeout_ms} "
                        f"last_motion_command_age_ms={None if latest_status is None else latest_status.last_motion_command_age_ms} "
                        f"invalid_received_frames={controller.invalid_received_frames} "
                        f"{startup_feedback_diagnostic(time.monotonic_ns())}",
                        flush=True,
                    )
                preflight = sequence.preflight(time.monotonic_ns(), checks)
                if preflight.state is MatchState.TERMINAL_STOP:
                    raise RuntimeError(preflight.reason)

                runtime_phase = "start_gate"
                start_gate_observer_errors: set[str] = set()
                feedback_deadline_ns = time.monotonic_ns() + _PREFLIGHT_RETRY_WINDOW_NS
                feedback_wait_reported = False

                def release_ready(timestamp_ns: int) -> bool:
                    nonlocal feedback_wait_reported, calibration_deadline_ns
                    if startup_feedback_ready(timestamp_ns):
                        gripper_ready = (
                            startup_gripper_ready_ns is None
                            or timestamp_ns >= startup_gripper_ready_ns
                        )
                        calibration = launch_gripper_calibration
                        if calibration is None or calibration.finished:
                            return gripper_ready
                        if calibration_deadline_ns is None:
                            calibration_deadline_ns = timestamp_ns + calibration.START_WAIT_NS
                            if observers_enabled:
                                print(f"match_gripper_calibration=waiting "
                                      f"{calibration.diagnostic(timestamp_ns, calibration_deadline_ns)} "
                                      f"{startup_feedback_diagnostic(timestamp_ns)}", flush=True)
                        if timestamp_ns < calibration_deadline_ns or not gripper_ready:
                            return False
                        if observers_enabled:
                            print(f"match_gripper_calibration=fallback cause=deadline_reached "
                                  f"{calibration.diagnostic(timestamp_ns, calibration_deadline_ns)} "
                                  f"{startup_feedback_diagnostic(timestamp_ns)}", flush=True)
                        return True
                    if observers_enabled and not feedback_wait_reported:
                        print(
                            "start_gate=waiting_for_motion_feedback "
                            f"{startup_feedback_diagnostic(timestamp_ns)} "
                            f"deadline_ns={feedback_deadline_ns}",
                            flush=True,
                        )
                        feedback_wait_reported = True
                    return False

                def service_start_gate() -> None:
                    nonlocal latest_snapshot, stop_requested, feedback_deadline_ns

                    now_ns = time.monotonic_ns()
                    apply_motion_acceleration_limits()
                    try:
                        controller.update(now_ns=now_ns)
                    except UartError as error:
                        recover_startup_uart(error)
                    for message in controller.drain_messages():
                        consume(message)
                    if (
                        latest_status is not None
                        and latest_status.emergency_stop_latched
                    ):
                        raise RuntimeError(
                            "STM32 emergency stop was latched while waiting to start."
                        )
                    if not controller.motion_synchronized:
                        raise RuntimeError(
                            "STM32 motion synchronization was lost while waiting to start."
                        )
                    camera_pump.check_health()
                    feedback_now_ns = time.monotonic_ns()
                    if startup_feedback_ready(feedback_now_ns):
                        feedback_deadline_ns = feedback_now_ns + _PREFLIGHT_RETRY_WINDOW_NS
                    elif feedback_now_ns >= feedback_deadline_ns:
                        raise RuntimeError(
                            "STM32 motion feedback did not recover while waiting to start: "
                            f"{startup_feedback_diagnostic(feedback_now_ns)}."
                        )
                    service_launch_gripper_calibration(feedback_now_ns)
                    if observers_enabled:
                        _update_match_render_demand(
                            renderer, local_preview=local_preview,
                            remote_transport=remote_transport,
                        )
                    fresh_snapshot = renderer.latest_fresh_snapshot(
                        now_ns,
                        config.processing.max_observation_age_ms,
                    )
                    if fresh_snapshot is not None:
                        latest_snapshot = fresh_snapshot
                    rendered = renderer.latest() if observers_enabled else None
                    if preview is not None:
                        submit_local_preview(
                            rendered,
                            state_text=sequence.state.value,
                            reason_text="ready_press_pa11_or_enter",
                            localization_lines=_format_match_preview_localization(
                                sequence, preview_heading_rad()
                            ),
                        )
                    if remote_transport is not None:
                        try:
                            _publish_remote_match_state(
                                remote_transport,
                                pose=None,
                                timestamp_ns=now_ns,
                                rendered=rendered,
                            )
                        except Exception as exc:
                            error = f"remote_observer:{exc}"
                            if "remote_observer" not in start_gate_observer_errors:
                                start_gate_observer_errors.add("remote_observer")
                                if observers_enabled:
                                    print(f"start_gate_side_path_error={error}", flush=True)

                def take_start_request() -> int | None:
                    nonlocal pending_start_request
                    request = pending_start_request
                    pending_start_request = None
                    return None if request is None else request.request_sequence

                process_started_timestamp_ns = _wait_for_start_request(
                    service=service_start_gate,
                    should_stop=lambda: stop_requested,
                    start_request=take_start_request,
                    release_ready=release_ready,
                    report=observers_enabled,
                )
                if launch_gripper_calibration is not None:
                    launch_gripper_calibration.close()
                    launch_gripper_calibration = None
                if process_started_timestamp_ns is None:
                    return
                latest_snapshot = renderer.latest_fresh_snapshot(
                    process_started_timestamp_ns,
                    config.processing.max_observation_age_ms,
                )
                if latest_snapshot is None:
                    raise RuntimeError(
                        "No fresh perception snapshot when start was requested."
                    )
                heading_before_start_anchor_rad = gyro_heading_rad
                gyro_heading_rad = effective_initial_heading_rad
                heading_reset_rad = normalize_angle(
                    gyro_heading_rad - heading_before_start_anchor_rad
                )
                if observers_enabled:
                    print(
                        "start_pose_anchor="
                        f"heading_before_rad={heading_before_start_anchor_rad:.6f} "
                        f"heading_after_rad={gyro_heading_rad:.6f} "
                        f"heading_reset_rad={heading_reset_rad:.6f} "
                        f"cumulative_distance_m={encoder_tracker.distance_m:.6f}",
                        flush=True,
                    )
                sequence.start(process_started_timestamp_ns)
                runtime_phase = "control"
                if d2_telemetry_logger is not None:
                    d2_telemetry_logger.set_process_start_timestamp_ns(
                        process_started_timestamp_ns
                    )
                last_gripper_angles = startup_closed_angles
                braking = False
                near_field_worker_session_id: int | None = None
                near_field_last_error: str | None = None
                near_field_last_failure_reported: str | None = None
                breakup_last_failure_reported: str | None = None
                last_state: MatchState | None = None
                last_opening_phase: str | None = None
                preview_state_text = sequence.state.value
                preview_reason_text = "started"
                next_progress_ns = 0
                next_observer_render_ns = 0
                planning_capture_ns = -1
                last_control_tick_ns: int | None = None
                control_period_ms: list[float] = []
                next_control_timing_report_ns = time.monotonic_ns() + 2_000_000_000
                recent_rendered_frames = {}
                control_error_reported: str | None = None
                motion_hold_reason: str | None = None
                stall_retry_ns: int | None = None
                next_sync_retry_ns: int | None = None
                while not stop_requested:
                    control_phase = "motion_update"
                    try:
                        now_ns = time.monotonic_ns()
                        if observers_enabled and last_control_tick_ns is not None:
                            control_period_ms.append(
                                (now_ns - last_control_tick_ns) / 1_000_000.0
                            )
                        last_control_tick_ns = now_ns
                        apply_motion_acceleration_limits()
                        control_phase = "uart"
                        branch_error: str | None = None
                        try:
                            for message in controller.drain_messages():
                                if (
                                    isinstance(message, CarCommandReply)
                                    and message.result is not CommandResult.ACCEPTED
                                ):
                                    if observers_enabled:
                                        print(
                                            f"stm32_rejected={message.command_type.name.lower()}:"
                                            f"{message.result.name.lower()}",
                                            flush=True,
                                        )
                                    continue
                                consume(message)
                        except MotionStallError:
                            raise
                        except Exception as exc:
                            branch_error = f"uart_consumer:{exc}"
                        # Consume queued replies before judging ACK age. A
                        # delayed control tick must not brake a replied command.
                        control_phase = "motion_update"
                        now_ns = time.monotonic_ns()
                        if sequence.safe_zone_final_push_active:
                            if (sequence.safe_zone_final_feedback_gap_ns is None
                                    and not wheel_feedback.usable(now_ns)):
                                sequence.observe_heading_gap(now_ns)
                            if sequence.safe_zone_final_feedback_gap_ns is not None and not braking:
                                controller.soft_brake()
                                braking = True
                                if observers_enabled:
                                    print("match_final_push_feedback_gap "
                                          f"feedback_gap_ns={sequence.safe_zone_final_feedback_gap_ns} "
                                          f"brake_timestamp_ns={now_ns} "
                                          f"{wheel_feedback.diagnostic(now_ns)}", flush=True)
                        controller.update(now_ns=now_ns)
                        control_phase = "observation"
                        if observers_enabled:
                            try:
                                update_contact_observer(now_ns)
                            except Exception as exc:
                                branch_error = branch_error or f"contact_observer:{exc!r}"
                        try:
                            camera_pump.check_health()
                            if observers_enabled:
                                _update_match_render_demand(
                                    renderer, local_preview=local_preview,
                                    remote_transport=remote_transport,
                                )
                        except Exception as exc:
                            branch_error = branch_error or f"side_path:{exc}"
                        fresh_snapshot = None
                        try:
                            fresh_snapshot = renderer.latest_snapshot()
                        except Exception as exc:
                            branch_error = branch_error or f"perception_renderer:{exc}"
                        latest_snapshot = fresh_snapshot
                        if raw_dataset_capture is not None:
                            try:
                                raw_frame = camera_pump.latest_raw_frame()
                                if raw_frame is not None and raw_frame.timestamp_ns >= process_started_timestamp_ns:
                                    raw_dataset_capture.submit(raw_frame)
                            except Exception as exc:
                                raw_dataset_capture.worker_error = repr(exc)
                            if (raw_dataset_capture.worker_error is not None
                                    and raw_dataset_capture.worker_error != raw_capture_error_reported):
                                raw_capture_error_reported = raw_dataset_capture.worker_error
                                if observers_enabled:
                                    print(f"match_raw_capture_error={raw_capture_error_reported}", flush=True)
                        if dataset_capture is not None:
                            try:
                                sample = renderer.latest_detection_sample()
                                if sample is not None:
                                    dataset_capture.submit(*sample)
                            except Exception as exc:
                                dataset_capture.worker_error = repr(exc)
                            if (dataset_capture.worker_error is not None
                                    and dataset_capture.worker_error != capture_error_reported):
                                capture_error_reported = dataset_capture.worker_error
                                if observers_enabled:
                                    print(f"match_capture_error={capture_error_reported}", flush=True)
                        if near_camera_capture is not None:
                            if capture_near_dataset:
                                try:
                                    near_camera_capture.poll(started_timestamp_ns=process_started_timestamp_ns)
                                except Exception as exc:
                                    near_camera_capture.dataset.worker_error = repr(exc)
                            near_error = near_camera_capture.worker_error
                            if near_error != near_capture_error_reported:
                                near_capture_error_reported = near_error
                                if observers_enabled:
                                    print("match_near_capture_resumed" if near_error is None
                                          else f"match_near_capture_error={near_error}", flush=True)
                        try:
                            rendered = renderer.latest() if observers_enabled else None
                        except Exception as exc:
                            rendered = None
                            branch_error = branch_error or f"perception_renderer:{exc}"
                        if rendered is not None:
                            recent_rendered_frames[rendered.timestamp_ns] = rendered
                            while len(recent_rendered_frames) > 8:
                                recent_rendered_frames.pop(next(iter(recent_rendered_frames)))
                        if preview is not None:
                            submit_local_preview(
                                rendered,
                                state_text=preview_state_text,
                                reason_text=preview_reason_text,
                                localization_lines=_format_match_preview_localization(
                                    sequence, preview_heading_rad()
                                ),
                                process_timestamp_ms=frame_process_timestamp_ms(rendered),
                            )
                        if branch_error is not None:
                            preview_reason_text = branch_error
                            if preview is not None:
                                submit_local_preview(
                                    rendered,
                                    state_text=preview_state_text,
                                    reason_text=preview_reason_text,
                                    localization_lines=_format_match_preview_localization(
                                        sequence, preview_heading_rad()
                                    ),
                                    process_timestamp_ms=frame_process_timestamp_ms(rendered),
                                )
                        safety = SafetySignals.nominal(now_ns)
                        if stop_requested:
                            safety = SafetySignals(
                                last_motion_timestamp_ns=now_ns,
                                external_stop_requested=True,
                            )
                        near_field_preparation = None
                        near_field_path_clear = None
                        if (
                            sequence.near_field_enabled and (
                                sequence.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
                                or sequence.breakup_observing
                                or (sequence.state in {MatchState.SEARCH_CLUSTER, MatchState.TRANSPORT_ALIGN_GREEN}
                                    and isinstance(pipeline.ground_projector, GroundProjector)
                                    and latest_snapshot is not None and latest_snapshot.observations)
                            )
                        ):
                            ensure_near_field_worker()
                        if (
                            near_field_worker is not None
                            and (sequence.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP or sequence.breakup_observing)
                        ):
                            session_id = sequence.near_field_session_id
                            if near_field_worker_session_id != session_id:
                                near_field_worker.begin(session_id)
                                near_field_worker_session_id = session_id
                                planning_capture_ns = -1
                            observation_window_open = (
                                sequence.near_field_observation_window_open(now_ns)
                            )
                            if (
                                latest_snapshot is not None
                                and latest_snapshot.capture_timestamp_ns > planning_capture_ns
                                and observation_window_open
                                and sequence.grasp_scene_capture_valid(latest_snapshot, now_ns)
                                and sequence.near_field_active_plan is None
                            ):
                                planning_snapshot = latest_snapshot
                                accepted = near_field_worker.submit(
                                    planning_snapshot,
                                    excluded_observation_indices=sequence.grasp_excluded_observation_indices(planning_snapshot),
                                    session_id=session_id,
                                    policy=sequence.near_field_policy,
                                    locked_ids=sequence.near_field_locked_ids,
                                    handoff_prior=sequence.near_field_handoff_prior,
                                    require_handoff=(sequence.grasp_task is not None
                                                     and sequence.grasp_task.side_grasp is not None),
                                    recovery_context=sequence.grasp_recovery_context(planning_snapshot),
                                    capture_pose=sequence.grasp_capture_pose(planning_snapshot.capture_timestamp_ns),
                                    stationary_since_ns=sequence.grasp_stationary_since_ns(now_ns),
                                )
                                if accepted:
                                    planning_capture_ns = planning_snapshot.capture_timestamp_ns
                                    sequence.record_grasp_planning_submission(planning_snapshot, now_ns)
                            sequence.grasp_planning_pending = near_field_worker.pending(session_id)
                            # Read pending first: if completion clears it between
                            # reads, latest must include the published result.
                            near_field_preparation = near_field_worker.latest(session_id)
                            near_field_selection = (
                                None
                                if near_field_preparation is None
                                else near_field_preparation.selection
                            )
                            if (
                                near_field_preparation is not None
                                and near_field_selection is not None
                                and near_field_selection.plan is not None
                            ):
                                near_field_path_clear = sequence.near_field_plan_path_clear(
                                    near_field_selection.plan,
                                    sequence.estimated_field_heading_rad
                                    if sequence.estimated_field_heading_rad is not None
                                    else gyro_heading_rad,
                                    cumulative_distance_m=encoder_tracker.distance_m,
                                )
                        # 消费UART和准备结果后再取控制时刻，避免新结果看起来来自未来。
                        near_speed_timestamp_ns = time.monotonic_ns()
                        sequence.near_detection_gate.observe_speed(near_speed_timestamp_ns,
                            latest_speed_feedback if wheel_feedback.usable(near_speed_timestamp_ns) else (None, None),
                            config.match.near_detection_max_wheel_speed_m_s)
                        near_sample = None if near_detection_worker is None else near_detection_worker.latest()
                        if near_detection_worker is not None and near_detection_worker.worker_error is not None:
                            error = near_detection_worker.worker_error
                            if error != near_detection_error_reported:
                                near_detection_error_reported = error
                                if observers_enabled:
                                    print(f"match_near_detection_error={error}", flush=True)
                        now_ns = time.monotonic_ns()
                        # Hardware holds pause motion without latching the
                        # mission terminal. UART/perception stay live above;
                        # restored feedback resumes this same sequence below.
                        motion_age_s = (None if previous_odometry is None else
                            (now_ns - previous_odometry.received_timestamp_ns) / 1e9)
                        hold_reason = None
                        if controller.emergency_stop_latched:
                            hold_reason = "emergency_stop_latched"
                        elif not controller.motion_synchronized or controller.link_degraded:
                            hold_reason = "motion_synchronization_pending"
                        elif not wheel_feedback.usable(now_ns):
                            hold_reason = "critical_motion_feedback_unavailable"
                        elif stall_retry_ns is not None and now_ns < stall_retry_ns:
                            hold_reason = "encoder_stall_retry_delay"
                        if hold_reason is not None:
                            sequence.interrupt_search_patrol_drive(now_ns, hold_reason)
                            preview_reason_text = hold_reason
                            control_phase = "motion_command"
                            if not braking:
                                controller.soft_brake()
                                braking = True
                            if hold_reason == "motion_synchronization_pending":
                                if next_sync_retry_ns is None:
                                    next_sync_retry_ns = now_ns + _MOTION_SYNC_RETRY_INTERVAL_NS
                                elif now_ns >= next_sync_retry_ns:
                                    controller.soft_brake()
                                    next_sync_retry_ns = now_ns + _MOTION_SYNC_RETRY_INTERVAL_NS
                            else:
                                next_sync_retry_ns = None
                            control_phase = "observer"
                            if hold_reason == "critical_motion_feedback_unavailable":
                                aborted = sequence.interrupt_side_grasp_for_motion_loss(now_ns)
                                if aborted is not None and observers_enabled:
                                    print(aborted.reason, flush=True)
                            if hold_reason != motion_hold_reason:
                                if observers_enabled:
                                    print(
                                        f"match_motion_hold state={sequence.state.value} "
                                        f"reason={hold_reason} motion_age_s={motion_age_s} "
                                        f"sensor_flags={None if previous_odometry is None else int(previous_odometry.sensor_flags)} "
                                        f"{wheel_feedback.diagnostic(now_ns)} "
                                        f"{controller.synchronization_diagnostic} "
                                        f"confirmation={None if near_field_preparation is None else near_field_preparation.confirmation_progress} "
                                        f"capture_age_ms={None if latest_snapshot is None else (now_ns - latest_snapshot.capture_timestamp_ns) / 1e6} "
                                        f"stationary_since_ns={sequence.grasp_stationary_since_ns(now_ns)} "
                                        f"preparation_age_ms={None if near_field_preparation is None else near_field_preparation.preparation_age_ns(now_ns) / 1e6} "
                                        f"task_deadline_ns={None if sequence.grasp_task is None else sequence.grasp_task.deadline_ns} "
                                        f"stall_retry_ns={stall_retry_ns} next_sync_retry_ns={next_sync_retry_ns}",
                                        flush=True,
                                    )
                                motion_hold_reason = hold_reason
                            time.sleep(0.005)
                            continue
                        if motion_hold_reason is not None:
                            if observers_enabled:
                                print(
                                    f"match_motion_resumed state={sequence.state.value} "
                                    f"previous_reason={motion_hold_reason} timestamp_ns={now_ns}",
                                    flush=True,
                                )
                            motion_hold_reason = None
                        stall_retry_ns = None
                        next_sync_retry_ns = None
                        control_phase = "decision"
                        if opponent_remote is not None:
                            opponent = poll_opponent()
                            if opponent is None:
                                sequence.forget_opponent()
                            elif opponent.available and (
                                    config.opponent_remote.switch_empty_target or config.opponent_remote.detour_to_d1):
                                sequence.observe_opponent(opponent.observation, pipeline.ground_projector,
                                                          config.camera.image_size)
                        decision = sequence.step(
                            now_ns,
                            perception=latest_snapshot,
                            heading_rad=gyro_heading_rad,
                            cumulative_distance_m=encoder_tracker.distance_m,
                            left_speed_feedback_m_s=latest_speed_feedback[0],
                            right_speed_feedback_m_s=latest_speed_feedback[1],
                            wheel_feedback_timestamp_ns=wheel_feedback.measured_timestamp_ns,
                            safety=safety,
                            near_field_preparation=near_field_preparation,
                            near_field_path_clear=near_field_path_clear,
                            near_observation=None if near_sample is None else near_sample[1],
                        )

                        # The action result is the control deadline.  Apply the
                        # wheel command before any observer-only image overlay,
                        # remote publication, or verbose diagnostic formatting.
                        control_phase = "motion_command"
                        apply_motion_acceleration_limits()
                        braking = _apply_match_motion(controller, decision, braking=braking)

                        if decision.gripper_angles_deg is not None:
                            angles = decision.gripper_angles_deg
                        elif decision.gripper_posture is GripperPosture.OPEN:
                            angles = (gripper.open_left_angle_deg, gripper.open_right_angle_deg)
                        elif decision.gripper_posture is GripperPosture.TRANSPORT:
                            angles = gripper.transport_angles_deg
                        elif decision.gripper_posture is GripperPosture.PARALLEL:
                            angles = gripper.parallel_angles_deg
                        else:
                            angles = (gripper.closed_left_angle_deg, gripper.closed_right_angle_deg)
                        assert angles is not None
                        if angles != last_gripper_angles:
                            controller.set_gripper_angles(*angles)
                            last_gripper_angles = angles
                            control_phase = "observer"
                            if observers_enabled:
                                print(
                                    "gripper_command="
                                    f"posture={decision.gripper_posture.value} "
                                    f"left={angles[0]:g} right={angles[1]:g}",
                                    flush=True,
                                )

                        if not observers_enabled:
                            if decision.state is MatchState.FINISH_STOP:
                                break
                            time.sleep(0.005)
                            continue

                        control_phase = "observer"
                        severe_yaw = sequence.last_severe_yaw
                        if severe_yaw is not None and severe_yaw != last_severe_yaw_report:
                            last_severe_yaw_report = severe_yaw
                            stamp_ns, phase, error_deg = severe_yaw
                            print(f"match_severe_yaw timestamp_ns={stamp_ns} route_phase={phase} "
                                  f"heading_error_deg={error_deg:.1f} source=contact_gyro "
                                  f"action=reacquire_own_safe_zone", flush=True)
                        uncertain_since_ns = sequence.wheel_travel_uncertain_since_ns
                        reduction = sequence.wheel_travel_last_reduction
                        wheel_travel_report = (uncertain_since_ns, reduction)
                        if wheel_travel_report != last_wheel_travel_report:
                            last_wheel_travel_report = wheel_travel_report
                            report = f"uncertain_since_ns={uncertain_since_ns} observed_ns={now_ns}"
                            if reduction is not None:
                                report += (
                                    f" capture_start_ns={reduction.start_ns}"
                                    f" capture_end_ns={reduction.end_ns} result_ns={reduction.result_ns}"
                                    f" wheel_mm={reduction.wheel_mm:.1f}"
                                    f" landmark_along_mm={reduction.landmark_along_mm:.1f}"
                                    f" removed_mm={reduction.removed_mm:.1f}"
                                )
                            print(f"match_wheel_travel {report}", flush=True)
                        if opponent_disabled_reason is not None and not opponent_disable_reported:
                            print(f"opponent=disabled reason={opponent_disabled_reason}", flush=True)
                            opponent_disable_reported = True
                        if misgrasp_recorder is not None:
                            misgrasp_recorder.observe(decision, near_sample)
                        if near_field_worker is not None:
                            worker_error = near_field_worker.error
                            if worker_error is not None and worker_error != near_field_last_error:
                                print(f"near_field_worker_hold={worker_error}", flush=True)
                            near_field_last_error = worker_error

                        if branch_error is not None and now_ns >= next_observer_render_ns:
                            print(f"side_path_error={branch_error}", flush=True)

                        # Selected-target/plan overlays are useful for supervision
                        # but are not control evidence.  Keep them in a bounded
                        # observer cadence so large ROI masks and projections do
                        # not elongate the control period.
                        if now_ns >= next_observer_render_ns:
                            try:
                                if (
                                    decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
                                    and sequence.near_field_active_plan is None
                                ):
                                    corridor_frame = rendered
                                    if near_field_preparation is not None:
                                        corridor_frame = recent_rendered_frames.get(
                                            near_field_preparation.capture_timestamp_ns,
                                            rendered,
                                        )
                                    rendered = _overlay_near_field_corridor(
                                        corridor_frame,
                                        near_field_preparation,
                                        near_field_selector,
                                    )
                                rendered = _overlay_match_selected_targets(
                                    rendered,
                                    sequence,
                                    near_field_preparation,
                                )
                                rendered = _overlay_breakup_plan(
                                    rendered,
                                    sequence,
                                    pipeline.ground_projector,
                                )
                            except Exception as exc:
                                print(f"observer_overlay_hold={exc}", flush=True)
                            next_observer_render_ns = now_ns + 100_000_000
                        if decision.reason == "near_field_grasp_complete_start_safe_zone_d1_line":
                            print(
                                f"near_field_result={sequence.near_field_result}",
                                flush=True,
                            )
                        failure_diagnostic = sequence.near_field_last_failure_diagnostic
                        if (
                            failure_diagnostic is not None
                            and failure_diagnostic != near_field_last_failure_reported
                        ):
                            print(failure_diagnostic, flush=True)
                            near_field_last_failure_reported = failure_diagnostic
                        breakup_failure = sequence.breakup_last_failure_diagnostic
                        if (
                            breakup_failure is not None
                            and breakup_failure != breakup_last_failure_reported
                        ):
                            print(breakup_failure, flush=True)
                            breakup_last_failure_reported = breakup_failure
                        update_d2_telemetry_phase(decision, now_ns)
                        preview_state_text = decision.state.value
                        preview_reason_text = decision.reason
                        if decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
                            near_plan = (
                                None
                                if near_field_preparation is None
                                else (
                                    near_field_preparation.selection.plan
                                    or near_field_preparation.selection.preview_plan
                                )
                            )
                            if near_plan is not None:
                                preview_reason_text = (
                                    f"{decision.reason} ids={near_plan.member_ids} "
                                    f"classes={[item.observation.target_class.value for item in near_plan.members]} "
                                    f"open={near_plan.opening_width_mm:.1f}mm "
                                    f"forward={near_plan.forward_distance_mm:.1f}mm"
                                )
                        if preview is not None:
                            submit_local_preview(
                                rendered,
                                state_text=preview_state_text,
                                reason_text=preview_reason_text,
                                localization_lines=_format_match_preview_localization(
                                    sequence, preview_heading_rad()
                                ),
                                process_timestamp_ms=frame_process_timestamp_ms(rendered),
                            )
                        state_changed = decision.state is not last_state
                        if state_changed:
                            _print_state_banner(decision.state, decision.reason)
                            last_state = decision.state
                        opening_phase = getattr(sequence, "opening_route_phase", None)
                        if opening_phase != last_opening_phase:
                            last_opening_phase = opening_phase
                            if opening_phase is not None:
                                print(f"opening_route={opening_phase}", flush=True)
                        if decision.reason == "near_field_opening:open_group_width_and_advance":
                            plan_age = (
                                None
                                if near_field_preparation is None
                                else near_field_preparation.plan_age_ns(now_ns)
                            )
                            preparation_age = (
                                None
                                if near_field_preparation is None
                                else near_field_preparation.preparation_age_ns(now_ns)
                            )
                            print(
                                "near_field_grasp_commit="
                                f"session={sequence.near_field_session_id} "
                                f"ids={None if sequence.near_field_active_plan is None else sequence.near_field_active_plan.member_ids} "
                                f"plan_age_ms={_age_ms_text(plan_age)} "
                                f"preparation_age_ms={_age_ms_text(preparation_age)} "
                                f"confirmation={None if near_field_preparation is None else near_field_preparation.confirmation_progress}",
                                flush=True,
                            )
                        if remote_transport is not None:
                            try:
                                _publish_remote_match_state(
                                    remote_transport,
                                    pose=None,
                                    timestamp_ns=now_ns,
                                    rendered=rendered,
                                )
                            except Exception as exc:
                                print(f"remote_image_error={exc}", flush=True)
                        if decision.state in {
                            MatchState.FINISH_STOP,
                            MatchState.TERMINAL_STOP,
                        }:
                            if state_changed:
                                print(
                                    f"terminal_state={decision.state.value} "
                                    f"reason={decision.reason}",
                                    flush=True,
                                )
                            if decision.state is MatchState.FINISH_STOP:
                                break
                        if now_ns >= next_progress_ns:
                            path_text = (
                                sequence.green_isolation_diagnostic(now_ns)
                                if decision.state
                                in {
                                    MatchState.CHECK_ISOLATED_GREEN,
                                    MatchState.TRANSPORT_ALIGN_GREEN,
                                    MatchState.TRANSPORT_APPROACH_GREEN,
                                    MatchState.TRANSPORT_NEAR_FIELD_GRASP,
                                    MatchState.TRANSPORT_PRE_CLOSE_RECHECK,
                                    MatchState.TRANSPORT_CLOSE_GRIPPER,
                                }
                                or decision.reason.startswith("no_isolated_green")
                                or decision.reason.startswith("green_path")
                                else "not_checked"
                            )
                            safe_zone_text = (
                                sequence.safe_zone_diagnostic(latest_snapshot)
                                if decision.state
                                in {
                                    MatchState.TRANSPORT_ALIGN_RED_ZONE,
                                    MatchState.TRANSPORT_FORWARD,
                                    MatchState.TRANSPORT_RELEASE,
                                }
                                else "not_checked"
                            )
                            near_field_text = "not_checked"
                            if decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
                                near_log_plan = sequence.near_field_active_plan
                                if near_log_plan is None and near_field_preparation is not None:
                                    near_log_plan = (
                                        near_field_preparation.selection.plan
                                        or near_field_preparation.selection.preview_plan
                                    )
                                near_field_text = (
                                    f"{sequence.near_field_route_diagnostic},"
                                    f"session={sequence.near_field_session_id},"
                                    f"policy={sorted(item.value for item in sequence.near_field_policy.allowed_classes)},"
                                    f"max_targets={sequence.near_field_policy.max_targets},"
                                    f"obstacle_extent_required={sequence.near_field_policy.obstacle_extent_required},"
                                    f"longitudinal_obstacle_extent={sequence.near_field_policy.longitudinal_obstacle_extent},"
                                    f"target_final_x_mm={sequence.near_field_target_final_x_mm:.1f},"
                                    f"locked_ids={sequence.near_field_locked_ids},"
                                    f"active_ids={None if sequence.near_field_active_plan is None else sequence.near_field_active_plan.member_ids},"
                                    f"preview_ids={None if near_log_plan is None else near_log_plan.member_ids},"
                                    f"progress_mm={sequence.near_field_progress_mm(encoder_tracker.distance_m):.1f},"
                                    f"opening_angles={None if near_log_plan is None else near_log_plan.opening_servo_angles_deg},"
                                    f"prep={None if near_field_preparation is None else near_field_preparation.selection.rejections},"
                                    f"{sequence.near_field_confirmation_diagnostic(now_ns, near_field_preparation)}"
                                )
                            print(
                                f"state={decision.state.value} "
                                f"reason={decision.reason} "
                                f"carried_target_count={sequence.carried_target_count} "
                                f"near_cargo=({sequence.near_cargo_diagnostic(now_ns)}) "
                                f"field_inventory=({sequence.field_inventory_diagnostic()}) "
                                f"process_timestamp_ms={process_timestamp_ms(now_ns)} "
                                f"uart_overflow_dropped_frames={channel.dropped_received_frames} "
                                f"distance_m={encoder_tracker.distance_m} "
                                f"heading_rad={preview_heading_rad()} "
                                f"target_wheel_speeds={controller.target_wheel_speeds_m_s} "
                                f"commanded_wheel_speeds={controller.commanded_wheel_speeds_m_s} "
                                f"acceleration_limits={controller.acceleration_limits} "
                                f"isolation={path_text} "
                                f"safe_zone={safe_zone_text} "
                                f"near_field={near_field_text} "
                                f"green_target={sequence.green_target_diagnostic(now_ns)} "
                                f"approach_seed={sequence.approach_seed_diagnostic(now_ns)} "
                                f"cluster_target={sequence.cluster_diagnostic(now_ns)} "
                                f"green_angular_velocity_rad_s={decision.angular_velocity_rad_s} "
                                f"d2_telemetry_active={d2_telemetry_active} "
                                f"d2_telemetry_dropped_records="
                                f"{0 if d2_telemetry_logger is None else d2_telemetry_logger.dropped_records}",
                                flush=True,
                            )
                            last_state = decision.state
                            next_progress_ns = now_ns + 1_000_000_000
                        if now_ns >= next_control_timing_report_ns:
                            if control_period_ms:
                                ordered = sorted(control_period_ms)
                                p50 = ordered[(len(ordered) - 1) * 50 // 100]
                                p95 = ordered[(len(ordered) - 1) * 95 // 100]
                                print(
                                    "control_timing="
                                    f"(samples={len(ordered)},period_ms_p50={p50:.1f},"
                                    f"period_ms_p95={p95:.1f},period_ms_max={max(ordered):.1f})",
                                    flush=True,
                                )
                            control_period_ms = []
                            next_control_timing_report_ns = now_ns + 2_000_000_000
                        if (control_error_reported is not None
                                and branch_error is None
                                and controller.motion_synchronized):
                            print(
                                f"match_control_recovered state={sequence.state.value} "
                                f"previous_error={control_error_reported}",
                                flush=True,
                            )
                            control_error_reported = None
                    except Exception as exc:
                        error = f"{control_phase}:{type(exc).__name__}:{exc}"
                        if isinstance(exc, MotionStallError):
                            # Encoder stall detection has already sent a brake.
                            # Retry the current task after 1 s, using new motion
                            # feedback and the current scene/path checks.
                            braking = True
                            stall_retry_ns = time.monotonic_ns() + _STALL_RETRY_INTERVAL_NS
                            error += f";retry_ns={stall_retry_ns}"
                        elif isinstance(exc, MotionControlTimingError):
                            # update() has already braked and cleared the old
                            # speeds. Keep the task and service its brake ACK
                            # on the next poll before applying a new decision.
                            braking = True
                        elif (control_phase in {"motion_update", "decision", "motion_command"}
                                and not braking):
                            try:
                                controller.soft_brake()
                                braking = True
                            except Exception as brake_error:
                                error += f";soft_brake:{type(brake_error).__name__}:{brake_error}"
                        if error != control_error_reported:
                            preview_reason_text = error
                            try:
                                if observers_enabled:
                                    print(
                                        f"match_control_retry state={sequence.state.value} "
                                        f"timestamp_ns={time.monotonic_ns()} error={error}",
                                        flush=True,
                                    )
                            except Exception:
                                # A failed terminal/log sink must not turn the
                                # recovery report itself into a session exit.
                                pass
                            control_error_reported = error
                    time.sleep(0.005)
        finally:
            try:
                if preview is not None:
                    try:
                        preview.stop()
                    except Exception as exc:
                        if observers_enabled:
                            print(f"match_local_preview_close_error={exc!r}", flush=True)
            finally:
                try:
                    if near_field_worker is not None:
                        near_field_worker.__exit__()
                finally:
                    try:
                        if camera_pump is not None and (
                            camera_start_thread is not None or camera_started
                        ):
                            camera_pump.stop()
                    finally:
                        try:
                            controller.soft_brake()
                        except Exception:
                            pass
                        if remote_transport is not None:
                            remote_transport.stop()
                        if d2_telemetry_logger is not None:
                            worker_error = d2_telemetry_logger.worker_error
                            try:
                                d2_telemetry_logger.stop(timestamp_ns=time.monotonic_ns())
                            except Exception as exc:
                                if observers_enabled:
                                    print(f"d2_telemetry_log_error={exc}", flush=True)
                            if worker_error is not None:
                                if observers_enabled:
                                    print(
                                        f"d2_telemetry_worker_error={worker_error}",
                                        flush=True,
                                    )
    except BaseException as error:
        add_exception_note(error, f"match runtime_phase={runtime_phase}")
        if log_stream is not None and log_stream.name is not None:
            # The interpreter prints the uncaught traceback only after the
            # finally below restores stderr. Persist its chain before closing.
            import traceback

            try:
                log_stream.write(f"runtime_phase={runtime_phase}\n")
                traceback.print_exception(
                    type(error), error, error.__traceback__, file=log_stream
                )
                log_stream.flush()
            except Exception as log_error:
                add_exception_note(error, f"exception logging failed: {log_error!r}")
        raise
    finally:
        try:
            if launch_gripper_calibration is not None:
                launch_gripper_calibration.close()
            if opponent_remote is not None:
                opponent_remote.request_stop()
                if not opponent_remote.join(timeout=config.opponent_remote.timeout_s + 1):
                    if observers_enabled:
                        print("opponent=unknown reason=shutdown_timeout", flush=True)
            if misgrasp_recorder is not None:
                misgrasp_recorder.stop()
            if near_detection_worker is not None:
                near_detection_worker.stop()
            if near_camera_capture is not None:
                near_camera_capture.stop()
                near_dataset = near_camera_capture.dataset
                if near_dataset is not None:
                    if observers_enabled:
                        print(
                            f"match_near_capture_written={near_dataset.written} "
                            f"dropped={near_dataset.dropped} motion_skipped={near_dataset.motion_skipped} "
                            f"error={near_camera_capture.worker_error}", flush=True,
                        )
                else:
                    if observers_enabled:
                        print(f"match_near_preview_error={near_camera_capture.worker_error}", flush=True)
            if raw_dataset_capture is not None:
                raw_dataset_capture.stop()
                if observers_enabled:
                    print(
                        f"match_raw_capture_written={raw_dataset_capture.written} "
                        f"dropped={raw_dataset_capture.dropped} motion_skipped={raw_dataset_capture.motion_skipped} "
                        f"error={raw_dataset_capture.worker_error}", flush=True,
                    )
            if dataset_capture is not None:
                dataset_capture.stop()
                if observers_enabled:
                    print(
                        f"match_capture_written={dataset_capture.written} "
                        f"dropped={dataset_capture.dropped} "
                        f"motion_skipped={dataset_capture.motion_skipped} "
                        f"error={dataset_capture.worker_error}", flush=True,
                    )
            signal.signal(signal.SIGTERM, previous_sigterm)
            if log_stream is not None:
                _end_time_named_log(log_stream, original_stdout, original_stderr)
        finally:
            try:
                near_resources.close()
            finally:
                cv2.setNumThreads(previous_opencv_threads)
