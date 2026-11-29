"""正式比赛流程：基于当前正式动作编排，纯逻辑不打开硬件。"""
from __future__ import annotations

import argparse
import math
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from rescue_vision.app.opponent_avoidance import OpponentTrack, projected_candidates
from rescue_vision.app.safe_zone_geometry import SafeZoneEntrance
from rescue_vision.app.side_grasp import (
    SideGraspRoute, SideGraspScene, advance, axis_side_grasp_route, bearing,
    direct_grasp_stroke_mm, distance, local, segment_gap_mm,
)
from rescue_vision.config.opponent_remote import OpponentRemoteConfig
from rescue_vision.app.d3_delivery import (
    D3DeliverySession, maybe_begin_d3_delivery, d3_route_risk, step_d3_return,
    abort_d3_delivery, step_d3_push_centering,
)
from rescue_vision.app.cluster_breakup import GripperPosture
from rescue_vision.app.breakup_planner import (
    BreakupPlan, BreakupSceneContext, BreakupTarget, ObservedSafeZone, physical_radii, plan_breakup,
    StaticPathCheck, breakup_origin_near_safe_zone, check_static_path,
    safe_zone_intersection, same_local_group, segment_clear, robot_clearance_mm,
    relocation_segment_clear,
    segment_intersects_box,
    forward_shift_for_reverse_path_mm,
)
from rescue_vision.app.supply_entry import (
    SUPPLIES, SupplyEntryWindow, SupplyOverloadCount, enclosed_supply_counts,
)
from rescue_vision.app.near_gripper import (
    EmptyCargoConfirmation, ExcessBlackConfirmation, ForwardHalfClampConfirmation, NearCargo, SupplyCargoPeak,
    excess_black_causes_violation, finals_enclosed_blue, half_clamped_adjustment, has_usable_blue_half,
    SupplyConfirmationWindow, legal_observed_cargo, near_cargo_presence_targets,
    near_cargo_violation, near_observation_current, observe_near_cargo, recheck_half_clamp,
    unchanged_cancelled_half, usable_half_clamped_targets,
)
from rescue_vision.perception.near_camera import NearCameraObservation
from rescue_vision.perception.near_camera_worker import NearDetectionGate, near_detection_allowed
from rescue_vision.perception.target_ground_geometry import TargetGroundGeometryConfig

from rescue_vision.app.gripper_width_sequence import (
    GraspPreparation,
    GraspSceneAction,
    GripperWidthPickupDecision,
    GripperWidthPickupResult,
    GripperWidthPickupSequence,
    GripperWidthPickupState,
)
from rescue_vision.app.near_field_grasp import (
    GraspTarget,
    NearFieldGraspPlan,
    NearFieldGraspSelector,
    NearFieldHandoffPrior,
    NearFieldGraspPolicy,
    GRASPABLE_CLASSES,
    collectible_classes,
    pickup_score_points,
    polygon_distance,
)
from rescue_vision.config.near_field_grasp import NearFieldGraspConfig
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.localization import (
    FieldPose2D,
    SafeZoneCornerLocalizer,
    SafeZoneCornerPoseObservation,
    normalize_angle,
)
from rescue_vision.localization.wheel_travel import WheelTravelReduction, WheelTravelTrust
from rescue_vision.perception import (
    ObservationQuality,
    FieldFeatureDetectionResult,
    PerceptionSnapshot,
    SafeZoneColor,
    SafeZoneObservation,
    TargetClass,
    TargetObservation,
    UndistortedBoundingBox,
)
from rescue_vision.tracking import MultiTargetTracker, TrackStatus, TrackedTarget
from rescue_vision.mission import SafetySignals
from rescue_vision.motion.approach_speed import (
    alignment_angular_velocity_rad_s, approach_speed_m_s, timed_push_speed_m_s,
)
from rescue_vision.motion.controller import (
    MotionAccelerationOverrides,
    WheelAccelerationOverrides,
)
from rescue_vision.motion.gripper_kinematics import GripperKinematics
from rescue_vision.motion.protocol import OdometryImu, SensorFlags
from rescue_vision.motion.collision import CollisionEvidence
from rescue_vision.motion.contact import SevereYawMonitor
from rescue_vision.motion.heading import HeadingIncrement
from rescue_vision.motion.stationary import StationaryMotionEvidence
from rescue_vision.motion.relative_action import (
    RelativeActionController, RelativeActionProfile, RelativeActionFeedback,
    RelativeActionCommand, RelativeActionKind, RelativeActionPhase,
)
from rescue_vision.motion.point_action import PointActionController
from rescue_vision.world.static_map import PhysicalRegionKind, StaticFieldMap, TeamColor
from rescue_vision.config.runtime import (
    MatchOpeningAction,
    MatchOpeningStraight,
    MatchOpeningTurn,
)

MATCH_TARGET_NEIGHBOR_CLEARANCE_MM = 10.0

if TYPE_CHECKING:
    from rescue_vision.geometry.camera_model import CameraModel
    from rescue_vision.geometry.ground_projector import GroundProjector
    from rescue_vision.perception.opponent_remote import OpponentObservation
    from rescue_vision.config import AppConfig, MatchRuntimeConfig
class MatchState(str, Enum):
    """正式动作策略的状态。"""

    BOOT = "boot"
    PREFLIGHT = "preflight"
    COLLISION_RETREAT = "collision_retreat"
    STARTUP_TURN_RIGHT = "startup_turn_right"
    STARTUP_TURN_SETTLE = "startup_turn_settle"
    STARTUP_FORWARD = "startup_forward"
    STARTUP_FORWARD_SETTLE = "startup_forward_settle"
    # 正式 match 的可配置开场。
    OPENING_SEQUENCE = "opening_sequence"
    OPENING_SETTLE = "opening_settle"
    SEARCH_CLUSTER = "search_cluster"
    ALIGN_CLUSTER_ONCE = "align_cluster_once"
    APPROACH_CLUSTER = "approach_cluster"
    BREAKUP_SETTLE = "breakup_settle"
    RELOCATE_FORWARD = "relocate_forward"
    BREAKUP_FORWARD = "breakup_forward"
    BREAKUP_BACKWARD = "breakup_backward"
    OPEN_GRIPPER_SETTLE = "open_gripper_settle"
    CLOSE_GRIPPER_SETTLE = "close_gripper_settle"
    CLOSE_GRIPPER_SPIN = "close_gripper_spin"
    CHECK_ISOLATED_GREEN = "check_isolated_green"
    TRANSPORT_ALIGN_GREEN = "transport_align_green"
    TRANSPORT_APPROACH_GREEN = "transport_approach_green"
    TRANSPORT_SIDE_GRASP = "transport_side_grasp"
    TRANSPORT_NEAR_FIELD_GRASP = "transport_near_field_grasp"
    TRANSPORT_GREEDY_SCAN = "transport_greedy_scan"
    TRANSPORT_PRE_CLOSE_RECHECK = "transport_pre_close_recheck"
    TRANSPORT_CLOSE_GRIPPER = "transport_close_gripper"
    TRANSPORT_EDGE_RETREAT = "transport_edge_retreat"
    TRANSPORT_ALIGN_RED_ZONE = "transport_align_red_zone"
    TRANSPORT_FORWARD = "transport_forward"
    TRANSPORT_RELEASE = "transport_release"
    NEAR_CARGO_ADJUST = "near_cargo_adjust"
    MISGRASP_OPEN = "misgrasp_open"
    MISGRASP_BACKUP = "misgrasp_backup"
    MISGRASP_SETTLE = "misgrasp_settle"
    RETURN_BACKUP = "return_backup"
    FINISH_STOP = "finish_stop"
    TERMINAL_STOP = "terminal_stop"


class MatchStartArea(str, Enum):
    """正式流程支持的物理启动区域。"""

    AREA_1 = "1"
    AREA_2 = "2"
    AREA_3 = "3"
    AREA_4 = "4"

    @classmethod
    def parse(cls, value: object) -> MatchStartArea:
        """把 CLI/调用方输入解析为受限的启动区域枚举。"""

        if isinstance(value, cls):
            return value
        # ``python -m rescue_vision.app.match`` can load this module once as
        # ``rescue_vision.app.match`` through the package and once as
        # ``__main__``.  Accept an equivalent Enum from the other module copy.
        if isinstance(value, Enum):
            value = value.value
        if isinstance(value, bool):
            raise ValueError(
                f"start_area must be '1', '2', '3' or '4', got {value!r}."
            )
        try:
            return cls(str(value))
        except ValueError as exc:
            raise ValueError(
                f"start_area must be '1', '2', '3' or '4', got {value!r}."
            ) from exc


class GraspRoute(str, Enum):
    """近场停车后的一次性抓取路由。"""

    DECIDING = "deciding"
    DIRECT_NEAR = "direct_near"
    FAR_REAPPROACH = "far_reapproach"
    RESELECT = "reselect"
    BREAKUP = "breakup"


@dataclass(frozen=True, slots=True)
class GraspRouteDecision:
    """停车窗口内的确定性抓取路由结果；仅供 MatchSequence 内部使用。"""

    route: GraspRoute
    plan: NearFieldGraspPlan | None = None
    target: TrackedTarget | None = None
    candidate_count: int = 0
    rejection_reasons: tuple[str, ...] = ()
    elapsed_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class MatchPreflight:
    """启动前的最小安全证据。"""

    telemetry_fresh: bool
    controller_status_received: bool
    emergency_stop_clear: bool
    zero_speed_command_accepted: bool
    camera_observation_fresh: bool
    ground_mapping_enabled: bool

    def __post_init__(self) -> None:
        for name in (
            "telemetry_fresh",
            "controller_status_received",
            "emergency_stop_clear",
            "zero_speed_command_accepted",
            "camera_observation_fresh",
            "ground_mapping_enabled",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")

    @property
    def ready(self) -> bool:
        return not self.failed_checks

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(name for name in (
            "telemetry_fresh", "controller_status_received", "emergency_stop_clear",
            "zero_speed_command_accepted", "camera_observation_fresh", "ground_mapping_enabled",
        ) if not getattr(self, name))


@dataclass(frozen=True, slots=True)
class MatchDecision:
    """单个控制周期的差速速度意图与夹爪姿态。"""

    timestamp_ns: int
    state: MatchState
    linear_velocity_m_s: float
    angular_velocity_rad_s: float
    gripper_posture: GripperPosture
    reason: str
    selected_track_id: int | None = None
    gripper_angles_deg: tuple[float, float] | None = None
    soft_brake: bool = False
    min_wheel_velocity_m_s: float | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.timestamp_ns, bool)
            or not isinstance(self.timestamp_ns, int)
            or self.timestamp_ns < 0
        ):
            raise ValueError("timestamp_ns must be a non-negative integer.")
        if not isinstance(self.state, MatchState):
            raise ValueError("state must be a MatchState.")
        for name in ("linear_velocity_m_s", "angular_velocity_rad_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if not isinstance(self.gripper_posture, GripperPosture):
            raise ValueError("gripper_posture must be a GripperPosture.")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string.")
        if self.selected_track_id is not None and (
            isinstance(self.selected_track_id, bool)
            or not isinstance(self.selected_track_id, int)
            or self.selected_track_id <= 0
        ):
            raise ValueError("selected_track_id must be a positive integer or None.")
        if self.gripper_angles_deg is not None and (
            not isinstance(self.gripper_angles_deg, tuple)
            or len(self.gripper_angles_deg) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 180.0
                for value in self.gripper_angles_deg
            )
        ):
            raise ValueError(
                "gripper_angles_deg must contain two angles in [0, 180] or None."
            )
        if not isinstance(self.soft_brake, bool):
            raise ValueError("soft_brake must be a boolean.")
        if self.min_wheel_velocity_m_s is not None and (
            isinstance(self.min_wheel_velocity_m_s, bool)
            or not isinstance(self.min_wheel_velocity_m_s, (int, float))
            or not math.isfinite(float(self.min_wheel_velocity_m_s))
            or float(self.min_wheel_velocity_m_s) < 0.0
        ):
            raise ValueError(
                "min_wheel_velocity_m_s must be finite and non-negative or None."
            )


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(max(value, minimum), maximum)


def _print_state_banner(state: MatchState, reason: str) -> None:
    """用醒目的单行横幅记录状态，便于终端和日志快速定位。"""

    print(
        f"\n==================== state={state.value} "
        f"reason={reason} ====================",
        flush=True,
    )


def configure_match_team_color(config: AppConfig, team_color: TeamColor) -> AppConfig:
    """覆盖队伍颜色；切换红蓝方时中心对称转换本方/策略运输终点。"""

    runtime = config.match
    if (config.world.team_color is TeamColor.BLUE) != (team_color is TeamColor.BLUE):
        material = runtime.safe_zone_fallback_target_field
        injured = runtime.safe_zone_injured_target_field
        runtime = replace(
            runtime,
            safe_zone_fallback_target_field=FieldPoint(-material.x, -material.y),
            safe_zone_injured_target_field=FieldPoint(-injured.x, -injured.y),
            safe_zone_d1_fallback_x_mm=-runtime.safe_zone_d1_fallback_x_mm,
            safe_zone_d1_injured_x_mm=-runtime.safe_zone_d1_injured_x_mm,
        )
    return replace(
        config, match=runtime, world=replace(config.world, team_color=team_color)
    )


def configure_match_start_area(
    config: AppConfig,
    start_area: MatchStartArea | str | int,
) -> AppConfig:
    """按 YAML 中的四区位姿返回正式流程配置副本。

    初始融合位姿由 ``config.match.start_pose()`` 给出。红蓝方由 ``world.team_color``
    及对应安全区航点独立配置；选择出发区不会改写队伍颜色或运输路线。
    """

    from rescue_vision.config import AppConfig

    if not isinstance(config, AppConfig):
        raise TypeError("config must be an AppConfig.")
    area = MatchStartArea.parse(start_area)
    area_number = int(area.value)
    start_pose = config.match.start_pose(area_number)
    match = replace(config.match, start_area=area_number)
    localization = replace(
        config.localization,
        fusion=replace(
            config.localization.fusion,
            initial_pose=start_pose.pose,
            initial_position_uncertainty_mm=start_pose.position_uncertainty_mm,
            initial_heading_uncertainty_rad=start_pose.heading_uncertainty_rad,
            initial_confidence=start_pose.confidence,
        ),
    )
    return replace(config, match=match, localization=localization)


@dataclass(frozen=True, slots=True)
class _OpeningLineTurn:
    """Face the preceding straight's heading plus a signed offset."""

    angle_rad: float
    angular_velocity_rad_s: float
    settle_time_s: float | None = None

    @property
    def kind(self) -> str:
        return "heading_correction" if self.angle_rad == 0.0 else "turn"


@dataclass(frozen=True, slots=True)
class _GroundClusterMeasurement:
    """当前目标团的中心和最前方有效地面锚点距离，单位 mm。"""

    center: GroundPoint
    nearest_forward_x_mm: float


@dataclass(frozen=True, slots=True)
class _PoseHistoryEntry:
    """场地航位在一个控制时刻的快照，用于对齐延迟观测。"""

    timestamp_ns: int
    cumulative_distance_m: float
    heading_rad: float
    position: FieldPoint


@dataclass(frozen=True, slots=True)
class _D1OppositeFit:
    applied_timestamp_ns: int
    observation: SafeZoneCornerPoseObservation


@dataclass(frozen=True, slots=True)
class _AttemptFailureRecord:
    """按物理目标/区域记忆一次失败，而不是按 tracker ID 记忆。"""

    target_class: TargetClass | None
    relative_point: GroundPoint | None
    field_point: FieldPoint | None
    robot_position: FieldPoint | None
    heading_rad: float | None
    track_id: int | None
    reason: str
    timestamp_ns: int
    region_field_points: tuple[FieldPoint, ...] = ()


@dataclass(slots=True)
class BreakupMarkedTarget:
    """Last measured position of a scoring block; never a predicted grasp point."""

    target_class: TargetClass
    field_point: FieldPoint
    capture_timestamp_ns: int
    capture_distance_m: float
    track_id: int | None = None


@dataclass(slots=True)
class SideGraspAttempt:
    target: FieldPoint
    start: FieldPoint
    scene: SideGraspScene
    capture_ns: int
    deadline_ns: int
    trigger: str
    handoff_range_mm: float
    target_clearance_mm: float
    route: SideGraspRoute | None = None
    phase: str = "stop"
    drive_heading_rad: float | None = None
    drive_distance_m: float = 0.0
    prepared_ns: int | None = None
    extended_handoff: FieldPoint | None = None
    pre_x_backoff_m: float = 0.0
    last_target_capture_ns: int | None = None


@dataclass(slots=True)
class EdgeGraspRetreat:
    close_ready_ns: int
    angles_deg: tuple[float, float] | None
    observed_zone: ObservedSafeZone | None
    finish_reason: str | None = None


@dataclass(slots=True)
class _SearchPatrolMove:
    toward_own_zone: bool
    distance_m: float
    drive_until_ns: int | None = None
    interruption: str | None = None


@dataclass(slots=True)
class GraspTask:
    """Physical grasp intent; sessions are scene revisions, not new attempts."""

    task_id: int
    started_ns: int
    deadline_ns: int
    entry_track_id: int | None
    entry_class: TargetClass | None
    entry_field: FieldPoint | None
    entry_ground: GroundPoint | None
    core: tuple[GraspTarget, ...] = ()
    recovery_count: int = 0
    alignment_used: bool = False
    scene_revision: int = 0
    scene_floor_ns: int = -1
    failure_recorded_revision: int = -1
    last_progress_ns: int = 0
    blocking: tuple[str, ...] = ()
    recovery_aim: FieldPoint | None = None
    marked_targets: tuple[BreakupMarkedTarget, ...] = ()
    outside_zone_track_id: int | None = None
    outside_zone_handoff: FieldPoint | None = None
    outside_zone_grasp: bool = False
    side_grasp: SideGraspAttempt | None = None


class MatchSequence:
    """可重放的正式动作流程；step() 只消费观测、里程和航向并输出意图。"""

    # 独立的抓取—运输联调入口覆盖为只搜索，不执行正式解团路由。
    _first_green_blocked_routes_to_breakup = True
    _dynamic_breakup_enabled = True
    _NEAR_ADJUST_MAX_COUNT = 3
    # 当前已锁定目标但停稳后有效图像尚未形成时，允许原地重观测一次，不写
    # 物理失败记忆。普通 confirmation_timeout 仍然直接退出，避免无限延长等待。
    _NEAR_FIELD_REOBSERVE_REASONS = frozenset({
        "scene_evidence_unavailable",
        "stationary_evidence_timeout",
        "servo_command_out_of_range",
    })
    _NEAR_FIELD_REOBSERVE_LIMIT = 1
    # 证据交接失败不表示物理目标不可执行；仍受原任务截止时间约束。
    _NEAR_FIELD_EVIDENCE_FAILURES = frozenset({
        "scene_evidence_unavailable", "stationary_evidence_timeout", "planning_timeout",
        "recovery_scene_invalid", "target_geometry_unavailable", "target_geometry_lost",
        "target_disappeared_no_next_target",
    })

    def __init__(
        self,
        config: MatchRuntimeConfig,
        *,
        tracker: MultiTargetTracker,
        gripper_full_travel_time_s: float,
        team_color: TeamColor,
        initial_field_position: FieldPoint | None = None,
        safe_zone_corner_localizer: SafeZoneCornerLocalizer | None = None,
        static_map: StaticFieldMap | None = None,
        breakup_clearance_mm: float = 240.0,
        near_field_pickup: GripperWidthPickupSequence | None = None,
        near_field_grasp_config: NearFieldGraspConfig | None = None,
        transport_corridor_half_width_mm: float | None = None,
        breakup_target_geometry: TargetGroundGeometryConfig | None = None,
        near_camera_control: bool = False,
        gripper_half_open_servo_angles_deg: tuple[float, float] | None = None,
        supply_confirmation: SupplyConfirmationWindow | None = None,
    ) -> None:
        from rescue_vision.config import MatchRuntimeConfig

        if not isinstance(config, MatchRuntimeConfig):
            raise TypeError("config must be a MatchRuntimeConfig.")
        if not config.enabled:
            raise ValueError("MatchSequence requires enabled config.")
        if not isinstance(tracker, MultiTargetTracker):
            raise TypeError("tracker must be a MultiTargetTracker.")
        if near_field_pickup is not None and not isinstance(
            near_field_pickup, GripperWidthPickupSequence
        ):
            raise TypeError(
                "near_field_pickup must be a GripperWidthPickupSequence or None."
            )
        if near_field_grasp_config is not None and not isinstance(
            near_field_grasp_config, NearFieldGraspConfig
        ):
            raise TypeError(
                "near_field_grasp_config must be a NearFieldGraspConfig or None."
            )
        if transport_corridor_half_width_mm is not None:
            if (
                isinstance(transport_corridor_half_width_mm, bool)
                or not isinstance(transport_corridor_half_width_mm, (int, float))
                or not math.isfinite(float(transport_corridor_half_width_mm))
                or float(transport_corridor_half_width_mm) <= 0.0
            ):
                raise ValueError(
                    "transport_corridor_half_width_mm must be finite and positive."
                )
        if not isinstance(team_color, TeamColor):
            raise TypeError("team_color must be a TeamColor.")
        for name, point in (
            ("initial_field_position", initial_field_position),
        ):
            if point is not None and not isinstance(point, FieldPoint):
                raise TypeError(f"{name} must be a FieldPoint or None.")
        if (
            isinstance(gripper_full_travel_time_s, bool)
            or not isinstance(gripper_full_travel_time_s, (int, float))
            or not math.isfinite(float(gripper_full_travel_time_s))
            or float(gripper_full_travel_time_s) <= 0.0
        ):
            raise ValueError(
                "gripper_full_travel_time_s must be finite and positive."
            )
        self._breakup_grasp_preparation: GraspPreparation | None = None
        self._breakup_target_geometry = breakup_target_geometry
        self._breakup_plan: BreakupPlan | None = None
        self._breakup_proposal: BreakupPlan | None = None
        # 近场 RECOVERY 已经算出接触计划的解团：对准转向只修正接触射线，
        # 不使计划失效。该字段与 ``_breakup_proposal`` 分开，因为后者既表示
        # "待对准的候选"也表示"待确认的观察目标"。
        self._breakup_frozen_plan: BreakupPlan | None = None
        self._breakup_attempts: list[BreakupPlan] = []
        self._breakup_rejected_grasp_ids: set[int] = set()
        self._breakup_phase_started_ns: int | None = None
        self._breakup_stopped_ns: int | None = None
        self._breakup_reference_frames: set[tuple[int, int]] = set()
        self._breakup_last_capture_ns = -1
        self._breakup_actual_forward_mm = 0.0
        self._breakup_actual_backward_mm = 0.0
        self._breakup_retreat_mm = 0.0
        evidence_config = near_field_grasp_config or NearFieldGraspConfig()
        self._d2_exit_stop_wait_ns = round(evidence_config.stationary_wait_timeout_ms * 1e6)
        # 夹爪实际开口之外的走廊余量：包络外侧的一半 ``clearance_mm`` 加
        # 近场走廊横向安全余量。远场走廊门禁与近场扫掠使用同一组数值。
        self._path_corridor_margin_mm = (
            evidence_config.clearance_mm / 2.0
            + evidence_config.corridor_lateral_margin_mm
        )
        self._stationary_motion = (near_field_pickup.motion_evidence if near_field_pickup is not None
                                   else StationaryMotionEvidence(
                                       max_gap_ns=round(
                                           evidence_config.stationary_max_telemetry_gap_ms * 1e6
                                       ),
                                       max_gyro_rad_s=evidence_config.stationary_max_gyro_rad_s,
                                       exit_gyro_rad_s=(
                                           evidence_config.stationary_exit_gyro_rad_s
                                       ),
                                       motion_confirm_ns=round(
                                           evidence_config.stationary_motion_confirm_ms * 1e6
                                       ),
                                       encoder_tolerance_counts=(
                                           evidence_config.stationary_encoder_tolerance_counts
                                       )))
        self._breakup_feedback_since_ns: int | None = None
        self._breakup_feedback_pose: tuple[float | None, float | None] | None = None
        self._breakup_anchor: FieldPoint | None = None
        self._breakup_reference_current = False
        self._breakup_observation_deadline_ns: int | None = None
        self._breakup_no_plan_since_ns: int | None = None
        self._breakup_failed_aims: list[FieldPoint] = []
        # Keep the robot pose alongside physical breakup failures.  A turn or
        # a new session does not change this memory; a verified translation can
        # make a later retry a genuinely different approach.
        self._breakup_failed_aim_positions: list[FieldPoint | None] = []
        self._breakup_attempt_positions: list[FieldPoint | None] = []
        self._rotation_budget_commit_diagnostic: str | None = None
        self._last_relocation_path_blocker = "none"
        self._breakup_search_frame: tuple[int, int] | None = None
        self._breakup_wait_detail = "not_observing"
        self._breakup_last_failure_diagnostic: str | None = None
        # 最近一次解团选组的逐候选拒绝原因，用于解释"选不出接触计划"。
        self._breakup_plan_rejections: tuple[str, ...] = ()
        # 当前确认集合首帧对应的机器人位姿；位姿变化才作废既有确认。
        self._breakup_confirm_pose: tuple[float | None, float | None] | None = None
        self._d3_delivery: D3DeliverySession | None = None
        self._d3_camera_model: CameraModel | None = None
        self._d3_attempted = False
        self.config = config
        self._collision_pending: CollisionEvidence | None = None
        self._collision_evidence: CollisionEvidence | None = None
        self._collision_resume_state: MatchState | None = None
        self._collision_controller: RelativeActionController | None = None
        self._collision_base_distance_m = 0.0
        self._collision_deadline_ns = 0
        self._motion_profile = RelativeActionProfile()
        self._motion_gyro_z_sign = 1.0
        self._motion_wheel_track_m = 0.2
        self._motion_max_wheel_speed_m_s = 1.5
        self._motion_max_angular_rad_s = 1.0
        self._motion_wheel_weights = (1.0, 1.0)
        self._noncontact_key: str | None = None
        self._noncontact_controller: RelativeActionController | None = None
        self._noncontact_started_ns: int | None = None
        self._noncontact_budget_s = self._motion_profile.action_timeout_s
        self._noncontact_base_distance = 0.0
        self._noncontact_last_heading = 0.0
        self._noncontact_turn_progress = 0.0
        self._noncontact_direction = 1.0
        self._noncontact_last_command: RelativeActionCommand | None = None
        self._fallback_last_heading_rad: float | None = None
        self._tracker = tracker
        self._team_color = team_color
        # 运输方向由独立抽签的队伍颜色决定，不由出发区域推断。
        # UNKNOWN 仅保留纯逻辑调用方的 +y 行为。
        self._safe_zone_forward_y_sign = (
            -1.0 if team_color is TeamColor.BLUE else 1.0
        )
        self._gripper_full_travel_time_ns = round(
            float(gripper_full_travel_time_s) * 1_000_000_000
        )
        self.near_camera_control = near_camera_control
        self._latest_near_observation: NearCameraObservation | None = None
        self._near_supply_confirmation = supply_confirmation
        self._near_field_pickup = near_field_pickup
        self._near_field_grasp_config = near_field_grasp_config
        self._transport_corridor_half_width_mm = (
            float(transport_corridor_half_width_mm)
            if transport_corridor_half_width_mm is not None
            else float(config.green_path_half_width_mm)
        )
        self._near_field_session_id = 0
        self.grasp_planning_pending = False
        self._grasp_planning_session_id: int | None = None
        self._grasp_planning_started_ns: int | None = None
        self._grasp_planning_deadline_ns: int | None = None
        self._grasp_planning_frame: int | None = None
        self._grasp_planning_capture_ns: int | None = None
        self._grasp_planning_scene_floor_ns = -1
        self._grasp_planning_result_consumed = False
        self._perception_interval_ns: int | None = None
        self._side_grasp_selector: NearFieldGraspSelector | None = None
        self._side_grasp_frame = -1
        self._side_grasp_checked: set[tuple[int, bool]] = set()
        self._side_grasp_failures: deque[tuple[TargetClass, FieldPoint, FieldPoint]] = deque(maxlen=16)
        self._near_field_result_timing: deque[tuple[int, int]] = deque(maxlen=8)
        self._near_field_no_plan_budget_ms: float | None = None
        self._near_field_evidence_rejection = "none"
        self._breakup_no_plan_budget_ms = float(config.breakup_no_plan_reobserve_ms)
        # 同一片区域连续"没有发出过动作"的退出次数；真实动作或离开区域即清零。
        self._near_field_reobserve_retries = 0
        self._grasp_task: GraspTask | None = None
        self._next_grasp_task_id = 1
        self.state = MatchState.BOOT
        self._started = False
        self._last_timestamp_ns: int | None = None
        self._last_tracker_frame_sequence: int | None = None
        self._preview_target_history: dict[
            tuple[int, int], tuple[TrackedTarget, ...]
        ] = {}
        self._startup_turn_last_heading: float | None = None
        self._startup_turn_progress_rad = 0.0
        self._startup_forward_base_distance_m: float | None = None
        self._opening_actions: tuple[MatchOpeningAction | _OpeningLineTurn, ...] = ()
        self._opening_action_index = 0
        self._opening_action_settle_until_ns = 0
        self._opening_line: FieldPose2D | None = None
        self._start_zone_relaunch_pose: FieldPose2D | None = None
        self._safe_zone_d2_trial = False
        self._start_zone_relaunch_armed = False
        self._start_zone_relaunch_ns = -1
        self._straight_pid_integral = 0.0
        self._straight_pid_last_error: float | None = None
        self._straight_pid_last_timestamp_ns: int | None = None
        self._cluster_approach_base_distance_m: float | None = None
        self._cluster_approach_travel_distance_m: float | None = None
        self._breakup_forward_base_distance_m: float | None = None
        self._breakup_segment_stop_started_ns: int | None = None
        self._breakup_segment_stop_deadline_ns: int | None = None
        self._breakup_backward_base_distance_m: float | None = None
        self._spin_last_heading: float | None = None
        self._spin_progress_rad = 0.0
        self._settle_until_ns = 0
        self._gripper_phase_started_ns: int | None = None
        self._selected_track_id: int | None = None
        self._cluster_selected_track_ids: tuple[int, ...] = ()
        self._selected_green_ground: GroundPoint | None = None
        self._green_align_lost_since_ns: int | None = None
        self._green_align_hold_ns = round(
            float(config.green_align_hold_ms) * 1_000_000
        )
        self._green_approach_base_distance_m: float | None = None
        self._green_approach_distance_m: float | None = None
        self._transport_forward_base_distance_m: float | None = None
        self._transport_forward_distance_m: float | None = None
        self._cargo_capture_floor_ns: int | None = None
        self._near_cargo_approach_exit_ns = 0
        self._counted_pickup_session: int | None = None
        self._near_cargo_route_changed = False
        self._near_gripper_closed_floor_ns: int | None = 0
        self._near_gripper_command_closed = True
        self._near_cargo_last_reconciled_ns = -1
        self._near_cargo_count_uncertain = False
        self.near_detection_gate = NearDetectionGate()
        self._empty_cargo_confirmation = EmptyCargoConfirmation()
        self._excess_black_confirmation = ExcessBlackConfirmation()
        self._supply_cargo_peak = SupplyCargoPeak()
        self._supply_entries: SupplyEntryWindow | None = None
        self._supply_overload: SupplyOverloadCount | None = None
        if gripper_half_open_servo_angles_deg is not None:
            if (len(gripper_half_open_servo_angles_deg) != 2
                    or any(not math.isfinite(angle) or not 0 <= angle <= 180
                           for angle in gripper_half_open_servo_angles_deg)):
                raise ValueError(f"gripper_half_open_servo_angles_deg must contain two finite servo angles in [0,180], got {gripper_half_open_servo_angles_deg!r}")
        self._near_adjust_half_open_angles_deg = gripper_half_open_servo_angles_deg
        self._near_adjust_move_until_ns = 0
        self._near_adjust_speed_m_s = .10
        self._near_adjust_phase = "idle"
        self._near_adjust_phase_ns = 0
        self._near_adjust_deadline_ns = 0
        self._near_adjust_distance_m = 0.0
        self._near_adjust_heading_rad: float | None = None
        self._near_adjust_path_blocker: str | None = None
        self._near_adjust_observation: NearCameraObservation | None = None
        self._near_adjust_geometry_deadline_ns: int | None = None
        self._near_adjust_missing_capture_ns = 0
        self._near_adjust_cancelled_observation: NearCameraObservation | None = None
        self._near_adjust_retry_floor_ns = 0
        self._near_adjust_forward_confirmation = ForwardHalfClampConfirmation()
        self._near_adjust_interrupted_state: MatchState | None = None
        self._near_adjust_count = 0
        self._misgrasp_started_ns = 0
        self._misgrasp_recheck_supply_votes = False
        self._misgrasp_recheck_phase = "idle"
        self._misgrasp_recheck_phase_ns = 0
        self._misgrasp_recheck_deadline_ns = 0
        self._misgrasp_recheck_processing_ns = 0
        self._misgrasp_recheck_reason = ""
        self._misgrasp_recheck_breakup = True
        self._misgrasp_recheck_base_m: float | None = None
        self._misgrasp_base_distance_m: float | None = None
        self._misgrasp_heading_rad: float | None = None
        self._misgrasp_release_pose: FieldPose2D | None = None
        self._misgrasp_breakup_active = False
        self._misgrasp_breakup_requested = True
        self._misgrasp_forward_distance_m: float | None = None
        self._misgrasp_reverse_distance_m = self.config.misgrasp_backup_distance_m
        self._greedy_active = False
        self._greedy_trip_scan_started = False
        self._greedy_static_path_blocked = False
        self._full_supply_load: tuple[TargetClass, ...] = ()
        self._planned_full_supply_load: tuple[TargetClass, ...] = ()
        self._greedy_started_ns = 0
        self._greedy_scan_elapsed_ns = 0
        self._greedy_scan_last_ns: int | None = None
        self._greedy_last_heading: float | None = None
        self._greedy_progress_rad = 0.0
        self._transport_count = 0
        self._delivered_supply_counts: Counter[TargetClass] = Counter()
        self._inventory_last_delivery_ns: int | None = None
        self._greedy_scan_attempted = False
        self._greedy_opportunity_frame: tuple[int, int] | None = None
        self._transport_target_classes: tuple[TargetClass, ...] = ()
        self._breakup_only = False
        self._near_field_route = GraspRoute.DECIDING
        self._near_field_confirmation_started_ns: int | None = None
        self._near_field_stop_deadline_ns: int | None = None
        self._near_field_handoff_prior: NearFieldHandoffPrior | None = None
        self._near_field_last_failure_diagnostic: str | None = None
        self._near_field_far_reapproach_used = False
        self._near_field_route_rejections: tuple[str, ...] = ()
        self._near_field_route_elapsed_ms = 0.0
        self._near_field_route_candidate_count = 0
        self._return_backup_base_distance_m: float | None = None
        self._initial_field_position = initial_field_position
        self._fallback_field_position = initial_field_position
        self._fallback_last_distance_m: float | None = None
        self._opponent_config = OpponentRemoteConfig()
        self._opponent: OpponentTrack | None = None
        self._opponent_capture_ns = -1
        self._opponent_published_ns = -1
        self._d1_waypoint: FieldPoint | None = None
        self._d1_route_checked: tuple | None = None
        self._d1_blocker: str | None = None
        self._d1_return_leg = False
        self._pose_history: list[_PoseHistoryEntry] = []
        self._wheel_travel_trust: WheelTravelTrust | None = None
        self._wheel_travel_gyro_turn: Callable[[int, int], float | None] | None = None
        self._green_target_field_point: FieldPoint | None = None
        self._green_geometry_capture_ns: int | None = None
        self._green_geometry_deadline_ns: int | None = None
        self._green_geometry_field_point: FieldPoint | None = None
        self._near_field_failures: list[_AttemptFailureRecord] = []
        self._failed_grasp_scene_key: tuple[int, int] | None = None
        self._failed_grasp_scene_entries: list[tuple[TargetClass, FieldPoint]] = []
        self._safe_zone_scan_last_heading: float | None = None
        self._safe_zone_scan_progress_rad = 0.0
        self._cluster_search_angular_velocity_rad_s = (
            config.cluster_search_angular_velocity_rad_s
        )
        self._cluster_search_last_heading: float | None = None
        self._cluster_search_progress_rad = 0.0
        self._relocate_retreat_distance_m: float | None = None
        self._search_patrol_move: _SearchPatrolMove | None = None
        self._search_patrol_next_toward_own: bool | None = None
        self._cluster_align_hold_center: GroundPoint | None = None
        self._cluster_align_lost_since_ns: int | None = None
        self._cluster_align_hold_ns = round(
            float(config.cluster_align_hold_ms) * 1_000_000
        )
        self._consecutive_cluster_losses = 0
        if safe_zone_corner_localizer is not None and not isinstance(
            safe_zone_corner_localizer,
            SafeZoneCornerLocalizer,
        ):
            raise TypeError(
                "safe_zone_corner_localizer must be a SafeZoneCornerLocalizer "
                "or None."
            )
        if static_map is not None and not isinstance(static_map, StaticFieldMap):
            raise TypeError("static_map must be a StaticFieldMap or None.")
        if isinstance(breakup_clearance_mm, bool):
            raise ValueError(
                "breakup_clearance_mm must be a finite nonnegative number."
            )
        try:
            clearance_mm = float(breakup_clearance_mm)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "breakup_clearance_mm must be a finite nonnegative number, "
                f"got {breakup_clearance_mm!r}."
            ) from exc
        if not math.isfinite(clearance_mm) or clearance_mm < 0.0:
            raise ValueError(
                "breakup_clearance_mm must be finite and nonnegative, "
                f"got {breakup_clearance_mm!r}."
            )
        self._breakup_static_map = static_map
        self._breakup_clearance_mm = clearance_mm
        self._safe_zone_corner_localizer = safe_zone_corner_localizer
        self._safe_zone_phase = "idle"
        self._transport_opened = False
        self._latest_heading_rad: float | None = None
        self._raw_heading_rad: float | None = None
        self._heading_offset_rad = 0.0
        self._latest_perception: PerceptionSnapshot | None = None
        self._green_reference_samples: list[GroundPoint] = []
        self._green_reference_last_seen_ns: int | None = None
        self._green_reference: GroundPoint | None = None
        self._green_reference_heading_rad: float | None = None
        self._green_reference_distance_m: float | None = None
        self._green_alignment_started_ns: int | None = None
        self._green_alignment_last_frame_sequence: int | None = None
        self._green_alignment_stable_count = 0
        self._opportunistic_single_green = False
        self._near_field_group_preview = False
        self._green_realign_pending = False
        self._green_realign_done = False
        self._green_preclose_consumed_track_ids: set[int] = set()
        self._green_preclose_carried_count = 0
        self._green_preclose_realign_active = False
        self._green_preclose_frame_floor: int | None = None
        self._green_preclose_recheck_started_ns: int | None = None
        self._green_preclose_recheck_hold_ns = round(
            float(config.green_preclose_recheck_hold_ms) * 1_000_000
        )
        self._safe_zone_confirmation_deadline_ns: int | None = None
        self._safe_zone_observation_deadline_ns: int | None = None
        self._safe_zone_calibration_deadline_ns: int | None = None
        self._safe_zone_calibration_relocated = False
        self._safe_zone_calibration_reposition_target: FieldPoint | None = None
        self._safe_zone_calibration_retreat_base_distance_m: float | None = None
        self._safe_zone_identity_turn_attempted = False
        self._heading_requires_visual_correction = False
        self._heading_anchor_ns = 0
        self._severe_yaw = SevereYawMonitor()
        self._last_severe_yaw: tuple[int, str, float] | None = None
        self._heading_gap_timestamp_ns: int | None = None
        self._safe_zone_acquisition_floor_ns = 0
        self._safe_zone_search_last_heading: float | None = None
        self._safe_zone_search_progress_rad = 0.0
        self._safe_zone_search_deadline_ns: int | None = None
        self._safe_zone_search_failed_reposition_targets: set[FieldPoint] = set()
        self._safe_zone_search_rejected_heading: float | None = None
        self._safe_zone_nominal_observation_pending = False
        self._safe_zone_search_pose_frame: tuple[int, int] | None = None
        self._safe_zone_search_pose_cache: dict[int, SafeZoneCornerPoseObservation | None] = {}
        self._safe_zone_key_samples: list[tuple[GroundPoint | None, GroundPoint | None, GroundPoint | None]] = []
        self._safe_zone_key_last_frame: int | None = None
        self._safe_zone_key_reobserve_until_ns: int | None = None
        self._safe_zone_key_reobserve_frame_floor: int | None = None
        self._safe_zone_keypoint_reverse_base_distance_m: float | None = None
        self._safe_zone_keypoint_reverse_attempted = False
        self._safe_zone_pair_frame: tuple[int, int] | None = None
        self._safe_zone_pair_indices = (0, 1)
        self._safe_zone_observation_frame: tuple[int, int, SafeZoneColor] | None = None
        self._safe_zone_observation_zones: tuple[SafeZoneObservation, ...] = ()
        self._safe_zone_selected_observation: SafeZoneObservation | None = None
        self._safe_zone_calibration_snapshot: PerceptionSnapshot | None = None
        self._safe_zone_calibration_zone: SafeZoneObservation | None = None
        self._safe_zone_keys: tuple[GroundPoint | None, GroundPoint | None, GroundPoint | None] | None = None
        self._safe_zone_calibration_pose: SafeZoneCornerPoseObservation | None = None
        self._safe_zone_d1_opposite_fit: _D1OppositeFit | None = None
        self._safe_zone_calibration_heading_rad: float | None = None
        self._grasp_zone_frame: tuple[int, int] | None = None
        self._grasp_zone_observation: tuple[int, ObservedSafeZone] | None = None
        self._safe_zone_entrance_frame: FieldFeatureDetectionResult | None = None
        self._safe_zone_entrances: dict[tuple[int, TeamColor], SafeZoneEntrance | None] = {}
        self._safe_zone_calibration_prior: FieldPose2D | None = None
        self._safe_zone_d1_capture_floor_ns: int | None = None
        self._safe_zone_d2_capture_floor_ns: int | None = None
        self._delivery_background_close_floor_ns: int | None = None
        self._edge_grasp_retreat: EdgeGraspRetreat | None = None
        self._edge_grasp_delivery_committed = False
        self._delivery_route_locked = False
        self._safe_zone_calibration_last_failure: str | None = None
        self._safe_zone_stop_since_ns: int | None = None
        self._safe_zone_bbox_turn_direction: float | None = None
        self._latest_speed_feedback: tuple[float | None, float | None] = (
            None,
            None,
        )
        self._latest_wheel_feedback_timestamp_ns: int | None = None
        self._path_recovery = False
        self._path_recovery_stopped_ns: int | None = None
        self._path_recovery_posture = GripperPosture.CLOSED
        self._return_phase = "idle"
        self._d2_exit_posture = GripperPosture.CLOSED
        self._d2_exit_gripper_ready_ns = 0
        self._safe_zone_exit_base_distance_m: float | None = None
        self._safe_zone_exit_open_loop_until_ns: int | None = None
        self._safe_zone_final_forward_until_ns: int | None = None
        self._safe_zone_final_target_m_s = 0.0
        self._safe_zone_final_feedback_gap_ns: int | None = None
        self._d2_arrival_ns = 0
        self._safe_zone_d2_retry_attempts = 0
        self._safe_zone_d2_observe_until_ns: int | None = None
        self._d1_line_heading_rad: float | None = None
        self._d1_line_distance_m: float | None = None
        self._d1_line_start_position: FieldPoint | None = None
        self._d1_calibration_offset_mm = (
            self.config.safe_zone_calibration_start_offset_mm
        )
        self._d2_line_heading_rad: float | None = None
        self._d2_line_distance_m: float | None = None
        self._d2_line_start_position: FieldPoint | None = None
        self._latest_cumulative_distance_m: float | None = None
        self._action_settle_phase: str | None = None
        self._action_settle_until_ns: int | None = None
        self._search_frame_floor: int | None = None
        self._cluster_reference_samples: list[GroundPoint] = []
        self._cluster_distance_samples_mm: list[float] = []
        self._cluster_reference: GroundPoint | None = None
        self._cluster_reference_distance_mm: float | None = None
        self._cluster_capture_heading_rad: float | None = None
        self._cluster_reference_field_point: FieldPoint | None = None
        self._cluster_breakup_end_field_point: FieldPoint | None = None
        self._last_cluster_rejection_reason: str | None = None

    @classmethod
    def from_app_config(
        cls,
        config: AppConfig,
        *,
        start_area: MatchStartArea | str | int | None = None,
    ) -> MatchSequence:
        """从唯一运行配置创建策略，不打开任何硬件资源。"""

        from rescue_vision.config import AppConfig

        if not isinstance(config, AppConfig):
            raise TypeError("config must be an AppConfig.")
        if start_area is not None:
            config = configure_match_start_area(config, start_area)
        runtime = config.match
        if not runtime.enabled:
            raise ValueError("match.enabled must be true.")
        if not config.geometry.ground_mapping_enabled:
            raise RuntimeError("Match flow requires ground mapping.")
        gripper = config.motion.gripper.build_calibration()
        if gripper is None:
            raise RuntimeError("Match flow requires gripper calibration.")
        near_field_pickup = GripperWidthPickupSequence(
            opening_retreat_distance_m=config.near_field_grasp.opening_retreat_distance_m,
            opening_retreat_clearance_mm=config.near_field_grasp.clearance_mm,
            opening_blue_sweep_threshold_mm=config.near_field_grasp.opening_blue_sweep_threshold_mm,
            release_open_servo_angles_deg=(gripper.open_left_angle_deg, gripper.open_right_angle_deg),
            target_geometry=config.perception.target_ground_geometry,
            alignment_motion_profile=config.motion.action_profile,
            max_inward_angle_deg=gripper.max_inward_angle_deg,
            near_camera_control=config.near_camera is not None,
            entry_confirmation_enabled=config.near_field_grasp.entry_confirmation_enabled,
            entry_min_inside_fraction=config.near_field_grasp.entry_min_inside_fraction,
            stop_tolerance_mm=config.near_field_grasp.stop_tolerance_mm,
            gripper_full_travel_time_s=gripper.full_travel_time_s,
            forward_speed_m_s=runtime.green_approach_speed_m_s,
            cruise_speed_scale=runtime.pickup_cruise_speed_scale,
            terminal_speed_gain_s_inv=runtime.pickup_terminal_speed_gain_s_inv,
            deceleration_m_s2=min(
                config.near_field_grasp.braking_deceleration_m_s2,
                config.motion.max_linear_deceleration_m_s2,
            ),
            closed_servo_angles_deg=(
                gripper.closed_left_angle_deg,
                gripper.closed_right_angle_deg,
            ),
            max_observation_age_ms=config.processing.max_observation_age_ms,
            alignment_kp_rad_s=runtime.green_alignment_kp_rad_s,
            alignment_max_angular_velocity_rad_s=(
                runtime.green_alignment_max_angular_velocity_rad_s
            ),
            alignment_min_wheel_velocity_m_s=(
                runtime.green_alignment_min_wheel_velocity_m_s
            ),
            alignment_timeout_ms=config.near_field_grasp.alignment_timeout_ms,
            alignment_continue_max_age_ms=(
                config.near_field_grasp.alignment_continue_max_age_ms
            ),
            grasp_commit_max_observation_age_ms=(
                config.near_field_grasp.grasp_commit_max_observation_age_ms
            ),
            stationary_confirm_ms=config.near_field_grasp.stationary_confirm_ms,
            stationary_wait_timeout_ms=config.near_field_grasp.stationary_wait_timeout_ms,
            stationary_max_gyro_rad_s=config.near_field_grasp.stationary_max_gyro_rad_s,
            gyro_calibration=config.motion.odometry.gyro_calibration,
            stationary_exit_gyro_rad_s=(
                config.near_field_grasp.stationary_exit_gyro_rad_s
            ),
            stationary_motion_confirm_ms=(
                config.near_field_grasp.stationary_motion_confirm_ms
            ),
            stationary_encoder_tolerance_counts=(
                config.near_field_grasp.stationary_encoder_tolerance_counts
            ),
            stationary_max_telemetry_gap_ms=(
                config.near_field_grasp.stationary_max_telemetry_gap_ms
            ),
            fine_alignment_zone_rad=config.near_field_grasp.fine_alignment_zone_rad,
            fine_alignment_min_wheel_velocity_m_s=(
                config.near_field_grasp.fine_alignment_min_wheel_velocity_m_s
            ),
        )
        transport_angles = gripper.transport_angles_deg
        if transport_angles is None:
            raise RuntimeError("Match flow requires transport gripper calibration.")
        kinematics = GripperKinematics()
        transport_left_relative_angle_deg = (
            gripper.closed_left_angle_deg - transport_angles[0]
        )
        transport_right_relative_angle_deg = (
            transport_angles[1] - gripper.closed_right_angle_deg
        )
        transport_left_tip = kinematics.left_tip_position(
            transport_left_relative_angle_deg
        )
        transport_right_tip = kinematics.right_tip_position(
            transport_right_relative_angle_deg
        )
        transport_opening_width_mm = transport_left_tip.y - transport_right_tip.y
        if not math.isfinite(transport_opening_width_mm) or transport_opening_width_mm <= 0.0:
            raise RuntimeError(
                "Match flow transport gripper calibration produces an invalid opening."
            )
        initial = config.match.start_pose(config.match.start_area).pose
        sequence = cls(
            runtime,
            tracker=config.tracking.build_tracker(),
            gripper_full_travel_time_s=gripper.full_travel_time_s,
            team_color=config.world.team_color,
            initial_field_position=initial.position,
            near_field_pickup=near_field_pickup,
            near_field_grasp_config=config.near_field_grasp,
            transport_corridor_half_width_mm=transport_opening_width_mm / 2.0,
            breakup_target_geometry=config.perception.target_ground_geometry,
            near_camera_control=config.near_camera is not None,
            gripper_half_open_servo_angles_deg=gripper.transport_angles_deg,
            supply_confirmation=(
                SupplyConfirmationWindow(config.near_detection.supply_vote_required,
                                         config.near_detection.supply_vote_window)
                if cls is MatchSequence and config.near_camera is not None and not config.match.finals_single_pickup else None
            ),
        )
        if cls is MatchSequence:
            sequence._opponent_config = config.opponent_remote
            sequence._wheel_travel_trust = WheelTravelTrust(
                config.localization.center_cross,
                max_observation_age_ms=config.processing.max_observation_age_ms,
            )
            if config.near_camera is not None and not config.match.finals_single_pickup:
                sequence._start_zone_relaunch_pose = initial
        sequence._safe_zone_corner_localizer = config.build_safe_zone_corner_localizer()
        sequence._breakup_static_map = config.world.static_map
        sequence._breakup_clearance_mm = (
            config.match.robot_footprint_radius_mm
            + config.match.safety_margin_mm
        )
        sequence._motion_gyro_z_sign = config.motion.odometry.gyro_z_sign
        sequence._motion_profile = config.motion.action_profile
        sequence._motion_wheel_track_m = config.motion.wheel_track_m or 0.2
        sequence._motion_max_wheel_speed_m_s = config.motion.max_wheel_velocity_m_s
        sequence._motion_max_angular_rad_s = config.motion.max_angular_velocity_rad_s
        sequence._motion_wheel_weights = (config.motion.left_wheel_speed_weight,
                                         config.motion.right_wheel_speed_weight)
        return sequence

    @classmethod
    def for_safe_zone_d2(
        cls, config: AppConfig, *, exit_distance_m: float | None = None,
    ) -> tuple[MatchSequence, FieldPose2D]:
        """Use the formal D1/D2 chain for one delivery from a hand-placed pose."""
        match_exit_distance_m = config.match.safe_zone_exit_distance_m
        if exit_distance_m is None:
            exit_distance_m = match_exit_distance_m * 0.75
        if not 0.0 < exit_distance_m < match_exit_distance_m:
            raise ValueError(
                f"exit_distance_m={exit_distance_m:g} must be positive and shorter than "
                f"the formal match exit distance of {match_exit_distance_m:g} m."
            )
        runtime = replace(
            config.match,
            required_transports=1,
            safe_zone_exit_distance_m=exit_distance_m,
            d3_delivery=replace(config.match.d3_delivery, enabled=False),
        )
        sequence = cls.from_app_config(replace(config, match=runtime))
        prior = FieldPose2D(
            sequence._safe_zone_d1_target(), sequence._safe_zone_forward_heading_rad(),
        )
        sequence._initial_field_position = prior.position
        sequence._fallback_field_position = prior.position
        sequence._safe_zone_d2_trial = True
        sequence._start_zone_relaunch_pose = None
        return sequence, prior

    @classmethod
    def for_timed_d2_push_trial(cls, config: AppConfig) -> tuple[MatchSequence, float]:
        """从手摆入区朝向直接进入正式 D2 末段，无需视觉或赛场发车。"""
        config = replace(config, match=replace(
            config.match, required_transports=1,
            safe_zone_d2_retry=replace(config.match.safe_zone_d2_retry, enabled=False),
        ))
        sequence = cls.from_app_config(config)
        sequence._started = True
        sequence.state = MatchState.TRANSPORT_RELEASE
        sequence._safe_zone_phase = "closing_before_final_forward"
        return sequence, sequence._safe_zone_forward_heading_rad()

    @property
    def grasp_task(self) -> GraspTask | None:
        return self._grasp_task

    def set_d3_camera_model(self, camera_model: CameraModel | None) -> None:
        """Bind the calibrated, undistorted main image used for D3 centering."""
        self._d3_camera_model = camera_model

    def _same_target_identity_tolerance_mm(self) -> float:
        """同一物理目标身份判定的场地坐标容差。

        必须窄于成团尺度：相邻物资不能被并入同一物理目标；机器人系
        位移经采集位姿补偿后只剩里程漂移，不需要更宽的容差。
        """

        return min(100.0, self.config.cluster_group_ground_mm)

    def _adopt_grasp_task(self, timestamp_ns: int, *, track_id: int | None,
                          target_class: TargetClass | None, point: GroundPoint | None,
                          field: FieldPoint | None) -> None:
        task = self._grasp_task
        same = task is not None and (
            (field is not None and task.entry_field is not None
             and target_class is task.entry_class
             and math.hypot(field.x-task.entry_field.x, field.y-task.entry_field.y)
                 <= self._same_target_identity_tolerance_mm())
            or (track_id is not None and track_id == task.entry_track_id
                and target_class is task.entry_class)
        )
        if same:
            return
        # 换一个候选本身不是原目标物理失败；真实失败在退出点记录。
        self._grasp_task = GraspTask(
            self._next_grasp_task_id, timestamp_ns,
            (self._greedy_started_ns if self._greedy_active else timestamp_ns)
            + round(self.config.grasp_task_timeout_ms * 1e6),
            track_id, target_class, field, point, last_progress_ns=timestamp_ns,
        )
        self._next_grasp_task_id += 1

    def _member_continues_grasp_entry(
        self,
        member: GraspTarget,
        task: GraspTask,
        timestamp_ns: int,
    ) -> bool:
        """判断近场计划成员是否仍是任务入口的同一物理目标。

        机器人系坐标会随接近、制动整体平移，同一物理目标只能按采集
        位姿补偿后的场地坐标判断；交接命中、入口场地锚点和主 tracker
        的入口轨迹都算关联线索，解团推移换号不应被误认成换目标。
        """

        if member.handoff_matched:
            return True
        observation = member.observation
        point = observation.ground_point
        if point is None:
            return False
        pose = self._pose_at(observation.capture_timestamp_ns)
        if pose is None:
            return False
        member_field = self._field_point_from_pose(pose, point)
        tolerance = self._same_target_identity_tolerance_mm()
        if (
            task.entry_field is not None
            and (task.entry_class is None
                 or observation.target_class is task.entry_class)
            and math.hypot(
                member_field.x - task.entry_field.x,
                member_field.y - task.entry_field.y,
            ) <= tolerance
        ):
            return True
        entry_track = None if task.entry_track_id is None else next(
            (
                item
                for item in self._tracker.tracks
                if item.track_id == task.entry_track_id
            ),
            None,
        )
        if entry_track is not None and self._target_is_fresh(entry_track, timestamp_ns):
            track_field = self._field_point_for_target(entry_track)
            if (
                track_field is not None
                and observation.target_class is entry_track.target_class
                and math.hypot(
                    member_field.x - track_field.x,
                    member_field.y - track_field.y,
                ) <= tolerance
            ):
                return True
        return False

    def _refresh_grasp_task_entry(self, member: GraspTarget) -> None:
        """把任务入口锚定到当前可执行核心成员的几何。

        同一物理目标经过接近、制动或解团推移后，入口的机器人系/场地
        锚点跟随最新可靠几何；主 tracker 轨迹只作关联线索重新映射，
        失败记录使用各自记录时的区域点，不随锚点漂移。
        """

        task = self._grasp_task
        point = member.observation.ground_point
        if task is None or point is None:
            return
        pose = self._pose_at(member.observation.capture_timestamp_ns)
        if pose is not None:
            task.entry_field = self._field_point_from_pose(pose, point)
        task.entry_ground = point
        task.entry_class = member.observation.target_class
        matches = [(math.hypot(item.ground_point.x-point.x, item.ground_point.y-point.y), item)
                   for item in self._tracker.tracks
                   if item.target_class is task.entry_class and item.ground_point is not None]
        selected = min(matches, key=lambda pair: pair[0])[1] if matches else None
        task.entry_track_id = None if selected is None else selected.track_id
        self._selected_track_id = task.entry_track_id

    def _refresh_grasp_association(self, timestamp_ns: int) -> None:
        task = self._grasp_task
        if (task is None or task.entry_field is None or self.state not in {
                MatchState.TRANSPORT_ALIGN_GREEN, MatchState.TRANSPORT_APPROACH_GREEN}):
            return
        selected = self._selected_target()
        if (selected is not None and selected.target_class is task.entry_class
                and self._target_is_fresh(selected, timestamp_ns)):
            # A live identity owns the approach, including short coasting or
            # missing K0. Nearby tracks cannot steal it through anchor ranking.
            return
        matches = []
        for target in self._tracker.tracks:
            if target.target_class is not task.entry_class or not self._target_is_fresh(target, timestamp_ns):
                continue
            point = self._field_point_for_target(target)
            if point is not None:
                distance = math.hypot(point.x-task.entry_field.x, point.y-task.entry_field.y)
                if distance <= min(100.0, self.config.cluster_group_ground_mm):
                    matches.append((distance, target))
        matches.sort(key=lambda item: item[0])
        if matches and (len(matches) == 1 or matches[1][0]-matches[0][0] > 20.0):
            if task.outside_zone_track_id is not None and task.outside_zone_track_id == self._selected_track_id:
                task.outside_zone_track_id = matches[0][1].track_id
            self._selected_track_id = matches[0][1].track_id
            self._selected_green_ground = matches[0][1].ground_point

    def _mark_breakup_targets(self, preparation: GraspPreparation) -> bool:
        """Freeze the group's scoring objectives before alignment or contact."""
        plan = preparation.recovery_plan
        pose = self._pose_at(preparation.capture_timestamp_ns)
        if plan is None or pose is None:
            return False
        members = tuple(item for item in preparation.targets
                        if item.track_id in plan.member_ids and item.observed
                        and item.selectable and item.observation.ground_point is not None
                        and item.observation.target_class in {
                            TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE,
                            TargetClass.ORANGE_INJURED,
                        })
        if not members:
            return False
        members = tuple(sorted(
            members,
            key=lambda item: (
                item.track_id != plan.aim_id,
                item.observation.target_class is not TargetClass.ORANGE_INJURED,
                item.track_id,
            ),
        ))
        if self._grasp_task is None:
            entry = next((item for item in members
                          if item.observation.target_class in self.near_field_policy.allowed_classes), None)
            if entry is None:
                return False
            point = entry.observation.ground_point
            self._adopt_grasp_task(preparation.capture_timestamp_ns, track_id=None,
                                  target_class=entry.observation.target_class, point=point,
                                  field=self._field_point_from_pose(pose, point))
        task = self._grasp_task
        assert task is not None
        aim_member = next(
            (item for item in members if item.track_id == plan.aim_id),
            None,
        )
        if (
            aim_member is not None
            and aim_member.observation.target_class is TargetClass.ORANGE_INJURED
        ):
            aim_point = aim_member.observation.ground_point
            assert aim_point is not None
            task.entry_class = TargetClass.ORANGE_INJURED
            task.entry_ground = aim_point
            task.entry_field = self._field_point_from_pose(pose, aim_point)
            task.entry_track_id = aim_member.track_id
        # A further recovery cannot silently replace the original physical group.
        if not task.marked_targets:
            task.marked_targets = tuple(BreakupMarkedTarget(
                item.observation.target_class,
                self._field_point_from_pose(pose, item.observation.ground_point),
                preparation.capture_timestamp_ns, pose.cumulative_distance_m,
                next((track.track_id for track in self._tracker.tracks
                      if track.last_seen_timestamp_ns == preparation.capture_timestamp_ns
                      and track.target_class is item.observation.target_class
                      and track.ground_point == item.observation.ground_point), None),
            ) for item in members)
        return True

    def _mark_misgrasp_targets(self, timestamp_ns: int) -> None:
        """Keep measured scoring blocks in the release footprint for regrasp."""
        if not self.near_field_enabled or self._grasp_task is not None:
            return
        scene = self._latest_perception
        pose = None if scene is None else self._pose_at(scene.capture_timestamp_ns)
        if pose is None:
            return
        members = tuple(target for target in self._breakup_targets(timestamp_ns)
                        if target.target_class in {
                            TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE,
                            TargetClass.ORANGE_INJURED,
                        } and self._target_in_misgrasp_release(target)
                        and not self._candidate_in_safe_zone(self._track_for_id(target.track_id), scene))
        eligible = tuple(target for target in members
                         if target.target_class in self.near_field_policy.allowed_classes)
        if not eligible:
            return
        entry = min(eligible, key=lambda target: (
            target.target_class is not TargetClass.ORANGE_INJURED,
            math.hypot(target.center.x, target.center.y), target.track_id))
        self._adopt_grasp_task(timestamp_ns, track_id=entry.track_id,
                              target_class=entry.target_class, point=entry.center,
                              field=self._field_point_from_ground(entry.center))
        task = self._grasp_task
        assert task is not None
        marks = []
        for target in members:
            field = self._field_point_from_ground(target.center)
            assert field is not None
            marks.append(BreakupMarkedTarget(
                target.target_class, field, target.capture_timestamp_ns,
                pose.cumulative_distance_m, target.track_id,
            ))
        task.marked_targets = tuple(marks)

    def _update_breakup_marks(self, timestamp_ns: int) -> None:
        task, scene = self._grasp_task, self._latest_perception
        if task is None or not task.marked_targets or scene is None:
            return
        pose = self._pose_at(scene.capture_timestamp_ns)
        plan = (self._breakup_proposal if self.state is MatchState.BREAKUP_SETTLE
                else self._breakup_plan)
        if pose is None or plan is None or not self._fresh_perception(scene, timestamp_ns):
            return
        observations = [(index, item, self._field_point_from_pose(pose, item.ground_point))
                        for index, item in enumerate(scene.observations)
                        if item.ground_point is not None
                        and item.ground_point.x > 0.0
                        and self._observation_is_selectable(item, scene)]
        proposals = []
        c, s = math.cos(plan.heading_rad), math.sin(plan.heading_rad)
        for mark in task.marked_targets:
            if scene.capture_timestamp_ns <= mark.capture_timestamp_ns:
                continue
            # Allow measured contact travel along the push ray, but do not write
            # the predicted displacement back as an observed position.
            base = self._breakup_forward_base_distance_m
            peak = pose.cumulative_distance_m if base is None else max(
                pose.cumulative_distance_m, base + self._breakup_actual_forward_mm / 1000)
            push_mm = min(plan.forward_distance_mm,
                          max(0.0, peak-mark.capture_distance_m)*1000)
            if self.state not in {MatchState.BREAKUP_FORWARD, MatchState.BREAKUP_BACKWARD}:
                push_mm = 0.0
            tolerance = self._same_target_identity_tolerance_mm()
            matches = []
            for index, item, point in observations:
                if item.target_class is not mark.target_class:
                    continue
                dx, dy = point.x-mark.field_point.x, point.y-mark.field_point.y
                along, lateral = c*dx+s*dy, -s*dx+c*dy
                residual = math.hypot(along-_clamp(along, 0.0, push_mm), lateral)
                if residual <= tolerance:
                    matches.append((residual, index, point, item))
            matches.sort(key=lambda match: (match[0], match[1]))
            if matches and (len(matches) == 1 or matches[1][0]-matches[0][0] > 20.0):
                proposals.append((mark, matches[0]))
        for mark, (_, index, point, item) in proposals:
            if sum(match[1] == index for _, match in proposals) != 1:
                continue
            mark.field_point = point
            mark.capture_timestamp_ns = scene.capture_timestamp_ns
            mark.capture_distance_m = pose.cumulative_distance_m
            mark.track_id = next((track.track_id for track in self._tracker.tracks
                                  if track.frame_sequence == scene.frame_sequence
                                  and track.target_class is item.target_class
                                  and track.ground_point == item.ground_point), None)

    def _breakup_grasp_prior(self, timestamp_ns: int) -> NearFieldHandoffPrior | None:
        """Use the last measured block to rank fresh plans after retreat."""
        task = self._grasp_task
        pose = self._pose_at(timestamp_ns)
        if task is None or pose is None:
            return None
        allowed = self.near_field_policy.allowed_classes
        limit = self._near_field_handoff_range_mm()
        c, s = math.cos(pose.heading_rad), math.sin(pose.heading_rad)
        candidates = []
        for mark in task.marked_targets:
            if mark.target_class not in allowed:
                continue
            dx, dy = mark.field_point.x - pose.position.x, mark.field_point.y - pose.position.y
            point = GroundPoint(c * dx + s * dy, -s * dx + c * dy)
            distance = math.hypot(point.x, point.y)
            if point.x > 0.0 and distance <= limit:
                candidates.append((mark, point, distance))
        best = min(candidates, key=lambda item: (item[0].target_class is not task.entry_class,
                                                 -item[0].capture_timestamp_ns, item[2]), default=None)
        if best is None:
            return None
        mark, point, _ = best
        return NearFieldHandoffPrior(mark.target_class, point, mark.track_id)

    def grasp_task_diagnostic(self, timestamp_ns: int) -> str:
        task = self._grasp_task
        if task is None:
            return "grasp_task=none"
        return (f"grasp_task={task.task_id} task_stage={self.state.value} "
                f"entry_track={task.entry_track_id} entry_field={task.entry_field} "
                f"core={tuple(member.track_id for member in task.core)} "
                f"outside_zone_track={task.outside_zone_track_id} outside_zone_grasp={task.outside_zone_grasp} "
                f"scene_revision={task.scene_revision} recoveries={task.recovery_count} alignment_used={task.alignment_used} "
                f"scene_floor_ns={task.scene_floor_ns} "
                f"marked_targets={tuple((m.target_class.value, m.track_id, m.field_point, m.capture_timestamp_ns) for m in task.marked_targets)} "
                f"blocking={task.blocking} last_progress_ns={task.last_progress_ns} "
                f"task_deadline_ns={task.deadline_ns}")

    @property
    def selected_track_id(self) -> int | None:
        return self._selected_track_id

    @property
    def preview_selected_track_ids(self) -> tuple[int, ...]:
        """返回当前流程选中的目标 ID，供本地预览叠加使用。

        远场单目标、解团时锁定的目标团和近场已锁定的多目标计划都通过同一
        入口提供。这里不返回候选全集；候选仍由感知帧中的普通 bbox 表示。
        """

        selected: set[int] = set()
        if self._selected_track_id is not None:
            selected.add(self._selected_track_id)
        if self._near_field_pickup is not None:
            if self._near_field_pickup.active_plan is not None:
                selected.update(self._near_field_pickup.active_plan.member_ids)
            elif self._near_field_pickup.locked_ids is not None:
                selected.update(self._near_field_pickup.locked_ids)
        if not selected:
            selected.update(self._cluster_selected_track_ids)
        return tuple(sorted(selected))

    @property
    def preview_remaining_target_counts(self) -> dict[TargetClass, int]:
        """返回扣除当前载荷、己方交付和双方安全区已知数量后的场上余量。"""

        return self._remaining_field_target_counts()

    def preview_selected_targets(
        self,
        frame_sequence: int,
        capture_timestamp_ns: int,
    ) -> tuple[TrackedTarget, ...]:
        """返回属于指定图像帧的当前选中轨迹，避免预览错配旧 bbox。"""

        if (
            isinstance(frame_sequence, bool)
            or not isinstance(frame_sequence, int)
            or frame_sequence < 0
        ):
            raise ValueError("frame_sequence must be a non-negative integer.")
        if (
            isinstance(capture_timestamp_ns, bool)
            or not isinstance(capture_timestamp_ns, int)
            or capture_timestamp_ns < 0
        ):
            raise ValueError("capture_timestamp_ns must be a non-negative integer.")
        selected = set(self.preview_selected_track_ids)
        if self._grasp_task is not None:
            selected.update(mark.track_id for mark in self._grasp_task.marked_targets
                            if mark.track_id is not None
                            and mark.capture_timestamp_ns == capture_timestamp_ns)
        tracks = self._preview_target_history.get(
            (frame_sequence, capture_timestamp_ns),
            self._tracker.tracks,
        )
        return tuple(
            target
            for target in tracks
            if target.track_id in selected
            and target.frame_sequence == frame_sequence
            and target.last_seen_timestamp_ns == capture_timestamp_ns
        )

    def observe_grasp_motion(self, message: OdometryImu) -> None:
        """将真实轮编码器和IMU样本交给近场几何有效性检查。"""
        previous = self._stationary_motion.latest
        self._stationary_motion.observe(message)
        if (self._grasp_task is not None and previous is not None
                and message.sample_timestamp_us > previous.sample_timestamp_us
                and 0 <= message.received_timestamp_ns-previous.received_timestamp_ns <= self._stationary_motion.max_gap_ns
                and math.isfinite(message.gyro_z_rad_s)
                and self._stationary_motion.invalid_reason in {"rotation", "encoder_motion"}):
            self._grasp_task.last_progress_ns = message.received_timestamp_ns

    @property
    def near_field_enabled(self) -> bool:
        return self._near_field_pickup is not None

    @property
    def near_field_session_id(self) -> int:
        return self._near_field_session_id

    @property
    def near_field_locked_ids(self) -> tuple[int, ...] | None:
        return (
            None
            if self._near_field_pickup is None
            else self._near_field_pickup.locked_ids
        )

    @property
    def near_field_active_plan(self) -> NearFieldGraspPlan | None:
        return (
            None
            if self._near_field_pickup is None
            else self._near_field_pickup.active_plan
        )

    @property
    def near_field_result(self) -> GripperWidthPickupResult | None:
        return (
            None
            if self._near_field_pickup is None
            else self._near_field_pickup.result
        )

    @property
    def near_field_route(self) -> GraspRoute:
        return self._near_field_route

    @property
    def near_field_handoff_prior(self) -> NearFieldHandoffPrior | None:
        """返回当前近场决策阶段使用的远场目标先验。"""

        return self._near_field_handoff_prior

    @property
    def near_field_last_failure_diagnostic(self) -> str | None:
        """返回最近一次近场路由失败的结构化诊断文本。"""

        return self._near_field_last_failure_diagnostic

    @property
    def near_field_route_diagnostic(self) -> str:
        elapsed = self._near_field_route_elapsed_ms
        return (
            f"route={self._near_field_route.value},"
            f"far_reapproach_used={self._near_field_far_reapproach_used},"
            f"candidates={self._near_field_route_candidate_count},"
            f"confirmation_ms={elapsed:.1f},"
            f"failure_trace_records={len(self._near_field_failures)},"
            f"rejections={self._near_field_route_rejections}"
        )

    def near_field_confirmation_diagnostic(
        self,
        timestamp_ns: int,
        preparation: GraspPreparation | None = None,
    ) -> str:
        """返回近场窗口、确认进度和两种年龄诊断。"""

        if (
            isinstance(timestamp_ns, bool)
            or not isinstance(timestamp_ns, int)
            or timestamp_ns < 0
        ):
            raise ValueError("timestamp_ns must be a non-negative integer.")
        started = self._near_field_confirmation_started_ns
        elapsed = (
            None
            if started is None
            else max(0.0, (timestamp_ns - started) / 1_000_000.0)
        )
        prior = self._near_field_handoff_prior
        if prior is None:
            prior_text = "none"
        else:
            prior_text = (
                f"track={prior.source_track_id},class={prior.target_class.value},"
                f"xy=({prior.ground_point.x:.1f},{prior.ground_point.y:.1f})"
            )
        scene = self._latest_perception
        if preparation is None:
            plan_age_text = "none"
            preparation_age_text = "none"
            confirmation_text = "none"
            capture_age_text = ("none" if scene is None or scene.capture_timestamp_ns > timestamp_ns
                                else f"{(timestamp_ns - scene.capture_timestamp_ns) / 1e6:.1f}")
        else:
            capture_age = timestamp_ns - preparation.capture_timestamp_ns
            capture_age_text = (
                "none" if capture_age < 0 else f"{capture_age / 1_000_000.0:.1f}"
            )
            plan_age = preparation.plan_age_ns(timestamp_ns)
            preparation_age = preparation.preparation_age_ns(timestamp_ns)
            plan_age_text = (
                "none" if plan_age is None else f"{plan_age / 1_000_000.0:.1f}"
            )
            preparation_age_text = (
                "none"
                if preparation_age is None
                else f"{preparation_age / 1_000_000.0:.1f}"
            )
            confirmation_text = (
                f"{preparation.confirmation_count}/"
                f"{preparation.confirmation_required}"
            )
        started_text = "none" if started is None else f"{started / 1_000_000.0:.1f}"
        elapsed_text = "none" if elapsed is None else f"{elapsed:.1f}"
        deadline_text = (
            "none"
            if started is None
            else f"{(started + round(self._near_field_handoff_timeout_ms() * 1_000_000.0)) / 1_000_000.0:.1f}"
        )
        evidence_reason = self._near_field_evidence_rejection
        since = self._stationary_motion.stationary_since(timestamp_ns)
        if evidence_reason == "none" and self.near_field_active_plan is None:
            if scene is None:
                evidence_reason = "perception_missing"
            elif since is None:
                evidence_reason = "stationary_evidence_unavailable"
            elif scene.capture_timestamp_ns < since:
                evidence_reason = "capture_before_stationary"
            elif self._grasp_task is not None and scene.capture_timestamp_ns <= self._grasp_task.scene_floor_ns:
                evidence_reason = "capture_before_scene_floor"
            elif not self.grasp_scene_capture_valid(scene, timestamp_ns):
                evidence_reason = "capture_or_result_expired"
            elif preparation is None:
                evidence_reason = "planning_pending" if self.grasp_planning_pending else "preparation_missing"
        return (
            f"confirmation_started_ms={started_text} "
            f"confirmation_elapsed_ms={elapsed_text} "
            f"attempt_deadline_ms={deadline_text} "
            f"stop_deadline_ns={self._near_field_stop_deadline_ns} "
            f"alignment_deadline_ns={None if self._near_field_pickup is None else self._near_field_pickup.alignment_deadline_ns} "
            f"post_settle_ns={None if self._near_field_pickup is None else self._near_field_pickup.post_settle_started_ns} "
            f"no_plan_budget_ms={self._near_field_no_plan_wait_ms():.1f} "
            f"planning_pending={self.grasp_planning_pending} "
            f"planning_frame={self._grasp_planning_frame if self._grasp_planning_session_id == self._near_field_session_id else None} "
            f"planning_elapsed_ms={None if self.grasp_planning_deadline_ns is None else (timestamp_ns-self._grasp_planning_started_ns)/1e6} "
            f"planning_capture_age_ms={None if self.grasp_planning_deadline_ns is None else (timestamp_ns-self._grasp_planning_capture_ns)/1e6} "
            f"planning_deadline_ns={self.grasp_planning_deadline_ns} "
            f"capture_age_ms={capture_age_text} "
            f"plan_age_ms={plan_age_text} "
            f"preparation_age_ms={preparation_age_text} "
            f"confirmation={confirmation_text} "
            f"evidence_rejection={evidence_reason} "
            f"scene_capture_ns={None if self._latest_perception is None else self._latest_perception.capture_timestamp_ns} "
            f"stationary_since_ns={self._stationary_motion.stationary_since(timestamp_ns)} "
            f"scan_elapsed_ms={self._greedy_scan_elapsed_ns / 1e6:.1f} "
            f"scan_wall_age_ms={(timestamp_ns - self._greedy_started_ns) / 1e6 if self._greedy_active else 0.0:.1f} "
            f"greedy_deadline_ns={self._greedy_started_ns + round(self.config.grasp_task_timeout_ms * 1e6) if self._greedy_active else None} "
            f"handoff_prior={prior_text} "
            f"{self.grasp_task_diagnostic(timestamp_ns)} "
            + (self._near_field_pickup.motion_diagnostic(timestamp_ns)
               if self._near_field_pickup is not None else "")
        )

    def near_field_progress_mm(self, cumulative_distance_m: float | None) -> float:
        if self._near_field_pickup is None:
            return 0.0
        return self._near_field_pickup.progress_mm(cumulative_distance_m)

    def near_field_plan_path_clear(
        self,
        plan: NearFieldGraspPlan,
        heading_rad: float | None,
        *,
        cumulative_distance_m: float | None = None,
    ) -> bool | None:
        if not isinstance(plan, NearFieldGraspPlan):
            raise TypeError("plan must be a NearFieldGraspPlan.")
        pickup = self._near_field_pickup
        if (pickup is not None and pickup.active_plan is not None
                and pickup.state in {GripperWidthPickupState.OPENING,
                    GripperWidthPickupState.FORWARD, GripperWidthPickupState.STOPPING}):
            # The worker's last preparation still describes the capture pose.
            # Once moving, validate the frozen stroke's remainder from now;
            # adding its original length again moves the endpoint each poll.
            distance = (self._latest_cumulative_distance_m
                        if cumulative_distance_m is None else cumulative_distance_m)
            if distance is None or heading_rad is None:
                return None
            remaining_mm = (0.0 if pickup.state is GripperWidthPickupState.STOPPING
                            else max(0.0, pickup.active_plan.forward_distance_mm
                                     - pickup.progress_mm(distance)))
            task = self._grasp_task
            forward_heading = pickup._forward_heading_rad if pickup._forward_heading_rad is not None else heading_rad
            if task is not None and task.side_grasp is not None:
                assert self._last_timestamp_ns is not None
                return self._side_handoff_blocker(
                    self._last_timestamp_ns, task, pickup.active_plan, forward_heading,
                    remaining_mm=remaining_mm) is None
            return self._near_field_segment_clear(
                forward_heading, remaining_mm / 1000.0, grasping=True,
                check_safe_zone=self._grasp_task is None or not self._grasp_task.outside_zone_grasp)
        return self._near_field_path_clear(plan, heading_rad)

    @property
    def breakup_preview_plan(self) -> BreakupPlan | None:
        if not self._dynamic_breakup_enabled or self.state not in self._BREAKUP_ACCELERATION_LIMIT_STATES:
            return None
        return self._breakup_plan or self._breakup_proposal

    @property
    def breakup_observing(self) -> bool:
        # 解团确认只消费 MatchSequence 自己的当前帧，不启动近场抓取准备器。
        # CLOSE_GRIPPER_SPIN 仅用于固定动作入口；正式解团闭爪后回到当前抓取任务。
        return self._dynamic_breakup_enabled and self.state is MatchState.CLOSE_GRIPPER_SPIN

    @property
    def breakup_last_failure_diagnostic(self) -> str | None:
        """Return the most recent bounded breakup failure for telemetry."""

        return self._breakup_last_failure_diagnostic

    def near_field_observation_window_open(self, timestamp_ns: int) -> bool:
        """真实静止后即可准备方案；必要转向另等停稳确认。"""

        if (
            isinstance(timestamp_ns, bool)
            or not isinstance(timestamp_ns, int)
            or timestamp_ns < 0
        ):
            raise ValueError("timestamp_ns must be a non-negative integer.")
        since = self._stationary_motion.stationary_since(timestamp_ns)
        latest = self._stationary_motion.latest
        if (since is None or latest is None
                or latest.received_timestamp_ns - since
                < round(self._motion_profile.stationary_confirm_time_s * 1e9)):
            return False
        if self.breakup_observing:
            return self._breakup_stopped_ns is not None
        if self.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            return False
        pickup = self._near_field_pickup
        if pickup is not None and pickup.state is GripperWidthPickupState.ALIGNING:
            pickup.account_alignment_stop(timestamp_ns)
            if pickup.post_settle_started_ns is None:
                return False
            if not (self._grasp_planning_result_consumed
                    and self._grasp_planning_session_id == self._near_field_session_id
                    and self._grasp_planning_scene_floor_ns >= pickup.post_settle_started_ns):
                self._near_field_confirmation_started_ns = pickup.post_settle_started_ns
        if (
            self._near_field_route is GraspRoute.DECIDING
            and (self._near_field_confirmation_started_ns is None
                 or since > self._near_field_confirmation_started_ns)
        ):
            # A quiet sample before the brake finishes may be followed by
            # actual motion. Charge that motion to the fixed stop budget;
            # the new physical stopped interval gets its own frame window.
            self._near_field_confirmation_started_ns = timestamp_ns
            window_ms = self._grasp_observation_window_ms()
            config = self._near_field_grasp_config or NearFieldGraspConfig()
            submit_ms = self._near_field_handoff_timeout_ms()
            reserve_ms = self._stationary_motion.max_gap_ns / 1e6
            self._near_field_no_plan_budget_ms = min(
                max(config.no_plan_wait_ms, window_ms),
                max(0.0, submit_ms - reserve_ms),
            )
        return True

    def _grasp_observation_window_ms(self) -> float:
        samples = self._near_field_result_timing
        if len(samples) >= 3:
            delivery_ns = median(delay_ns for _, delay_ns in samples)
            interval_ns = median(
                newer[0] - older[0] for older, newer in zip(samples, tuple(samples)[1:])
            )
            window_ms = (delivery_ns + 2 * interval_ns) / 1e6
        else:
            window_ms = 600.0
            scene = self._latest_perception
            if scene is not None and self._perception_interval_ns is not None:
                delivery_ns = scene.result_timestamp_ns - scene.capture_timestamp_ns
                window_ms = max(window_ms, (delivery_ns + 2 * self._perception_interval_ns) / 1e6)
        return window_ms

    def record_grasp_planning_submission(self, snapshot: PerceptionSnapshot, timestamp_ns: int) -> None:
        """Latch computation once per session or post-motion scene floor."""
        pickup = self._near_field_pickup
        floor_ns = max(
            0 if self._grasp_task is None else self._grasp_task.scene_floor_ns,
            0 if pickup is None else (pickup.post_settle_started_ns or 0),
        )
        if (self._grasp_planning_session_id == self._near_field_session_id
                and floor_ns <= self._grasp_planning_scene_floor_ns):
            return
        self._grasp_planning_session_id = self._near_field_session_id
        self._grasp_planning_scene_floor_ns = floor_ns
        self._grasp_planning_result_consumed = False
        self._grasp_planning_started_ns = timestamp_ns
        self._grasp_planning_frame = snapshot.frame_sequence
        self._grasp_planning_capture_ns = snapshot.capture_timestamp_ns
        config = self._near_field_grasp_config or NearFieldGraspConfig()
        self._grasp_planning_deadline_ns = timestamp_ns + round(config.alignment_timeout_ms * 1e6)

    @property
    def grasp_planning_deadline_ns(self) -> int | None:
        """Only the current session owns the fixed computation deadline."""
        return (self._grasp_planning_deadline_ns
                if self._grasp_planning_session_id == self._near_field_session_id else None)

    def grasp_recovery_context(self, snapshot: PerceptionSnapshot) -> BreakupSceneContext | None:
        """Capture-pose inputs only; the worker owns combination and boundary search."""
        task = self._grasp_task
        if (not self._dynamic_breakup_enabled
                or (self._transport_target_classes and not self._greedy_active)
                or (self._greedy_active and not self._can_greedy_pickup())
                or self._breakup_static_map is None
                or (task is not None and (task.side_grasp is not None
                                         or task.recovery_count >= self.config.breakup_max_attempts))):
            return None
        pose = self._pose_at(snapshot.capture_timestamp_ns)
        if pose is None:
            return None
        attempt = 1 if task is None else task.recovery_count + 1
        return BreakupSceneContext(
            self.config, pose.position, pose.heading_rad, self._breakup_static_map,
            self._physical_field_bounds(), GripperKinematics().left_tip_position(0).x,
            self._breakup_plan if task is not None and task.recovery_count else None,
            attempt,
            None if task is None or self._greedy_active else task.entry_field,
            observed_zone=self._observed_grasp_zone(
                snapshot, max(snapshot.result_timestamp_ns, self._last_timestamp_ns or 0),
            ),
        )

    def _observed_grasp_zone(
        self, snapshot: PerceptionSnapshot | None, timestamp_ns: int,
    ) -> ObservedSafeZone | None:
        """Fit the visible boundary once per frame without changing the vehicle pose."""
        localizer, static_map = self._safe_zone_corner_localizer, self._breakup_static_map
        if localizer is None or static_map is None:
            return None
        if snapshot is not None and snapshot.field_features is not None:
            frame = snapshot.capture_timestamp_ns, snapshot.frame_sequence
            if ((self._grasp_zone_frame is None or frame > self._grasp_zone_frame)
                    and self._safe_zone_snapshot_recent(snapshot, timestamp_ns)
                    and (pose := self._pose_at(snapshot.capture_timestamp_ns)) is not None):
                self._grasp_zone_frame = frame
                prior = (self._safe_zone_calibration_pose.pose
                         if snapshot is self._safe_zone_calibration_snapshot and self._safe_zone_calibration_pose is not None
                         else FieldPose2D(pose.position, pose.heading_rad))
                measured = self._grasp_zone_from_snapshot(snapshot, prior, timestamp_ns)
                if measured is not None:
                    self._grasp_zone_observation = (snapshot.capture_timestamp_ns, measured)
        entry = self._grasp_zone_observation
        if entry is not None and 0 <= timestamp_ns - entry[0] <= localizer.config.max_observation_age_ms * 1e6:
            return entry[1]
        return None

    def _grasp_zone_from_snapshot(
        self, snapshot: PerceptionSnapshot, prior: FieldPose2D, timestamp_ns: int,
    ) -> ObservedSafeZone | None:
        features, localizer, static_map = snapshot.field_features, self._safe_zone_corner_localizer, self._breakup_static_map
        assert features is not None and localizer is not None and static_map is not None
        if (features.frame_sequence != snapshot.frame_sequence
                or features.capture_timestamp_ns != snapshot.capture_timestamp_ns):
            return None
        for zone in sorted(features.safe_zones, key=lambda zone: zone.confidence, reverse=True):
            if zone.physical_color is not SafeZoneColor.UNKNOWN:
                color = TeamColor(zone.physical_color.value)
                entrance = self._visible_safe_zone_entrance(zone, snapshot, color=color)
                if entrance is not None:
                    return ObservedSafeZone(prior, color, entrance=entrance)

        result = localizer.localize(
            features, prior_pose=prior, current_timestamp_ns=max(timestamp_ns, features.result_timestamp_ns),
            approach_from_field=True,
        ).observation
        if result is None:
            return None
        color = TeamColor(result.physical_color.value)
        if len(features.safe_zones) == 1 and features.safe_zones[0].physical_color is SafeZoneColor.UNKNOWN:
            entrance = self._visible_safe_zone_entrance(features.safe_zones[0], snapshot, color=color)
            if entrance is not None:
                return ObservedSafeZone(prior, color, entrance=entrance)
        polygon = static_map.safe_zone_polygon_field(color)
        return None if polygon is None else ObservedSafeZone(prior, color, visual_pose=result.pose, polygon=polygon)

    def grasp_capture_pose(self, capture_timestamp_ns: int) -> FieldPose2D | None:
        """Measured capture pose for associating a core across stopped scenes."""
        pose = self._pose_at(capture_timestamp_ns)
        return None if pose is None else FieldPose2D(pose.position, pose.heading_rad)

    def grasp_stationary_since_ns(self, timestamp_ns: int) -> int | None:
        return self._stationary_motion.stationary_since(timestamp_ns)

    def grasp_scene_capture_valid(self, snapshot: PerceptionSnapshot, timestamp_ns: int) -> bool:
        """Stable capture and bounded delivery; generic stream expiry is separate."""
        return (
            snapshot.dropped_stale_age_ms is None
            and (self._grasp_task is None
                 or snapshot.capture_timestamp_ns > self._grasp_task.scene_floor_ns)
            and (self._near_field_pickup is None
                 or self._near_field_pickup.post_settle_started_ns is None
                 or snapshot.capture_timestamp_ns >= self._near_field_pickup.post_settle_started_ns)
            and 0 <= timestamp_ns - snapshot.result_timestamp_ns <= self.config.green_max_age_ms * 1e6
            and self._stationary_motion.capture_valid(
                snapshot.capture_timestamp_ns, timestamp_ns,
                max_age_ns=round(self._near_field_handoff_timeout_ms() * 1e6),
            )
        )

    def _near_field_scene_evidence_unavailable(self, timestamp_ns: int) -> bool:
        """Return whether the locked near-field target lacks a current stable frame."""

        snapshot = self._latest_perception
        return snapshot is None or not self.grasp_scene_capture_valid(snapshot, timestamp_ns)

    @property
    def _needs_first_green(self) -> bool:
        return self._transport_count == 0 and self._start_zone_relaunch_ns < 0

    @property
    def near_field_policy(self) -> NearFieldGraspPolicy:
        allow_alignment = not (
            (self._grasp_task is not None and self._grasp_task.alignment_used)
            or (self._near_field_pickup is not None and self._near_field_pickup.alignment_used)
        )
        task = self._grasp_task
        dogleg = task is not None and task.side_grasp is not None
        prefer_current_heading = dogleg or (task is not None and task.recovery_count > 0)
        if self._needs_first_green:
            return NearFieldGraspPolicy(
                frozenset((TargetClass.GREEN_SUPPLY,)), 1,
                longitudinal_obstacle_extent=self.config.finals_single_pickup,
                prioritize_current_heading=self.config.finals_single_pickup,
                allow_alignment=allow_alignment,
                prefer_current_heading=prefer_current_heading,
                single_frame_commit=dogleg,
            )
        allowed = collectible_classes(self._near_field_grasp_config)
        if self._greedy_active:
            return NearFieldGraspPolicy(
                allowed.intersection(SUPPLIES),
                max(1, self._supply_capacity() - len(self._transport_target_classes)),
                target_final_x_mm=(
                    None
                    if self._near_field_grasp_config is None
                    else self._near_field_grasp_config.greedy_target_final_x_mm
                ),
                allow_alignment=allow_alignment,
            )
        return NearFieldGraspPolicy(
            allowed,
            self._supply_capacity(),
            longitudinal_obstacle_extent=self.config.finals_single_pickup,
            prioritize_current_heading=self.config.finals_single_pickup,
            allow_alignment=allow_alignment,
            prefer_current_heading=prefer_current_heading,
            single_frame_commit=dogleg,
        )

    @property
    def transport_corridor_half_width_mm(self) -> float:
        """固定 ``TRANSPORT`` 姿态的物理开口半宽，单位 mm。"""

        return self._transport_corridor_half_width_mm

    @property
    def transport_corridor_effective_half_width_mm(self) -> float:
        """固定 ``TRANSPORT`` 走廊半宽（含近场横向安全余量），单位 mm。"""

        return self._transport_corridor_effective_half_width_mm()

    @property
    def estimated_field_position(self) -> FieldPoint | None:
        """基于初始位姿、编码器和陀螺仪的受限航位估计。"""

        return self._fallback_field_position

    @property
    def wheel_travel_uncertain_since_ns(self) -> int | None:
        trust = self._wheel_travel_trust
        return None if trust is None else trust.uncertain_since_ns

    @property
    def wheel_travel_last_reduction(self) -> WheelTravelReduction | None:
        trust = self._wheel_travel_trust
        return None if trust is None else trust.last_reduction

    def use_wheel_travel_gyro(
        self, gyro_turn_between: Callable[[int, int], float | None],
    ) -> None:
        self._wheel_travel_gyro_turn = gyro_turn_between

    def observe_wheel_travel_yaw(self, timestamp_ns: int, *, start_ns: int) -> None:
        if self._wheel_travel_trust is not None:
            self._wheel_travel_trust.observe_yaw_disagreement(timestamp_ns, start_ns=start_ns)

    def _discount_unreliable_wheel_travel(
        self, timestamp_ns: int, perception: PerceptionSnapshot | None,
    ) -> None:
        trust = self._wheel_travel_trust
        gyro_turn = self._wheel_travel_gyro_turn
        if trust is None or gyro_turn is None:
            return
        if self.collision_ramp_exempt:
            trust.discard_visual_before(timestamp_ns)
            return
        if (self._fallback_field_position is None or perception is None
                or perception.field_features is None or perception.dropped_stale_age_ms is not None
                or perception.result_timestamp_ns > timestamp_ns):
            return
        reduction = trust.observe_cross(perception.field_features, timestamp_ns, self.grasp_capture_pose, gyro_turn)
        if reduction is None:
            return
        self._fallback_field_position = reduction.position_at(timestamp_ns, self._fallback_field_position)
        self._pose_history[:] = [
            replace(sample, position=reduction.position_at(sample.timestamp_ns, sample.position))
            if sample.timestamp_ns > reduction.start_ns else sample
            for sample in self._pose_history
        ]
        if self._grasp_zone_observation is not None:
            capture_ns, zone = self._grasp_zone_observation
            if capture_ns > reduction.start_ns:
                pose = zone.odometry_pose
                position = reduction.position_at(capture_ns, pose.position)
                self._grasp_zone_observation = (capture_ns, replace(zone, odometry_pose=replace(pose, position=position)))

    def preflight(
        self,
        timestamp_ns: int,
        checks: MatchPreflight,
    ) -> MatchDecision:
        self._validate_timestamp(timestamp_ns)
        if self.state is not MatchState.BOOT:
            raise RuntimeError("preflight() can only be called from BOOT.")
        if not isinstance(checks, MatchPreflight):
            raise TypeError("checks must be a MatchPreflight.")
        if not checks.ready:
            self.state = MatchState.TERMINAL_STOP
            return self._decision(timestamp_ns, 0.0, 0.0,
                                  "preflight_failed:" + ",".join(checks.failed_checks))
        self.state = MatchState.PREFLIGHT
        return self._decision(timestamp_ns, 0.0, 0.0, "preflight_ready")

    def start(self, timestamp_ns: int) -> MatchDecision:
        self._validate_timestamp(timestamp_ns)
        if self.state is not MatchState.PREFLIGHT:
            raise RuntimeError("start() requires a successful PREFLIGHT.")
        self._started = True
        self._fallback_field_position = self._initial_field_position
        self._fallback_last_distance_m = None
        self._fallback_last_heading_rad = None
        self._latest_cumulative_distance_m = None
        self._pose_history.clear()
        self._grasp_zone_frame = self._grasp_zone_observation = None
        if self._wheel_travel_trust is not None:
            self._wheel_travel_trust.reset(timestamp_ns)
        self._near_field_session_id = 0
        self._delivered_supply_counts.clear()
        self._inventory_last_delivery_ns = None
        if self._safe_zone_d2_trial:
            self._heading_requires_visual_correction = False
            self._heading_anchor_ns = timestamp_ns
            self._heading_gap_timestamp_ns = None
            self._begin_safe_zone_acquisition(timestamp_ns, aim=False)
            return self._decision(timestamp_ns, 0.0, 0.0, "safe_zone_d2_trial_start_calibration")
        self._prepare_opening(timestamp_ns)
        reason = "opening_started" if self._opening_actions else "strategy_started"
        return self._decision(timestamp_ns, 0.0, 0.0, reason)

    def _prepare_opening(self, timestamp_ns: int) -> None:
        # The launch pose anchors heading anew; preparation gaps no longer
        # require visual recovery. Gaps observed after launch still do.
        self._heading_requires_visual_correction = False
        self._heading_anchor_ns = timestamp_ns
        self._heading_gap_timestamp_ns = None
        self._safe_zone_nominal_observation_pending = False
        self._d3_delivery = None
        self._d3_attempted = False
        self._startup_turn_last_heading = None
        self._startup_turn_progress_rad = 0.0
        self._reset_straight_pid()
        self._finish_noncontact()
        self._search_patrol_move = None
        self._search_patrol_next_toward_own = None
        self._opponent = None
        self._opponent_capture_ns = timestamp_ns
        self._reset_d1_detour()
        self._grasp_task = None
        self._near_field_failures.clear()
        self._failed_grasp_scene_key = None
        self._failed_grasp_scene_entries.clear()
        self._breakup_failed_aims.clear()
        self._breakup_failed_aim_positions.clear()
        self._breakup_attempts.clear()
        self._breakup_attempt_positions.clear()
        self._green_target_field_point = None
        self._green_geometry_capture_ns = None
        self._green_geometry_deadline_ns = None
        self._green_geometry_field_point = None
        self._opening_action_index = 0
        self._opening_action_settle_until_ns = timestamp_ns
        self._opening_line = None
        if self._near_field_pickup is not None:
            self._near_field_pickup.reset()
            self._near_field_handoff_prior = None
            self._near_field_last_failure_diagnostic = None
            self._near_field_confirmation_started_ns = None
            self._near_field_far_reapproach_used = False
        self._transport_target_classes = ()
        self._supply_entries = None
        self._supply_overload = None
        self._supply_cargo_peak.reset()
        self._edge_grasp_retreat = None
        self._edge_grasp_delivery_committed = False
        self._delivery_route_locked = False
        self._cargo_capture_floor_ns = None
        # 新一轮尚未提交合爪，准备期图像不能冒充机械合爪后的载荷证据。
        self._near_gripper_command_closed = False
        self._near_gripper_closed_floor_ns = None
        self._counted_pickup_session = None
        self._greedy_active = False
        self._greedy_trip_scan_started = False
        self._greedy_static_path_blocked = False
        self._full_supply_load = ()
        self._planned_full_supply_load = ()
        self._greedy_scan_attempted = False
        self._greedy_opportunity_frame = None
        self._begin_safe_zone_scan()
        self._begin_cluster_search()
        self._opening_actions = self._build_opening_actions()
        self.state = MatchState.OPENING_SEQUENCE if self._opening_actions else MatchState.STARTUP_TURN_RIGHT

    def _maybe_relaunch_from_start_zone(self, timestamp_ns: int) -> MatchDecision | None:
        pose = self._start_zone_relaunch_pose
        observation = self._latest_near_observation
        if pose is None or observation is None:
            return None
        capture_ns = observation.captured_timestamp_ns
        max_age_ns = round(self.config.green_max_age_ms * 1e6)
        if timestamp_ns - capture_ns > max_age_ns:
            return None
        fraction = observation.start_zone_purple_fraction
        if fraction is None:
            self._start_zone_relaunch_armed = True
            return None
        raw_heading, distance_m = self._raw_heading_rad, self._latest_cumulative_distance_m
        if (not self._start_zone_relaunch_armed or self.state in self._OPENING_STATES
                or raw_heading is None or distance_m is None
                or not self._stationary_motion.capture_valid(capture_ns, timestamp_ns, max_age_ns=max_age_ns)):
            return None

        previous_state = self.state
        self._prepare_opening(timestamp_ns)
        self._start_zone_relaunch_ns = timestamp_ns
        self._start_zone_relaunch_armed = False
        self._heading_offset_rad = normalize_angle(pose.heading_rad - raw_heading)
        self._latest_heading_rad = self._fallback_last_heading_rad = pose.heading_rad
        self._fallback_field_position = pose.position
        self._fallback_last_distance_m = distance_m
        self._pose_history.clear()
        self._grasp_zone_frame = self._grasp_zone_observation = None
        if self._wheel_travel_trust is not None:
            self._wheel_travel_trust.reset(timestamp_ns)
        self._record_pose_history(timestamp_ns, pose.heading_rad, distance_m)

        # Queued camera and planner results from before the relocation no longer
        # describe the surroundings. Keep the encoders, match clock and delivery ledger.
        self._latest_near_observation = None
        self._latest_perception = None
        self._reset_tracker_for_new_preview_epoch()
        self._last_tracker_frame_sequence = None
        self._breakup_rejected_grasp_ids.clear()
        self._near_field_session_id += 1
        self.grasp_planning_pending = False
        self._breakup_grasp_preparation = None
        self._selected_track_id = None
        self._selected_green_ground = None
        self._breakup_only = False
        self._path_recovery = False
        self._reset_rotation_budget()
        self._collision_pending = None
        self._collision_controller = None
        self._collision_resume_state = None
        self._collision_evidence = None
        self._safe_zone_phase = "idle"
        self._safe_zone_calibration_pose = None
        self._safe_zone_calibration_prior = None
        self._safe_zone_calibration_heading_rad = None
        self._safe_zone_d1_opposite_fit = None
        self._safe_zone_final_forward_until_ns = None
        self._safe_zone_final_feedback_gap_ns = None
        self._safe_zone_stop_since_ns = None
        self._transport_opened = False
        self._misgrasp_recheck_phase = "idle"
        self._near_adjust_cancelled_observation = None
        self._near_adjust_count = 0
        self._near_cargo_route_changed = False
        self._near_cargo_count_uncertain = False
        self._empty_cargo_confirmation.reset()
        if self._near_supply_confirmation is not None:
            self._near_supply_confirmation.frames.clear()

        return self._decision(
            timestamp_ns, 0.0, 0.0,
            f"start_zone_relaunch from={previous_state.value} area={self.config.start_area} "
            f"near_frame={observation.frame_sequence} purple_fraction={fraction:.3f} "
            f"capture_age_ms={(timestamp_ns - capture_ns) / 1e6:.1f} "
            f"result_age_ms={(timestamp_ns - observation.published_timestamp_ns) / 1e6:.1f} "
            f"stationary_since_ns={self._stationary_motion.stationary_since(timestamp_ns)} "
            f"position_mm=({pose.position.x:g},{pose.position.y:g}) heading_rad={pose.heading_rad:.6f}",
            soft_brake=True,
        )

    def _step_actions(
        self,
        timestamp_ns: int,
        *,
        perception: PerceptionSnapshot | None,
        heading_rad: float | None,
        cumulative_distance_m: float | None,
        left_speed_feedback_m_s: float | None = None,
        right_speed_feedback_m_s: float | None = None,
        safety: SafetySignals | None = None,
        near_field_preparation: GraspPreparation | None = None,
        near_field_path_clear: bool | None = None,
    ) -> MatchDecision:
        """消费最新快照并返回本周期控制意图。"""

        self._validate_timestamp(timestamp_ns)
        if not self._started:
            return self._decision(timestamp_ns, 0.0, 0.0, "waiting_start")
        if heading_rad is not None and not math.isfinite(float(heading_rad)):
            raise ValueError("heading_rad must be finite when present.")
        if perception is not None and not isinstance(perception, PerceptionSnapshot):
            raise TypeError("perception must be a PerceptionSnapshot or None.")
        if cumulative_distance_m is not None and not math.isfinite(
            float(cumulative_distance_m)
        ):
            raise ValueError("cumulative_distance_m must be finite when present.")
        self._update_fallback_field_position(heading_rad, cumulative_distance_m)
        self._record_pose_history(timestamp_ns, heading_rad, cumulative_distance_m)
        if safety is None:
            safety = SafetySignals.nominal(timestamp_ns)
        if not isinstance(safety, SafetySignals):
            raise TypeError("safety must be a SafetySignals or None.")
        if self.state in {
            MatchState.FINISH_STOP,
            MatchState.TERMINAL_STOP,
        }:
            return self._decision(timestamp_ns, 0.0, 0.0, "stop_is_latched")
        direct_reason = self._direct_safety_reason(safety)
        if direct_reason is not None:
            self.state = MatchState.TERMINAL_STOP
            return self._decision(timestamp_ns, 0.0, 0.0, direct_reason)
        relaunch = self._maybe_relaunch_from_start_zone(timestamp_ns)
        if relaunch is not None:
            return relaunch
        self._discount_unreliable_wheel_travel(timestamp_ns, perception)
        self._update_tracker(timestamp_ns, perception)
        self._observe_d3_arrival(cumulative_distance_m)
        self._observe_supply_overload(timestamp_ns, perception)
        side_task = self._grasp_task
        if (side_task is not None and side_task.side_grasp is not None
                and self.state in {MatchState.TRANSPORT_SIDE_GRASP, MatchState.TRANSPORT_NEAR_FIELD_GRASP}
                and self._collision_pending is not None
                and 0 <= timestamp_ns-self._collision_pending.timestamp_ns <=
                    self._motion_profile.max_telemetry_age_s*1e9):
            self._collision_pending = None
            return self._abort_side_grasp(timestamp_ns, "collision")
        if self.state is MatchState.TRANSPORT_SIDE_GRASP:
            self._collision_pending = None
            return self._step_side_grasp(timestamp_ns)
        collision = self._step_collision_recovery(timestamp_ns)
        if collision is not None:
            return collision
        self._observe_delivery_background(timestamp_ns)
        identity_recovery = self._maybe_recover_destination_identity(timestamp_ns)
        if identity_recovery is not None:
            return identity_recovery
        if self.state in {MatchState.MISGRASP_OPEN, MatchState.MISGRASP_BACKUP, MatchState.MISGRASP_SETTLE}:
            return self._step_misgrasp_recovery(timestamp_ns, cumulative_distance_m)
        if self.state is MatchState.NEAR_CARGO_ADJUST:
            return self._step_near_cargo_adjustment(timestamp_ns)
        overload = self._supply_overload_reason(timestamp_ns)
        if overload and not self._near_cargo_recovery_suspended_en_route():
            return self._begin_misgrasp_recovery(timestamp_ns, self._near_cargo_conflict(timestamp_ns) or overload)
        adjustment = self._maybe_adjust_half_clamped(timestamp_ns)
        if adjustment is not None:
            return adjustment
        empty_cargo = self._maybe_restart_empty_grasp(timestamp_ns)
        if empty_cargo is not None:
            return empty_cargo
        conflict = self._near_cargo_conflict(timestamp_ns)
        if conflict and not self._near_cargo_recovery_suspended_en_route():
            return self._begin_misgrasp_recovery(timestamp_ns, conflict)
        if self._near_cargo_route_changed and self.state is not MatchState.TRANSPORT_EDGE_RETREAT:
            self._near_cargo_route_changed = False
            self._finish_noncontact()
            if self._greedy_active:
                return self._finish_greedy_pickup(timestamp_ns, "capacity_or_carried_member")
            return self._start_safe_zone_transport(timestamp_ns, transport_opened=False,
                posture=GripperPosture.CLOSED, reason="near_actual_cargo_changed_destination")
        contested = None
        if self.state in {MatchState.TRANSPORT_ALIGN_GREEN, MatchState.TRANSPORT_APPROACH_GREEN}:
            contested = self._green_target_field_point
        elif self.state is MatchState.BREAKUP_SETTLE and not self._misgrasp_breakup_active:
            contested = self._breakup_anchor
        if contested is not None and self._opponent_at_target(contested, timestamp_ns):
            self._grasp_task = None
            self._finish_noncontact()
            return self._start_path_reselection(timestamp_ns, posture=GripperPosture.CLOSED,
                                                reason="opponent_at_target_reselect", wait_for_new_scene=False)
        if (self.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
                and self._safe_zone_phase in {"align_d1_line", "forward_d1_line"}
                and self._opponent_config.detour_to_d1 and self._transport_target_classes):
            reroute = self._check_d1_opponent(timestamp_ns)
            if reroute is not None:
                return reroute
        d3_risk = d3_route_risk(self, timestamp_ns)
        if d3_risk is not None:
            return d3_risk
        d3_decision = maybe_begin_d3_delivery(self, timestamp_ns)
        if d3_decision is not None:
            return d3_decision
        opportunity = self._maybe_begin_greedy_opportunity(timestamp_ns)
        if opportunity is not None:
            return opportunity
        self._update_breakup_marks(timestamp_ns)
        self._refresh_grasp_association(timestamp_ns)
        self._breakup_grasp_preparation = near_field_preparation
        self._observe_breakup_feedback(timestamp_ns)
        # 整次补夹复用已有抓取尝试预算；换候选不能反复续期。
        if (self._greedy_active and self.near_field_active_plan is None
                and self.state not in {MatchState.BREAKUP_FORWARD, MatchState.BREAKUP_BACKWARD}
                and timestamp_ns - self._greedy_started_ns
                    >= round(self.config.grasp_task_timeout_ms * 1e6)):
            return self._finish_greedy_pickup(timestamp_ns, "pickup_attempt_timeout")

        task = self._grasp_task
        if (task is not None and timestamp_ns >= task.deadline_ns
                and self.state not in {
                    MatchState.BREAKUP_FORWARD, MatchState.BREAKUP_BACKWARD,
                    MatchState.OPEN_GRIPPER_SETTLE, MatchState.CLOSE_GRIPPER_SETTLE,
                }
                and self.near_field_active_plan is None):
            return self._return_to_near_field_search(timestamp_ns, "grasp_task_deadline")

        if self._dynamic_breakup_enabled:
            dynamic = self._step_dynamic_breakup(timestamp_ns, cumulative_distance_m)
            if dynamic is not None:
                return dynamic

        return self._dispatch_state(
            timestamp_ns,
            perception=perception,
            heading_rad=heading_rad,
            cumulative_distance_m=cumulative_distance_m,
            left_speed_feedback_m_s=left_speed_feedback_m_s,
            right_speed_feedback_m_s=right_speed_feedback_m_s,
            near_field_preparation=near_field_preparation,
            near_field_path_clear=near_field_path_clear,
        )

    def _dispatch_state(
        self,
        timestamp_ns: int,
        *,
        perception: PerceptionSnapshot | None,
        heading_rad: float | None,
        cumulative_distance_m: float | None,
        left_speed_feedback_m_s: float | None,
        right_speed_feedback_m_s: float | None,
        near_field_preparation: GraspPreparation | None,
        near_field_path_clear: bool | None,
    ) -> MatchDecision:
        """按当前状态分发控制意图；子类可先处理自身状态再委托父类。"""

        if self.state is MatchState.OPENING_SEQUENCE:
            return self._step_opening_sequence(timestamp_ns)
        if self.state is MatchState.OPENING_SETTLE:
            return self._step_opening_settle(timestamp_ns)
        if self.state is MatchState.STARTUP_TURN_RIGHT:
            return self._step_startup_turn(timestamp_ns, heading_rad)
        if self.state is MatchState.STARTUP_TURN_SETTLE:
            return self._step_settle(
                timestamp_ns,
                MatchState.STARTUP_FORWARD,
                "startup_turn_settled",
            )
        if self.state is MatchState.STARTUP_FORWARD:
            return self._step_startup_forward(
                timestamp_ns,
                cumulative_distance_m,
                left_speed_feedback_m_s,
                right_speed_feedback_m_s,
            )
        if self.state is MatchState.STARTUP_FORWARD_SETTLE:
            return self._step_settle(
                timestamp_ns,
                MatchState.SEARCH_CLUSTER,
                "startup_forward_settled_search_cluster",
            )
        if self.state is MatchState.SEARCH_CLUSTER:
            return self._step_search_cluster(timestamp_ns, heading_rad)
        if self.state is MatchState.ALIGN_CLUSTER_ONCE:
            return self._step_align_cluster(timestamp_ns)
        if self.state is MatchState.APPROACH_CLUSTER:
            return self._step_approach_cluster(timestamp_ns, cumulative_distance_m)
        if self.state is MatchState.BREAKUP_SETTLE:
            return self._step_settle(
                timestamp_ns,
                MatchState.BREAKUP_FORWARD,
                "cluster_alignment_settled_start_breakup",
            )
        if self.state is MatchState.RELOCATE_FORWARD:
            return self._step_relocate_forward(timestamp_ns)
        if self.state is MatchState.BREAKUP_FORWARD:
            return self._step_breakup_forward(timestamp_ns, cumulative_distance_m)
        if self.state is MatchState.OPEN_GRIPPER_SETTLE:
            return self._step_gripper_settle(
                timestamp_ns,
                MatchState.CLOSE_GRIPPER_SETTLE,
                GripperPosture.CLOSED,
                "open_gripper_settled_close_without_retreat",
            )
        if self.state is MatchState.CLOSE_GRIPPER_SETTLE:
            return self._step_gripper_settle(
                timestamp_ns,
                MatchState.CLOSE_GRIPPER_SPIN,
                GripperPosture.CLOSED,
                "close_gripper_settled_spin_once",
            )
        if self.state is MatchState.CLOSE_GRIPPER_SPIN:
            target = self._find_isolated_green(timestamp_ns)
            if target is not None:
                return self._begin_green_transport(timestamp_ns, target)
            return self._step_spin(
                timestamp_ns,
                heading_rad,
                self.config.close_gripper_spin_angular_velocity_rad_s,
                GripperPosture.CLOSED,
                MatchState.CHECK_ISOLATED_GREEN,
                "close_gripper_spin_complete",
            )
        if self.state is MatchState.CHECK_ISOLATED_GREEN:
            return self._step_check_green(timestamp_ns)
        if self.state is MatchState.TRANSPORT_ALIGN_GREEN:
            return self._step_align_green(timestamp_ns)
        if self.state is MatchState.TRANSPORT_APPROACH_GREEN:
            return self._step_approach_green(timestamp_ns, cumulative_distance_m)
        if self.state is MatchState.TRANSPORT_GREEDY_SCAN:
            return self._step_greedy_scan(timestamp_ns, heading_rad)
        if self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            return self._step_near_field_grasp(
                timestamp_ns,
                cumulative_distance_m,
                near_field_preparation,
                near_field_path_clear,
            )
        if self.state is MatchState.TRANSPORT_PRE_CLOSE_RECHECK:
            return self._step_preclose_recheck(timestamp_ns)
        if self.state is MatchState.TRANSPORT_CLOSE_GRIPPER:
            return self._step_transport_close(timestamp_ns)
        if self.state is MatchState.TRANSPORT_EDGE_RETREAT:
            return self._step_edge_grasp_retreat(timestamp_ns)
        if self.state is MatchState.TRANSPORT_ALIGN_RED_ZONE:
            return self._step_align_red_zone(
                timestamp_ns,
                perception,
                heading_rad,
                cumulative_distance_m,
            )
        if self.state is MatchState.TRANSPORT_FORWARD:
            return self._step_transport_forward(timestamp_ns, cumulative_distance_m)
        if self.state is MatchState.TRANSPORT_RELEASE:
            return self._step_transport_release(timestamp_ns)
        if self.state is MatchState.RETURN_BACKUP:
            return self._step_return_backup(timestamp_ns, cumulative_distance_m)
        return self._decision(timestamp_ns, 0.0, 0.0, f"unhandled_state:{self.state.value}")

    def _noncontact_feedback(self, timestamp_ns: int, progress: float) -> RelativeActionFeedback:
        latest = self._stationary_motion.latest
        age = (None if latest is None or latest.received_timestamp_ns > timestamp_ns else
               (timestamp_ns - latest.received_timestamp_ns) / 1e9)
        angular_velocity = None
        encoder_flags = SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
        if latest is not None:
            if (latest.sensor_flags & SensorFlags.IMU_VALID
                    and not latest.sensor_flags & (SensorFlags.GYRO_SATURATED | SensorFlags.SAMPLE_OVERRUN)):
                angular_velocity = self._motion_gyro_z_sign * (
                    self._stationary_motion.gyro_calibration.corrected_z_rad_s(latest)
                )
            elif (not latest.sensor_flags & SensorFlags.GYRO_SATURATED
                    and latest.sensor_flags & encoder_flags == encoder_flags
                    and age is not None and age <= self._motion_profile.max_telemetry_age_s
                    and all(speed is not None for speed in self._latest_speed_feedback)):
                left, right = self._latest_speed_feedback
                assert left is not None and right is not None
                angular_velocity = (right - left) / self._motion_wheel_track_m
        return RelativeActionFeedback(
            timestamp_ns, progress, self._latest_heading_rad,
            *self._latest_speed_feedback,
            angular_velocity,
            age, self._stationary_motion.stationary_since(timestamp_ns),
            None if latest is None else latest.received_timestamp_ns,
        )

    def _noncontact_motion(self, timestamp_ns: int, key: str, *, target: float,
                           speed: float, turn: bool = False, point: FieldPoint | None = None,
                           tolerance: float | None = None,
                           heading_tolerance: float | None = None,
                           target_heading_rad: float | None = None,
                           continuous_alignment: bool = False,
                           straight_steering_offset_rad: float = 0.0,
                           linear_deceleration_m_s2: float | None = None,
                           angular_deceleration_rad_s2: float | None = None,
                           constant_speed_until_brake: bool = False,
                           stop_on_arrival: bool = False,
                           braking_distance_reduction_m: float = 0.0) -> RelativeActionCommand:
        """One action owns its goal, deadline and failure across control polls."""
        phase_limits = self.breakup_motion_acceleration_limits or self.safe_zone_motion_acceleration_limits
        if phase_limits is not None:
            if linear_deceleration_m_s2 is None:
                linear_deceleration_m_s2 = phase_limits.linear_deceleration_m_s2
            if angular_deceleration_rad_s2 is None:
                angular_deceleration_rad_s2 = phase_limits.angular_deceleration_rad_s2
        if self._noncontact_key != key:
            self._noncontact_key = key
            self._noncontact_started_ns = timestamp_ns
            self._noncontact_controller = None
            heading = self._latest_heading_rad
            position = self.estimated_field_position
            travel = abs(target) if point is None else (
                0.0 if position is None else math.hypot(point.x-position.x, point.y-position.y)/1000)
            rotation_s = 0.0
            if point is not None and position is not None and heading is not None:
                rotation_s = abs(normalize_angle(math.atan2(point.y-position.y, point.x-position.x)-heading)) / min(
                    self._motion_max_angular_rad_s, self.config.safe_zone_fallback_max_angular_velocity_rad_s)
            deceleration = (
                angular_deceleration_rad_s2
                if turn and angular_deceleration_rad_s2 is not None
                else linear_deceleration_m_s2
                if not turn and linear_deceleration_m_s2 is not None
                else (self._motion_profile.angular_deceleration_rad_s2 if turn
                      else self._motion_profile.linear_deceleration_m_s2)
            )
            self._noncontact_budget_s = self._noncontact_time_budget_s(travel / speed + rotation_s, speed, deceleration)
        assert self._noncontact_started_ns is not None
        heading, distance = self._latest_heading_rad, self._latest_cumulative_distance_m
        position = self.estimated_field_position
        missing = heading is None or (not turn and distance is None) or (point is not None and position is None)
        expired = timestamp_ns - self._noncontact_started_ns >= self._noncontact_budget_s * 1e9
        if missing or expired:
            command = RelativeActionCommand(0.0, 0.0,
                RelativeActionPhase.TIMEOUT if expired else RelativeActionPhase.WAITING_FEEDBACK,
                False, expired, "noncontact_deadline" if expired else "critical_motion_pose_unavailable",
                0.0, None, 0.0, 0.0, True)
            self._noncontact_last_command = command
            return command
        controller = self._noncontact_controller
        if controller is None:
            profile = replace(
                self._motion_profile,
                action_timeout_s=self._noncontact_budget_s,
                linear_deceleration_m_s2=(
                    self._motion_profile.linear_deceleration_m_s2
                    if linear_deceleration_m_s2 is None
                    else linear_deceleration_m_s2
                ),
                angular_deceleration_rad_s2=(
                    self._motion_profile.angular_deceleration_rad_s2
                    if angular_deceleration_rad_s2 is None
                    else angular_deceleration_rad_s2
                ),
            )
            if point is None:
                controller = RelativeActionController(profile)
            else:
                controller = PointActionController(profile,
                    wheel_track_m=self._motion_wheel_track_m,
                    max_wheel_speed_m_s=self._motion_max_wheel_speed_m_s,
                    max_angular_velocity_rad_s=min(self._motion_max_angular_rad_s,
                        self.config.safe_zone_fallback_max_angular_velocity_rad_s),
                    left_wheel_weight=self._motion_wheel_weights[0],
                    right_wheel_weight=self._motion_wheel_weights[1])
            controller.set_tolerances(
                position_tolerance=tolerance or (self.config.noncontact_heading_tolerance_rad if turn
                                                else self.config.noncontact_distance_tolerance_m),
                heading_tolerance=(heading_tolerance
                                   if heading_tolerance is not None
                                   else (tolerance if turn and tolerance is not None
                                         else self.config.noncontact_heading_tolerance_rad)))
            self._noncontact_base_distance = distance or 0.0
            self._noncontact_last_heading = heading
            self._noncontact_turn_progress = 0.0
            self._noncontact_direction = 1.0 if target >= 0 else -1.0
            if isinstance(controller, PointActionController):
                controller.begin_point(point, pose=FieldPose2D(position, heading),
                    timestamp_ns=self._noncontact_started_ns, cruise_speed_m_s=speed)
            else:
                controller.begin(RelativeActionKind.TURN if turn else RelativeActionKind.STRAIGHT,
                    target if target != 0 else 1e-9, start_heading_rad=heading,
                    timestamp_ns=self._noncontact_started_ns, cruise_speed=speed,
                    constant_speed_until_brake=constant_speed_until_brake,
                    stop_on_arrival=stop_on_arrival,
                    braking_distance_reduction_m=braking_distance_reduction_m,
                    target_heading_rad=(normalize_angle(heading + target)
                                        if turn
                                        else (heading if target_heading_rad is None
                                              else normalize_angle(target_heading_rad))))
            self._noncontact_controller = controller
        if turn:
            self._noncontact_turn_progress += self._noncontact_direction * normalize_angle(
                heading - self._noncontact_last_heading)
            self._noncontact_last_heading = heading
            progress = self._noncontact_turn_progress
        else:
            progress = self._noncontact_direction * ((distance or 0.0) - self._noncontact_base_distance)
        feedback = self._noncontact_feedback(timestamp_ns, progress)
        if isinstance(controller, PointActionController):
            command = controller.update_point(feedback, FieldPose2D(position, heading))
        else:
            command = controller.update(
                feedback, straight_steering_offset_rad=straight_steering_offset_rad,
                alignment_heading_rad=target_heading_rad if continuous_alignment else None,
            )
        self._noncontact_last_command = command
        return command

    def _noncontact_time_budget_s(self, travel_time_s: float, speed: float, deceleration: float) -> float:
        profile = self._motion_profile
        return max(profile.action_timeout_s, travel_time_s + 2 * speed / deceleration
                   + profile.stationary_confirm_time_s + profile.correction_timeout_s)

    def _noncontact_decision(self, timestamp_ns: int, command: RelativeActionCommand,
                             posture: GripperPosture = GripperPosture.CLOSED) -> MatchDecision:
        action_key = self._noncontact_key
        action_started_ns = self._noncontact_started_ns
        if command.timed_out and self._d3_delivery is not None:
            return abort_d3_delivery(self, timestamp_ns, f"{action_key}:{command.reason}")
        if command.timed_out:
            # Action timeouts are recoverable during a match.  Drop the stale
            # controller so the next control poll replans from current motion
            # feedback/pose instead of latching the whole mission stopped.
            # Explicit emergency/safety termination is handled separately in
            # step() and remains latched.
            self._finish_noncontact()
            command = replace(command, timed_out=False,
                              reason=f"recoverable_timeout:{action_key}:{command.reason}")
        snapshot = self._latest_perception
        age = None if snapshot is None else (timestamp_ns-snapshot.capture_timestamp_ns)/1e9
        evidence = self._stationary_motion.stationary_since(timestamp_ns)
        deadline = (action_started_ns or 0) + round(self._noncontact_budget_s*1e9)
        return self._decision(timestamp_ns, command.linear_velocity_m_s, command.angular_velocity_rad_s,
            f"noncontact={action_key},phase={command.phase.value},{command.reason},"
            f"capture_age_s={age},stationary_since_ns={evidence},"
            f"confirmation={'complete' if command.complete else command.phase.value},"
            f"preparation_age_s={(timestamp_ns-(action_started_ns or timestamp_ns))/1e9},deadline_ns={deadline}",
            posture=posture, min_wheel_velocity_m_s=0.0)

    def _finish_noncontact(self) -> None:
        self._severe_yaw.reset()
        self._noncontact_controller = None
        self._noncontact_key = None
        self._noncontact_started_ns = None

    def _build_opening_actions(self) -> tuple[MatchOpeningAction | _OpeningLineTurn, ...]:
        actions = self.config.opening_actions or ()
        start_area = self.config.start_area
        if start_area in {2, 3}:
            actions = tuple(
                replace(action, angle_rad=-action.angle_rad)
                if isinstance(action, MatchOpeningTurn) else action
                for action in actions
            )
        # 相对转角同时改变车头和行进方向，倒车仍用同一符号偏向本方安全区。
        turn_direction = {
            (1, TeamColor.BLUE): -1,
            (2, TeamColor.BLUE): 1,
            (3, TeamColor.RED): 1,
            (4, TeamColor.RED): -1,
        }.get((start_area, self._team_color))
        straight_actions = [
            (index, action) for index, action in enumerate(actions)
            if isinstance(action, MatchOpeningStraight)
        ]
        forward_indices = [index for index, action in straight_actions if action.distance_m > 0.0]
        entry_indices = forward_indices or [index for index, _ in straight_actions]
        # 回正与偏转的位置由原序列确定，反向只改变直行的行驶方向。
        if self.config.opening_reverse_enabled:
            actions = tuple(
                replace(action, distance_m=-action.distance_m)
                if isinstance(action, MatchOpeningStraight) else action
                for action in actions
            )
        if len(entry_indices) < 2:
            return actions
        second_entry = entry_indices[1]
        speed = min(0.4, self._motion_max_angular_rad_s)
        follows_straight = isinstance(actions[second_entry - 1], MatchOpeningStraight)
        turns: tuple[MatchOpeningTurn | _OpeningLineTurn, ...] = ()
        if follows_straight:
            turns = (_OpeningLineTurn(0.0, speed, 0.0),)
        if turn_direction is not None:
            angle_rad = turn_direction * math.radians(self.config.opening_turn_offset_deg)
            turn_type = _OpeningLineTurn if follows_straight else MatchOpeningTurn
            turns += (turn_type(angle_rad, speed),)
        return (*actions[:second_entry], *turns, *actions[second_entry:])

    def _opening_active_action(self) -> MatchOpeningAction | _OpeningLineTurn | None:
        if self._opening_action_index >= len(self._opening_actions):
            return None
        return self._opening_actions[self._opening_action_index]

    @property
    def opening_route_phase(self) -> str | None:
        """返回正式 ``match`` 当前独立开场动作，结束后返回 ``None``。"""

        if self.state not in {
            MatchState.OPENING_SEQUENCE,
            MatchState.OPENING_SETTLE,
        }:
            return None
        if self.state is MatchState.OPENING_SETTLE:
            action_number = self._opening_action_index
            return f"action_{action_number}_{len(self._opening_actions)}_settle"
        action = self._opening_active_action()
        if action is None:
            return None
        kind = action.kind if isinstance(action, _OpeningLineTurn) else (
            "turn" if isinstance(action, MatchOpeningTurn) else "straight"
        )
        return (
            f"action_{self._opening_action_index + 1}_"
            f"{len(self._opening_actions)}_{kind}"
        )

    def _step_opening_sequence(self, timestamp_ns: int) -> MatchDecision:
        action = self._opening_active_action()
        if action is None:
            self._finish_noncontact()
            self._begin_cluster_search()
            self.state = MatchState.SEARCH_CLUSTER
            return self._decision(
                timestamp_ns,
                0.0,
                self._cluster_search_angular_velocity_rad_s,
                "opening_sequence_complete",
            )
        action_number = self._opening_action_index + 1
        heading_diagnostic = ""
        if isinstance(action, (MatchOpeningTurn, _OpeningLineTurn)):
            # 小角度转向用更窄的到位范围，避免刚起转就进入停稳。
            tolerance = min(
                self.config.noncontact_heading_tolerance_rad,
                max(math.radians(0.5), abs(action.angle_rad) / 4),
            )
            kind = action.kind if isinstance(action, _OpeningLineTurn) else "turn"
            turn_rad = action.angle_rad
            heading = self._latest_heading_rad
            line = self._opening_line
            if isinstance(action, _OpeningLineTurn) and line is not None and heading is not None:
                target_heading = normalize_angle(line.heading_rad + action.angle_rad)
                turn_rad = normalize_angle(target_heading - heading)
                heading_diagnostic = (
                    f",opening_line_heading_rad={line.heading_rad:.4f}"
                    f",opening_turn_target_heading_rad={target_heading:.4f}"
                    f",opening_heading_rad={heading:.4f}"
                )
            if (kind == "heading_correction" and self._noncontact_key is None
                    and heading is not None and abs(turn_rad) <= tolerance
                    and self._stationary_motion.stationary_since(timestamp_ns) is not None):
                # The preceding straight already confirmed the stop.
                self._opening_action_index += 1
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"opening_heading_correction_{action_number}_already_aligned{heading_diagnostic}")
            command = self._noncontact_motion(
                timestamp_ns,
                f"opening_action_{action_number}",
                target=turn_rad,
                speed=action.angular_velocity_rad_s,
                turn=True,
                tolerance=tolerance,
            )
            if heading_diagnostic:
                command = replace(command, reason=command.reason + heading_diagnostic)
        else:
            position = self.estimated_field_position
            heading = self._latest_heading_rad
            if (self._opening_line is None and position is not None and heading is not None
                    and self._latest_cumulative_distance_m is not None):
                self._opening_line = FieldPose2D(position, heading)
            line = self._opening_line
            cross_track_mm = 0.0
            steering_offset_rad = 0.0
            if line is not None and position is not None:
                cross_track_mm = (
                    math.cos(line.heading_rad) * (position.y - line.position.y)
                    - math.sin(line.heading_rad) * (position.x - line.position.x)
                )
                # Steer toward the line 400 mm ahead in the direction of travel.
                # Limit the intercept angle on the start-area bumps.
                direction = math.copysign(1.0, action.distance_m)
                steering_offset_rad = _clamp(
                    math.atan2(-direction * cross_track_mm, 400.0), -0.25, 0.25,
                )
            command = self._noncontact_motion(
                timestamp_ns,
                f"opening_action_{action_number}",
                target=action.distance_m,
                speed=action.speed_m_s,
                tolerance=self.config.noncontact_distance_tolerance_m,
                # Maintain the line while driving. At rest only distance
                # matters here; actual turns are separate opening actions.
                heading_tolerance=math.pi,
                target_heading_rad=None if line is None else line.heading_rad,
                straight_steering_offset_rad=steering_offset_rad,
            )
            if line is not None:
                command = replace(command, reason=(
                    f"{command.reason},opening_line_heading_rad={line.heading_rad:.4f},"
                    f"opening_cross_track_mm={cross_track_mm:.1f},"
                    f"opening_steering_offset_rad={steering_offset_rad:.4f}"
                ))
            kind = "straight"
        if command.timed_out:
            # A relative restart would anchor the whole leg at the current
            # encoder position and drive its full distance again.
            assert self._noncontact_started_ns is not None
            deadline_ns = self._noncontact_started_ns + round(self._noncontact_budget_s * 1e9)
            self._finish_noncontact()
            self._begin_cluster_search()
            self.state = MatchState.SEARCH_CLUSTER
            return self._decision(timestamp_ns, 0.0, 0.0,
                f"opening_action_{action_number}_timed_out:{command.reason},deadline_ns={deadline_ns}",
                soft_brake=True)
        if not command.complete:
            return self._noncontact_decision(timestamp_ns, command)

        if kind == "turn":
            self._opening_line = None
        self._finish_noncontact()
        self._opening_action_index += 1
        settle_time_s = (
            action.settle_time_s
            if action.settle_time_s is not None
            else self.config.action_settle_time_s
        )
        self._opening_action_settle_until_ns = timestamp_ns + round(
            settle_time_s * 1_000_000_000
        )
        self.state = MatchState.OPENING_SETTLE
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            f"opening_{kind}_{action_number}_complete_wait{heading_diagnostic}",
        )

    def _step_opening_settle(self, timestamp_ns: int) -> MatchDecision:
        if timestamp_ns < self._opening_action_settle_until_ns:
            return self._decision(timestamp_ns, 0.0, 0.0, "opening_waiting_settle")
        if self._opening_action_index >= len(self._opening_actions):
            self._begin_cluster_search()
            self.state = MatchState.SEARCH_CLUSTER
            return self._decision(
                timestamp_ns,
                0.0,
                self._cluster_search_angular_velocity_rad_s,
                "opening_sequence_complete",
            )
        self.state = MatchState.OPENING_SEQUENCE
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            f"opening_action_{self._opening_action_index}_settled",
        )

    def _step_startup_turn(self, timestamp_ns: int, heading_rad: float | None) -> MatchDecision:
        command = self._noncontact_motion(timestamp_ns, "startup_turn",
            target=math.copysign(self.config.startup_turn_angle_rad,
                                 self.config.startup_turn_angular_velocity_rad_s),
            speed=abs(self.config.startup_turn_angular_velocity_rad_s), turn=True)
        if not command.complete:
            return self._noncontact_decision(timestamp_ns, command)
        self._finish_noncontact()
        self.state = MatchState.STARTUP_TURN_SETTLE
        self._settle_until_ns = timestamp_ns
        return self._decision(timestamp_ns, 0.0, 0.0, "startup_turn_complete_wait")

    def _step_startup_forward(
        self, timestamp_ns: int, cumulative_distance_m: float | None,
        left_speed_feedback_m_s: float | None, right_speed_feedback_m_s: float | None,
    ) -> MatchDecision:
        command = self._noncontact_motion(timestamp_ns, "startup_forward",
            target=self.config.startup_forward_distance_m,
            speed=self.config.startup_forward_speed_m_s)
        if not command.complete:
            return self._noncontact_decision(timestamp_ns, command)
        self._finish_noncontact()
        self.state = MatchState.STARTUP_FORWARD_SETTLE
        self._settle_until_ns = timestamp_ns
        return self._decision(timestamp_ns, 0.0, 0.0, "startup_forward_complete_wait")

    def _step_settle(
        self,
        timestamp_ns: int,
        next_state: MatchState,
        reason: str,
    ) -> MatchDecision:
        if timestamp_ns < self._settle_until_ns:
            return self._decision(timestamp_ns, 0.0, 0.0, "waiting_settle")
        self.state = next_state
        if next_state is MatchState.STARTUP_FORWARD:
            self._startup_forward_base_distance_m = None
            self._reset_straight_pid()
        if next_state is MatchState.SEARCH_CLUSTER:
            self._begin_cluster_search()
        angular = (
            self._cluster_search_angular_velocity_rad_s
            if next_state is MatchState.SEARCH_CLUSTER
            else 0.0
        )
        return self._decision(timestamp_ns, 0.0, angular, reason)

    def _cluster_alignment_decision(
        self,
        timestamp_ns: int,
        heading_error_rad: float,
    ) -> MatchDecision:
        if abs(heading_error_rad) <= self.config.cluster_align_tolerance_rad:
            self._cluster_align_hold_center = None
            self._cluster_align_lost_since_ns = None
            self._consecutive_cluster_losses = 0
            self.state = MatchState.APPROACH_CLUSTER
            self._cluster_approach_base_distance_m = None
            self._cluster_approach_travel_distance_m = None
            self._breakup_forward_base_distance_m = None
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "cluster_aligned_once_start_approach",
            )
        angular = _clamp(
            self.config.cluster_align_kp_rad_s * heading_error_rad,
            -self.config.cluster_align_max_angular_velocity_rad_s,
            self.config.cluster_align_max_angular_velocity_rad_s,
        )
        return self._decision(timestamp_ns, 0.0, angular, "align_cluster_once")

    def _step_relocate_forward(self, timestamp_ns: int) -> MatchDecision:
        """Finish the committed observation move before searching again."""
        if self._search_patrol_move is not None:
            return self._step_search_patrol_move(timestamp_ns, self._search_patrol_move)
        if self._relocate_retreat_distance_m is not None:
            command = self._noncontact_motion(timestamp_ns, "grasp_scene_retreat",
                target=-self._relocate_retreat_distance_m,
                speed=self.config.cluster_relocate_speed_m_s)
            if not command.complete:
                return self._noncontact_decision(timestamp_ns, command)
            self._finish_noncontact()
            self._relocate_retreat_distance_m = None
            self._reset_rotation_budget()
            self._begin_cluster_search()
            self.state = MatchState.SEARCH_CLUSTER
            return self._decision(timestamp_ns, 0.0, self._cluster_search_angular_velocity_rad_s,
                "grasp_scene_retreat_complete_resume_search", posture=GripperPosture.CLOSED)
        command = self._noncontact_motion(timestamp_ns, "relocate_center",
            target=0.0, point=FieldPoint(0.0, 0.0),
            speed=self.config.cluster_relocate_speed_m_s)
        if not (command.complete or command.timed_out):
            return self._noncontact_decision(timestamp_ns, command)
        return self._resume_search_after_relocation(
            timestamp_ns, "relocate_center_timeout" if command.timed_out else "relocate_center",
            failure=command.reason if command.timed_out else None,
        )

    def _resume_search_after_relocation(
        self, timestamp_ns: int, action: str, *, failure: str | None = None,
    ) -> MatchDecision:
        self._finish_noncontact()
        self._consecutive_cluster_losses = 0
        self._reset_rotation_budget()
        self._begin_cluster_search()
        self._breakup_only = False
        self.state = MatchState.SEARCH_CLUSTER
        if failure is not None:
            return self._decision(timestamp_ns, 0.0, 0.0,
                f"{action}_resume_search:{failure}", posture=GripperPosture.CLOSED, soft_brake=True)
        return self._decision(timestamp_ns, 0.0, self._cluster_search_angular_velocity_rad_s,
                              f"{action}_complete_resume_search", posture=GripperPosture.CLOSED)

    def interrupt_search_patrol_drive(self, timestamp_ns: int, reason: str) -> None:
        """End an active timed pulse when the runtime has to hold motion."""
        move = self._search_patrol_move
        if (self.state is MatchState.RELOCATE_FORWARD and move is not None
                and move.drive_until_ns is not None and timestamp_ns < move.drive_until_ns):
            move.drive_until_ns = timestamp_ns
            move.interruption = reason

    def _step_search_patrol_move(self, timestamp_ns: int, move: _SearchPatrolMove) -> MatchDecision:
        speed_m_s = 1.0
        side = "own" if move.toward_own_zone else "opponent"
        action = f"search_patrol_{side}"
        heading = self._latest_heading_rad
        desired = self._safe_zone_forward_heading_rad() * (1 if move.toward_own_zone else -1)
        if move.drive_until_ns is None:
            command = self._noncontact_motion(
                timestamp_ns, f"{action}_turn", turn=True,
                target=0.0 if heading is None else normalize_angle(desired - heading),
                speed=min(self._motion_max_angular_rad_s, self._safe_zone_calibration_turn_speed()),
                target_heading_rad=desired, continuous_alignment=True,
            )
            if command.timed_out:
                return self._resume_search_after_relocation(
                    timestamp_ns, f"{action}_turn_timeout", failure=command.reason)
            if not command.complete:
                return self._noncontact_decision(timestamp_ns, command)
            self._finish_noncontact()
            move.drive_until_ns = timestamp_ns + round(move.distance_m / speed_m_s * 1e9)

        feedback = self._noncontact_feedback(timestamp_ns, 0.0)
        left, right = self._latest_speed_feedback
        feedback_current = (heading is not None and left is not None and right is not None
                            and feedback.angular_velocity_rad_s is not None
                            and feedback.telemetry_age_s is not None
                            and feedback.telemetry_age_s <= self._motion_profile.max_telemetry_age_s)
        if not feedback_current:
            self.interrupt_search_patrol_drive(timestamp_ns, "critical_motion_feedback_unavailable")

        stationary_since = feedback.stationary_since_ns
        snapshot = self._latest_perception
        evidence = (
            f"distance_m={move.distance_m:g},deadline_ns={move.drive_until_ns},"
            f"capture_age_ms={None if snapshot is None else (timestamp_ns-snapshot.capture_timestamp_ns)/1e6},"
            f"preparation_age_ms=None,stationary_since_ns={stationary_since}"
        )
        if timestamp_ns < move.drive_until_ns:
            return self._decision(timestamp_ns, speed_m_s, 0.0,
                f"{action}_open_loop_drive,confirmation=drive,{evidence}",
                posture=GripperPosture.CLOSED)
        if (feedback_current and stationary_since is not None and feedback.stationary_latest_ns is not None
                and feedback.stationary_latest_ns - max(stationary_since, move.drive_until_ns)
                >= self._motion_profile.stationary_confirm_time_s * 1e9
                and max(abs(left), abs(right)) <= self._motion_profile.stop_wheel_speed_m_s):
            if move.interruption is None:
                self._search_patrol_next_toward_own = not move.toward_own_zone
            return self._resume_search_after_relocation(timestamp_ns, action, failure=move.interruption)
        return self._decision(timestamp_ns, 0.0, 0.0,
            f"{action}_brake:waiting_for_fresh_stationary_feedback,confirmation=settle,"
            f"interruption={move.interruption},{evidence}",
            posture=GripperPosture.CLOSED, soft_brake=True)

    def _step_breakup_forward(
        self,
        timestamp_ns: int,
        cumulative_distance_m: float | None,
    ) -> MatchDecision:
        if cumulative_distance_m is None:
            return self._decision(timestamp_ns, 0.0, 0.0, "breakup_forward_waiting_for_odometry")
        if self._breakup_forward_base_distance_m is None:
            self._breakup_forward_base_distance_m = cumulative_distance_m
        travelled = cumulative_distance_m - self._breakup_forward_base_distance_m
        if travelled >= self.config.breakup_forward_distance_m - 1e-9:
            self.state = MatchState.OPEN_GRIPPER_SETTLE
            self._gripper_phase_started_ns = timestamp_ns
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "breakup_forward_limit_reached_open_gripper",
                posture=GripperPosture.OPEN,
            )
        return self._decision(
            timestamp_ns,
            self.config.breakup_forward_speed_m_s,
            0.0,
            "breakup_forward_to_plan_limit",
        )

    def _step_gripper_settle(
        self,
        timestamp_ns: int,
        next_state: MatchState,
        posture: GripperPosture,
        reason: str,
    ) -> MatchDecision:
        if not self._gripper_action_completed(timestamp_ns):
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "waiting_gripper_full_travel",
                posture=posture,
            )
        self.state = next_state
        self._spin_last_heading = None
        self._spin_progress_rad = 0.0
        if next_state is MatchState.BREAKUP_BACKWARD:
            self._breakup_backward_base_distance_m = None
        return self._decision(timestamp_ns, 0.0, 0.0, reason, posture=posture)

    def _gripper_action_completed(self, timestamp_ns: int) -> bool:
        """暂时跳过舵机全行程等待，动作指令下发后立即进入下一步。"""

        # 舵机等待时间暂时注释，保留原实现便于恢复：
        # started = self._gripper_phase_started_ns
        # return (
        #     started is not None
        #     and timestamp_ns - started >= self._gripper_full_travel_time_ns
        # )
        del timestamp_ns
        return True

    def _step_spin(
        self,
        timestamp_ns: int,
        heading_rad: float | None,
        angular_velocity: float,
        posture: GripperPosture,
        next_state: MatchState,
        reason: str,
    ) -> MatchDecision:
        if heading_rad is None:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "spin_waiting_for_heading",
                posture=posture,
            )
        heading = heading_rad
        previous = self._spin_last_heading
        self._spin_last_heading = heading
        if previous is not None:
            self._spin_progress_rad += self._directional_delta(
                previous,
                heading,
                angular_velocity,
            )
        if self._spin_progress_rad >= self.config.spin_angle_rad:
            self.state = next_state
            if next_state is MatchState.CLOSE_GRIPPER_SETTLE:
                self._gripper_phase_started_ns = timestamp_ns
            return self._decision(timestamp_ns, 0.0, 0.0, reason, posture=posture)
        return self._decision(
            timestamp_ns,
            0.0,
            angular_velocity,
            f"{posture.value}_spin_one_turn",
            posture=posture,
        )

    def _step_check_green(self, timestamp_ns: int) -> MatchDecision:
        target = self._find_isolated_green(timestamp_ns)
        if target is None:
            self._selected_track_id = None
            self._begin_cluster_search()
            self.state = MatchState.SEARCH_CLUSTER
            return self._decision(
                timestamp_ns,
                0.0,
                self._cluster_search_angular_velocity_rad_s,
                "no_isolated_green_repeat_breakup",
            )
        return self._begin_green_transport(timestamp_ns, target)







    def _update_tracker(
        self,
        timestamp_ns: int,
        perception: PerceptionSnapshot | None,
    ) -> None:
        if perception is None or not self._fresh_perception(perception, timestamp_ns):
            return
        if (
            self._last_tracker_frame_sequence is not None
            and perception.frame_sequence <= self._last_tracker_frame_sequence
        ):
            return
        tracks = self._tracker.update(
            perception.capture_timestamp_ns,
            perception.observations,
        )
        self._preview_target_history[
            (perception.frame_sequence, perception.capture_timestamp_ns)
        ] = tracks
        while len(self._preview_target_history) > 16:
            self._preview_target_history.pop(next(iter(self._preview_target_history)))
        self._last_tracker_frame_sequence = perception.frame_sequence

    def _reset_tracker_for_new_preview_epoch(self) -> None:
        """重置跟踪器时同步丢弃可能复用帧号的预览历史。"""

        self._tracker.reset()
        self._preview_target_history.clear()


    def _breakup_targets(self, timestamp_ns: int) -> tuple[BreakupTarget, ...]:
        geometry = self._breakup_target_geometry
        perception = self._latest_perception
        if geometry is None or perception is None or not self._fresh_perception(perception, timestamp_ns):
            return ()
        targets = []
        for target in self._tracker.tracks:
            if (target.ground_point is None or not target.ever_confirmed
                    or target.frame_sequence != perception.frame_sequence
                    or target.last_seen_timestamp_ns != perception.capture_timestamp_ns
                    or not self._target_is_fresh(target, timestamp_ns)):
                continue
            contact, safety = physical_radii(geometry.geometry_for(target.target_class))
            point = self._current_ground_point_for_track(target, timestamp_ns)
            if point is None:
                # Missing motion history cannot turn an old ray into current geometry,
                # nor silently remove a dangerous member from the full path check.
                return ()
            targets.append(BreakupTarget(target.track_id, target.last_seen_timestamp_ns,
                                         target.target_class, point, contact, safety))
        return tuple(targets)

    def _aim_in_failed_aims(self, aim: FieldPoint) -> bool:
        """只封锁真正失败过的瞄准点。

        旧实现拿失败计划的整组成员去和候选做多数匹配，一次确认超时就把
        整片区域判死；现场 20260912_0053 里一个失败点让 100 mm 内所有团
        连续 20 秒无法解团。
        """

        current_position = self.estimated_field_position
        positions = self._breakup_failed_aim_positions
        positions_aligned = len(positions) == len(self._breakup_failed_aims)
        for index, failed in enumerate(self._breakup_failed_aims):
            if math.hypot(aim.x - failed.x, aim.y - failed.y) > self.config.cluster_group_ground_mm:
                continue
            # An explicitly recorded relocation is the only way to make a
            # failed physical aim eligible again.  In particular, rotating in
            # place and starting a new session keep the failure active.
            failed_position = positions[index] if positions_aligned else None
            if (
                failed_position is not None
                and current_position is not None
                and math.hypot(
                    current_position.x - failed_position.x,
                    current_position.y - failed_position.y,
                ) >= 100.0
            ):
                continue
            return True
        return False

    def _near_side_purple_fence_evidence(
        self,
        target: TrackedTarget | TargetObservation | None,
        perception: PerceptionSnapshot | None = None,
    ) -> tuple[bool, bool]:
        if target is None:
            return False, False
        if isinstance(target, TargetObservation):
            return (
                target.near_side_purple_fence_checked,
                target.near_side_purple_fence_visible,
            )
        perception = self._latest_perception if perception is None else perception
        if (perception is None
                or target.frame_sequence != perception.frame_sequence
                or target.last_seen_timestamp_ns != perception.capture_timestamp_ns):
            return False, False
        item = next((item for item in perception.observations
                     if item.frame_sequence == target.frame_sequence
                     and item.capture_timestamp_ns == target.last_seen_timestamp_ns
                     and item.box == target.box), None)
        if item is None:
            return False, False
        return item.near_side_purple_fence_checked, item.near_side_purple_fence_visible

    def _target_overlaps_safe_zone_bbox(
        self,
        target: TrackedTarget | TargetObservation | None,
        perception: PerceptionSnapshot | None = None,
        *,
        for_candidate: bool = False,
    ) -> bool:
        """安全区覆盖物块框的面积达到配置比例时排除候选。

        分母为物块框面积，不是两个框的 IoU。后方地毯框擦到顶面不能
        将前方物块变成已交付物资；场地坐标及完整路径检查仍独立执行。
        物块与安全区必须来自同一帧和采集时刻；滑行旧框不贡献排除证据。
        for_candidate=True 时，双方区域都须有近侧紫色围栏证据。
        """

        perception = self._latest_perception if perception is None else perception
        if target is None or perception is None:
            return False
        capture_ns = (target.last_seen_timestamp_ns if isinstance(target, TrackedTarget)
                      else target.capture_timestamp_ns)
        if (target.frame_sequence != perception.frame_sequence
                or capture_ns != perception.capture_timestamp_ns):
            # Coasting pixels belong to the old camera view. Missing this
            # frame's match adds no image evidence about zone membership.
            return False
        features = perception.field_features
        if (features is None or features.frame_sequence != perception.frame_sequence
                or features.capture_timestamp_ns != perception.capture_timestamp_ns):
            return False
        if for_candidate:
            _, fence_visible = self._near_side_purple_fence_evidence(
                target, perception,
            )
            if not fence_visible:
                return False
        box = target.box
        target_area = (box.x_max - box.x_min) * (box.y_max - box.y_min)
        threshold = target_area * self.config.safe_zone_target_overlap_min_ratio
        return any(
            max(0.0, min(box.x_max, zone.box.x_max) - max(box.x_min, zone.box.x_min))
            * max(0.0, min(box.y_max, zone.box.y_max) - max(box.y_min, zone.box.y_min))
            >= threshold
            for zone in features.safe_zones
        )

    def _remember_outside_zone_target(self, target: TrackedTarget) -> None:
        """Use the same frame's entrance line to confirm a distant block is on the car side."""
        task, scene, point = self._grasp_task, self._latest_perception, target.ground_point
        if (task is None or task.outside_zone_track_id == target.track_id
                or scene is None or scene.field_features is None or point is None
                or math.hypot(point.x, point.y) <= self._near_field_handoff_range_mm()
                or self._near_side_purple_fence_evidence(target, scene) != (True, False)):
            return
        box = target.box
        for zone in scene.field_features.safe_zones:
            if (min(box.x_max, zone.box.x_max) <= max(box.x_min, zone.box.x_min)
                    or min(box.y_max, zone.box.y_max) <= max(box.y_min, zone.box.y_min)):
                continue
            left, right = zone.image_left_landmark.ground, zone.image_right_landmark.ground
            if left is None or right is None:
                continue
            dx, dy = right.x - left.x, right.y - left.y
            car_side = dy * left.x - dx * left.y
            target_side = dx * (point.y - left.y) - dy * (point.x - left.x)
            if car_side * target_side > 0.0:
                task.outside_zone_track_id = target.track_id
                return

    def _track_for_id(self, track_id: int) -> TrackedTarget | None:
        return next(
            (target for target in self._tracker.tracks
             if target.track_id == track_id),
            None,
        )

    def _choose_breakup_plan(self, timestamp_ns: int, *, approach: bool = False,
                             required_ids: frozenset[int] | None = None,
                             required_aim_id: int | None = None) -> BreakupPlan | None:
        origin, heading = self.estimated_field_position, self._latest_heading_rad
        if origin is None or heading is None or self._breakup_static_map is None or self._breakup_target_geometry is None:
            self._last_cluster_rejection_reason = "breakup_missing_pose_map_or_geometry"
            return None
        targets = self._breakup_targets(timestamp_ns)
        # 已放入安全区的物资不再作为成组或瞄准点候选；它们仍留在 targets 中
        # 参加推移净空检查，不能被碰撞也不能被忽略。
        non_contact_ids = frozenset(
            target.track_id
            for target in targets
            if self._candidate_in_safe_zone(self._track_for_id(target.track_id))
            or (self.state is MatchState.SEARCH_CLUSTER and self._opponent is not None
                and self._opponent_at_target(self._field_point_from_ground(target.center), timestamp_ns))
        )
        priority_ids: set[int] = set()
        for reason in self._near_field_route_rejections:
            if reason.startswith("blocked_target:"):
                parts = reason.split(":", 2)
                if len(parts) > 1 and parts[1].isdigit():
                    priority_ids.add(int(parts[1]))
            for token in reason.split(":"):
                if token.startswith("track=") and token[6:].isdigit():
                    priority_ids.add(int(token[6:]))
        plan_config = self.config
        if self._misgrasp_breakup_active:
            # The release footprint is fixed in the field before reversing. It
            # selects only this cargo, even after tracker IDs or ranks change.
            released_ids = frozenset(t.track_id for t in targets
                                    if self._target_in_misgrasp_release(t))
            non_contact_ids |= frozenset(t.track_id for t in targets
                                        if t.track_id not in released_ids)
            plan_config = replace(
                self.config,
                cluster_min_detections=1,
                breakup_forward_distance_m=self.config.misgrasp_breakup_forward_distance_m,
                breakup_contact_push_distance_mm=0.0,
                breakup_forward_extra_mm=self.config.misgrasp_breakup_forward_extra_mm,
            )
        args = dict(config=plan_config, origin=origin, heading_rad=heading,
                    backward_distance_mm=(self.config.misgrasp_breakup_backward_distance_m * 1000
                                          if self._misgrasp_breakup_active
                                          else self.config.breakup_backward_distance_m * 1000),
                    static_map=self._breakup_static_map, field_bounds=self._physical_field_bounds(),
                    front_mm=GripperKinematics().left_tip_position(0).x,
                    allowed_classes=self.near_field_policy.allowed_classes,
                    approach=approach, required_ids=required_ids,
                    rejection_reasons=self._near_field_route_rejections,
                    priority_ids=frozenset(priority_ids), required_aim_id=required_aim_id,
                    excluded_aim_classes=(frozenset((TargetClass.BLACK_CORE,))
                                          if self._near_field_grasp_config is not None
                                          and not self._near_field_grasp_config.collect_black_core
                                          else frozenset()),
                    non_contact_ids=non_contact_ids,
                    observed_zone=self._observed_grasp_zone(self._latest_perception, timestamp_ns),
                    shorten_to_safe=self._misgrasp_breakup_active)
        rejections: list[str] = []
        candidates = plan_breakup(targets, rejections=rejections, **args)
        if self._misgrasp_breakup_active:
            rejected = tuple(p for p in candidates if not self._misgrasp_breakup_heading_allowed(p))
            rejections.extend(f"aim={p.aim_id} reason=release_heading_exceeds_limit "
                              f"limit_rad={self.config.misgrasp_breakup_max_heading_change_rad:.3f}"
                              for p in rejected)
            candidates = tuple(p for p in candidates if self._misgrasp_breakup_heading_allowed(p))
        if self.state is MatchState.BREAKUP_SETTLE and self._breakup_proposal is not None:
            anchor = self._breakup_anchor or self._breakup_proposal.aim_field
            # Preserve the physical ray when peripheral members change its rank.
            candidates = tuple(sorted(candidates, key=lambda plan: math.hypot(
                plan.aim_field.x-anchor.x, plan.aim_field.y-anchor.y)))
        tried_groups: set[tuple[int, ...]] = set()
        for candidate in candidates:
            if self._aim_in_failed_aims(candidate.aim_field):
                rejections.append(
                    f"aim={candidate.aim_id} reason=group_in_failed_region "
                    f"members={candidate.member_ids}"
                )
                continue
            if candidate.member_ids in tried_groups:
                continue
            tried_groups.add(candidate.member_ids)
            history = [
                plan
                for index, plan in enumerate(self._breakup_attempts)
                if math.hypot(
                    plan.aim_field.x - candidate.aim_field.x,
                    plan.aim_field.y - candidate.aim_field.y,
                ) <= self.config.cluster_group_ground_mm
                and self._breakup_attempt_is_current(index)
            ]
            if len(history) >= self.config.breakup_max_attempts:
                rejections.append(
                    f"aim={candidate.aim_id} reason=group_attempts_exhausted "
                    f"members={candidate.member_ids} attempts={len(history)}"
                )
                continue
            if history:
                previous = history[-1]
                retries = plan_breakup(targets, **{**args, 'required_ids': frozenset(candidate.member_ids)},
                                       attempt=len(history)+1, previous_aim=previous.aim_field,
                                       previous_penetration_mm=previous.penetration_mm,
                                       rejections=rejections)
                if self._misgrasp_breakup_active:
                    retries = tuple(p for p in retries if self._misgrasp_breakup_heading_allowed(p))
                if retries:
                    self._breakup_plan_rejections = tuple(rejections[-8:])
                    return retries[0]
            else:
                self._breakup_plan_rejections = tuple(rejections[-8:])
                return candidate
        self._breakup_plan_rejections = tuple(rejections[-8:])
        self._last_cluster_rejection_reason = "breakup_no_contact_plan_or_retry_exhausted"
        return None

    def _breakup_attempt_is_current(self, index: int) -> bool:
        """Return whether an old completed push still has the same geometry."""

        if len(self._breakup_attempt_positions) != len(self._breakup_attempts):
            # Tests and legacy pure-logic callers may seed only plan history;
            # without a pose there is no evidence of a valid relocation.
            return True
        recorded = self._breakup_attempt_positions[index]
        current = self.estimated_field_position
        if recorded is None or current is None:
            return True
        return math.hypot(
            current.x - recorded.x,
            current.y - recorded.y,
        ) < 100.0

    def _try_dynamic_grasp(self, timestamp_ns: int) -> MatchDecision | None:
        if not self.config.opportunistic_single_green_enabled:
            return None
        preparation = self._breakup_grasp_preparation
        if self._breakup_preparation_valid(timestamp_ns):
            assert preparation is not None
            # preview_plan includes REJECTED geometry and is never execution evidence.
            plan = preparation.selection.plan
            if (plan is not None
                    and (self._supply_capacity() > 1 or self._pickup_plan_allowed(plan))
                    and self._near_field_path_clear(plan, self._latest_heading_rad) is True
                    and not any(self._opponent_at_observation(member.observation, timestamp_ns)
                                for member in plan.members)):
                target = next((t for t in self._tracker.tracks if t.ground_point is not None and any(
                    m.observation.ground_point is not None
                    and m.observation.target_class is t.target_class
                    and math.hypot(t.ground_point.x-m.observation.ground_point.x,
                                   t.ground_point.y-m.observation.ground_point.y) < self.config.cluster_group_ground_mm
                    for m in plan.members)), None)
                if (target is not None and not self._target_reuses_failed_scene(target, timestamp_ns)
                        and not self._side_grasp_failed_here(target.target_class, self._field_point_for_target(target))
                        and not self._opponent_at_track(target, timestamp_ns)):
                    self._breakup_rejected_grasp_ids.discard(target.track_id)
                    self._breakup_only = False
                    return self._begin_green_transport(timestamp_ns, target, group_preview=True)
        target = self._find_approach_seed(
            timestamp_ns, allow_local_breakup=self.config.finals_single_pickup,
        )
        if target is None and self._side_grasp_selector is not None:
            blocked = []
            for item in self._tracker.tracks:
                point = self._current_ground_point_for_track(item, timestamp_ns)
                if (point is not None and self._approach_seed_rejection(
                        item, point, timestamp_ns, minimum_last_seen_ns=None,
                        policy=self.near_field_policy) == "path_blocked"):
                    blocked.append((item, point))
            for item, point in sorted(blocked, key=lambda pair: self._approach_seed_rank(*pair)):
                decision = self._maybe_begin_side_grasp(timestamp_ns, item, point)
                if decision is not None:
                    return decision
        if target is None or target.track_id in self._breakup_rejected_grasp_ids:
            return None
        self._breakup_only = False
        if self._supply_capacity() == 1:
            return self._begin_green_transport(timestamp_ns, target)
        direct = self._transport_group_size(target, timestamp_ns) is not None
        return self._begin_green_transport(timestamp_ns, target, opportunistic=direct,
                                           group_preview=self._near_field_pickup is not None and not direct)

    def _breakup_geometric_block(self, timestamp_ns: int) -> bool:
        if self._breakup_only:
            # 即使已明确进入解团模式，也要等当前帧出现可靠的已确认 K0，
            # 不能用“需要解团”本身替代接触核心证据。
            return any(
                self._target_is_fresh(target, timestamp_ns)
                and self._graspable_target_is_usable(target)
                and target.target_class in self.near_field_policy.allowed_classes
                for target in self._tracker.tracks
            )
        for target in self._tracker.tracks:
            if (not self._target_is_fresh(target, timestamp_ns)
                    or not self._graspable_target_is_usable(target)
                    or target.target_class not in self.near_field_policy.allowed_classes
                    or target.ground_point is None):
                continue
            if self._candidate_path_blocked(target.ground_point, breakup=False):
                continue
            if (not self._transport_orange_isolation_clear(target, timestamp_ns)
                    or not self._green_path_is_clear_for_point(target, target.ground_point, timestamp_ns)):
                return True
        return False

    def _start_breakup_observation(self, timestamp_ns: int) -> None:
        self._near_field_session_id += 1
        if self._near_field_pickup is not None:
            self._near_field_pickup.reset()
        self._near_field_handoff_prior = None
        self._breakup_grasp_preparation = None
        self._breakup_phase_started_ns = timestamp_ns
        self._breakup_stopped_ns = None
        self._breakup_reference_frames.clear()
        self._breakup_last_capture_ns = -1
        self._breakup_anchor = None
        self._breakup_proposal = None
        self._breakup_frozen_plan = None
        self._cluster_selected_track_ids = ()
        self._breakup_reference_current = False
        self._breakup_observation_deadline_ns = None
        self._breakup_wait_detail = "waiting_stationarity"
        self._breakup_last_failure_diagnostic = None
        self._breakup_plan_rejections = ()
        self._breakup_confirm_pose = None
        self._breakup_no_plan_since_ns: int | None = None
        scene = self._latest_perception
        delivery_ms = (self.config.green_max_age_ms if scene is None else
                       max(0, scene.result_timestamp_ns - scene.capture_timestamp_ns) / 1e6)
        interval_ms = (self._perception_interval_ns or 0) / 1e6
        self._breakup_no_plan_budget_ms = max(
            self.config.breakup_no_plan_reobserve_ms, delivery_ms + 2 * interval_ms,
        )

    def _start_breakup_attempt(
        self,
        timestamp_ns: int,
        plan: BreakupPlan | None = None,
    ) -> None:
        task = self._grasp_task
        if task is None and plan is not None and self.near_field_enabled:
            target = next((item for item in self._tracker.tracks if item.track_id == plan.aim_id), None)
            self._adopt_grasp_task(timestamp_ns, track_id=plan.aim_id,
                                  target_class=None if target is None else target.target_class,
                                  point=plan.aim, field=plan.aim_field)
            task = self._grasp_task
        if task is not None:
            task.blocking = self._near_field_route_rejections
            task.recovery_aim = None if plan is None else plan.aim_field
        self._start_breakup_observation(timestamp_ns)
        self._breakup_proposal = plan
        self._breakup_alignment_done = plan is None
        self._breakup_alignment_allowance_ns = (0 if plan is None or self._latest_heading_rad is None else
            round(self._breakup_alignment_time_s(plan) * 1e9))
        self._cluster_selected_track_ids = () if plan is None else plan.member_ids
        # 先按采集位姿补偿后的接触射线对准，再停稳确认并连续推进。
        self.state = MatchState.BREAKUP_SETTLE

    def _breakup_alignment_tolerance(self, plan: BreakupPlan) -> float:
        tolerance = self.config.cluster_align_tolerance_rad
        geometry = self._breakup_target_geometry
        target = next((target for target in self._tracker.tracks
                       if target.track_id == plan.aim_id), None)
        if geometry is not None and target is not None:
            radius, _ = physical_radii(geometry.geometry_for(target.target_class))
            # A fixed angular tolerance can miss a small distant contact disk.
            tolerance = min(tolerance, math.atan2(radius / 2, math.hypot(plan.aim.x, plan.aim.y)))
        return tolerance

    def _breakup_alignment_time_s(self, plan: BreakupPlan) -> float:
        error = abs(normalize_angle(plan.heading_rad - self._latest_heading_rad))
        maximum = self.config.cluster_align_max_angular_velocity_rad_s
        minimum = min(0.08, maximum)
        tolerance = self._breakup_alignment_tolerance(plan)
        # Integrate the actual saturated proportional angular command, including
        # its slow final segment; settle/observation retain their own budgets.
        return (max(0.0, error-maximum)/maximum
                + max(0.0, math.log(max(min(error, maximum), minimum)
                                    / max(tolerance, minimum)))
                + max(0.0, min(error, minimum)-tolerance)/minimum + 0.4)

    def _observe_breakup_feedback(self, timestamp_ns: int) -> None:
        """Pure-step callers can supply speed/odometry; hardware always uses encoder/IMU evidence."""
        if self._stationary_motion.latest is not None:
            return
        pose = (self._latest_cumulative_distance_m, self._latest_heading_rad)
        speeds = self._latest_speed_feedback
        if (any(value is None or not math.isfinite(value) for value in (*pose, *speeds))
                or max(abs(value) for value in speeds if value is not None)
                > self.config.safe_zone_calibration_stop_speed_threshold_m_s
                or (self._breakup_feedback_pose is not None and pose != self._breakup_feedback_pose)):
            self._breakup_feedback_since_ns = None
        elif self._breakup_feedback_since_ns is None:
            self._breakup_feedback_since_ns = timestamp_ns
        self._breakup_feedback_pose = pose

    def _breakup_stationary_since(self, timestamp_ns: int) -> int | None:
        since = (self._stationary_motion.stationary_since(timestamp_ns)
                 if self._stationary_motion.latest is not None else self._breakup_feedback_since_ns)
        if since is None or timestamp_ns-since < self.config.safe_zone_calibration_stop_confirm_time_s*1e9:
            return None
        return since

    def _breakup_capture_valid(self, capture_ns: int, timestamp_ns: int) -> bool:
        if self._stationary_motion.latest is not None:
            return self._stationary_motion.capture_valid(capture_ns, timestamp_ns,
                                                         max_age_ns=round(self.config.green_max_age_ms*1e6))
        since = self._breakup_stationary_since(timestamp_ns)
        return since is not None and since <= capture_ns <= timestamp_ns and timestamp_ns-capture_ns <= self.config.green_max_age_ms*1e6

    def _breakup_preparation_valid(self, timestamp_ns: int) -> bool:
        preparation = self._breakup_grasp_preparation
        if preparation is None or preparation.session_id != self._near_field_session_id:
            return False
        age = preparation.preparation_age_ns(timestamp_ns)
        return (age is not None and age <= self._stationary_motion.max_gap_ns
                and self._breakup_capture_valid(preparation.capture_timestamp_ns, timestamp_ns))

    def _breakup_new_stopped_frame(self, timestamp_ns: int) -> bool:
        # 只有机器人自身位姿确实变化才作废既有确认。静止区间会因为设备样本
        # 重复或质量位抖动重新落定，但那不是核心变化；冻结前仍会用当前静止
        # 区间重新校验候选帧的采集时间，所以这里不需要为安全多清一次。
        pose = (self._latest_cumulative_distance_m, self._latest_heading_rad)
        if self._breakup_confirm_pose is not None and (
            (pose[0] is not None and self._breakup_confirm_pose[0] is not None
             and abs(pose[0] - self._breakup_confirm_pose[0]) >= 0.01)
            or (pose[1] is not None and self._breakup_confirm_pose[1] is not None
                and abs(normalize_angle(pose[1] - self._breakup_confirm_pose[1])) >= 0.01)
        ):
            self._breakup_reference_frames.clear()
            self._breakup_reference_current = False
            self._breakup_anchor = None
            self._cluster_selected_track_ids = ()
            self._breakup_confirm_pose = None
        since = self._breakup_stationary_since(timestamp_ns)
        if since is None:
            # 遥测断档或静止证据尚未重新连续，只说明当前帧不能用于冻结。
            self._breakup_stopped_ns = None
            self._breakup_wait_detail = "waiting_stationarity_or_telemetry"
            return False
        # 静止区间重新落定只更新起点，不清确认。
        self._breakup_stopped_ns = since
        # Time budget starts when actual stationary evidence is available. Frame
        # delivery latency gets a bounded allowance, never an artificial new stop.
        # 参考确认需要 breakup_confirmation_frames 个不同采集，按每帧允许的
        # 观测年龄逐帧预算；只加单帧余量会让多帧确认在慢感知下必然超时。
        if self._breakup_observation_deadline_ns is None:
            self._breakup_no_plan_since_ns = timestamp_ns
            self._breakup_observation_deadline_ns = (
                timestamp_ns
                + self._cluster_align_hold_ns
                + self.config.breakup_confirmation_frames
                * round(self.config.green_max_age_ms * 1e6)
            )
        perception = self._latest_perception
        if perception is None:
            self._breakup_wait_detail = "waiting_perception_delivery"
            return False
        if not self._fresh_perception(perception, timestamp_ns):
            self._breakup_wait_detail = "observation_expired"
            return False
        if not self._breakup_capture_valid(perception.capture_timestamp_ns, timestamp_ns):
            self._breakup_wait_detail = "capture_outside_stationary_interval"
            return False
        key = (perception.frame_sequence, perception.capture_timestamp_ns)
        if perception.capture_timestamp_ns <= self._breakup_last_capture_ns or any(frame == key[0] for frame, _ in self._breakup_reference_frames):
            self._breakup_wait_detail = "waiting_distinct_capture"
            return False
        self._breakup_last_capture_ns = perception.capture_timestamp_ns
        if self._breakup_confirm_pose is None:
            # 记录首帧确认时的机器人位姿：此后的确认只在位姿未变时继续有效。
            self._breakup_confirm_pose = (
                self._latest_cumulative_distance_m, self._latest_heading_rad,
            )
        self._breakup_wait_detail = "new_stationary_capture"
        return True

    def _breakup_observation_expired(self, timestamp_ns: int) -> bool:
        if self._breakup_observation_deadline_ns is not None:
            return timestamp_ns >= self._breakup_observation_deadline_ns
        return (self._breakup_phase_started_ns is not None
                and timestamp_ns-self._breakup_phase_started_ns >= self._cluster_align_hold_ns + getattr(self, "_breakup_alignment_allowance_ns", 0))

    def _resume_dynamic_search(self, timestamp_ns: int, reason: str) -> MatchDecision:
        plan = self._breakup_proposal or self._breakup_plan
        perception = self._latest_perception
        observation_age = (
            "none"
            if perception is None
            else f"{max(0, timestamp_ns - perception.capture_timestamp_ns) / 1_000_000.0:.1f}"
        )
        if plan is not None and ("timeout" in reason or "rejection" in reason):
            self._breakup_failed_aims.append(plan.aim_field)
            self._breakup_failed_aim_positions.append(self.estimated_field_position)
            self._breakup_failed_aims = self._breakup_failed_aims[-32:]
            self._breakup_failed_aim_positions = self._breakup_failed_aim_positions[-32:]
            self._breakup_last_failure_diagnostic = (
                "breakup_failure "
                f"aim_id={plan.aim_id} members={plan.member_ids} "
                f"contact={plan.contact_ids} attempt={plan.attempt} "
                f"reason={reason} confirmation={len(self._breakup_reference_frames)}/"
                f"{self.config.breakup_confirmation_frames} "
                f"observation_age_ms={observation_age} "
                f"deadline_ns={self._breakup_observation_deadline_ns} "
                f"rejected_candidates=[{';'.join(self._breakup_plan_rejections)}]"
            )
        elif "timeout" in reason or "rejection" in reason:
            self._breakup_last_failure_diagnostic = (
                "breakup_failure aim_id=none members=none "
                f"reason={reason} confirmation={len(self._breakup_reference_frames)}/"
                f"{self.config.breakup_confirmation_frames} "
                f"observation_age_ms={observation_age} "
                f"deadline_ns={self._breakup_observation_deadline_ns} "
                f"rejected_candidates=[{';'.join(self._breakup_plan_rejections)}]"
            )
        if self._greedy_active:
            return self._finish_greedy_pickup(timestamp_ns, reason)
        if self._grasp_task is not None:
            self._remember_near_field_failure(timestamp_ns, reason)
            self._grasp_task = None
        if self._misgrasp_breakup_active and self._misgrasp_release_pose is not None:
            released = next((target for target in self._breakup_targets(timestamp_ns)
                             if self._target_in_misgrasp_release(target)), None)
            release = self._misgrasp_release_pose
            jaws = GripperKinematics()
            center_x = (jaws.pivot_x_mm + jaws.left_tip_position(0).x) / 2
            fallback_point = FieldPoint(
                release.position.x + center_x * math.cos(release.heading_rad),
                release.position.y + center_x * math.sin(release.heading_rad),
            )
            release_point = (self._field_point_from_ground(released.center)
                             if released is not None else None) or fallback_point
            self._near_field_failures.append(_AttemptFailureRecord(
                None if released is None else released.target_class,
                None if released is None else released.center,
                release_point, self.estimated_field_position,
                self._latest_heading_rad,
                None if released is None else released.track_id,
                reason, timestamp_ns, (release_point,),
            ))
            del self._near_field_failures[:-32]
        self._begin_cluster_search()
        self._breakup_only = False
        self.state = MatchState.SEARCH_CLUSTER
        return self._decision(timestamp_ns, 0.0, 0.0, reason, posture=GripperPosture.CLOSED, soft_brake=True)

    def _step_dynamic_cluster_search(self, timestamp_ns: int, heading_rad: float | None) -> MatchDecision:
        if self._greedy_active:
            return self._finish_greedy_pickup(timestamp_ns, "no_direct_plan")
        if self._transport_target_classes:
            return self._start_safe_zone_transport(timestamp_ns, transport_opened=False,
                                                  posture=GripperPosture.CLOSED, reason="loaded_skip_breakup")
        self._update_cluster_search_velocity()
        committed = self._advance_cluster_search_sweep(timestamp_ns, heading_rad)
        if committed is not None:
            return committed
        target_decision = self._try_dynamic_search_target(timestamp_ns)
        if target_decision is not None:
            return target_decision
        return self._decision(timestamp_ns, 0.0, self._cluster_search_angular_velocity_rad_s,
                              "search_cluster_right" if self._cluster_search_angular_velocity_rad_s < 0 else "search_cluster_left")

    def _try_dynamic_search_target(self, timestamp_ns: int) -> MatchDecision | None:
        """Route current targets and completed plans while searching."""
        grasp = self._try_dynamic_grasp(timestamp_ns)
        if grasp is not None:
            return grasp
        perception = self._latest_perception
        key = None if perception is None else (perception.frame_sequence, perception.capture_timestamp_ns)
        is_new = key is not None and key != self._breakup_search_frame
        if is_new:
            self._breakup_search_frame = key
        if is_new and self._breakup_geometric_block(timestamp_ns) and self.near_field_enabled:
            target = next((item for item in self._tracker.tracks
                           if self._target_is_fresh(item, timestamp_ns)
                           and self._graspable_target_is_usable(item)
                           and not self._opponent_at_track(item, timestamp_ns)
                           and item.target_class in self.near_field_policy.allowed_classes
                           and item.ground_point is not None
                           and (current := self._current_ground_point_for_track(item, timestamp_ns)) is not None
                           and math.hypot(current.x, current.y) <= self._near_field_handoff_range_mm()
                           and not self._target_reuses_failed_scene(item, timestamp_ns)
                           and not self._side_grasp_failed_here(
                               item.target_class, self._field_point_for_target(item))), None)
            if target is not None:
                point = self._current_ground_point_for_track(target, timestamp_ns)
                if point is not None:
                    self._adopt_grasp_task(timestamp_ns, track_id=target.track_id,
                                          target_class=target.target_class, point=point,
                                          field=self._field_point_for_target(target))
                    return self._begin_near_field_grasp(timestamp_ns, handoff_prior=
                        NearFieldHandoffPrior(target.target_class, point, target.track_id))
        if is_new and self._breakup_geometric_block(timestamp_ns) and not self.near_field_enabled:
            # 先确认当前区域确实有尚未失败的接触计划，再停车；计划本身
            # 只会在停稳后的当前帧重新生成和检查。
            plan = self._choose_breakup_plan(timestamp_ns, approach=False)
            if plan is not None:
                # 该计划只用于记录本次待确认区域；执行计划仍必须来自停稳后的当前帧。
                self._start_breakup_attempt(timestamp_ns, plan)
                return self._decision(timestamp_ns, 0.0, 0.0, "cluster_seen_stop_collect_reference", soft_brake=True)
        return None

    def _collect_dynamic_breakup(self, timestamp_ns: int) -> MatchDecision | None:
        if self._breakup_observation_expired(timestamp_ns):
            return self._resume_dynamic_search(timestamp_ns, "breakup_reference_timeout_reselect")
        proposal = self._breakup_proposal
        if proposal is not None and not getattr(self, "_breakup_alignment_done", True):
            if self._latest_heading_rad is None:
                return self._decision(timestamp_ns, 0.0, 0.0, "breakup_alignment_missing_heading", soft_brake=True)
            error = normalize_angle(proposal.heading_rad - self._latest_heading_rad)
            if abs(error) > self._breakup_alignment_tolerance(proposal):
                maximum = self.config.cluster_align_max_angular_velocity_rad_s
                return self._decision(timestamp_ns, 0.0, math.copysign(min(maximum, max(0.08, abs(error))), error),
                                      "breakup_align_contact_imu", posture=GripperPosture.CLOSED)
            self._breakup_alignment_done = True
        if self._breakup_frozen_plan is not None:
            # 近场已经确认过"抓不了、必须推开"并给出了接触计划；对准转向只是
            # 修正接触射线，不能让计划失效。回到近场重新观察会在
            # "近场判定必须解团 → 对准 → 弃团 → 近场再判定必须解团"之间死循环，
            # 而每次循环都把车转离已对准的朝向。保留计划，收转后直接推进。
            if self._latest_heading_rad is None:
                return self._decision(timestamp_ns, 0.0, 0.0, "breakup_alignment_missing_heading", soft_brake=True)
            if (not self._safe_zone_vehicle_stopped(timestamp_ns)
                    or self._breakup_stationary_since(timestamp_ns) is None):
                self._breakup_wait_detail = "frozen_contact_waiting_rotation_stop"
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"breakup_reference:{self._breakup_wait_detail},"
                    f"{self.cluster_diagnostic(timestamp_ns)}", soft_brake=True)
            error = normalize_angle(self._breakup_frozen_plan.heading_rad - self._latest_heading_rad)
            tolerance = self._breakup_alignment_tolerance(self._breakup_frozen_plan)
            if abs(error) > tolerance:
                self._breakup_alignment_done = False
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"breakup_contact_heading_residual:error_rad={error:.4f},tolerance_rad={tolerance:.4f}",
                    soft_brake=True)
            self._breakup_plan = self._breakup_frozen_plan
            self._breakup_no_plan_since_ns = None
            self._breakup_wait_detail = "frozen_contact_plan"
            return None
        if self._grasp_task is not None and self.near_field_enabled and not self._misgrasp_breakup_active:
            # The turn changed camera geometry but did not end the grasp task.
            # 交接 prior 必须跟着走：否则这一转既丢了朝向也丢了目标，近场只能
            # 从零重扫。
            return self._begin_near_field_grasp(
                timestamp_ns,
                handoff_prior=(self._near_field_handoff_prior
                               or self._selected_handoff_prior(timestamp_ns)),
            )
        new_capture = self._breakup_new_stopped_frame(timestamp_ns)
        if new_capture:
            self._breakup_reference_current = False
            # Pin the physical impact core, not the entire connected component:
            # peripheral omissions and tracker ID changes must not erase evidence.
            candidate = self._choose_breakup_plan(
                timestamp_ns,
                approach=False,
            )
            if (candidate is not None and self._breakup_anchor is not None
                    and math.hypot(candidate.aim_field.x-self._breakup_anchor.x,
                                   candidate.aim_field.y-self._breakup_anchor.y)
                    > self.config.cluster_group_ground_mm):
                candidate = None
            if candidate is not None:
                if self._misgrasp_breakup_active:
                    self._mark_misgrasp_targets(timestamp_ns)
                self._breakup_no_plan_since_ns = None
                error = normalize_angle(candidate.heading_rad - self._latest_heading_rad)
                if abs(error) > self._breakup_alignment_tolerance(candidate):
                    # The stopped frame may refine the initial moving-frame ray.
                    # Align before driving; do not bend a supposedly straight push.
                    self._breakup_proposal = candidate
                    self._breakup_alignment_done = False
                    self._breakup_reference_frames.clear()
                    self._breakup_wait_detail = "contact_heading_requires_alignment"
                    return self._decision(timestamp_ns, 0.0, 0.0,
                        "breakup_reference:contact_heading_requires_alignment", soft_brake=True)
                if self._breakup_anchor is None:
                    self._breakup_anchor = candidate.aim_field
                self._breakup_proposal = candidate
                self._cluster_selected_track_ids = candidate.member_ids
                self._breakup_reference_current = True
                perception = self._latest_perception
                assert perception is not None
                if len(self._breakup_reference_frames) < self.config.breakup_confirmation_frames:
                    self._breakup_reference_frames.add((perception.frame_sequence, perception.capture_timestamp_ns))
            else:
                if self._breakup_no_plan_since_ns is None:
                    self._breakup_no_plan_since_ns = timestamp_ns
                self._breakup_wait_detail = "impact_core_unavailable_or_unsafe"
        # A boundary-arriving valid frame is processed before the no-plan cutoff.
        if (self._breakup_no_plan_since_ns is not None
                and timestamp_ns - self._breakup_no_plan_since_ns
                >= round(self._breakup_no_plan_budget_ms * 1e6)):
            return self._resume_dynamic_search(timestamp_ns, "breakup_reference_timeout_reselect")
        candidate = self._breakup_proposal
        if len(self._breakup_reference_frames) < self.config.breakup_confirmation_frames:
            return self._decision(timestamp_ns, 0.0, 0.0, f"breakup_reference:{self._breakup_wait_detail}", soft_brake=True)
        if not self._breakup_reference_current or candidate is None or not self._breakup_capture_valid(candidate.capture_timestamp_ns, timestamp_ns):
            return self._decision(timestamp_ns, 0.0, 0.0, "breakup_reference:waiting_current_safe_geometry", soft_brake=True)
        self._breakup_plan = candidate
        return None

    def _dynamic_segment_speed(
        self, timestamp_ns: int, remaining_mm: float, maximum_m_s: float, *, forward: bool,
    ) -> float:
        acceleration = self.config.breakup_deceleration_m_s2
        if self.config.breakup_max_linear_deceleration_m_s2 is not None:
            acceleration = min(
                acceleration,
                self.config.breakup_max_linear_deceleration_m_s2,
            )
        profile = self._motion_profile
        sample = self._stationary_motion.latest
        age_s = 0.0 if sample is None else max(0.0, (timestamp_ns - sample.received_timestamp_ns) / 1e9)
        # 16:55 实测轮速在解团降指令后仍继续上升。除命令延迟外，
        # 预留正在执行的上一段加速命令退出所需的一次驱动响应。
        response_s = age_s + profile.command_wait_s + 2 * profile.execution_response_s
        distance_m = (remaining_mm - 1.0) / 1000.0
        reaction_velocity = acceleration * response_s
        speed = math.sqrt(reaction_velocity**2 + 2 * acceleration * distance_m) - reaction_velocity
        left, right = self._latest_speed_feedback
        if left is not None and right is not None:
            measured = max(0.0, (left + right) / 2 * (1 if forward else -1))
            braking_distance_m = measured * (response_s + measured / (2 * acceleration))
            if braking_distance_m >= distance_m:
                return 0.0
        return min(maximum_m_s, max(profile.fine_linear_speed_m_s, speed))

    def _breakup_segment_speed_limit(self, *, forward: bool) -> float:
        if self._misgrasp_breakup_active:
            return (self.config.misgrasp_breakup_forward_speed_m_s if forward
                    else self.config.misgrasp_breakup_backward_speed_m_s)
        return self.config.breakup_forward_speed_m_s

    def _breakup_start_blocked(self, timestamp_ns: int) -> bool:
        origin, static_map = self.estimated_field_position, self._breakup_static_map
        return origin is not None and static_map is not None and breakup_origin_near_safe_zone(
            origin, static_map, self.config.breakup_safe_zone_start_margin_mm,
            self._observed_grasp_zone(self._latest_perception, timestamp_ns),
        )

    def _step_dynamic_breakup(self, timestamp_ns: int, distance_m: float | None) -> MatchDecision | None:
        state = self.state
        if state not in {MatchState.BREAKUP_SETTLE,
                         MatchState.BREAKUP_FORWARD, MatchState.BREAKUP_BACKWARD,
                         MatchState.OPEN_GRIPPER_SETTLE, MatchState.CLOSE_GRIPPER_SETTLE,
                         MatchState.CLOSE_GRIPPER_SPIN, MatchState.CHECK_ISOLATED_GREEN}:
            return None
        if self._greedy_active and state not in {
            MatchState.BREAKUP_SETTLE, MatchState.BREAKUP_FORWARD,
            MatchState.BREAKUP_BACKWARD, MatchState.CHECK_ISOLATED_GREEN,
        }:
            return self._finish_greedy_pickup(timestamp_ns, "no_direct_plan")
        if self._transport_target_classes and not self._greedy_active:
            return self._start_safe_zone_transport(timestamp_ns, transport_opened=False,
                                                  posture=GripperPosture.CLOSED, reason="loaded_skip_breakup")
        if state is MatchState.BREAKUP_SETTLE:
            if self._breakup_start_blocked(timestamp_ns):
                return self._resume_dynamic_search(timestamp_ns, "breakup_origin_in_safe_zone_margin")
            waiting = self._collect_dynamic_breakup(timestamp_ns)
            if waiting is not None:
                return waiting
            plan = self._breakup_plan
            assert plan is not None
            if distance_m is None:
                return self._decision(timestamp_ns, 0.0, 0.0, "breakup_commit_missing_control_state", soft_brake=True)
            if self._misgrasp_breakup_active and timestamp_ns < self._settle_until_ns:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"misgrasp_breakup_wait_closed:deadline_ns={self._settle_until_ns}",
                    posture=GripperPosture.CLOSED, soft_brake=True)
            self._breakup_forward_base_distance_m = distance_m
            self._breakup_segment_stop_started_ns = None
            self._breakup_segment_stop_deadline_ns = None
            self._breakup_retreat_mm = plan.backward_distance_mm
            self._breakup_actual_forward_mm = self._breakup_actual_backward_mm = 0.0
            self._safe_zone_stop_since_ns = None
            self.state = MatchState.BREAKUP_FORWARD
            return self._decision(timestamp_ns, 0.0, 0.0, "breakup_plan_frozen", soft_brake=True)
        if state in {MatchState.BREAKUP_FORWARD, MatchState.BREAKUP_BACKWARD}:
            plan = self._breakup_plan
            forward = state is MatchState.BREAKUP_FORWARD
            base = self._breakup_forward_base_distance_m if forward else self._breakup_backward_base_distance_m
            posture = GripperPosture.CLOSED
            deadline = self._breakup_segment_stop_deadline_ns
            if (deadline is not None and timestamp_ns >= deadline
                    and not self._safe_zone_vehicle_stopped(timestamp_ns)):
                # Continued motion or missing critical telemetry after braking
                # means control is not established.  Keep braking, but remain
                # recoverable when valid stationary evidence returns.
                reason = (f"breakup_stop_unconfirmed:segment={'forward' if forward else 'backward'},"
                          f"distance_m={distance_m},base_distance_m={base},"
                          f"stop_started_ns={self._breakup_segment_stop_started_ns},deadline_ns={deadline},"
                          f"{self._stationary_motion.diagnostic(timestamp_ns)}")
                self._breakup_last_failure_diagnostic = reason
                return self._decision(timestamp_ns, 0.0, 0.0, reason, posture=posture, soft_brake=True)
            if plan is None or base is None or distance_m is None or self._latest_heading_rad is None:
                return self._decision(timestamp_ns, 0.0, 0.0, "breakup_safe_zone_guard_missing_pose_or_map", posture=posture, soft_brake=True)
            travel = max(0.0, (distance_m-base)*1000*(1 if forward else -1))
            if forward:
                self._breakup_actual_forward_mm = travel
            else:
                self._breakup_actual_backward_mm = travel
            remaining = (plan.forward_distance_mm if forward else self._breakup_retreat_mm)-travel
            # Forward distance already includes the physical penetration. Braking
            # clearance belongs outside that endpoint, not inside the material.
            stop_margin_mm = 1.0
            if remaining > stop_margin_mm and self._breakup_segment_stop_started_ns is None:
                self._safe_zone_stop_since_ns = None
                maximum = self._breakup_segment_speed_limit(forward=forward)
                # Contact can deflect the body. Chasing the original heading
                # here adds alternating wheel differentials to a straight push
                # or retreat; alignment belongs before the contact segment.
                speed = self._dynamic_segment_speed(timestamp_ns, remaining, maximum, forward=forward)
                reason = "breakup_forward_dynamic" if forward else "breakup_backward_dynamic"
                if speed == 0.0:
                    reason += f":braking_for_endpoint:remaining_mm={remaining:.1f}"
                return self._decision(timestamp_ns, speed if forward else -speed,
                                      0.0, reason,
                                      posture=posture, min_wheel_velocity_m_s=0.0, soft_brake=speed == 0.0)
            if self._breakup_segment_stop_started_ns is None:
                # Reaching the endpoint is irreversible for this segment. A
                # rebound, rollback or external displacement cannot resume it.
                self._breakup_segment_stop_started_ns = timestamp_ns
                maximum = self._breakup_segment_speed_limit(forward=forward)
                acceleration = self.config.breakup_deceleration_m_s2
                if self.config.breakup_max_linear_deceleration_m_s2 is not None:
                    acceleration = min(
                        acceleration,
                        self.config.breakup_max_linear_deceleration_m_s2,
                    )
                budget_s = (maximum / acceleration
                            + self.config.safe_zone_calibration_stop_confirm_time_s
                            + 2 * self._stationary_motion.max_gap_ns / 1e9)
                self._breakup_segment_stop_deadline_ns = timestamp_ns + round(budget_s * 1e9)
            deadline = self._breakup_segment_stop_deadline_ns
            assert deadline is not None
            if (self._stationary_motion.latest is not None
                    and self._stationary_motion.stationary_since(timestamp_ns) is None):
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"breakup_segment_stop:deadline_ns={deadline},remaining_mm={remaining:.1f},"
                    f"{self._stationary_motion.diagnostic(timestamp_ns)}",
                    posture=posture, soft_brake=True)
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"breakup_waiting_segment_stop:stop_started_ns={self._breakup_segment_stop_started_ns},"
                    f"deadline_ns={deadline},speed_feedback={self._latest_speed_feedback}",
                    posture=posture, soft_brake=True)
            if forward:
                self._breakup_retreat_mm = plan.backward_distance_mm
                self._breakup_attempts.append(plan)
                self._breakup_attempts = self._breakup_attempts[-32:]
                self._breakup_attempt_positions.append(self.estimated_field_position)
                self._breakup_attempt_positions = self._breakup_attempt_positions[-32:]
                if plan.backward_distance_mm > 0:
                    self._breakup_backward_base_distance_m = distance_m
                    self._breakup_segment_stop_started_ns = None
                    self._breakup_segment_stop_deadline_ns = None
                    self._safe_zone_stop_since_ns = None
                    self.state = MatchState.BREAKUP_BACKWARD
                    return self._decision(timestamp_ns, 0.0, 0.0, "breakup_forward_complete_closed_retreat",
                                          posture=posture, soft_brake=True)
            self._breakup_rejected_grasp_ids.clear()
            self._breakup_only = False
            if self.near_field_enabled:
                if self._grasp_task is None:
                    self._adopt_grasp_task(timestamp_ns, track_id=None, target_class=None,
                                          point=None, field=plan.aim_field)
                task = self._grasp_task
                assert task is not None
                self._misgrasp_breakup_active = False
                task.recovery_count += 1
                task.outside_zone_track_id = None
                task.scene_revision += 1
                task.core = ()
                task.last_progress_ns = timestamp_ns
                # The stationary evidence already exists. A frame from that
                # interval can be used as soon as the worker sees it.
                task.scene_floor_ns = max(task.scene_floor_ns, self._breakup_segment_stop_started_ns)
                prior = None if self._greedy_active else self._breakup_grasp_prior(timestamp_ns)
                reason = ("greedy_breakup_complete_replan_supplies" if self._greedy_active
                          else "breakup_complete_replan_grasp_task")
                return replace(self._begin_near_field_grasp(timestamp_ns, handoff_prior=prior),
                               reason=reason)
            self._begin_cluster_search()
            self.state = MatchState.SEARCH_CLUSTER
            return self._decision(timestamp_ns, 0.0, self._cluster_search_angular_velocity_rad_s,
                                  "breakup_complete_resume_search", posture=posture, soft_brake=True)
        return None

    def _guard_dynamic_breakup(self, decision: MatchDecision, distance_m: float | None) -> MatchDecision:
        if decision.linear_velocity_m_s == 0:
            return decision
        plan, origin, heading = self._breakup_plan, self.estimated_field_position, self._latest_heading_rad
        if plan is None or distance_m is None or origin is None or heading is None or self._breakup_static_map is None:
            return replace(decision, linear_velocity_m_s=0.0, angular_velocity_rad_s=0.0,
                           soft_brake=True, reason="breakup_safe_zone_guard_missing_pose_or_map")
        if decision.state is MatchState.APPROACH_CLUSTER:
            base = self._cluster_approach_base_distance_m
            remaining = plan.approach_distance_mm + plan.forward_distance_mm - (distance_m-(distance_m if base is None else base))*1000
        elif decision.state is MatchState.BREAKUP_FORWARD:
            base = self._breakup_forward_base_distance_m
            remaining = plan.forward_distance_mm-(distance_m-(distance_m if base is None else base))*1000
        else:
            base = self._breakup_backward_base_distance_m
            remaining = -(self._breakup_retreat_mm-((distance_m if base is None else base)-distance_m)*1000)
        remaining += math.copysign(self.config.breakup_braking_margin_mm, remaining)
        end = FieldPoint(origin.x+remaining*math.cos(heading), origin.y+remaining*math.sin(heading))
        zone = self._observed_grasp_zone(self._latest_perception, decision.timestamp_ns)
        if remaining > 0:
            if breakup_origin_near_safe_zone(
                origin, self._breakup_static_map, self.config.breakup_safe_zone_start_margin_mm, zone,
            ):
                return replace(self._start_path_reselection(
                    decision.timestamp_ns, posture=decision.gripper_posture,
                    reason="breakup_origin_in_safe_zone_margin",
                ), soft_brake=True)
            if zone is not None and zone.intersects(origin, end, self._robot_path_clearance_mm()):
                return replace(self._start_path_reselection(
                    decision.timestamp_ns, posture=decision.gripper_posture,
                    reason="breakup_observed_safe_zone_stop_and_reselect",
                ), soft_brake=True)
        elif zone is not None and zone.entrance is None:
            zone = None
        if not segment_clear(self._breakup_static_map, origin, end, self._physical_field_bounds(),
                             self._robot_path_clearance_mm(), observed_zone=zone):
            return self._start_path_reselection(decision.timestamp_ns, posture=decision.gripper_posture,
                                               reason="target_path_intersects_safe_zone_stop_and_reselect")
        return decision

    def _cluster_ground_measurement(
        self,
        timestamp_ns: int,
    ) -> _GroundClusterMeasurement | None:
        """返回目标团中心和最前方正向 K0 地面距离。"""

        if self._dynamic_breakup_enabled:
            # This legacy diagnostic helper is not part of the active simple
            # breakup state machine; keep its historical standoff measurement
            # for callers that still inspect the cluster reference.
            self._breakup_proposal = self._choose_breakup_plan(timestamp_ns, approach=True)
            if self._breakup_proposal is None:
                return None
            plan = self._breakup_proposal
            self._cluster_selected_track_ids = plan.member_ids
            return _GroundClusterMeasurement(plan.aim, math.hypot(plan.aim.x, plan.aim.y))
        self._cluster_selected_track_ids = ()
        # 已放入安全区的物资不再是搜索目标：它仍留在轨迹里继续参与障碍、
        # 危险和解团推移检查，但不能成为被选中去接近/解团的团成员。
        candidates = tuple(
            target
            for target in self._tracker.tracks
            if target.ground_point is not None
            and target.ever_confirmed
            and self._target_is_fresh(target, timestamp_ns)
            and not self._candidate_in_safe_zone(target)
        )
        points = [target.ground_point for target in candidates]
        remaining_points = points
        preferred_points = self._preferred_cluster_ground_points(timestamp_ns)
        largest: list[GroundPoint] | None = None
        while remaining_points:
            largest = self._largest_ground_group(
                remaining_points,
                preferred_points=preferred_points,
            )
            if largest is None:
                return None
            selected_points = frozenset(largest)
            selected_classes = frozenset(
                target.target_class
                for target in candidates
                if target.ground_point in selected_points
            )
            if selected_classes != frozenset((TargetClass.BLUE_DANGER,)):
                break
            self._last_cluster_rejection_reason = "all_blue_cluster_ignored"
            remaining_points = [
                point for point in remaining_points
                if point not in selected_points
            ]
            if not remaining_points:
                largest = None
                break
        if largest is None:
            return None
        forward_x = [point.x for point in largest if point.x > 0.0]
        if not forward_x:
            return None
        selected_points = frozenset(largest)
        self._cluster_selected_track_ids = tuple(
            target.track_id
            for target in candidates
            if target.ground_point in selected_points
        )
        return _GroundClusterMeasurement(
            center=GroundPoint(
                sum(point.x for point in largest) / len(largest),
                sum(point.y for point in largest) / len(largest),
            ),
            nearest_forward_x_mm=min(forward_x),
        )

    def _connected_ground_group(
        self,
        points: list[GroundPoint],
        *,
        preferred_points: frozenset[GroundPoint] | None = None,
    ) -> list[GroundPoint] | None:
        if len(points) < self.config.cluster_min_detections:
            return None
        parent = list(range(len(points)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        threshold = self.config.cluster_group_ground_mm
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                if (
                    math.hypot(
                        points[i].x - points[j].x,
                        points[i].y - points[j].y,
                    )
                    <= threshold
                ):
                    root_i = find(i)
                    root_j = find(j)
                    if root_i != root_j:
                        parent[root_j] = root_i
        groups: dict[int, list[GroundPoint]] = {}
        for index, point in enumerate(points):
            groups.setdefault(find(index), []).append(point)
        preferred = preferred_points or frozenset()
        largest = max(
            groups.values(),
            key=lambda group: (
                any(point in preferred for point in group),
                len(group),
            ),
        )
        if len(largest) < self.config.cluster_min_detections:
            return None
        return largest


    @staticmethod
    def _green_target_is_usable(target: TrackedTarget) -> bool:
        if (
            target.target_class is not TargetClass.GREEN_SUPPLY
            or target.status is not TrackStatus.CONFIRMED
            or not target.ever_confirmed
            or target.ground_point is None
        ):
            return False
        return True

    def _graspable_target_is_usable(self, target: TrackedTarget) -> bool:
        """确认的绿/黑物资或橙色伤员候选。"""
        if self._candidate_in_safe_zone(target):
            return False

        if (
            target.target_class not in collectible_classes(self._near_field_grasp_config)
            or target.status is not TrackStatus.CONFIRMED
            or not target.ever_confirmed
            or target.ground_point is None
        ):
            return False
        return True

    def _selected_green_is_usable(self, target: TrackedTarget) -> bool:
        """已选目标允许短时 coasting，但类别/质量变化仍不能继续夹取。

        地面点是否可用由调用方单独判断并 coast；这里只看类别与颜色质量。
        """

        return (
            target.target_class in self.near_field_policy.allowed_classes
            and target.ever_confirmed

        )

    def _selected_target(self) -> TrackedTarget | None:
        if self._selected_track_id is None:
            return None
        return next(
            (
                target
                for target in self._tracker.tracks
                if target.track_id == self._selected_track_id
            ),
            None,
        )

    def _active_target_alignment_tolerance_mm(self) -> float:
        """Return the lateral alignment tolerance for the selected target class."""

        target = self._selected_target()
        if target is not None:
            target_class = target.target_class
        elif self._grasp_task is not None:
            target_class = self._grasp_task.entry_class
        else:
            target_class = None
        if target_class is TargetClass.ORANGE_INJURED:
            return self.config.orange_alignment_tolerance_mm
        return self.config.green_alignment_tolerance_mm

    def _ground_in_safe_zone(
        self,
        point: GroundPoint | None,
        capture_ns: int,
        *,
        for_candidate: bool = False,
        candidate_target: TrackedTarget | TargetObservation | None = None,
    ) -> bool:
        """识别框附近缺近侧紫色时放行候选；其余地图判定独立执行。"""
        if for_candidate:
            fence_checked, fence_visible = self._near_side_purple_fence_evidence(candidate_target)
            if fence_checked and not fence_visible:
                return False
        if point is None or self._breakup_static_map is None:
            return False
        now_ns = self._last_timestamp_ns or capture_ns
        current = self._ground_point_at_now(point, capture_ns, now_ns)
        field = self._field_point_from_ground(current if current is not None else point)
        if field is None:
            return False
        if not for_candidate or self.config.safe_zone_opponent_target_exclusion_enabled:
            return safe_zone_intersection(self._breakup_static_map, field, field, 0.0) is True
        polygon = self._breakup_static_map.safe_zone_polygon_field(self._team_color)
        if polygon is None:
            return False
        bounds = (min(p.x for p in polygon), max(p.x for p in polygon),
                  min(p.y for p in polygon), max(p.y for p in polygon))
        return segment_intersects_box(field, field, bounds)

    def _candidate_relative_zone_membership(
        self, target: TrackedTarget | TargetObservation, scene: PerceptionSnapshot,
    ) -> bool | None:
        point = target.ground_point
        capture_ns = (target.last_seen_timestamp_ns if isinstance(target, TrackedTarget)
                      else target.capture_timestamp_ns)
        now_ns = max(scene.result_timestamp_ns, self._last_timestamp_ns or 0)
        features = scene.field_features
        if (point is None or features is None or target.frame_sequence != scene.frame_sequence
                or capture_ns != scene.capture_timestamp_ns or not self._safe_zone_snapshot_recent(scene, now_ns)):
            return None

        _, fence_visible = self._near_side_purple_fence_evidence(target, scene)
        margin = self.config.safety_margin_mm
        verdicts: list[bool | None] = []
        for zone in features.safe_zones:
            if not target.box.iou(zone.box):
                continue
            colors = ((TeamColor.RED, TeamColor.BLUE) if zone.physical_color is SafeZoneColor.UNKNOWN
                      else (TeamColor(zone.physical_color.value),))
            entrances = tuple(entrance for color in colors
                              if (entrance := self._visible_safe_zone_entrance(zone, scene, color=color)) is not None)
            if not entrances:
                verdicts.append(None)
                continue
            entrance = entrances[0]  # The measured front edge is shared by either identity.
            relative = entrance.coordinates(point)
            if not margin <= relative.along_mm <= entrance.width_mm - margin:
                verdicts.append(None)
            elif relative.depth_mm < -margin:
                verdicts.append(False)
            elif (margin < relative.depth_mm <= min(e.depth_mm for e in entrances)
                  and (fence_visible or self._ground_in_safe_zone(point, capture_ns, for_candidate=True))):
                return True
            else:
                verdicts.append(None)
        return False if verdicts and all(verdict is False for verdict in verdicts) else None

    def _candidate_in_safe_zone(
        self, target: TrackedTarget | TargetObservation | None, scene: PerceptionSnapshot | None = None,
        *, use_field_fallback: bool = True,
    ) -> bool:
        if target is None:
            return False
        scene = self._latest_perception if scene is None else scene
        if scene is not None:
            membership = self._candidate_relative_zone_membership(target, scene)
            if membership is not None:
                return membership
        capture_ns = (target.last_seen_timestamp_ns if isinstance(target, TrackedTarget)
                      else target.capture_timestamp_ns)
        return ((use_field_fallback and self._ground_in_safe_zone(
                    target.ground_point, capture_ns, for_candidate=True, candidate_target=target))
                or self._target_overlaps_safe_zone_bbox(target, scene, for_candidate=True))

    def _observation_is_selectable(
        self,
        item: TargetObservation,
        perception: PerceptionSnapshot | None = None,
    ) -> bool:
        """排除已交付候选；主相机爪内图像区域已由检测器过滤。

        安全区内蓝色仍保留为危险证据。
        """

        is_danger = (
            item.target_class is TargetClass.BLUE_DANGER
            or item.model_target_class is TargetClass.BLUE_DANGER
        )
        if not is_danger and self._candidate_in_safe_zone(item, perception):
            return False
        if self.state is MatchState.SEARCH_CLUSTER and not is_danger and self._last_timestamp_ns is not None:
            if self._opponent_at_observation(item, self._last_timestamp_ns):
                return False
            if self._side_grasp_failures and item.ground_point is not None:
                pose = self._pose_at(item.capture_timestamp_ns)
                if pose is not None and self._side_grasp_failed_here(
                        item.target_class, self._field_point_from_pose(pose, item.ground_point)):
                    return False
        return True

    def grasp_excluded_observation_indices(self, perception: PerceptionSnapshot) -> frozenset[int]:
        """Mark delivered candidates without deleting obstacle evidence."""
        if not isinstance(perception, PerceptionSnapshot):
            raise TypeError("perception must be a PerceptionSnapshot.")
        return frozenset(index for index, item in enumerate(perception.observations)
                         if not self._observation_is_selectable(item, perception))

    def _target_is_fresh(self, target: TrackedTarget, timestamp_ns: int) -> bool:
        return (
            timestamp_ns >= target.last_seen_timestamp_ns
            and (timestamp_ns - target.last_seen_timestamp_ns) / 1_000_000.0
            <= self.config.green_max_age_ms
        )

    def _fresh_perception(
        self,
        perception: PerceptionSnapshot,
        timestamp_ns: int,
    ) -> bool:
        return (
            perception.dropped_stale_age_ms is None
            and perception.capture_timestamp_ns <= timestamp_ns
            and (timestamp_ns - perception.capture_timestamp_ns) / 1_000_000.0
            <= self.config.green_max_age_ms
        )

    def _straight_pid_output(
        self,
        timestamp_ns: int,
        left_speed_feedback_m_s: float | None,
        right_speed_feedback_m_s: float | None,
    ) -> float:
        """根据左右轮反馈生成启动直行的角速度修正。

        误差定义为 ``right - left``；右轮更快时输出负角速度，抵消车辆左偏。
        I/D 默认关闭，现场可在配置中逐步打开；缺少有效反馈时保守输出零。
        """

        if left_speed_feedback_m_s is None or right_speed_feedback_m_s is None:
            self._straight_pid_last_error = None
            self._straight_pid_last_timestamp_ns = None
            return 0.0
        error = right_speed_feedback_m_s - left_speed_feedback_m_s
        effective_error = (
            0.0
            if abs(error) <= self.config.startup_straight_pid_deadband_m_s
            else error
        )
        previous_error = self._straight_pid_last_error
        previous_timestamp_ns = self._straight_pid_last_timestamp_ns
        dt_s = (
            0.0
            if previous_timestamp_ns is None
            else max(0.0, (timestamp_ns - previous_timestamp_ns) / 1_000_000_000.0)
        )
        if dt_s > 0.0:
            self._straight_pid_integral = _clamp(
                self._straight_pid_integral + effective_error * dt_s,
                -self.config.startup_straight_pid_integral_limit,
                self.config.startup_straight_pid_integral_limit,
            )
        derivative = (
            0.0
            if previous_error is None or dt_s <= 0.0
            else (effective_error - previous_error) / dt_s
        )
        raw_output = -(
            self.config.startup_straight_pid_kp_rad_s_per_m_s * effective_error
            + self.config.startup_straight_pid_ki_rad_s_per_m
            * self._straight_pid_integral
            + self.config.startup_straight_pid_kd_rad_s_per_m_s2 * derivative
        )
        self._straight_pid_last_error = effective_error
        self._straight_pid_last_timestamp_ns = timestamp_ns
        return _clamp(
            raw_output,
            -self.config.startup_straight_pid_max_angular_velocity_rad_s,
            self.config.startup_straight_pid_max_angular_velocity_rad_s,
        )

    def _reset_straight_pid(self) -> None:
        self._straight_pid_integral = 0.0
        self._straight_pid_last_error = None
        self._straight_pid_last_timestamp_ns = None

    def _reset_green_alignment_gate(self) -> None:
        self._green_alignment_started_ns = None
        self._green_alignment_last_frame_sequence = None
        self._green_alignment_stable_count = 0

    def _begin_cluster_search(self) -> None:
        self._misgrasp_breakup_active = False
        self._search_patrol_move = None
        # 离开这片区域：连续无动作退出的计数随之清零。
        self._near_field_reobserve_retries = 0
        self._breakup_plan = None
        self._breakup_proposal = None
        self._breakup_frozen_plan = None
        self._breakup_phase_started_ns = None
        self._breakup_stopped_ns = None
        self._breakup_reference_frames.clear()
        self._breakup_anchor = None
        self._breakup_reference_current = False
        self._breakup_observation_deadline_ns = None
        self._cluster_search_angular_velocity_rad_s = (
            self.config.cluster_search_angular_velocity_rad_s
        )
        # 旋转预算跨状态连续，不在这里清零；见 _reset_rotation_budget()。
        self._cluster_align_hold_center = None
        self._cluster_align_lost_since_ns = None
        self._return_phase = "idle"
        self._safe_zone_exit_base_distance_m = None
        self._d1_line_heading_rad = None
        self._d1_line_distance_m = None
        self._d1_line_start_position = None
        self._d1_calibration_offset_mm = (
            self.config.safe_zone_calibration_start_offset_mm
        )
        self._d2_line_heading_rad = None
        self._d2_line_distance_m = None
        self._d2_line_start_position = None
        self._action_settle_phase = None
        self._action_settle_until_ns = None
        self._search_frame_floor = None
        self._cluster_reference_samples = []
        self._cluster_distance_samples_mm = []
        self._cluster_reference = None
        self._cluster_reference_distance_mm = None
        self._cluster_capture_heading_rad = None
        self._cluster_reference_field_point = None
        self._cluster_breakup_end_field_point = None
        self._cluster_selected_track_ids = ()
        self._last_cluster_rejection_reason = None
        self._green_target_field_point = None
        self._opportunistic_single_green = False
        self._near_field_group_preview = False
        self._green_realign_pending = False
        self._green_realign_done = False
        self._reset_green_alignment_gate()
        self._green_preclose_consumed_track_ids.clear()
        self._green_preclose_carried_count = 0
        self._green_preclose_realign_active = False
        self._green_preclose_frame_floor = None
        self._green_preclose_recheck_started_ns = None

    def _begin_safe_zone_scan(self) -> None:
        self._safe_zone_scan_last_heading = None
        self._safe_zone_scan_progress_rad = 0.0


    def _update_fallback_field_position(
        self, heading_rad: float | None, cumulative_distance_m: float | None,
    ) -> None:
        """Integrate an encoder arc; the same pose feeds capture-time history."""
        if cumulative_distance_m is None:
            return
        if self._safe_zone_d2_retry_attempts and self.safe_zone_final_push_active:
            # Treat the retry as stationary in translation. Consume the raw
            # baseline so its travel cannot be added when reversing starts.
            self._fallback_last_distance_m = cumulative_distance_m
            self._fallback_last_heading_rad = heading_rad
            return
        if heading_rad is None:
            return
        previous_distance = self._fallback_last_distance_m
        previous_heading = self._fallback_last_heading_rad
        if previous_distance is not None and self._fallback_field_position is not None:
            delta = cumulative_distance_m - previous_distance
            angle = 0.0 if previous_heading is None else normalize_angle(heading_rad - previous_heading)
            mid = heading_rad - angle / 2
            sinc = 1.0 if abs(angle) < 1e-9 else math.sin(angle / 2) / (angle / 2)
            self._fallback_field_position = FieldPoint(
                self._fallback_field_position.x + delta * 1000 * sinc * math.cos(mid),
                self._fallback_field_position.y + delta * 1000 * sinc * math.sin(mid),
            )
        self._fallback_last_distance_m = cumulative_distance_m
        self._fallback_last_heading_rad = heading_rad

    def forget_opponent(self) -> None:
        """远程服务关闭后立即解除对车占据；已开始的绕行段沿原路线完成。"""
        self._opponent = None

    def observe_opponent(self, observation: OpponentObservation, projector: GroundProjector,
                         image_size: tuple[int, int]) -> None:
        config = self._opponent_config
        stamp = observation.captured_timestamp_ns
        if not config.enabled or stamp <= self._opponent_capture_ns:
            return
        self._opponent_capture_ns = stamp
        pose = self._pose_at(stamp)
        if pose is None:
            return
        points = projected_candidates(observation, projector, image_size, config.opponent_radius_mm)
        xmin, xmax, ymin, ymax = self._physical_field_bounds()
        candidates = []
        for ground, score in points:
            center = self._field_point_from_pose(pose, ground)
            if xmin <= center.x <= xmax and ymin <= center.y <= ymax:
                candidates.append((center, score))
        if candidates:
            self._opponent = OpponentTrack.observe(self._opponent, stamp, candidates)
            self._opponent_published_ns = observation.published_timestamp_ns

    def _opponent_at_observation(self, item: TargetObservation, timestamp_ns: int) -> bool:
        if (not self._opponent_config.switch_empty_target or self._opponent is None
                or not self._opponent.active(timestamp_ns) or item.ground_point is None):
            return False
        pose = self._pose_at(item.capture_timestamp_ns)
        return pose is not None and self._opponent_at_target(
            self._field_point_from_pose(pose, item.ground_point), timestamp_ns)

    def _opponent_at_track(self, target: TrackedTarget, timestamp_ns: int) -> bool:
        return (self._opponent_config.switch_empty_target and self._opponent is not None
                and self._opponent.active(timestamp_ns)
                and self._opponent_at_target(self._field_point_for_target(target), timestamp_ns))

    def _opponent_at_target(self, point: FieldPoint | None, timestamp_ns: int) -> bool:
        track = self._opponent
        if (not self._opponent_config.switch_empty_target or self._transport_target_classes
                or self._greedy_active or point is None or track is None or not track.active(timestamp_ns)):
            return False
        position = self.estimated_field_position
        if position is None:
            return False
        age = (timestamp_ns - track.captured_ns) / 1e9
        approach_speed = self.config.limit_far_approach_speed(self.config.green_approach_speed_m_s)
        arrival = math.hypot(position.x-point.x, position.y-point.y) / (1000*approach_speed)
        predicted = track.predict(age + arrival)
        return math.hypot(point.x-predicted.x, point.y-predicted.y) <= (
            self._opponent_config.opponent_radius_mm + self.config.robot_footprint_radius_mm)

    def _record_pose_history(
        self,
        timestamp_ns: int,
        heading_rad: float | None,
        cumulative_distance_m: float | None,
    ) -> None:
        """Record measured pose pairs without inventing capture-time motion."""

        position = self._fallback_field_position
        if (
            heading_rad is None
            or cumulative_distance_m is None
            or position is None
            or not math.isfinite(float(heading_rad))
            or not math.isfinite(float(cumulative_distance_m))
        ):
            return
        entry = _PoseHistoryEntry(
            timestamp_ns,
            float(cumulative_distance_m),
            float(heading_rad),
            position,
        )
        if self._pose_history and self._pose_history[-1].timestamp_ns == timestamp_ns:
            self._pose_history[-1] = entry
        elif not self._pose_history or timestamp_ns > self._pose_history[-1].timestamp_ns:
            self._pose_history.append(entry)
        else:
            return
        del self._pose_history[:-256]

    def _pose_at(self, timestamp_ns: int) -> _PoseHistoryEntry | None:
        """Interpolate only inside recorded control history."""

        if not self._pose_history or timestamp_ns < self._pose_history[0].timestamp_ns:
            return None
        if timestamp_ns > self._pose_history[-1].timestamp_ns:
            return None
        for left, right in zip(self._pose_history, self._pose_history[1:]):
            if timestamp_ns == left.timestamp_ns:
                return left
            if left.timestamp_ns < timestamp_ns <= right.timestamp_ns:
                span = right.timestamp_ns - left.timestamp_ns
                ratio = 0.0 if span <= 0 else (timestamp_ns - left.timestamp_ns) / span
                heading_delta = normalize_angle(right.heading_rad - left.heading_rad)
                return _PoseHistoryEntry(
                    timestamp_ns,
                    left.cumulative_distance_m
                    + ratio * (right.cumulative_distance_m - left.cumulative_distance_m),
                    normalize_angle(left.heading_rad + ratio * heading_delta),
                    FieldPoint(
                        left.position.x + ratio * (right.position.x - left.position.x),
                        left.position.y + ratio * (right.position.y - left.position.y),
                    ),
                )
        if timestamp_ns == self._pose_history[-1].timestamp_ns:
            return self._pose_history[-1]
        return None

    @staticmethod
    def _field_point_from_pose(
        pose: _PoseHistoryEntry,
        ground_point: GroundPoint,
    ) -> FieldPoint:
        cosine = math.cos(pose.heading_rad)
        sine = math.sin(pose.heading_rad)
        return FieldPoint(
            pose.position.x + cosine * ground_point.x - sine * ground_point.y,
            pose.position.y + sine * ground_point.x + cosine * ground_point.y,
        )

    def _ground_point_at_now(
        self,
        ground_point: GroundPoint,
        capture_timestamp_ns: int,
        timestamp_ns: int,
    ) -> GroundPoint | None:
        """Transform a captured robot-frame point through measured motion."""

        capture_pose = self._pose_at(capture_timestamp_ns)
        current_pose = self._pose_at(timestamp_ns)
        if capture_pose is None or current_pose is None:
            return None
        field_point = self._field_point_from_pose(capture_pose, ground_point)
        delta_x = field_point.x - current_pose.position.x
        delta_y = field_point.y - current_pose.position.y
        cosine = math.cos(current_pose.heading_rad)
        sine = math.sin(current_pose.heading_rad)
        return GroundPoint(
            cosine * delta_x + sine * delta_y,
            -sine * delta_x + cosine * delta_y,
        )

    def _field_point_for_target(self, target: TrackedTarget) -> FieldPoint | None:
        point = target.ground_point
        if point is None:
            return None
        pose = self._pose_at(target.last_seen_timestamp_ns)
        if pose is None:
            return None
        return self._field_point_from_pose(pose, point)

    @staticmethod
    def _directional_delta(previous: float, current: float, angular_velocity: float) -> float:
        delta = normalize_angle(current - previous)
        if angular_velocity < 0.0:
            delta = -delta
        return max(0.0, delta)

    def _reset_rotation_budget(self) -> None:
        """开始一次动作尝试的旋转预算；空视野本身不能重置预算。"""

        self._cluster_search_last_heading = None
        self._cluster_search_progress_rad = 0.0
        self._rotation_budget_commit_diagnostic = None

    def _rotation_budget_text(self) -> str:
        text = f"progress_rad={self._cluster_search_progress_rad:.2f}"
        if self._rotation_budget_commit_diagnostic is None:
            return text
        return f"{text},{self._rotation_budget_commit_diagnostic}"

    def _advance_cluster_search_sweep(
        self,
        timestamp_ns: int,
        heading_rad: float | None,
    ) -> MatchDecision | None:
        """累计"上一次执行动作之后转过的角度"；预算用尽时返回提交决策。

        预算按绝对转角累计，并且在搜索、对准、近场和重选之间连续：每个状态
        切换都清零会让"转满一圈"永远不成立（现场 20260912_0053 从 63.3 s
        转到 85.4 s，约两圈，计数器仍是 0），失败记忆因此只增不减。
        """

        if heading_rad is not None:
            previous = self._cluster_search_last_heading
            self._cluster_search_last_heading = heading_rad
            if previous is not None:
                self._cluster_search_progress_rad += abs(normalize_angle(heading_rad - previous))
        if self._cluster_search_progress_rad < self.config.cluster_search_sweep_angle_rad:
            return None
        # 物理失败记忆保留，整圈只释放解团路由标记。
        self._breakup_rejected_grasp_ids.clear()
        return self._start_rotation_budget_relocation(timestamp_ns, after_sweep=True)

    def _start_rotation_budget_relocation(self, timestamp_ns: int, *, after_sweep: bool = False) -> MatchDecision:
        """Return to midfield, or alternate observation moves after a full sweep."""
        position = self.estimated_field_position
        heading = self._latest_heading_rad
        if position is None or heading is None or self._latest_cumulative_distance_m is None:
            return self._decision(timestamp_ns, 0.0, 0.0,
                "relocate_center_critical_pose_or_odometry_unavailable",
                posture=GripperPosture.CLOSED, soft_brake=True)
        distance_m = math.hypot(position.x, position.y) / 1000.0
        patrol_toward_own = self._search_patrol_next_toward_own
        self._finish_noncontact()
        self._relocate_retreat_distance_m = None
        self._grasp_task = None
        self._selected_track_id = None
        self._reset_rotation_budget()
        self._begin_cluster_search()
        self._breakup_only = False
        self.state = MatchState.RELOCATE_FORWARD
        if after_sweep and (patrol_toward_own is not None
                           or distance_m <= self.config.noncontact_distance_tolerance_m):
            first_leg = patrol_toward_own is None
            self._search_patrol_move = _SearchPatrolMove(
                toward_own_zone=patrol_toward_own is not False,
                distance_m=0.4 if first_leg else 0.8,
            )
            side = "own" if self._search_patrol_move.toward_own_zone else "opponent"
            return self._decision(timestamp_ns, 0.0, 0.0, f"rotation_budget_search_patrol_{side}_start",
                                  posture=GripperPosture.CLOSED, soft_brake=True)
        self._search_patrol_next_toward_own = None
        self._rotation_budget_commit_diagnostic = (
            f"relocate_center target_field_mm=(0,0) distance_mm={distance_m * 1000.0:.1f}")
        return self._decision(timestamp_ns, 0.0, 0.0, "rotation_budget_relocate_center_start",
            posture=GripperPosture.CLOSED, soft_brake=True)

    def _relocation_path_clear(
        self, timestamp_ns: int, heading_rad: float, distance_m: float,
    ) -> bool | None:
        """检查原地短退的场界及安全区净空。"""
        position = self.estimated_field_position
        if position is None or self._breakup_static_map is None:
            clear = None
        else:
            end = FieldPoint(position.x + distance_m*1000.0*math.cos(heading_rad),
                             position.y + distance_m*1000.0*math.sin(heading_rad))
            clear = relocation_segment_clear(self._breakup_static_map, position, end,
                self._physical_field_bounds(), self._robot_path_clearance_mm())
        if clear is not True:
            self._last_relocation_path_blocker = (
                "field_safe_zone_or_pose_unavailable" if clear is None
                else "field_boundary_or_safe_zone"
            )
            return clear
        self._last_relocation_path_blocker = "clear"
        return True

    @staticmethod
    def _seconds_to_ns(seconds: float) -> int:
        return round(float(seconds) * 1_000_000_000)

    @staticmethod
    def _direct_safety_reason(safety: SafetySignals) -> str | None:
        if safety.external_stop_requested:
            return "external_stop"
        if safety.safety_accident:
            return "safety_accident"
        if safety.lost_control:
            return "lost_control"
        if safety.human_touched_after_start:
            return "human_touched_after_start"
        if safety.target_carried_on_robot:
            return "illegal_carry"
        if safety.active_attack:
            return "active_attack"
        return None

    def _validate_timestamp(self, timestamp_ns: int) -> None:
        if (
            isinstance(timestamp_ns, bool)
            or not isinstance(timestamp_ns, int)
            or timestamp_ns < 0
        ):
            raise ValueError("timestamp_ns must be a non-negative integer.")
        if self._last_timestamp_ns is not None and timestamp_ns < self._last_timestamp_ns:
            raise ValueError(
                f"timestamp_ns moved backwards from {self._last_timestamp_ns} to {timestamp_ns}."
            )
        self._last_timestamp_ns = timestamp_ns

    def _decision(
        self,
        timestamp_ns: int,
        linear: float,
        angular: float,
        reason: str,
        *,
        posture: GripperPosture = GripperPosture.CLOSED,
        gripper_angles_deg: tuple[float, float] | None = None,
        soft_brake: bool = False,
        min_wheel_velocity_m_s: float | None = None,
    ) -> MatchDecision:
        # 正式近场流程在远场只携带闭合夹爪接近目标；进入近场后，
        # ``gripper_angles_deg`` 才能覆盖这个闭合默认值。这样不会在
        # 远场或近场选组等待阶段提前下发固定 TRANSPORT 开口。
        if (
            self._near_field_pickup is not None
            and self.state
            in {
                MatchState.TRANSPORT_ALIGN_GREEN,
                MatchState.TRANSPORT_APPROACH_GREEN,
                MatchState.TRANSPORT_NEAR_FIELD_GRASP,
            }
            and gripper_angles_deg is None
        ):
            posture = GripperPosture.CLOSED
        closed_command = posture is GripperPosture.CLOSED
        if gripper_angles_deg is not None:
            closed_command = (self._near_field_pickup is not None
                              and gripper_angles_deg == self._near_field_pickup.closed_angles)
        pickup = self._near_field_pickup
        if not self.config.near_supply_inventory_enabled:
            self._supply_entries = None
        elif not closed_command:
            collecting = (self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP and pickup is not None
                          and pickup.state in {GripperWidthPickupState.OPENING, GripperWidthPickupState.FORWARD,
                                               GripperWidthPickupState.STOPPING})
            adjusting = (self.state is MatchState.NEAR_CARGO_ADJUST and self._near_adjust_distance_m > 0)
            if not (collecting or adjusting):
                self._supply_entries = None
            elif self._supply_entries is None or self._supply_entries.close_command_ns is not None:
                previous = self._supply_entries
                carried = self._supply_cargo_peak.classes
                if previous is not None and previous.frozen:
                    carried = tuple(k for k, n in zip(SUPPLIES, previous.counts) for _ in range(n))
                self._supply_entries = SupplyEntryWindow(timestamp_ns, carried)
        elif self._supply_entries is not None and self._supply_entries.close_command_ns is None:
            self._supply_entries.close_command_ns = timestamp_ns
        self._record_supply_overload_gripper_command(timestamp_ns, closed_command, gripper_angles_deg, linear)
        if closed_command != self._near_gripper_command_closed:
            self._excess_black_confirmation.reset()
            if self.state is not MatchState.NEAR_CARGO_ADJUST:
                self._near_adjust_forward_confirmation.reset()
            self._near_gripper_closed_floor_ns = (
                timestamp_ns + (self._gripper_full_travel_time_ns // 2
                    if self.state is MatchState.NEAR_CARGO_ADJUST and self._near_adjust_phase == "close"
                    else self._gripper_full_travel_time_ns) if closed_command else None)
            self._near_gripper_command_closed = closed_command
            if not closed_command and self.state is not MatchState.NEAR_CARGO_ADJUST:
                self._near_adjust_cancelled_observation = None
                self._near_adjust_count = 0
        if not closed_command and self.state is not MatchState.NEAR_CARGO_ADJUST and not self._greedy_active:
            self._supply_cargo_peak.reset()
        return MatchDecision(
            timestamp_ns=timestamp_ns,
            state=self.state,
            linear_velocity_m_s=float(linear),
            angular_velocity_rad_s=float(angular),
            gripper_posture=posture,
            reason=reason,
            selected_track_id=self._selected_track_id,
            gripper_angles_deg=gripper_angles_deg,
            soft_brake=soft_brake,
            min_wheel_velocity_m_s=min_wheel_velocity_m_s,
        )

    CLUSTER_REFERENCE_AVERAGE_FRAMES = 5

    _OPENING_STATES = frozenset({
        MatchState.STARTUP_TURN_RIGHT, MatchState.STARTUP_TURN_SETTLE,
        MatchState.STARTUP_FORWARD, MatchState.STARTUP_FORWARD_SETTLE,
        MatchState.OPENING_SEQUENCE, MatchState.OPENING_SETTLE,
    })

    _D2_DELIVERY_PHASES = frozenset(
        {
            "stopping_before_d2_opening",
            "opening_at_d2",
            "align_y_at_d2",
            "align_d3_visual_heading",
            "stopping_after_d2_heading",
            "closing_before_final_forward",
            "opening_before_final_forward",
            "forward_final_open",
            "forward_final_closed",
            "stopping_before_exit_opening",
            "opening_after_transport",
        }
    )

    _SAFE_ZONE_ACQUISITION_PHASES = frozenset({
        "observing_d1_safe_zone", "aligning_to_safe_zone_nominal", "observing_nominal_safe_zone",
        "searching_any_safe_zone", "stopping_at_search_zone",
        "waiting_for_safe_zone_search_path",
    })

    @property
    def safe_zone_final_push_active(self) -> bool:
        """Whether the committed push still owns propulsion and braking."""
        return (self.state is MatchState.TRANSPORT_FORWARD
                and self._safe_zone_phase in {"forward_final_closed", "forward_final_open"}
                and self._safe_zone_final_forward_until_ns is not None)

    @property
    def safe_zone_final_feedback_gap_ns(self) -> int | None:
        return self._safe_zone_final_feedback_gap_ns if self.safe_zone_final_push_active else None

    @property
    def heading_anchor_ns(self) -> int:
        """Control time of the current launch or visual heading anchor."""
        return self._heading_anchor_ns

    @property
    def last_severe_yaw(self) -> tuple[int, str, float] | None:
        return self._last_severe_yaw

    def observe_contact_heading(self, sample: OdometryImu, raw_heading_rad: float,
                                increment: HeadingIncrement) -> None:
        """Abandon a committed D1/D2 line using only a continuous contact gyro heading."""
        phase = self._safe_zone_phase
        command = self._noncontact_last_command
        if (self._heading_requires_visual_correction or self.state is not MatchState.TRANSPORT_FORWARD
                or phase not in {"forward_d1_line", "forward_d2_line"}
                or self._noncontact_key != ("safe_zone_d1_forward" if phase == "forward_d1_line"
                                            else "safe_zone_d2_forward")
                or command is None or command.linear_velocity_m_s <= 0.0):
            self._severe_yaw.reset()
            return
        if increment.source in {"contact_imu_pending", "duplicate"}:
            return
        target = self._d1_line_heading_rad if phase == "forward_d1_line" else self._d2_line_heading_rad
        if target is None or increment.source not in {"contact_gyro", "contact_gyro_interpolated"}:
            self._severe_yaw.reset()
            return
        heading = normalize_angle(raw_heading_rad + self._heading_offset_rad)
        error = abs(normalize_angle(heading - target))
        if self._severe_yaw.observe(sample.sample_timestamp_us, error):
            self._last_severe_yaw = (sample.received_timestamp_ns, phase, math.degrees(error))
            self._begin_safe_zone_acquisition(sample.received_timestamp_ns)
            self._safe_zone_search_last_heading = raw_heading_rad

    def observe_heading_gap(self, timestamp_ns: int) -> None:
        """Keep recoverable yaw, but reacquire a landmark before absolute delivery."""
        self._heading_requires_visual_correction = True
        self._heading_gap_timestamp_ns = timestamp_ns
        if self.safe_zone_final_push_active:
            if self._safe_zone_final_feedback_gap_ns is None:
                self._safe_zone_final_feedback_gap_ns = timestamp_ns
            return
        if self._transport_target_classes and self.state in {
            MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD,
            MatchState.TRANSPORT_RELEASE,
        }:
            if self._near_cargo_recovery_suspended_en_route():
                self._near_cargo_approach_exit_ns = timestamp_ns
            self._begin_safe_zone_acquisition(timestamp_ns)

    _BREAKUP_ACCELERATION_LIMIT_STATES = frozenset(
        {
            MatchState.ALIGN_CLUSTER_ONCE,
            MatchState.APPROACH_CLUSTER,
            MatchState.BREAKUP_SETTLE,
            MatchState.BREAKUP_FORWARD,
            MatchState.OPEN_GRIPPER_SETTLE,
            MatchState.BREAKUP_BACKWARD,
            MatchState.CLOSE_GRIPPER_SETTLE,
            MatchState.CLOSE_GRIPPER_SPIN,
            MatchState.CHECK_ISOLATED_GREEN,
            MatchState.RELOCATE_FORWARD,
        }
    )

    def step(
        self,
        timestamp_ns: int,
        *,
        perception: PerceptionSnapshot | None,
        heading_rad: float | None,
        cumulative_distance_m: float | None,
        left_speed_feedback_m_s: float | None = None,
        right_speed_feedback_m_s: float | None = None,
        wheel_feedback_timestamp_ns: int | None = None,
        safety: SafetySignals | None = None,
        near_field_preparation: GraspPreparation | None = None,
        near_field_path_clear: bool | None = None,
        near_observation: NearCameraObservation | None = None,
    ) -> MatchDecision:
        speeds = (left_speed_feedback_m_s, right_speed_feedback_m_s)
        if speeds != (None, None):
            self.near_detection_gate.observe_speed(timestamp_ns, speeds,
                self.config.near_detection_max_wheel_speed_m_s)
        cached = self._latest_near_observation
        if cached is not None and not self.near_detection_gate.accepts_capture(cached.captured_timestamp_ns):
            self._latest_near_observation = None
            if self._supply_entries is not None:
                self._supply_entries.interrupt()
            self._empty_cargo_confirmation.reset()
        if (near_observation is not None
                and near_observation.captured_timestamp_ns >= self._start_zone_relaunch_ns
                and self.near_detection_gate.accepts_capture(near_observation.captured_timestamp_ns)):
            previous_near = self._latest_near_observation
            if (near_observation.camera_id == "near" and near_observation.coordinate_system == "raw_pixel"
                    and near_observation.captured_timestamp_ns <= near_observation.published_timestamp_ns <= timestamp_ns
                    and (previous_near is None or near_observation.captured_timestamp_ns >= previous_near.captured_timestamp_ns)):
                self._latest_near_observation = near_observation
                if near_observation is not previous_near and not near_observation.safe_zone_border_visible:
                    if self._near_supply_confirmation is not None:
                        self._near_supply_confirmation.observe(near_observation)
                    self._observe_supply_entries(near_observation, timestamp_ns)
        self._raw_heading_rad = heading_rad
        effective_heading = (
            None
            if heading_rad is None
            else normalize_angle(heading_rad + self._heading_offset_rad)
        )
        self._latest_heading_rad = effective_heading
        if perception is not None:
            previous = self._latest_perception
            if (not self._start_zone_relaunch_ns <= perception.capture_timestamp_ns <= timestamp_ns
                    or (previous is not None and
                        perception.capture_timestamp_ns < previous.capture_timestamp_ns)):
                perception = None
            else:
                if (previous is not None and perception.capture_timestamp_ns > previous.capture_timestamp_ns
                        and perception.frame_sequence > previous.frame_sequence):
                    self._perception_interval_ns = perception.capture_timestamp_ns-previous.capture_timestamp_ns
                timing = self._near_field_result_timing
                if (
                    perception.dropped_stale_age_ms is None
                    and perception.capture_timestamp_ns <= perception.result_timestamp_ns <= timestamp_ns
                    and (not timing or perception.capture_timestamp_ns > timing[-1][0])
                    and (previous is None or perception.frame_sequence != previous.frame_sequence)
                ):
                    timing.append((perception.capture_timestamp_ns,
                                   perception.result_timestamp_ns - perception.capture_timestamp_ns))
                self._latest_perception = perception
        self._latest_cumulative_distance_m = cumulative_distance_m
        self._latest_speed_feedback = (
            left_speed_feedback_m_s,
            right_speed_feedback_m_s,
        )
        self._latest_wheel_feedback_timestamp_ns = wheel_feedback_timestamp_ns
        recovery_suspended = self._near_cargo_recovery_suspended_en_route()
        decision = self._step_actions(
            timestamp_ns,
            perception=perception,
            heading_rad=effective_heading,
            cumulative_distance_m=cumulative_distance_m,
            left_speed_feedback_m_s=left_speed_feedback_m_s,
            right_speed_feedback_m_s=right_speed_feedback_m_s,
            safety=safety,
            near_field_preparation=near_field_preparation,
            near_field_path_clear=near_field_path_clear,
        )
        if recovery_suspended and not self._near_cargo_recovery_suspended_en_route():
            self._near_cargo_approach_exit_ns = timestamp_ns

        return self._guard_breakup_motion(decision, cumulative_distance_m)

    @property
    def collision_ramp_exempt(self) -> bool:
        """Only the timed D2 delivery push may deliberately stall on the ramp."""
        return (self.state is MatchState.TRANSPORT_FORWARD
                and self._safe_zone_phase in {"forward_final_closed", "forward_final_open"})

    @property
    def collision_detection_enabled(self) -> bool:
        return (self._started and self.config.collision_recovery.enabled
                and self.state not in {MatchState.COLLISION_RETREAT, MatchState.FINISH_STOP,
                                       MatchState.TERMINAL_STOP}
                and not self.collision_ramp_exempt)

    def observe_collision(self, evidence: CollisionEvidence) -> None:
        if self.collision_detection_enabled and self._collision_pending is None:
            self._collision_pending = evidence

    def _step_collision_recovery(self, timestamp_ns: int) -> MatchDecision | None:
        pending = self._collision_pending
        config = self.config.collision_recovery
        if pending is not None:
            self._collision_pending = None
            if (not self.collision_detection_enabled
                    or not 0 <= timestamp_ns - pending.timestamp_ns <= self._motion_profile.max_telemetry_age_s * 1e9):
                return None
            self._collision_evidence = pending
            self._collision_resume_state = self.state
            if self.state is MatchState.RELOCATE_FORWARD and self._search_patrol_move is not None:
                self._search_patrol_move = None
                self._finish_noncontact()
                self._collision_resume_state = MatchState.SEARCH_CLUSTER
            self._collision_base_distance_m = self._latest_cumulative_distance_m or 0.0
            self._collision_deadline_ns = timestamp_ns + round(config.recovery_timeout_s * 1e9)
            self._collision_controller = RelativeActionController(replace(
                self._motion_profile, action_timeout_s=config.recovery_timeout_s))
            self._collision_controller.begin(RelativeActionKind.STRAIGHT, -config.retreat_distance_m,
                start_heading_rad=self._latest_heading_rad or 0.0, timestamp_ns=timestamp_ns,
                cruise_speed=config.retreat_speed_m_s, stop_on_arrival=True)
            self.state = MatchState.COLLISION_RETREAT
        if self.state is not MatchState.COLLISION_RETREAT:
            return None
        assert self._collision_controller is not None and self._collision_evidence is not None
        progress_m = self._collision_base_distance_m - (self._latest_cumulative_distance_m or 0.0)
        remaining_m = max(0.0, config.retreat_distance_m - progress_m)
        position, heading = self.estimated_field_position, self._latest_heading_rad
        clear = False
        if position is not None and heading is not None and self._latest_cumulative_distance_m is not None:
            # Include actual braking travel when checking the remaining sweep.
            speeds = [abs(s) for s in self._latest_speed_feedback if s is not None]
            speed = max(speeds, default=0.0)
            limits = self.motion_acceleration_limits
            deceleration = (self._motion_profile.linear_deceleration_m_s2 if limits is None
                            or limits.linear_deceleration_m_s2 is None else limits.linear_deceleration_m_s2)
            sweep_m = max(remaining_m, speed * speed / (2 * deceleration)
                          + speed * self._motion_profile.max_telemetry_age_s)
            end = FieldPoint(position.x - sweep_m * 1000 * math.cos(heading),
                             position.y - sweep_m * 1000 * math.sin(heading))
            clear = self._transport_path_clear(end)
        feedback = self._noncontact_feedback(timestamp_ns, progress_m)
        command = self._collision_controller.update(feedback)
        reason = ("complete" if command.complete else "timeout" if timestamp_ns >= self._collision_deadline_ns
                  else "path_blocked" if not clear else command.reason)
        if command.complete or timestamp_ns >= self._collision_deadline_ns or not clear:
            previous_state = self._collision_resume_state
            self.state = previous_state or MatchState.SEARCH_CLUSTER
            self._collision_controller = None
            if reason != "complete":
                # A pinned robot must leave the failed action, not restart an
                # identical zero-speed/reverse attempt against the same contact.
                self._finish_noncontact()
                if self._transport_target_classes and not self._transport_opened:
                    self._start_safe_zone_transport(timestamp_ns, transport_opened=False,
                        posture=GripperPosture.CLOSED, reason="collision_replan_delivery")
                else:
                    self._return_to_near_field_search(timestamp_ns, "collision_retreat_failed")
                # Brake before applying the replacement route on the next poll.
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"collision_retreat_{reason},blocker={self._last_relocation_path_blocker}",
                    posture=GripperPosture.CLOSED, soft_brake=True)
            # Keep the original task, goal, accumulated encoder progress and
            # deadline. Its normal path/near-cargo checks run on the next poll.
            if self._noncontact_controller is not None:
                self._noncontact_controller.resume_after_external_motion()
            if (self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
                    and self._near_field_pickup is not None):
                self._near_field_pickup.resume_after_retreat(timestamp_ns,
                    self._latest_cumulative_distance_m or 0.0)
            return self._decision(timestamp_ns, 0.0, 0.0, "collision_retreat_complete_resume_task",
                posture=GripperPosture.CLOSED)
        capture = self._latest_perception
        return self._decision(timestamp_ns, command.linear_velocity_m_s, command.angular_velocity_rad_s,
            f"collision_retreat,phase={command.phase.value},reason={command.reason},"
            f"{self._collision_evidence.diagnostic()},progress_mm={progress_m * 1000:.1f},"
            f"confirmation={command.phase.value},"
            f"capture_age_ms={None if capture is None else (timestamp_ns - capture.capture_timestamp_ns) / 1e6},"
            f"preparation_age_ms={(timestamp_ns - self._collision_evidence.timestamp_ns) / 1e6},"
            f"deadline_ns={self._collision_deadline_ns}," + self._stationary_motion.diagnostic(timestamp_ns),
            posture=GripperPosture.CLOSED,
            min_wheel_velocity_m_s=0.0)

    def _guard_breakup_motion(
        self,
        decision: MatchDecision,
        cumulative_distance_m: float | None,
    ) -> MatchDecision:
        """检查整个剩余直线路径；不依赖解团期间可能已锁定的视觉目标。"""

        if self._dynamic_breakup_enabled and decision.state in {
            MatchState.APPROACH_CLUSTER, MatchState.BREAKUP_FORWARD, MatchState.BREAKUP_BACKWARD,
        }:
            return self._guard_dynamic_breakup(decision, cumulative_distance_m)
        task, pickup = self._grasp_task, self._near_field_pickup
        if (decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
                and task is not None and task.side_grasp is not None
                and pickup is not None and pickup.active_plan is not None
                and pickup.state in {GripperWidthPickupState.OPENING, GripperWidthPickupState.FORWARD}):
            heading = self._latest_heading_rad
            if cumulative_distance_m is None or heading is None:
                return self._abort_side_grasp(decision.timestamp_ns, "critical_motion_pose_unavailable")
            plan = pickup.active_plan
            remaining_mm = max(0.0, plan.forward_distance_mm-pickup.progress_mm(cumulative_distance_m))
            reason = self._side_handoff_blocker(
                decision.timestamp_ns, task, plan, heading, remaining_mm=remaining_mm)
            if reason is not None:
                return self._abort_side_grasp(decision.timestamp_ns, reason)
            return decision
        phases = {
            MatchState.APPROACH_CLUSTER,
            MatchState.BREAKUP_FORWARD,
            MatchState.BREAKUP_BACKWARD,
            MatchState.TRANSPORT_APPROACH_GREEN,
            MatchState.TRANSPORT_NEAR_FIELD_GRASP,
        }
        if decision.state not in phases or decision.linear_velocity_m_s == 0.0:
            return decision
        heading = self._latest_heading_rad
        if cumulative_distance_m is None or heading is None:
            return replace(decision, linear_velocity_m_s=0.0, angular_velocity_rad_s=0.0,
                           reason="breakup_safe_zone_guard_missing_pose_or_map")
        if decision.state is MatchState.APPROACH_CLUSTER:
            base = self._cluster_approach_base_distance_m
            travel = self._cluster_approach_travel_distance_m
            if base is None or travel is None:
                return replace(
                    decision,
                    linear_velocity_m_s=0.0,
                    angular_velocity_rad_s=0.0,
                    reason="breakup_safe_zone_guard_missing_pose_or_map",
                )
            remaining = max(0.0, travel - (cumulative_distance_m - base))
            # 接近前连同随后的固定前推一起检查，不能等贴近安全区才停车。
            remaining += self.config.breakup_forward_distance_m
        elif decision.state is MatchState.BREAKUP_FORWARD:
            base = self._breakup_forward_base_distance_m
            if base is None:
                return replace(
                    decision,
                    linear_velocity_m_s=0.0,
                    angular_velocity_rad_s=0.0,
                    reason="breakup_safe_zone_guard_missing_pose_or_map",
                )
            remaining = max(
                0.0,
                self.config.breakup_forward_distance_m
                - (cumulative_distance_m - base),
            )
        elif decision.state is MatchState.BREAKUP_BACKWARD:
            base = self._breakup_backward_base_distance_m
            if base is None:
                return replace(
                    decision,
                    linear_velocity_m_s=0.0,
                    angular_velocity_rad_s=0.0,
                    reason="breakup_safe_zone_guard_missing_pose_or_map",
                )
            remaining = -max(
                0.0,
                self._breakup_retreat_mm / 1000
                - (base - cumulative_distance_m),
            )
        elif decision.state is MatchState.TRANSPORT_APPROACH_GREEN:
            base = self._green_approach_base_distance_m
            travel = self._green_approach_distance_m
            if base is None or travel is None:
                return replace(
                    decision,
                    linear_velocity_m_s=0.0,
                    angular_velocity_rad_s=0.0,
                    reason="breakup_safe_zone_guard_missing_pose_or_map",
                )
            remaining = max(0.0, travel - (cumulative_distance_m - base))
        elif decision.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            pickup = self._near_field_pickup
            if pickup is None or pickup.state not in {
                GripperWidthPickupState.OPENING, GripperWidthPickupState.FORWARD,
            }:
                return decision
            plan = pickup.active_plan
            if plan is None:
                return decision
            remaining = max(0.0, plan.forward_distance_mm / 1000.0 - pickup.progress_mm(cumulative_distance_m) / 1000.0)
            check_safe_zone = self._grasp_task is None or not self._grasp_task.outside_zone_grasp
            if decision.linear_velocity_m_s > 0 and self._observed_grasp_path_blocked(
                decision.timestamp_ns, heading, remaining * 1000, allow_partial_exemption=not check_safe_zone,
            ):
                return replace(self._start_path_reselection(
                    decision.timestamp_ns, posture=GripperPosture.CLOSED,
                    reason="grasp_observed_safe_zone_stop_and_reselect",
                ), soft_brake=True)
            segment_clear = self._near_field_segment_clear(
                heading, remaining, grasping=True, check_safe_zone=check_safe_zone)
            if segment_clear is None:
                return replace(
                    decision,
                    linear_velocity_m_s=0.0,
                    angular_velocity_rad_s=0.0,
                    reason="near_field_safe_zone_guard_missing_pose_or_map",
                    soft_brake=True,
                )
            if not segment_clear:
                if self._greedy_active:
                    return self._finish_greedy_pickup(decision.timestamp_ns, "static_path_blocked")
                return self._start_path_reselection(
                    decision.timestamp_ns,
                    posture=GripperPosture.TRANSPORT,
                    reason="near_field_path_intersects_safe_zone_restart_search",
                )
            return decision
        blocked = self._safe_zone_path_blocked(
            heading, remaining, grasping=decision.state is MatchState.TRANSPORT_APPROACH_GREEN,
        )
        if blocked is None:
            return replace(decision, linear_velocity_m_s=0.0, angular_velocity_rad_s=0.0,
                           reason="breakup_safe_zone_guard_missing_pose_or_map")
        if not blocked:
            return decision
        if decision.state is MatchState.TRANSPORT_APPROACH_GREEN:
            target = self._selected_target()
            if target is not None:
                point = self._current_ground_point_for_track(target, decision.timestamp_ns)
                if point is not None:
                    detour = self._maybe_begin_side_grasp(decision.timestamp_ns, target, point)
                    if detour is not None:
                        return detour
        return self._start_path_reselection(
            decision.timestamp_ns,
            posture=decision.gripper_posture,
            reason="target_path_intersects_safe_zone_stop_and_reselect",
        )

    def _start_path_reselection(
        self,
        timestamp_ns: int,
        *,
        posture: GripperPosture,
        reason: str,
        wait_for_new_scene: bool = True,
    ) -> MatchDecision:
        """放弃当前路线；允许用已有物块观测直接选其他团。"""

        if self._grasp_task is not None and self._grasp_task.side_grasp is not None:
            return self._abort_side_grasp(timestamp_ns, reason)
        self._near_field_last_failure_diagnostic = (
            f"route_reselect reason={reason} physical_failure_recorded=false "
            f"field_position={self.estimated_field_position} heading_rad={self._latest_heading_rad}"
        )
        if self._grasp_task is not None:
            self._grasp_task.outside_zone_track_id = None
        if self._near_field_pickup is not None:
            self._near_field_pickup.reset()
            self._near_field_session_id += 1
        self._begin_cluster_search()
        self._selected_track_id = None
        self._selected_green_ground = None
        self._green_reference_samples = []
        self._green_reference_last_seen_ns = None
        self._green_reference = None
        self._green_reference_heading_rad = None
        self._green_reference_distance_m = None
        self._cluster_approach_base_distance_m = None
        self._cluster_approach_travel_distance_m = None
        self._breakup_forward_base_distance_m = None
        self._breakup_backward_base_distance_m = None
        self._green_approach_base_distance_m = None
        self._green_approach_distance_m = None
        self._green_align_lost_since_ns = None
        self._reset_green_alignment_gate()
        self._path_recovery = wait_for_new_scene
        self._path_recovery_stopped_ns = None
        self._path_recovery_posture = posture
        self._safe_zone_stop_since_ns = None
        self.state = MatchState.SEARCH_CLUSTER
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            reason,
            posture=posture,
        )

    @property
    def _safe_zone_path_margin_mm(self) -> float:
        margin = self.config.safe_zone_path_margin_mm
        return self._breakup_clearance_mm if margin is None else margin

    def _safe_zone_path_blocked(
        self, heading: float, distance_m: float, *, grasping: bool = False,
        allow_partial_exemption: bool = False,
    ) -> bool | None:
        """检查车心路径与安全区的交集，地图或航位缺失返回 None。"""

        zone = self._complete_observed_grasp_zone()
        if allow_partial_exemption and zone is None:
            return False
        position = self.estimated_field_position
        if position is None or self._breakup_static_map is None:
            return None
        end = FieldPoint(position.x + distance_m * 1000.0 * math.cos(heading),
                         position.y + distance_m * 1000.0 * math.sin(heading))
        margin_mm = self.config.grasp_safe_zone_margin_mm if grasping else self._safe_zone_path_margin_mm
        return safe_zone_intersection(self._breakup_static_map, position, end, margin_mm, observed_zone=zone)

    def _complete_observed_grasp_zone(self) -> ObservedSafeZone | None:
        if self._last_timestamp_ns is None:
            return None
        zone = self._observed_grasp_zone(self._latest_perception, self._last_timestamp_ns)
        return zone if zone is not None and zone.entrance is not None else None

    def _near_field_target_final_x_mm(self) -> float:
        """Return the endpoint used by the active near-field transport phase."""

        config = self._near_field_grasp_config
        if config is None:
            return 160.0
        return float(
            config.greedy_target_final_x_mm
            if self._greedy_active
            else config.target_final_x_mm
        )

    @property
    def near_field_target_final_x_mm(self) -> float:
        """Effective configured endpoint for near-field diagnostics, in mm."""

        return self._near_field_target_final_x_mm()

    def _candidate_path_blocked(
        self, point: GroundPoint, *, breakup: bool, direct_grasp: bool = False,
    ) -> bool:
        heading = self._latest_heading_rad
        if heading is None:
            return False  # 缺失信息由平移出口保持零速，不伪造可行路线。
        bearing = heading + math.atan2(point.y, point.x)
        target_range_mm = math.hypot(point.x, point.y)
        if breakup:
            distance_m = max(0.0, target_range_mm - self.config.cluster_breakup_standoff_mm) / 1000.0
            return self._safe_zone_path_blocked(
                bearing, distance_m + self.config.breakup_forward_distance_m,
            ) is True
        elif self._near_field_pickup is not None:
            distance_m = (
                max(0.0, target_range_mm - self._near_field_target_final_x_mm()) / 1000.0
                if direct_grasp else self._near_field_approach_distance_m(point)
            )
            return self._near_field_segment_clear(
                bearing, distance_m, grasping=True,
            ) is False
        distance_m = max(0.0, target_range_mm - self.config.green_grab_offset_mm) / 1000.0
        return self._safe_zone_path_blocked(bearing, distance_m, grasping=True) is True

    def _field_point_from_ground(self, point: GroundPoint) -> FieldPoint | None:
        """把当前机器人地面系点转换为场地坐标，用于解团边界门禁。"""

        position = self.estimated_field_position
        heading = self._latest_heading_rad
        if position is None or heading is None:
            return None
        cosine = math.cos(heading)
        sine = math.sin(heading)
        return FieldPoint(
            position.x + cosine * point.x - sine * point.y,
            position.y + sine * point.x + cosine * point.y,
        )

    def _field_point_along_heading(
        self,
        distance_mm: float,
        heading_rad: float,
    ) -> FieldPoint | None:
        """返回从当前航位沿指定场地航向前进后的场地点。"""

        position = self.estimated_field_position
        if position is None:
            return None
        return FieldPoint(
            position.x + distance_mm * math.cos(heading_rad),
            position.y + distance_mm * math.sin(heading_rad),
        )

    def _breakup_center_within_field_boundary(
        self,
        field_point: FieldPoint | None,
    ) -> bool:
        """检查解团中点是否位于场界扣除夹爪偏移后的有效范围内。"""

        if field_point is None:
            return False
        min_x, max_x, min_y, max_y = self._breakup_allowed_field_bounds()
        return (
            min_x <= field_point.x <= max_x
            and min_y <= field_point.y <= max_y
        )

    def _breakup_allowed_field_bounds(self) -> tuple[float, float, float, float]:
        """Legacy point-only checks: field already inset by jaw reach."""
        min_x, max_x, min_y, max_y = self._physical_field_bounds()
        offset = self.config.breakup_gripper_offset_mm
        return min_x + offset, max_x - offset, min_y + offset, max_y - offset

    def _robot_path_clearance_mm(self) -> float:
        return max(self._breakup_clearance_mm,
                   robot_clearance_mm(self.config, GripperKinematics().left_tip_position(0).x))

    def _physical_field_bounds(self) -> tuple[float, float, float, float]:
        """返回未扣除任何实体尺寸的物理场界，路径检查按各实体包络扣一次。

        ``world.static_map`` 中的 field 区域是运行时首选权威；没有 field 区域
        的纯逻辑构造则使用配置的 ±1500 mm 回退值。
        """

        field_regions = tuple(
            region
            for region in (
                self._breakup_static_map.regions
                if self._breakup_static_map is not None
                else ()
            )
            if region.kind is PhysicalRegionKind.FIELD
        )
        if len(field_regions) == 1:
            points = field_regions[0].polygon_field
            min_x = min(point.x for point in points)
            max_x = max(point.x for point in points)
            min_y = min(point.y for point in points)
            max_y = max(point.y for point in points)
        else:
            extent = self.config.breakup_field_half_extent_mm
            min_x = min_y = -extent
            max_x = max_y = extent
        return min_x, max_x, min_y, max_y

    def _breakup_center_boundary_reason(
        self,
        field_point: FieldPoint | None,
    ) -> str:
        if field_point is None:
            return "breakup_center_boundary_missing_pose"
        min_x, max_x, min_y, max_y = self._breakup_allowed_field_bounds()
        return (
            "breakup_center_out_of_field_boundary:"
            f"center_field=({field_point.x:.1f},{field_point.y:.1f}),"
            f"allowed=({min_x:.1f}..{max_x:.1f},"
            f"{min_y:.1f}..{max_y:.1f})mm"
        )

    def _breakup_end_boundary_reason(
        self,
        field_point: FieldPoint | None,
    ) -> str:
        if field_point is None:
            return "breakup_end_boundary_missing_pose"
        min_x, max_x, min_y, max_y = self._breakup_allowed_field_bounds()
        return (
            "breakup_end_out_of_field_boundary:"
            f"end_field=({field_point.x:.1f},{field_point.y:.1f}),"
            f"allowed=({min_x:.1f}..{max_x:.1f},"
            f"{min_y:.1f}..{max_y:.1f})mm"
        )

    def _preferred_cluster_ground_points(
        self,
        timestamp_ns: int,
    ) -> frozenset[GroundPoint]:
        """仅首轮把规则要求的绿色物资所在团标为优先候选。"""

        if not self._needs_first_green:
            return frozenset()

        return frozenset(
            target.ground_point
            for target in self._tracker.tracks
            if target.ground_point is not None
            and target.target_class is TargetClass.GREEN_SUPPLY
            and target.ever_confirmed
            and self._target_is_fresh(target, timestamp_ns)
            # 已交付绿色同样不能作为首轮优先候选。
            and not self._candidate_in_safe_zone(target)
        )

    def _largest_ground_group(
        self,
        points: list[GroundPoint],
        *,
        preferred_points: frozenset[GroundPoint] | None = None,
    ) -> list[GroundPoint] | None:
        # 首轮按规则所需绿色、其余轮次按成员数处理完整连通团；拒绝危险路线后
        # 继续找下一团，不拆团制造假孤立目标。
        self._last_cluster_rejection_reason = None
        remaining = list(points)
        while remaining:
            group = self._connected_ground_group(
                remaining,
                preferred_points=preferred_points,
            )
            if group is None:
                return None
            center = GroundPoint(sum(p.x for p in group) / len(group),
                                 sum(p.y for p in group) / len(group))
            field_center = self._field_point_from_ground(center)
            if not self._breakup_center_within_field_boundary(field_center):
                self._last_cluster_rejection_reason = (
                    self._breakup_center_boundary_reason(field_center)
                )
            else:
                heading = self._latest_heading_rad
                forward_points = [point.x for point in group if point.x > 0.0]
                breakup_end = None
                if heading is not None and forward_points:
                    approach_mm = max(
                        0.0,
                        min(forward_points)
                        - self.config.cluster_breakup_standoff_mm,
                    )
                    breakup_heading = heading + math.atan2(center.y, center.x)
                    breakup_end = self._field_point_along_heading(
                        approach_mm
                        + self.config.breakup_forward_distance_m * 1000.0,
                        breakup_heading,
                    )
                if not self._breakup_center_within_field_boundary(breakup_end):
                    self._last_cluster_rejection_reason = (
                        self._breakup_end_boundary_reason(breakup_end)
                    )
                elif self._candidate_path_blocked(center, breakup=True):
                    self._last_cluster_rejection_reason = (
                        "breakup_candidate_path_blocked"
                    )
                else:
                    return group
            rejected = set(group)
            remaining = [point for point in remaining if point not in rejected]
        return None

    @property
    def estimated_field_heading_rad(self) -> float | None:
        """当前由陀螺仪并叠加最近一次视觉校正得到的场地航向。"""

        return self._latest_heading_rad

    @property
    def safe_zone_route_phase(self) -> str:
        """返回安全区路线的细分阶段，供车端诊断记录使用。"""

        return self._safe_zone_phase

    @property
    def safe_zone_motion_acceleration_limits(
        self,
    ) -> MotionAccelerationOverrides | None:
        """返回 D2→安全区末端当前应使用的车体加减速度覆盖。"""

        if (
            self._safe_zone_phase not in self._D2_DELIVERY_PHASES
            and not (self.state is MatchState.RETURN_BACKUP and self._return_phase == "d2_reposition_retreat")
        ):
            return None
        return MotionAccelerationOverrides(
            linear_acceleration_m_s2=(
                self.config.safe_zone_d2_to_final_max_linear_acceleration_m_s2
            ),
            linear_deceleration_m_s2=(
                self.config.safe_zone_d2_to_final_max_linear_deceleration_m_s2
            ),
            angular_acceleration_rad_s2=(
                self.config.safe_zone_d2_to_final_max_angular_acceleration_rad_s2
            ),
            angular_deceleration_rad_s2=(
                self.config.safe_zone_d2_to_final_max_angular_deceleration_rad_s2
            ),
        )

    @property
    def breakup_motion_acceleration_limits(
        self,
    ) -> MotionAccelerationOverrides | None:
        """返回解团阶段当前应使用的车体加减速度覆盖。"""

        if self.state not in self._BREAKUP_ACCELERATION_LIMIT_STATES:
            return None
        return MotionAccelerationOverrides(
            linear_acceleration_m_s2=(
                self.config.breakup_max_linear_acceleration_m_s2
            ),
            linear_deceleration_m_s2=(
                self.config.breakup_max_linear_deceleration_m_s2
            ),
            angular_acceleration_rad_s2=(
                self.config.breakup_max_angular_acceleration_rad_s2
            ),
            angular_deceleration_rad_s2=(
                self.config.breakup_max_angular_deceleration_rad_s2
            ),
        )

    @property
    def motion_acceleration_limits(self) -> MotionAccelerationOverrides | None:
        """返回当前 match 动作应使用的车体加减速度覆盖。"""

        if (self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
                and self._near_field_pickup is not None
                and self._near_field_pickup.state in {
                    GripperWidthPickupState.OPENING, GripperWidthPickupState.FORWARD,
                    GripperWidthPickupState.STOPPING,
                }):
            return MotionAccelerationOverrides(
                linear_deceleration_m_s2=self._near_field_pickup.deceleration_m_s2,
            )
        if self._noncontact_controller is not None:
            phase_limits = self.breakup_motion_acceleration_limits or self.safe_zone_motion_acceleration_limits
            profile = self._noncontact_controller.profile
            return MotionAccelerationOverrides(
                linear_acceleration_m_s2=(
                    None if phase_limits is None
                    else phase_limits.linear_acceleration_m_s2
                ),
                linear_deceleration_m_s2=profile.linear_deceleration_m_s2,
                angular_acceleration_rad_s2=(
                    None if phase_limits is None
                    else phase_limits.angular_acceleration_rad_s2
                ),
                angular_deceleration_rad_s2=profile.angular_deceleration_rad_s2,
            )
        breakup_limits = self.breakup_motion_acceleration_limits
        if breakup_limits is not None:
            return breakup_limits
        return self.safe_zone_motion_acceleration_limits

    @property
    def wheel_acceleration_limits(self) -> WheelAccelerationOverrides | None:
        """当前动作的独立左右轮加减速度覆盖。"""

        return None

    @property
    def safe_zone_calibration_pose(self) -> FieldPose2D | None:
        """最近一次 d1 安全区两点视觉校正后的场地位姿。"""

        observation = self._safe_zone_calibration_pose
        return None if observation is None else observation.pose

    def _begin_green_transport(
        self,
        timestamp_ns: int,
        target: TrackedTarget,
        *,
        opportunistic: bool = False,
        group_preview: bool = False,
    ) -> MatchDecision:
        """路径无阻挡时直接进入物资目标对准，不做反向回转确认。"""

        self._greedy_scan_last_ns = None
        if self.near_field_enabled:
            self._adopt_grasp_task(
                timestamp_ns, track_id=target.track_id, target_class=target.target_class,
                point=self._current_ground_point_for_track(target, timestamp_ns),
                field=self._field_point_for_target(target),
            )
            task = self._grasp_task
            assert task is not None
            if task.outside_zone_track_id != target.track_id:
                task.outside_zone_track_id = None
            self._remember_outside_zone_target(target)
        self._selected_track_id = target.track_id
        self._cluster_selected_track_ids = ()
        self._breakup_only = False
        self._selected_green_ground = target.ground_point
        self._green_target_field_point = self._field_point_for_target(target)
        self._green_geometry_capture_ns = (
            target.last_seen_timestamp_ns if target.ground_point is not None else None
        )
        self._green_geometry_deadline_ns = None
        self._green_geometry_field_point = self._green_target_field_point
        self._green_align_lost_since_ns = None
        self._opportunistic_single_green = opportunistic
        group_preview = group_preview and self._supply_capacity() > 1
        self._near_field_group_preview = group_preview
        self._green_realign_pending = False
        self._green_realign_done = False
        self._green_preclose_consumed_track_ids.clear()
        self._green_preclose_carried_count = 1
        self._green_preclose_realign_active = False
        self._green_preclose_frame_floor = None
        self._green_preclose_recheck_started_ns = None
        self._green_align_lost_since_ns = None
        self._green_approach_base_distance_m = None
        self._green_approach_distance_m = None
        self._green_reference_samples = []
        self._green_reference_last_seen_ns = None
        self._green_reference = None
        self._green_reference_heading_rad = None
        self._green_reference_distance_m = None
        self._reset_green_alignment_gate()
        self.state = MatchState.TRANSPORT_ALIGN_GREEN
        if self._near_field_pickup is None:
            self._begin_action_settle(timestamp_ns, "green_reference")
        else:
            self._action_settle_phase = None
            self._action_settle_until_ns = None
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            (
                f"near_field_group_preview:{target.track_id}"
                if group_preview
                else f"green_path_clear_opportunistic_single:{target.track_id}"
                if opportunistic
                else f"green_path_clear_align_direct:{target.track_id}"
            ),
            posture=GripperPosture.TRANSPORT,
        )

    def _begin_action_settle(
        self,
        timestamp_ns: int,
        phase: str,
        *,
        duration_s: float | None = None,
    ) -> bool:
        """登记一次非阻塞零速保持；返回是否需要等待。"""

        duration_ns = self._seconds_to_ns(
            self.config.action_settle_time_s if duration_s is None else duration_s
        )
        self._action_settle_phase = None
        self._action_settle_until_ns = None
        if duration_ns <= 0:
            return False
        self._action_settle_phase = phase
        self._action_settle_until_ns = timestamp_ns + duration_ns
        return True

    def _consume_action_settle(
        self,
        timestamp_ns: int,
        phase: str,
        *,
        posture: GripperPosture,
        reason: str,
    ) -> MatchDecision | None:
        """在指定状态消费动作间隔；未到期时始终返回零速。"""

        if self._action_settle_phase != phase:
            return None
        until_ns = self._action_settle_until_ns
        if until_ns is None or timestamp_ns < until_ns:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                reason,
                posture=posture,
            )
        self._action_settle_phase = None
        self._action_settle_until_ns = None
        return None

    def _heading_hold_angular_velocity(
        self,
        desired_heading_rad: float | None,
        *,
        kp_rad_s: float,
        max_angular_velocity_rad_s: float,
        tolerance_rad: float,
    ) -> float | None:
        """按当前有效航向保持直线段方向；缺少航向时返回 None。"""

        current_heading = self._latest_heading_rad
        if desired_heading_rad is None or current_heading is None:
            return None
        error = normalize_angle(desired_heading_rad - current_heading)
        if abs(error) <= tolerance_rad:
            return 0.0
        return _clamp(
            kp_rad_s * error,
            -max_angular_velocity_rad_s,
            max_angular_velocity_rad_s,
        )

    def _refresh_forward_segment_after_settle(
        self,
        phase: str,
        cumulative_distance_m: float | None,
    ) -> None:
        """用停稳后的位姿/里程重新起算下一段，排除刹车残余位移。"""

        position = self._fallback_field_position
        if position is None or cumulative_distance_m is None:
            return
        if phase == "safe_before_d1_forward":
            target = self._safe_zone_d1_target()
            delta_x = target.x - position.x
            delta_y = target.y - position.y
            self._d1_line_start_position = position
            self._d1_line_heading_rad = math.atan2(delta_y, delta_x)
            self._d1_line_distance_m = math.hypot(
                delta_x,
                delta_y,
            ) / 1000.0
            self._transport_forward_base_distance_m = cumulative_distance_m
            self._transport_forward_distance_m = self._d1_line_distance_m
            return
        if phase == "safe_before_d2_forward":
            target = self._safe_zone_d2_target()
            delta_x = target.x - position.x
            delta_y = target.y - position.y
            self._d2_line_start_position = position
            self._d2_line_heading_rad = math.atan2(delta_y, delta_x)
            self._d2_line_distance_m = math.hypot(
                delta_x,
                delta_y,
            ) / 1000.0
            self._transport_forward_base_distance_m = cumulative_distance_m
            self._transport_forward_distance_m = self._d2_line_distance_m
            return
        if phase == "safe_before_final_forward":
            self._transport_forward_base_distance_m = cumulative_distance_m
            self._transport_forward_distance_m = max(
                0.0,
                self._safe_zone_forward_y_sign
                * (self._safe_zone_final_target_y_mm() - position.y)
                / 1000.0,
            )

    def _safe_zone_final_target_y_mm(self) -> float:
        """返回路线诊断用安全区终点；定时末段不按此坐标停止。"""

        return self._safe_zone_transport_endpoint().y

    def _safe_zone_d2_to_final_speed_m_s(self) -> float:
        """所有载荷共用 d2→安全区末段速度。"""

        return self.config.safe_zone_d2_to_final_speed_m_s

    def _safe_zone_final_push_posture(self) -> GripperPosture:
        """返回当前末段推进爪姿。"""

        if self._d3_delivery is not None:
            return GripperPosture.TRANSPORT
        return GripperPosture.CLOSED

    def _has_searchable_collectible_information(self) -> bool:
        """新鲜帧或仍有效的确认轨迹有可收集物时使用精细搜索转速。"""

        perception = self._latest_perception
        if perception is None:
            return False
        allowed = collectible_classes(self._near_field_grasp_config)
        if any(
            observation.target_class in allowed
            and self._observation_is_selectable(observation, perception)
            for observation in perception.observations
        ):
            return True
        # 画面间隔、运动模糊或短暂遮挡期间，确认轨迹仍是有效的搜索线索。
        # 速度选择可以沿用它，但实际接近仍须通过当前路径与抓取几何门禁。
        return any(
            target.target_class in allowed
            and target.ever_confirmed
            and target.ground_point is not None
            and self._target_is_fresh(
                target,
                self._last_timestamp_ns or perception.capture_timestamp_ns,
            )
            and not self._candidate_in_safe_zone(target, perception)
            for target in self._tracker.tracks
        )

    def _update_cluster_search_velocity(self) -> None:
        """按当前帧信息量切换搜索转速，同时保留当前扫描方向。"""

        has_collectible_information = self._has_searchable_collectible_information()
        magnitude = abs(
            self.config.cluster_search_angular_velocity_rad_s
            if has_collectible_information
            else self.config.cluster_search_empty_angular_velocity_rad_s
        )
        self._cluster_search_angular_velocity_rad_s = math.copysign(
            magnitude,
            self._cluster_search_angular_velocity_rad_s,
        )

    def _step_search_cluster(
        self,
        timestamp_ns: int,
        heading_rad: float | None,
    ) -> MatchDecision:
        if self._path_recovery:
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                self._path_recovery_stopped_ns = None
                return self._decision(timestamp_ns, 0.0, 0.0,
                                      "safe_zone_reselect_waiting_for_stop",
                                      posture=self._path_recovery_posture)
            if self._path_recovery_stopped_ns is None:
                self._path_recovery_stopped_ns = timestamp_ns
                self._reset_tracker_for_new_preview_epoch()
                # The fresh-frame gate below is based on capture time.  Reset
                # the sequence gate together with the tracker so a replay
                # source that reuses sequence numbers can still provide the
                # first post-stop observation.
                self._last_tracker_frame_sequence = None
            perception = self._latest_perception
            if (perception is None or not self._fresh_perception(perception, timestamp_ns)
                    or perception.capture_timestamp_ns
                    <= self._path_recovery_stopped_ns):
                # ``self._step_actions()`` updates the tracker before dispatch.  A
                # repeated pre-stop snapshot must not repopulate the tracks we
                # deliberately cleared at the stop boundary.
                self._reset_tracker_for_new_preview_epoch()
                self._last_tracker_frame_sequence = None
                return self._decision(timestamp_ns, 0.0, 0.0,
                                      "safe_zone_reselect_waiting_for_new_frame",
                                      posture=self._path_recovery_posture)
            self._path_recovery = False
            self._path_recovery_stopped_ns = None
            self._safe_zone_stop_since_ns = None
        if self._dynamic_breakup_enabled:
            return self._step_dynamic_cluster_search(timestamp_ns, heading_rad)
        self._update_cluster_search_velocity()
        committed = self._advance_cluster_search_sweep(timestamp_ns, heading_rad)
        if committed is not None:
            return committed
        # 一般阶段统一比较当前可接近的目标，不让正前方低分远目标
        # 抢占侧方近目标；种子与对准复核使用相同的路径条件。
        if (not self._breakup_only and self.config.opportunistic_single_green_enabled
                and self._near_field_pickup is not None and not self._needs_first_green):
            target = self._find_approach_seed(timestamp_ns)
            if target is not None:
                if self._supply_capacity() == 1:
                    return self._begin_green_transport(timestamp_ns, target)
                direct = self._transport_group_size(target, timestamp_ns) is not None
                return self._begin_green_transport(timestamp_ns, target,
                                                   opportunistic=direct, group_preview=not direct)
        if (not self._breakup_only and self.config.opportunistic_single_green_enabled
                and (self._needs_first_green or self._near_field_pickup is None)):
            target = self._find_opportunistic_single_green(timestamp_ns)
            if target is not None:
                # 已确认目标进入对准；正式近场复用当前点，最终几何由近场确认。
                return self._begin_green_transport(
                    timestamp_ns,
                    target,
                    opportunistic=True,
                )
        measurement = self._cluster_ground_measurement(timestamp_ns)
        if measurement is None:
            rejection = self._last_cluster_rejection_reason
            self._last_cluster_rejection_reason = None
            reason = (
                "search_cluster_rejected_candidate:"
                f"{rejection}"
                if rejection is not None
                else (
                    "search_cluster_right"
                    if self._cluster_search_angular_velocity_rad_s < 0.0
                    else "search_cluster_left"
                )
            )
            return self._decision(
                timestamp_ns,
                0.0,
                self._cluster_search_angular_velocity_rad_s,
                reason,
            )
        self._cluster_reference_samples = [measurement.center]
        self._cluster_distance_samples_mm = [
            measurement.nearest_forward_x_mm
        ]
        self._cluster_capture_heading_rad = heading_rad
        self._cluster_align_hold_center = None
        self._cluster_align_lost_since_ns = None
        self._breakup_only = False
        self.state = MatchState.ALIGN_CLUSTER_ONCE
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            "cluster_seen_stop_collect_reference",
        )

    def _step_align_cluster(self, timestamp_ns: int) -> MatchDecision:
        if self._cluster_reference is None:
            measurement = self._cluster_ground_measurement(timestamp_ns)
            if measurement is None:
                lost_since = self._cluster_align_lost_since_ns
                if lost_since is None:
                    self._cluster_align_lost_since_ns = timestamp_ns
                elif timestamp_ns - lost_since >= self._cluster_align_hold_ns:
                    self._begin_cluster_search()
                    self.state = MatchState.SEARCH_CLUSTER
                    return self._decision(
                        timestamp_ns,
                        0.0,
                        self._cluster_search_angular_velocity_rad_s,
                        "cluster_reference_collection_timeout_restart_search",
                    )
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "cluster_collecting_reference_waiting_for_fresh_cluster",
                )
            self._cluster_align_lost_since_ns = None
            self._cluster_reference_samples.append(measurement.center)
            self._cluster_distance_samples_mm.append(
                measurement.nearest_forward_x_mm
            )
            if (
                len(self._cluster_reference_samples)
                < self.CLUSTER_REFERENCE_AVERAGE_FRAMES
            ):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "cluster_collecting_reference",
                )
            self._cluster_reference = GroundPoint(
                sum(
                    point.x for point in self._cluster_reference_samples
                )
                / len(self._cluster_reference_samples),
                sum(
                    point.y for point in self._cluster_reference_samples
                )
                / len(self._cluster_reference_samples),
            )
            self._cluster_reference_distance_mm = sum(
                self._cluster_distance_samples_mm
            ) / len(self._cluster_distance_samples_mm)
            field_center = self._field_point_from_ground(
                self._cluster_reference
            )
            if not self._breakup_center_within_field_boundary(field_center):
                reason = self._breakup_center_boundary_reason(field_center)
                return self._start_path_reselection(
                    timestamp_ns,
                    posture=GripperPosture.CLOSED,
                    reason=reason,
                )
            self._cluster_reference_field_point = field_center
            capture_heading = self._cluster_capture_heading_rad
            if capture_heading is not None:
                breakup_heading = capture_heading + math.atan2(
                    self._cluster_reference.y,
                    self._cluster_reference.x,
                )
                breakup_end = self._field_point_along_heading(
                    max(
                        0.0,
                        self._cluster_reference_distance_mm
                        - self.config.cluster_breakup_standoff_mm,
                    )
                    + self.config.breakup_forward_distance_m * 1000.0,
                    breakup_heading,
                )
                if not self._breakup_center_within_field_boundary(breakup_end):
                    return self._start_path_reselection(
                        timestamp_ns,
                        posture=GripperPosture.CLOSED,
                        reason=self._breakup_end_boundary_reason(breakup_end),
                    )
                self._cluster_breakup_end_field_point = breakup_end
        if (
            self._cluster_reference is None
            or self._cluster_capture_heading_rad is None
            or self._latest_heading_rad is None
        ):
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "cluster_reference_waiting_for_heading",
            )
        reference_bearing = math.atan2(
            self._cluster_reference.y,
            self._cluster_reference.x,
        )
        target_heading = (
            self._cluster_capture_heading_rad + reference_bearing
        )
        heading_error = normalize_angle(
            target_heading - self._latest_heading_rad
        )
        return self._cluster_alignment_decision(timestamp_ns, heading_error)

    def _step_approach_cluster(
        self,
        timestamp_ns: int,
        cumulative_distance_m: float | None,
    ) -> MatchDecision:
        """使用锁定的均值参照点和距离，不再更新团观测。"""

        reference_distance = self._cluster_reference_distance_mm
        if reference_distance is None:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "approach_cluster_waiting_for_locked_reference",
            )
        if reference_distance <= self.config.cluster_breakup_standoff_mm:
            rejected = self._start_breakup_settle_if_allowed(
                timestamp_ns,
                cumulative_distance_m,
            )
            if rejected is not None:
                return rejected
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "cluster_standoff_reached_wait_0_3s",
            )
        if self._cluster_approach_travel_distance_m is None:
            self._cluster_approach_travel_distance_m = (
                reference_distance - self.config.cluster_breakup_standoff_mm
            ) / 1000.0
        if cumulative_distance_m is None:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "approach_cluster_waiting_for_odometry",
            )
        if self._cluster_approach_base_distance_m is None:
            self._cluster_approach_base_distance_m = cumulative_distance_m
        travelled = cumulative_distance_m - self._cluster_approach_base_distance_m
        if travelled >= self._cluster_approach_travel_distance_m - 1e-9:
            rejected = self._start_breakup_settle_if_allowed(
                timestamp_ns,
                cumulative_distance_m,
            )
            if rejected is not None:
                return rejected
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "cluster_standoff_reached_wait_0_3s",
            )
        return self._decision(
            timestamp_ns,
            self.config.cluster_approach_speed_m_s,
            0.0,
            "approach_cluster_to_locked_standoff",
        )

    def _start_breakup_settle_if_allowed(
        self,
        timestamp_ns: int,
        cumulative_distance_m: float | None,
    ) -> MatchDecision | None:
        """解团前再次验证锁定中点边界，再进入非阻塞停稳阶段。"""

        field_center = self._cluster_reference_field_point
        if not self._breakup_center_within_field_boundary(field_center):
            reason = self._breakup_center_boundary_reason(field_center)
            return self._start_path_reselection(
                timestamp_ns,
                posture=GripperPosture.CLOSED,
                reason=reason,
            )
        reference = self._cluster_reference
        capture_heading = self._cluster_capture_heading_rad
        if reference is None or capture_heading is None:
            return self._start_path_reselection(
                timestamp_ns,
                posture=GripperPosture.CLOSED,
                reason="breakup_end_boundary_missing_target_heading",
            )
        target_heading = capture_heading + math.atan2(reference.y, reference.x)
        remaining_approach_m = 0.0
        if (
            cumulative_distance_m is not None
            and self._cluster_approach_base_distance_m is not None
            and self._cluster_approach_travel_distance_m is not None
        ):
            remaining_approach_m = max(
                0.0,
                self._cluster_approach_travel_distance_m
                - (
                    cumulative_distance_m
                    - self._cluster_approach_base_distance_m
                ),
            )
        else:
            remaining_approach_m = max(
                0.0,
                self._cluster_reference_distance_mm
                - self.config.cluster_breakup_standoff_mm,
            ) / 1000.0
        breakup_end = self._field_point_along_heading(
            (
                remaining_approach_m
                + self.config.breakup_forward_distance_m
            )
            * 1000.0,
            target_heading,
        )
        if not self._breakup_center_within_field_boundary(breakup_end):
            return self._start_path_reselection(
                timestamp_ns,
                posture=GripperPosture.CLOSED,
                reason=self._breakup_end_boundary_reason(breakup_end),
            )
        self._cluster_breakup_end_field_point = breakup_end
        self.state = MatchState.BREAKUP_SETTLE
        self._settle_until_ns = timestamp_ns + self._seconds_to_ns(
            self.config.breakup_settle_time_s
        )
        self._breakup_forward_base_distance_m = cumulative_distance_m
        return None

    def cluster_diagnostic(self, timestamp_ns: int) -> str:
        """返回当前新鲜团中心和最前方 x，供进度日志使用。"""

        if self._dynamic_breakup_enabled:
            plan = self._breakup_plan or self._breakup_proposal
            perception = self._latest_perception
            preparation = self._breakup_grasp_preparation
            obs_age = None if perception is None else perception.age_ns(timestamp_ns)
            prep_age = None if preparation is None else preparation.preparation_age_ns(timestamp_ns)
            diagnostic = (f"confirmation={len(self._breakup_reference_frames)}/{self.config.breakup_confirmation_frames},"
                          f"wait={self._breakup_wait_detail},"
                          f"misgrasp_locked_group={self._misgrasp_breakup_active},"
                          f"release_pose={self._misgrasp_release_pose},"
                          f"segment_stop_started_ns={self._breakup_segment_stop_started_ns},"
                          f"segment_stop_deadline_ns={self._breakup_segment_stop_deadline_ns},"
                          f"reference_current={self._breakup_reference_current},"
                          f"rejected_candidates=[{';'.join(self._breakup_plan_rejections)}],"
                          f"source={'encoder_imu' if self._stationary_motion.latest is not None else 'step_feedback'},"
                          f"frame={None if perception is None else perception.frame_sequence},"
                          f"capture_ns={None if perception is None else perception.capture_timestamp_ns},"
                          f"observation_age_ms={None if obs_age is None else round(obs_age/1e6, 1)},"
                          f"preparation_age_ms={None if prep_age is None else round(prep_age/1e6, 1)},"
                          f"preparation_capture_ns={None if preparation is None else preparation.capture_timestamp_ns},"
                          f"last_capture_ns={self._breakup_last_capture_ns},"
                          f"deadline_ns={self._breakup_observation_deadline_ns},"
                          f"alignment_deadline_ns={None if self._breakup_phase_started_ns is None else self._breakup_phase_started_ns + self._cluster_align_hold_ns + getattr(self, '_breakup_alignment_allowance_ns', 0)},"
                          f"no_plan_since_ns={self._breakup_no_plan_since_ns},"
                          f"no_plan_window_ms={self._breakup_no_plan_budget_ms},"
                          f"failed_regions={len(self._breakup_failed_aims)},"
                          f"rotation={self._rotation_budget_text()},"
                          f"{self._stationary_motion.diagnostic(timestamp_ns)},")
            if plan is None:
                return (diagnostic
                        + f"none,rejection={self._last_cluster_rejection_reason}"
                        + f",rejected_candidates=[{';'.join(self._breakup_plan_rejections)}]")
            return (diagnostic + f"aim={plan.aim_id}@({plan.aim.x:.1f},{plan.aim.y:.1f}),"
                    f"heading_error_rad={None if self._latest_heading_rad is None else round(normalize_angle(plan.heading_rad-self._latest_heading_rad), 4)},"
                    f"heading_tolerance_rad={self._breakup_alignment_tolerance(plan):.4f},"
                    f"members={plan.member_ids},contact={plan.contact_ids},attempt={plan.attempt},"
                    f"approach_mm={plan.approach_distance_mm:.1f},forward_mm={plan.forward_distance_mm:.1f},"
                    f"retreat_mm={self._breakup_retreat_mm:.1f},penetration_mm={plan.penetration_mm:.1f},"
                    f"actual_mm=({self._breakup_actual_forward_mm:.1f},{self._breakup_actual_backward_mm:.1f}),"
                    f"contact_gap_mm={plan.forward_distance_mm - plan.penetration_mm:.1f},"
                    f"sweep_half_width_mm={plan.sweep_half_width_mm:.1f},"
                    f"age_ms={(timestamp_ns-plan.capture_timestamp_ns)/1e6:.1f},"
                    f"grasp_rejections={plan.rejection_reasons}")
        if (
            self._cluster_reference is not None
            and self._cluster_reference_distance_mm is not None
        ):
            return (
                "reference_locked="
                f"({self._cluster_reference.x:.1f},"
                f"{self._cluster_reference.y:.1f}),"
                f"nearest_forward_x_mm={self._cluster_reference_distance_mm:.1f}"
            )
        measurement = self._cluster_ground_measurement(timestamp_ns)
        if measurement is None:
            return "none"
        return (
            f"center_xy_mm=({measurement.center.x:.1f},{measurement.center.y:.1f}),"
            f"nearest_forward_x_mm={measurement.nearest_forward_x_mm:.1f}"
        )

    def _find_opportunistic_single_green(
        self,
        timestamp_ns: int,
    ) -> TrackedTarget | None:
        """寻找可直接转运的目标入口种子。

        首轮只选择最近的单绿。一般阶段绿/黑可按走廊成组；橙色伤员
        只有在固定走廊内不与任何其它目标混合时才作为单目标入口。
        """

        candidates = tuple(
            (target, group_size)
            for target in self._tracker.tracks
            if self._target_is_fresh(target, timestamp_ns)
            and not self._target_reuses_failed_scene(target, timestamp_ns)
            for group_size in (
                self._transport_group_size(target, timestamp_ns)
                if self._near_field_pickup is not None
                else (
                    1
                    if self._opportunistic_single_green_is_clear(
                        target,
                        timestamp_ns,
                    )
                    else None
                ),
            )
            if group_size is not None
        )
        first_single_green = self._needs_first_green
        best = min(
            candidates,
            key=lambda item: (
                (
                    math.hypot(item[0].ground_point.x, item[0].ground_point.y)
                    if item[0].ground_point is not None
                    else math.inf,
                    abs(item[0].ground_point.y)
                    if item[0].ground_point is not None
                    else math.inf,
                    item[0].track_id,
                )
                if first_single_green
                else (
                    self._approach_seed_rank(
                        item[0],
                        item[0].ground_point,
                    )[:2]
                    + (-item[1],)
                    + self._approach_seed_rank(
                        item[0],
                        item[0].ground_point,
                    )[2:],
                )
            ),
            default=None,
        )
        return None if best is None else best[0]



    def _preview_ignored_track_ids(self, target: TrackedTarget, timestamp_ns: int,
                                   *, tracks: tuple[TrackedTarget, ...] | None = None) -> frozenset[int]:
        # 只有普通物资组可以共同收拢；伤员路径上的任何其它物块都不能忽略。
        if (self.config.finals_single_pickup
                or target.target_class not in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE}
                or (self._dynamic_breakup_enabled and self._needs_first_green)):
            return frozenset()
        return frozenset(other.track_id for other in (self._tracker.tracks if tracks is None else tracks)
                         if other.track_id != target.track_id
                         and self._target_is_fresh(other, timestamp_ns)
                         and self._graspable_target_is_usable(other)
                         and other.target_class in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE})

    def _find_approach_seed(
        self,
        timestamp_ns: int,
        *,
        minimum_last_seen_ns: int | None = None,
        prefer_nearest: bool = False,
        allow_local_breakup: bool = False,
    ) -> TrackedTarget | None:
        """寻找远距接近或近场交接的入口目标；不负责最终选组。

        ``minimum_last_seen_ns`` 供补夹扫描限制为扫描开始后的新观测；
        ``prefer_nearest`` 保留调用方兼容性，候选仍统一按近远场和类别优先级排序。
        """

        policy = self.near_field_policy
        current_points = {
            target.track_id: self._current_ground_point_for_track(target, timestamp_ns)
            for target in self._tracker.tracks
        }
        candidates = tuple(
            target
            for target in self._tracker.tracks
            if self._approach_seed_rejection(
                target,
                current_points[target.track_id],
                timestamp_ns,
                minimum_last_seen_ns=minimum_last_seen_ns,
                policy=policy,
                allow_local_breakup=allow_local_breakup,
            ) is None
        )
        return min(
            candidates,
            key=lambda target: self._approach_seed_rank(
                target,
                current_points[target.track_id],
            ),
            default=None,
        )

    def _approach_seed_rank(
        self,
        target: TrackedTarget,
        point: GroundPoint,
    ) -> tuple[object, ...]:
        range_mm = math.hypot(point.x, point.y)
        config = self._near_field_grasp_config
        if self.config.finals_single_pickup and config is not None:
            return (range_mm > self._near_field_handoff_range_mm(),
                    abs(math.atan2(point.y, point.x)), range_mm,
                    -pickup_score_points(config, target.target_class), target.track_id)
        if config is not None and config.max_targets == 1:
            return (-pickup_score_points(config, target.target_class), range_mm, abs(point.y), target.track_id)
        return (
            range_mm > self._near_field_handoff_range_mm(),
            target.target_class is not TargetClass.ORANGE_INJURED,
            range_mm,
            abs(point.y),
            target.track_id,
        )

    def _approach_seed_rejection(
        self,
        target: TrackedTarget,
        current: GroundPoint | None,
        timestamp_ns: int,
        *,
        minimum_last_seen_ns: int | None,
        policy: NearFieldGraspPolicy,
        allow_local_breakup: bool = False,
    ) -> str | None:
        """返回入口候选被淘汰的第一个门禁名；``None`` 表示可以作为种子。

        与 ``_find_approach_seed`` 共用同一套判据，现场的淘汰诊断因此不会
        与真实筛选逻辑脱节。
        """

        if not self._target_is_fresh(target, timestamp_ns):
            return "stale"
        if (minimum_last_seen_ns is not None
                and target.last_seen_timestamp_ns <= minimum_last_seen_ns):
            return "before_scan_start"
        if self._opponent_at_track(target, timestamp_ns):
            return "opponent_at_target"
        if self._side_grasp_failures and self._side_grasp_failed_here(
                target.target_class, self._field_point_for_target(target)):
            return "side_grasp_geometry_unchanged"
        if self._target_reuses_failed_scene(target, timestamp_ns):
            return "failed_scene_reused"
        if (self._dynamic_breakup_enabled
                and target.track_id in self._breakup_rejected_grasp_ids):
            return "breakup_rejected"
        if target.target_class not in policy.allowed_classes:
            return f"class_not_in_policy:{target.target_class.value}"
        if not self._graspable_target_is_usable(target):
            return "not_usable"
        if target.ground_point is None:
            return "missing_ground_point"
        if current is None:
            return "missing_current_point"
        if self._greedy_active and self._supplementary_failure_unchanged(target, timestamp_ns):
            return "supplementary_geometry_unchanged"
        if current.x <= 0.0:
            return "behind_robot"
        if self._candidate_path_blocked(current, breakup=False):
            return "path_blocked"
        # 已进入抓取半径的障碍交给停稳后的抓取/解团联合规划。
        if (allow_local_breakup and self._dynamic_breakup_enabled and self.near_field_enabled
                and math.hypot(current.x, current.y) <= self._near_field_handoff_range_mm()):
            return None
        if not self._transport_orange_isolation_clear(target, timestamp_ns):
            return "target_not_isolated"
        if not self._green_path_is_clear_for_point(target, current, timestamp_ns):
            return "path_blocked"
        return None

    def approach_seed_diagnostic(self, timestamp_ns: int) -> str:
        """列出每个新鲜目标被入口门禁淘汰的原因，供现场区分"没看见"与"被否决"。

        远场入口此前没有任何等价于近场 ``grasp_candidate`` 的淘汰日志，
        现场只能看到"车看见了却不靠近"。
        """

        policy = self.near_field_policy
        current_points = {
            target.track_id: self._current_ground_point_for_track(target, timestamp_ns)
            for target in self._tracker.tracks
        }
        entries = []
        for target in self._tracker.tracks:
            if not self._target_is_fresh(target, timestamp_ns):
                continue
            rejection = self._approach_seed_rejection(
                target,
                current_points[target.track_id],
                timestamp_ns,
                minimum_last_seen_ns=None,
                policy=policy,
            )
            entries.append(
                f"track={target.track_id},{target.target_class.value},"
                f"{rejection or 'accepted'}"
            )
        return "none" if not entries else ";".join(entries)

    def _find_far_reapproach_target(
        self,
        timestamp_ns: int,
        *,
        tracks: tuple[TrackedTarget, ...] | None = None,
    ) -> TrackedTarget | None:
        """选择近场不可直接执行时仍值得远距接近的目标。"""

        policy = self.near_field_policy
        max_range = self._near_field_handoff_range_mm()
        source_tracks = self._tracker.tracks if tracks is None else tuple(tracks)
        candidates = []
        for target in source_tracks:
            point = target.ground_point
            if (
                not self._target_is_fresh(target, timestamp_ns)
                or self._target_reuses_failed_scene(target, timestamp_ns)
                or (self._side_grasp_failures and self._side_grasp_failed_here(
                    target.target_class, self._field_point_for_target(target)))
                or target.target_class not in policy.allowed_classes
                or not self._graspable_target_is_usable(target)
                or point is None
                or point.x <= 0.0
                or math.hypot(point.x, point.y) <= max_range
                or self._candidate_path_blocked(point, breakup=False)
                or not self._transport_orange_isolation_clear(
                    target,
                    timestamp_ns,
                    tracks=source_tracks,
                )
                or not self._green_path_is_clear_for_point(target, point, timestamp_ns)
            ):
                continue
            candidates.append(target)
        return min(
            candidates,
            key=lambda target: self._approach_seed_rank(
                target,
                target.ground_point,
            ),
            default=None,
        )

    def _first_green_corridor_has_forbidden_target(
        self,
        rejection_reasons: tuple[str, ...],
    ) -> bool:
        """判断首轮最近单绿是否因前进走廊中的目标被拒绝。"""

        if (
            not self._first_green_blocked_routes_to_breakup
            or not self._needs_first_green
        ):
            return False
        forbidden_classes = {
            TargetClass.BLUE_DANGER.value,
            TargetClass.ORANGE_INJURED.value,
            TargetClass.BLACK_CORE.value,
        }
        return any(
            reason.startswith("blocked_target:")
            and reason.rsplit(":", 1)[-1] in forbidden_classes
            for reason in rejection_reasons
        )

    @staticmethod
    def _side_neighbor_has_no_safe_plan(
        rejection_reasons: tuple[str, ...],
    ) -> bool:
        """判断当前候选是否因蓝/橙侧邻而没有安全方案。"""

        return any(
            reason.startswith("side_adjacent_incompatible")
            for reason in rejection_reasons
        )

    def _near_field_handoff_target_missing(
        self,
        preparation: GraspPreparation | None,
    ) -> bool:
        """判断补夹交接目标是否在锁定执行计划前真正消失。"""

        if (
            not self._greedy_active
            or self._near_field_pickup is None
            or self._near_field_pickup.locked_ids is not None
            or self._near_field_handoff_prior is None
            or preparation is None
            or "handoff_target_missing" not in preparation.selection.rejections
        ):
            return False
        # A visible handoff target that merely lost its envelope or path
        # safety must not be replaced.  Only an unobserved handoff permits the
        # next supplementary target to take over.
        return not any(
            target.handoff_matched and target.observed
            for target in preparation.targets
        )

    def _near_field_route_decision(
        self,
        timestamp_ns: int,
        preparation: GraspPreparation | None,
    ) -> GraspRouteDecision | None:
        """在一次有界确认窗口内做近场、重接近或重选分流。"""

        if self._near_field_confirmation_started_ns is None:
            self._near_field_confirmation_started_ns = timestamp_ns
        elapsed_ms = max(
            0.0,
            (timestamp_ns - self._near_field_confirmation_started_ns) / 1_000_000.0,
        )
        selection = None if preparation is None else preparation.selection
        candidate_count = 0 if preparation is None else len(preparation.targets)
        self._near_field_route_candidate_count = candidate_count
        plan = None if selection is None else selection.plan
        rejection_reasons = () if selection is None else selection.rejections
        first_green_corridor_forbidden = (
            self._first_green_corridor_has_forbidden_target(rejection_reasons)
        )
        side_neighbor_no_safe_plan = (
            plan is None
            and self._side_neighbor_has_no_safe_plan(rejection_reasons)
        )
        geometric_block = (
            plan is None
            and (
                first_green_corridor_forbidden
                or side_neighbor_no_safe_plan
                or any(
                    (
                        reason.startswith("blocked_target:")
                        or (
                            self._dynamic_breakup_enabled
                            and (
                                reason
                                in {
                                    "maximum_opening_exceeded",
                                }
                                # 对准后仍够不到的目标（夹爪末端越不过中线、
                                # 开口物理不够）不是数据问题，等下去也不会好，
                                # 直接进入解团把目标分开再夹。
                                or reason.startswith(
                                    ("left_tip_y_mm", "right_tip_y_mm")
                                )
                            )
                        )
                    )
                    for reason in rejection_reasons
                )
            )
        )
        if geometric_block and self._dynamic_breakup_enabled and self._needs_first_green:
            previous = self._selected_track_id
            if previous is None and self._near_field_handoff_prior is not None:
                previous = self._near_field_handoff_prior.source_track_id
            if previous is not None:
                self._breakup_rejected_grasp_ids.add(previous)
            # 交接已经清空主 tracker 的选中 ID。必须在丢弃 prior、开启下一
            # 会话前记录物理失败核心，否则同一目标会立刻再次成为“替代目标”。
            self._record_near_field_route_failure(
                GraspRouteDecision(
                    GraspRoute.BREAKUP,
                    candidate_count=candidate_count,
                    rejection_reasons=rejection_reasons,
                    elapsed_ms=elapsed_ms,
                ),
                preparation,
                kind="geometric_block_before_alternative",
                timestamp_ns=timestamp_ns,
            )
            alternative = self._find_approach_seed(timestamp_ns)
            if alternative is not None:
                return GraspRouteDecision(GraspRoute.FAR_REAPPROACH, target=alternative,
                                          candidate_count=candidate_count, rejection_reasons=rejection_reasons,
                                          elapsed_ms=elapsed_ms)
        if geometric_block:
            self._near_field_route = GraspRoute.BREAKUP
            self._near_field_route_elapsed_ms = elapsed_ms
            self._near_field_route_rejections = rejection_reasons
            route = GraspRouteDecision(
                GraspRoute.BREAKUP,
                candidate_count=candidate_count,
                rejection_reasons=rejection_reasons,
                elapsed_ms=elapsed_ms,
            )
            self._record_near_field_route_failure(
                route,
                preparation,
                kind=(
                    "first_green_corridor_forbidden_target"
                    if first_green_corridor_forbidden
                    else "side_neighbor_incompatible"
                    if side_neighbor_no_safe_plan
                    else "geometric_blocked_target"
                ),
                timestamp_ns=timestamp_ns,
            )
            return route
        if plan is not None:
            self._near_field_route = GraspRoute.DIRECT_NEAR
            self._near_field_route_elapsed_ms = elapsed_ms
            self._near_field_route_rejections = rejection_reasons
            # 近场选择结果会在同一目标 ID 上持续更新几何；handoff prior
            # 只用于首轮把远场目标交给局部 tracker。
            return GraspRouteDecision(
                GraspRoute.DIRECT_NEAR,
                plan=plan,
                candidate_count=candidate_count,
                rejection_reasons=rejection_reasons,
                elapsed_ms=elapsed_ms,
            )
        # 无方案等待用独立的短预算：车已停稳、场景静止，重复观测不会改变
        # 门禁结果，等满提交预算只是空转。提交窗口的预算见
        # ``_near_field_handoff_timeout_ms``，只用于停稳后当前帧的提交。
        if elapsed_ms < self._near_field_no_plan_wait_ms():
            return None
        if self._near_field_far_reapproach_used:
            self._near_field_route = GraspRoute.RESELECT
            self._near_field_route_elapsed_ms = elapsed_ms
            self._near_field_route_rejections = rejection_reasons
            route = GraspRouteDecision(
                GraspRoute.RESELECT,
                candidate_count=candidate_count,
                rejection_reasons=rejection_reasons,
                elapsed_ms=elapsed_ms,
            )
            self._record_near_field_route_failure(
                route,
                preparation,
                kind="confirmation_timeout_after_reapproach",
                timestamp_ns=timestamp_ns,
            )
            return route
        far_target = (
            None if self._greedy_active
            else self._find_far_reapproach_target(timestamp_ns)
        )
        if far_target is not None and not self._needs_first_green:
            self._near_field_far_reapproach_used = True
            self._near_field_route = GraspRoute.FAR_REAPPROACH
            self._near_field_route_elapsed_ms = elapsed_ms
            self._near_field_route_rejections = rejection_reasons
            return GraspRouteDecision(
                GraspRoute.FAR_REAPPROACH,
                target=far_target,
                candidate_count=candidate_count,
                rejection_reasons=self._near_field_route_rejections,
                elapsed_ms=elapsed_ms,
            )
        self._near_field_route = GraspRoute.RESELECT
        self._near_field_route_elapsed_ms = elapsed_ms
        self._near_field_route_rejections = rejection_reasons
        route = GraspRouteDecision(
            GraspRoute.RESELECT,
            candidate_count=candidate_count,
            rejection_reasons=rejection_reasons,
            elapsed_ms=elapsed_ms,
        )
        self._record_near_field_route_failure(
            route,
            preparation,
            kind="confirmation_timeout_reselect",
            timestamp_ns=timestamp_ns,
        )
        return route

    def _near_field_handoff_timeout_ms(self) -> float:
        config = self._near_field_grasp_config
        return (
            NearFieldGraspConfig().alignment_timeout_ms
            if config is None
            else float(config.alignment_timeout_ms)
        ) + (0.0 if self._near_field_pickup is None or self._near_field_pickup.post_settle_started_ns is not None
             else self._near_field_pickup.alignment_motion_allowance_ns / 1e6)

    def _near_field_no_plan_wait_ms(self) -> float:
        """完全选不出方案时的等待上限；不影响停稳后当前帧的提交预算。"""

        if self._near_field_no_plan_budget_ms is not None:
            return self._near_field_no_plan_budget_ms
        config = self._near_field_grasp_config
        # 近场未启用时本路径不可达；与 NearFieldGraspConfig 默认值保持一致。
        return (
            NearFieldGraspConfig().no_plan_wait_ms
            if config is None
            else float(config.no_plan_wait_ms)
        )

    def _near_field_has_executable_plan(self) -> bool:
        """会话是否已经持有可执行计划（已定路由或已锁定成员）。

        ``no_plan_wait_ms`` 是"完全没有方案"的短窗口。已经定下路由或锁定
        成员的会话并不缺方案，只是当前帧的准备结果还没跟上，属于提交阶段，
        应当由 ``_near_field_handoff_timeout_ms()`` 的提交窗口约束。
        """

        if self._near_field_route is not GraspRoute.DECIDING:
            return True
        pickup = self._near_field_pickup
        return pickup is not None and pickup.locked_ids is not None

    @staticmethod
    def _near_field_confirmation_progress(
        preparation: GraspPreparation | None,
    ) -> str:
        if preparation is None:
            return "none"
        return f"{preparation.confirmation_count}/{preparation.confirmation_required}"

    @staticmethod
    def _preparation_observation_age_ms(
        preparation: GraspPreparation | None,
        timestamp_ns: int,
    ) -> str:
        if preparation is None or timestamp_ns < preparation.capture_timestamp_ns:
            return "none"
        return f"{(timestamp_ns - preparation.capture_timestamp_ns) / 1_000_000.0:.1f}"

    @staticmethod
    def _preparation_result_age_ms(
        preparation: GraspPreparation | None,
        timestamp_ns: int,
    ) -> str:
        if preparation is None:
            return "none"
        prepared = preparation.prepared_timestamp_ns or preparation.result_timestamp_ns
        if prepared is None or timestamp_ns < prepared:
            return "none"
        return f"{(timestamp_ns - prepared) / 1_000_000.0:.1f}"

    def _failure_region_points(
        self,
        timestamp_ns: int,
        preparation: GraspPreparation | None,
    ) -> tuple[FieldPoint, ...]:
        """Return physical field points for the failed action core/region."""

        points: list[FieldPoint] = []
        for member in self._failure_core_members(preparation):
            ground = member.observation.ground_point
            if ground is None:
                continue
            current = self._ground_point_at_now(
                ground,
                member.observation.capture_timestamp_ns,
                timestamp_ns,
            )
            if current is None:
                current = ground
            field = self._field_point_from_ground(current)
            if field is not None:
                points.append(field)
        # 计划成员已经给出物理核心时不再按主 tracker ID 追加第二个点：
        # 两个编号空间不同，混入的 ID 点会无故扩大被封锁区域。
        target = None if points else self._selected_target()
        if target is not None:
            current = self._current_ground_point_for_track(target, timestamp_ns)
            if current is not None:
                field = self._field_point_from_ground(current)
                if field is not None:
                    points.append(field)
        if not points and self._near_field_handoff_prior is not None:
            field = self._field_point_from_ground(
                self._near_field_handoff_prior.ground_point
            )
            if field is not None:
                points.append(field)
        unique: list[FieldPoint] = []
        for point in points:
            if not any(
                math.hypot(point.x - existing.x, point.y - existing.y) <= 1e-6
                for existing in unique
            ):
                unique.append(point)
        return tuple(unique)

    def _failure_core_members(
        self,
        preparation: GraspPreparation | None,
    ) -> tuple[GraspTarget, ...]:
        """返回本次尝试实际指向的物理核心成员。

        主 tracker 与近场会话各自编号，失败记录必须绑定计划成员的当前
        几何；按 ID 回查主 tracker 可能取到另一个物理目标。
        """

        if self._grasp_task is not None and self._grasp_task.core:
            return self._grasp_task.core
        plan = None if self._near_field_pickup is None else self._near_field_pickup.active_plan
        if plan is None and preparation is not None:
            plan = preparation.selection.plan
        return () if plan is None else plan.members

    def _remember_near_field_failure(
        self,
        timestamp_ns: int,
        reason: str,
        preparation: GraspPreparation | None = None,
    ) -> None:
        """Trace failures and reject reuse of this input, without region blacklists."""

        task, scene = self._grasp_task, self._latest_perception
        if scene is not None:
            key = (scene.frame_sequence, scene.capture_timestamp_ns)
            if key != self._failed_grasp_scene_key:
                self._failed_grasp_scene_key = key
                self._failed_grasp_scene_entries.clear()
            target = self._selected_target()
            if target is None and self._greedy_active and self._near_field_handoff_prior is not None:
                target = self._track_for_id(self._near_field_handoff_prior.source_track_id)
            if target is None and task is not None and task.entry_track_id is not None:
                target = self._track_for_id(task.entry_track_id)
            target_class = (target.target_class if target is not None else
                            None if task is None else task.entry_class)
            point = None if target is None else self._field_point_for_target(target)
            if point is None and self._greedy_active and self._near_field_handoff_prior is not None:
                target_class = self._near_field_handoff_prior.target_class
                point = self._field_point_from_ground(self._near_field_handoff_prior.ground_point)
            if point is None and task is not None:
                target_class, point = task.entry_class, task.entry_field
            if (target_class is not None and point is not None
                    and (target_class, point) not in self._failed_grasp_scene_entries):
                self._failed_grasp_scene_entries.append((target_class, point))
            if task is not None:
                task.scene_floor_ns = max(task.scene_floor_ns, scene.capture_timestamp_ns)

        if reason == "static_path_blocked":
            self._near_field_last_failure_diagnostic = (
                "near_field_route_blocked reason=static_path_blocked "
                "physical_failure_recorded=false "
                f"field_position={self.estimated_field_position} "
                f"heading_rad={self._latest_heading_rad}"
            )
            return
        if reason in self._NEAR_FIELD_EVIDENCE_FAILURES:
            self._near_field_last_failure_diagnostic = (
                f"grasp_evidence_unavailable reason={reason} "
                f"{self.near_field_confirmation_diagnostic(timestamp_ns, preparation)} "
                "physical_failure_recorded=false"
            )
            return
        task = self._grasp_task
        if task is not None and not self._greedy_active:
            if task.failure_recorded_revision == task.scene_revision:
                return
            task.failure_recorded_revision = task.scene_revision
        core = self._failure_core_members(preparation)
        relative = None
        target_class = None
        track_id = None
        if core:
            member = core[0]
            target_class = member.observation.target_class
            relative = member.observation.ground_point
            current = (
                None
                if relative is None
                else self._ground_point_at_now(
                    relative,
                    member.observation.capture_timestamp_ns,
                    timestamp_ns,
                )
            )
            relative = current if current is not None else relative
            # 几何与 ID 取自同一物理成员：近场局部 ID 与主 tracker ID 不同源，
            # 混用会让诊断指向另一个目标。
            track_id = member.track_id
        else:
            target = self._selected_target()
            if target is not None:
                target_class = target.target_class
                track_id = target.track_id
                relative = self._current_ground_point_for_track(target, timestamp_ns)
        if target_class is None and self._near_field_handoff_prior is not None:
            target_class = self._near_field_handoff_prior.target_class
            relative = self._near_field_handoff_prior.ground_point
            track_id = self._near_field_handoff_prior.source_track_id
        # Free supplementary selection intentionally has no handoff prior.
        # Its current task entry is refreshed by each accepted action core.
        if target_class is None and task is not None and self._greedy_active:
            target_class, track_id = task.entry_class, task.entry_track_id
            pose = self._pose_at(timestamp_ns)
            if task.entry_field is not None and pose is not None:
                dx = task.entry_field.x - pose.position.x
                dy = task.entry_field.y - pose.position.y
                c, s = math.cos(pose.heading_rad), math.sin(pose.heading_rad)
                relative = GroundPoint(c*dx+s*dy, -s*dx+c*dy)
        region_points = self._failure_region_points(timestamp_ns, preparation)
        # Endpoint failures belong to the executed members. The search entry
        # can be a different block; comparing a core against that entry would
        # falsely count their separation as a physical change and retry it.
        committed_core = bool(core) and reason in {
            "near_endpoint_stop_unconfirmed",
        }
        if task is not None and not committed_core and not self._greedy_active:
            if task.entry_field is not None:
                region_points = tuple(dict.fromkeys((*region_points, task.entry_field)))
            target_class = task.entry_class
            track_id = task.entry_track_id
            relative = task.entry_ground
        position = self.estimated_field_position
        field_point = (task.entry_field if task is not None and not committed_core and not self._greedy_active else
                       None if relative is None else self._field_point_from_ground(relative))
        record = _AttemptFailureRecord(
            target_class,
            relative,
            field_point,
            position,
            self._latest_heading_rad,
            track_id,
            reason,
            timestamp_ns,
            region_points,
        )
        if self._near_field_failures:
            previous = self._near_field_failures[-1]
            if (
                previous.reason == reason
                and previous.field_point == field_point
                and timestamp_ns - previous.timestamp_ns < 1_000_000_000
            ):
                return
        self._near_field_failures.append(record)
        del self._near_field_failures[:-32]
        self._near_field_last_failure_diagnostic = (
            (self._near_field_last_failure_diagnostic or "grasp_task_failure")
            + f" reason={reason} {self.grasp_task_diagnostic(timestamp_ns)} "
            + self._stationary_motion.diagnostic(timestamp_ns)
            + f" capture_age_ms={self._preparation_observation_age_ms(preparation, timestamp_ns)}"
            + f" preparation_age_ms={self._preparation_result_age_ms(preparation, timestamp_ns)}"
            + f" confirmation={self._near_field_confirmation_progress(preparation)}"
        )
        region_text = "none" if not region_points else ";".join(
            f"({point.x:.1f},{point.y:.1f})" for point in region_points
        )
        if self._near_field_last_failure_diagnostic is not None:
            self._near_field_last_failure_diagnostic += (
                f" track_id={track_id if track_id is not None else 'none'}"
                f" target_class={target_class.value if target_class is not None else 'none'}"
                f" region_field={region_text}"
                f" failure_trace_records={len(self._near_field_failures)} region_blacklist=false"
            )

    def _target_reuses_failed_scene(
        self,
        target: TrackedTarget,
        timestamp_ns: int,
    ) -> bool:
        """Skip a failed input only while that same perception scene is current."""

        current = self._current_ground_point_for_track(target, timestamp_ns)
        if current is None:
            return False
        current_field = self._field_point_from_ground(current)
        task = self._grasp_task
        if (task is not None and target.last_seen_timestamp_ns <= task.scene_floor_ns
                and target.target_class is task.entry_class
                and ((target.track_id == task.entry_track_id)
                     or (current_field is not None and task.entry_field is not None
                         and math.hypot(current_field.x - task.entry_field.x,
                                        current_field.y - task.entry_field.y) <= 1e-6))):
            return True
        scene = self._latest_perception
        if (scene is None or self._failed_grasp_scene_key != (
                scene.frame_sequence, scene.capture_timestamp_ns)
                or target.last_seen_timestamp_ns > scene.capture_timestamp_ns
                or current_field is None):
            return False
        return any(target.target_class is target_class
                   and math.hypot(current_field.x - point.x, current_field.y - point.y) <= 1e-6
                   for target_class, point in self._failed_grasp_scene_entries)

    def _record_near_field_route_failure(
        self,
        route: GraspRouteDecision,
        preparation: GraspPreparation | None,
        *,
        kind: str,
        timestamp_ns: int | None = None,
    ) -> None:
        """保留近场路由失败的细节，供状态切换后的终端日志输出。"""

        targets = () if preparation is None else preparation.targets
        matched_ids = tuple(
            target.track_id for target in targets if target.handoff_matched
        )
        prior = self._near_field_handoff_prior
        prior_track = "none" if prior is None else str(prior.source_track_id)
        prior_class = "none" if prior is None else prior.target_class.value
        rejection = "|".join(route.rejection_reasons) or "none"
        locked_ids = (
            "none"
            if preparation is None or preparation.checked_member_ids is None
            else ",".join(str(item) for item in preparation.checked_member_ids)
        )
        attempt_deadline_ns = (
            None
            if self._near_field_confirmation_started_ns is None
            else self._near_field_confirmation_started_ns
            + round(self._near_field_handoff_timeout_ms() * 1_000_000.0)
        )
        failure_timestamp_ns = (
            (self._last_timestamp_ns or 0)
            if timestamp_ns is None
            else timestamp_ns
        )
        self._near_field_last_failure_diagnostic = (
            "near_field_confirmation_failure "
            f"kind={kind} session={self._near_field_session_id} "
            f"elapsed_ms={route.elapsed_ms:.1f} "
            f"candidates={route.candidate_count} "
            f"live_targets={len(targets)} locked_ids={locked_ids} "
            f"handoff_prior_track={prior_track} "
            f"handoff_prior_class={prior_class} "
            f"handoff_prior_match_ids="
            f"{','.join(str(item) for item in matched_ids) or 'none'} "
            f"rejections={rejection} "
            f"confirmation_progress={self._near_field_confirmation_progress(preparation)} "
            f"observation_age_ms={self._preparation_observation_age_ms(preparation, failure_timestamp_ns)} "
            f"preparation_age_ms={self._preparation_result_age_ms(preparation, failure_timestamp_ns)} "
            f"attempt_deadline_ns={attempt_deadline_ns if attempt_deadline_ns is not None else 'none'}"
        )
        self._remember_near_field_failure(
            failure_timestamp_ns,
            kind,
            preparation,
        )

    def _breakup_plan_for_this_frame(self, timestamp_ns: int) -> BreakupPlan | None:
        """同一输入帧最多求一次接触计划，逐控制周期重复跑边界搜索不改变结果。"""

        perception = self._latest_perception
        key = (
            None
            if perception is None
            else (perception.frame_sequence, perception.capture_timestamp_ns)
        )
        if key is not None and key == self._breakup_search_frame:
            return None
        self._breakup_search_frame = key
        return self._choose_breakup_plan(timestamp_ns)

    def _enter_breakup_only_search(self, timestamp_ns: int) -> MatchDecision:
        """近场没有安全方案时只进入解团搜索，禁止同帧重入机会抓取。"""

        if self._greedy_active or self._transport_target_classes:
            return self._finish_greedy_pickup(timestamp_ns, "no_direct_plan")
        if self._grasp_task is not None and self._grasp_task.recovery_count >= self.config.breakup_max_attempts:
            return self._return_to_near_field_search(timestamp_ns, "recovery_budget_exhausted")
        if self.near_field_enabled and (self._grasp_task is not None or self.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP):
            return self._begin_near_field_grasp(timestamp_ns, handoff_prior=self._near_field_handoff_prior or self._selected_handoff_prior(timestamp_ns))
        plan = (
            self._breakup_plan_for_this_frame(timestamp_ns)
            if self._dynamic_breakup_enabled
            else None
        )
        if self._dynamic_breakup_enabled and plan is None:
            # 当前帧已经明确选不出合法接触计划：停车、停稳和重观测窗口都不会
            # 改变这个结论，按失败记忆带原因重选，不为不可能的动作停下。
            return self._return_to_near_field_search(
                timestamp_ns,
                "breakup_no_contact_plan",
            )
        if (
            self._near_field_last_failure_diagnostic is None
            or f"session={self._near_field_session_id}" not in self._near_field_last_failure_diagnostic
        ):
            self._near_field_last_failure_diagnostic = (
                "near_field_route_failure "
                f"kind=near_field_geometric_block_breakup session={self._near_field_session_id}"
            )
        self._remember_near_field_failure(
            timestamp_ns,
            "near_field_geometric_block_breakup",
            self._breakup_grasp_preparation,
        )
        if self._dynamic_breakup_enabled and self._selected_track_id is not None:
            self._breakup_rejected_grasp_ids.add(self._selected_track_id)
        self._near_field_route = GraspRoute.BREAKUP
        self._near_field_handoff_prior = None
        if self._near_field_pickup is not None:
            self._near_field_pickup.reset()
            self._near_field_session_id += 1
        self._near_field_far_reapproach_used = False
        self._selected_track_id = None
        self._selected_green_ground = None
        self._begin_cluster_search()
        self._breakup_only = True
        self.state = MatchState.SEARCH_CLUSTER
        if self._dynamic_breakup_enabled:
            assert plan is not None
            self._start_breakup_attempt(timestamp_ns, plan)
            self._breakup_only = True
            return self._decision(timestamp_ns, 0.0, 0.0, "near_field_route:breakup", posture=GripperPosture.CLOSED, soft_brake=True)
        return self._decision(
            timestamp_ns,
            0.0,
            self._cluster_search_angular_velocity_rad_s,
            "near_field_route:breakup",
            posture=GripperPosture.CLOSED,
        )

    def _return_to_near_field_search(
        self,
        timestamp_ns: int,
        reason: str,
        *,
        static_diagnostic: str | None = None,
    ) -> MatchDecision:
        """数据/确认预算耗尽后回到带原因的搜索，不伪装成解团阻挡。"""

        if self._grasp_task is not None and self._grasp_task.side_grasp is not None:
            return self._abort_side_grasp(timestamp_ns, reason)
        if self._greedy_active:
            return self._finish_greedy_pickup(timestamp_ns, reason)
        if self._reobserve_without_motion(reason):
            # 还没有发出过任何运动指令，交接 prior 与任务都保留，只换会话号
            # 重新观察；不消耗物理失败记忆，也就不需要靠换位解锁同一片区域。
            return replace(
                self._begin_near_field_grasp(
                    timestamp_ns,
                    handoff_prior=(self._near_field_handoff_prior
                                   or self._selected_handoff_prior(timestamp_ns)),
                ),
                reason=f"near_field_reobserve_without_motion:{reason}",
            )
        self._remember_near_field_failure(
            timestamp_ns,
            reason,
            self._breakup_grasp_preparation,
        )
        if static_diagnostic is not None:
            self._near_field_last_failure_diagnostic += f" {static_diagnostic}"
        if self._near_field_last_failure_diagnostic is not None:
            self._near_field_last_failure_diagnostic += " next_action=select_other_target_or_checked_relocation"
        self._safe_zone_final_forward_until_ns = None
        if reason == "grasp_task_deadline":
            self._grasp_task = None
        self._near_field_handoff_prior = None
        if self._near_field_pickup is not None:
            self._near_field_pickup.reset()
            self._near_field_session_id += 1
        self._near_field_route = GraspRoute.RESELECT
        self._near_field_route_candidate_count = 0
        self._near_field_confirmation_started_ns = None
        self._near_field_far_reapproach_used = False
        self._selected_track_id = None
        self._selected_green_ground = None
        self._breakup_only = False
        position = self.estimated_field_position
        if reason == "no_safe_grasp_or_recovery":
            far_target = self._find_far_reapproach_target(timestamp_ns)
            if far_target is not None:
                return replace(self._begin_green_transport(timestamp_ns, far_target, group_preview=True),
                    reason=f"near_field_exit_far_alternative:{far_target.track_id}")
        if (reason == "no_safe_grasp_or_recovery" and position is not None
                and math.hypot(position.x, position.y)
                    <= self.config.noncontact_distance_tolerance_m * 1000.0
                and self._latest_heading_rad is not None
                and self._latest_cumulative_distance_m is not None):
            distance_m = self.config.misgrasp_backup_distance_m
            if self._relocation_path_clear(timestamp_ns, self._latest_heading_rad, -distance_m) is True:
                self._grasp_task = None
                self._finish_noncontact()
                self._relocate_retreat_distance_m = distance_m
                self.state = MatchState.RELOCATE_FORWARD
                return self._step_relocate_forward(timestamp_ns)
        if (reason in {"static_path_blocked", "no_safe_grasp_or_recovery", "green_alignment_timeout"}
                and position is not None
                and math.hypot(position.x, position.y)
                    > self.config.noncontact_distance_tolerance_m * 1000.0):
            # A rejected full scene must change physically before another
            # handoff; switching to a neighboring member only repeats it.
            self._grasp_task = None
            return self._start_rotation_budget_relocation(timestamp_ns)
        alternative = self._find_approach_seed(timestamp_ns)
        if alternative is not None:
            return replace(self._begin_green_transport(timestamp_ns, alternative, group_preview=True),
                           reason=f"near_field_exit_approach_alternative:{reason}:{alternative.track_id}")
        self._begin_cluster_search()
        self.state = MatchState.SEARCH_CLUSTER
        return self._decision(
            timestamp_ns,
            0.0,
            self._cluster_search_angular_velocity_rad_s,
            f"near_field_route:reselect:{reason}",
            posture=GripperPosture.CLOSED,
        )

    def _reobserve_without_motion(self, reason: str) -> bool:
        """已定方案的会话丢帧时最多原地重观测一次，不写物理失败记忆。

        条件严格限定为"会话已经定下路由或锁定成员、但这次尝试没有发出过任何
        运动指令"。若按普通失败处理，会先把这片区域记成物理失败，再清掉交接
        prior、锁定目标和任务，必须转完一整圈并换位 300 mm 才能解锁，而重观测
        本身只需要一帧。完全没有方案时仍按 `CLAUDE.md` 的要求直接退出，不在此
        重试。同一片区域连续两次都拿不到确凿证据也照原路退出，不做无期限等待。
        """

        if reason not in self._NEAR_FIELD_REOBSERVE_REASONS:
            return False
        if not self._near_field_has_executable_plan():
            return False
        if self._near_field_reobserve_retries >= self._NEAR_FIELD_REOBSERVE_LIMIT:
            return False
        self._near_field_reobserve_retries += 1
        self._near_field_last_failure_diagnostic = (
            "near_field_reobserve_without_motion "
            f"reason={reason} attempt={self._near_field_reobserve_retries} "
            f"session={self._near_field_session_id} "
            "next_action=reobserve_same_region"
        )
        return True

    def _route_after_near_field_failure(
        self,
        timestamp_ns: int,
        *,
        reason: str = "near_field_action_failed",
        geometric_block: bool = False,
    ) -> MatchDecision:
        """按失败证据选择解团、一次重接近或带原因重选。"""

        if self._greedy_active:
            return self._finish_greedy_pickup(timestamp_ns, reason)
        if geometric_block:
            return self._enter_breakup_only_search(timestamp_ns)
        if self._near_field_far_reapproach_used:
            return self._return_to_near_field_search(
                timestamp_ns,
                f"{reason}_after_reapproach",
            )
        if not self._needs_first_green:
            far_target = self._find_far_reapproach_target(timestamp_ns)
            if far_target is not None:
                self._near_field_far_reapproach_used = True
                self._near_field_route = GraspRoute.FAR_REAPPROACH
                self._near_field_route_elapsed_ms = (
                    0.0
                    if self._near_field_confirmation_started_ns is None
                    else max(
                        0.0,
                        (
                            timestamp_ns
                            - self._near_field_confirmation_started_ns
                        )
                        / 1_000_000.0,
                    )
                )
                decision = self._begin_green_transport(
                    timestamp_ns,
                    far_target,
                    group_preview=True,
                )
                return replace(
                    decision,
                    reason=(
                        f"near_field_route:far_reapproach:"
                        f"{far_target.track_id}"
                    ),
                )
        return self._return_to_near_field_search(timestamp_ns, reason)

    def _opportunistic_single_green_is_clear(
        self,
        target: TrackedTarget,
        timestamp_ns: int,
        *,
        reference: GroundPoint | None = None,
    ) -> bool:
        """检查机会抓取的单物块门禁；正式近场路径使用固定 TRANSPORT。"""

        if not self.config.opportunistic_single_green_enabled:
            return False
        if self._near_field_pickup is not None:
            if not self._graspable_target_is_usable(target):
                return False
        elif not self._green_target_is_usable(target):
            return False
        if self._near_field_pickup is not None:
            return self._transport_single_green_is_clear(
                target,
                timestamp_ns,
                reference=reference,
            )
        point = target.ground_point if reference is None else reference
        if point is None or point.x <= 0.0:
            return False
        if not self._green_path_is_clear_for_point(target, point, timestamp_ns):
            return False
        clearance_mm = MATCH_TARGET_NEIGHBOR_CLEARANCE_MM
        for other in self._tracker.tracks:
            if (
                other.track_id == target.track_id
                or other.track_id
                in self._green_preclose_consumed_track_ids
                or not self._target_is_fresh(other, timestamp_ns)
            ):
                continue
            if other.ground_point is None:
                # _green_path_is_clear_for_point() already rejects this case;
                # keep the condition explicit for the singleton gate as well.
                return False
            if (
                math.hypot(
                    point.x - other.ground_point.x,
                    point.y - other.ground_point.y,
                )
                <= clearance_mm
            ):
                return False
        return True

    def _transport_corridor_effective_half_width_mm(self) -> float:
        """固定 ``TRANSPORT`` 姿态的走廊半宽，含配置的横向安全余量。"""

        margin = 0.0
        config = self._near_field_grasp_config
        if config is not None:
            margin = float(config.corridor_lateral_margin_mm)
        return self._transport_corridor_half_width_mm + margin

    def _transport_corridor_start_x_mm(self) -> float:
        config = self._near_field_grasp_config
        return 0.0 if config is None else float(config.corridor_start_x_mm)

    def _point_in_transport_corridor(
        self,
        point: GroundPoint,
        *,
        end_x_mm: float | None = None,
    ) -> bool:
        """判断 K0 是否落入当前机器人前向的固定 TRANSPORT 走廊。"""

        if not all(math.isfinite(value) for value in (point.x, point.y)):
            return False
        start_x_mm = self._transport_corridor_start_x_mm()
        if point.x < start_x_mm or abs(point.y) > self._transport_corridor_effective_half_width_mm():
            return False
        return end_x_mm is None or point.x <= end_x_mm

    def _transport_single_green_is_clear(
        self,
        target: TrackedTarget,
        timestamp_ns: int,
        *,
        reference: GroundPoint | None = None,
    ) -> bool:
        """兼容旧调用名；检查固定 TRANSPORT 走廊内的单绿/单黑入口组。"""

        return self._transport_group_size(
            target,
            timestamp_ns,
            reference=reference,
        ) is not None

    def _transport_orange_isolation_clear(
        self,
        target: TrackedTarget,
        timestamp_ns: int,
        *,
        tracks: tuple[TrackedTarget, ...] | None = None,
    ) -> bool:
        """检查正式入口所有黑/绿/橙目标统一的 10 mm 独立性门禁。"""
        point = target.ground_point
        if point is None:
            return False
        radius_mm = MATCH_TARGET_NEIGHBOR_CLEARANCE_MM
        source_tracks = self._tracker.tracks if tracks is None else tuple(tracks)
        for other in source_tracks:
            if (
                other.track_id == target.track_id
                or other.track_id in self._green_preclose_consumed_track_ids
                or not self._target_is_fresh(other, timestamp_ns)
            ):
                continue
            # 只有当前可定位目标才能证明其落入 10 mm 禁区；失观或缺 K0
            # 目标不能被无条件推定在橙色目标旁边。
            if other.status is TrackStatus.COASTING or other.ground_point is None:
                continue
            if (
                math.hypot(
                    point.x - other.ground_point.x,
                    point.y - other.ground_point.y,
                )
                <= radius_mm + 1e-9
            ):
                return False
        return True

    def _transport_side_neighbor_target(
        self,
        target: TrackedTarget,
        timestamp_ns: int,
        *,
        tracks: tuple[TrackedTarget, ...] | None = None,
    ) -> TrackedTarget | None:
        """返回候选的蓝色侧邻，或单橙计划的蓝/橙侧邻。

        橙色邻近隔离只约束单橙目标；绿/黑候选不因橙色侧邻被拒绝。
        """

        if target.target_class in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE}:
            # The near-field planner checks actual swept geometry including blue extent.
            return None
        point = target.ground_point
        if point is None:
            return None
        config = self._near_field_grasp_config
        longitudinal_margin = (
            60.0
            if config is None
            else config.side_neighbor_longitudinal_margin_mm
        )
        lateral_margin = (
            90.0
            if config is None
            else config.side_neighbor_lateral_margin_mm
        )
        target_range_mm = math.hypot(point.x, point.y)
        source_tracks = self._tracker.tracks if tracks is None else tuple(tracks)
        for other in source_tracks:
            if (
                other.track_id == target.track_id
                or not self._target_is_fresh(other, timestamp_ns)
                or other.target_class
                not in {TargetClass.BLUE_DANGER, TargetClass.ORANGE_INJURED}
                or other.ground_point is None
                or (
                    other.target_class is TargetClass.ORANGE_INJURED
                    and target.target_class is not TargetClass.ORANGE_INJURED
                )
            ):
                continue
            relative = self._target_aligned_coordinates(
                point,
                other.ground_point,
            )
            if relative is None:
                continue
            forward_mm, lateral_mm = relative
            if (
                abs(forward_mm - target_range_mm) <= longitudinal_margin
                and 1e-6 < abs(lateral_mm) <= lateral_margin
            ):
                return other
        return None

    def _transport_group_size(
        self,
        target: TrackedTarget,
        timestamp_ns: int,
        *,
        reference: GroundPoint | None = None,
    ) -> int | None:
        """返回以目标 X 为终点时覆盖的合法目标数。

        橙色伤员必须独立转运；其中心 10 mm 半径内出现当前可定位的
        其它新鲜目标时拒绝。缺少地面点的无关目标不推定在禁区内。
        """

        point = target.ground_point if reference is None else reference
        if (
            not self._graspable_target_is_usable(target)
            or point is None
            or not self._point_in_transport_corridor(point)
            or self._candidate_path_blocked(point, breakup=False)
        ):
            return None
        policy = self.near_field_policy
        member_count = 1
        if target.target_class not in policy.allowed_classes:
            return None
        if not self._transport_orange_isolation_clear(target, timestamp_ns):
            return None
        for other in self._tracker.tracks:
            if (
                other.track_id == target.track_id
                or other.track_id in self._green_preclose_consumed_track_ids
                or not self._target_is_fresh(other, timestamp_ns)
            ):
                continue
            other_point = other.ground_point
            if other_point is None:
                continue
            if math.hypot(
                point.x - other_point.x,
                point.y - other_point.y,
            ) <= MATCH_TARGET_NEIGHBOR_CLEARANCE_MM + 1e-9:
                return None
            if not self._point_in_transport_corridor(
                other_point,
                end_x_mm=point.x,
            ):
                continue
            if target.target_class is TargetClass.ORANGE_INJURED:
                return None
            if other.target_class not in policy.allowed_classes:
                return None
            if other.target_class is TargetClass.ORANGE_INJURED:
                return None
            member_count += 1
            if member_count > policy.max_targets:
                return None
        return member_count

    def _find_isolated_green(
        self,
        timestamp_ns: int,
    ) -> TrackedTarget | None:
        """保留旧方法名；一般阶段也可返回固定走廊内的单个黑色物资。"""

        policy = self.near_field_policy
        candidates = tuple(
            target
            for target in self._tracker.tracks
            if self._target_is_fresh(target, timestamp_ns)
            and target.target_class in policy.allowed_classes
            and self._graspable_target_is_usable(target)
            and target.ground_point is not None
            and self._green_path_is_clear_for_point(
                target,
                target.ground_point,
                timestamp_ns,
            )
        )
        return min(
            candidates,
            key=lambda item: (
                item.ground_point.x if item.ground_point is not None else math.inf,
                item.track_id,
            ),
            default=None,
        )


    def _green_path_is_clear(
        self,
        target: TrackedTarget,
        timestamp_ns: int,
    ) -> bool:
        """检查绿色目标及静态通行边界，不以其他物块阻挡接近。"""

        if not self._green_target_is_usable(target):
            return False
        point = target.ground_point
        assert point is not None
        return self._green_path_is_clear_for_point(target, point, timestamp_ns)

    def _green_path_is_clear_for_point(
        self,
        target: TrackedTarget,
        point: GroundPoint,
        timestamp_ns: int,
        *,
        allow_behind: bool = False,
    ) -> bool:
        """接近只检查目标可用性、场界和安全区；允许碰开沿途物块。"""
        return (
            self._graspable_target_is_usable(target)
            and (point.x > 0.0 or allow_behind)
            and math.hypot(point.x, point.y) > 1e-6
            and not self._candidate_path_blocked(point, breakup=False)
        )

    def _path_block_half_width_mm(
        self,
        reference_class: TargetClass,
        other_class: TargetClass,
    ) -> float:
        """返回其它目标算作“位于夹取路径上”的横向中心距门限，单位 mm。

        只按两块实体的内切半径之和叠加实际夹爪余量：目标包络外侧的一半
        ``clearance_mm`` 加近场走廊横向安全余量。外接半径和固定半宽会把
        只是近旁、并不在夹取路径上的异类目标当成阻挡，使搜索提前进入解团；
        内切半径是两块实体确实可能接触的距离，因此门限内才真正需要阻挡。
        缺少目标物理尺寸配置的纯逻辑调用方回退到
        ``green_path_half_width_mm``。
        """

        geometry = self._breakup_target_geometry
        if geometry is None:
            return float(self.config.green_path_half_width_mm)
        return (
            physical_radii(geometry.geometry_for(reference_class))[0]
            + physical_radii(geometry.geometry_for(other_class))[0]
            + self._path_corridor_margin_mm
        )

    @staticmethod
    def _target_aligned_coordinates(
        reference: GroundPoint,
        point: GroundPoint,
    ) -> tuple[float, float] | None:
        """把机器人地面系点投影到指向 ``reference`` 的相对坐标系。"""

        reference_range_mm = math.hypot(reference.x, reference.y)
        if reference_range_mm <= 1e-6:
            return None
        cos_theta = reference.x / reference_range_mm
        sin_theta = reference.y / reference_range_mm
        return (
            cos_theta * point.x + sin_theta * point.y,
            -sin_theta * point.x + cos_theta * point.y,
        )

    def _format_path_target_diagnostic(
        self,
        reference: GroundPoint | None,
        other: TrackedTarget,
        timestamp_ns: int,
        reference_class: TargetClass | None = None,
    ) -> tuple[str, bool]:
        """记录相对物块和可能接触；接触不再阻挡导航。"""

        fresh = self._target_is_fresh(other, timestamp_ns)
        consumed = (
            other.track_id in self._green_preclose_consumed_track_ids
        )
        point = other.ground_point
        point_text = "unknown" if point is None else f"({point.x:.1f},{point.y:.1f})"
        relative = (
            None
            if reference is None or point is None
            else self._target_aligned_coordinates(reference, point)
        )
        if relative is None:
            forward_text = "unknown"
            lateral_text = "unknown"
        else:
            forward_text = f"{relative[0]:.1f}"
            lateral_text = f"{relative[1]:.1f}"

        geometrically_blocked = False
        threshold_mm = (
            self._path_block_half_width_mm(reference_class, other.target_class)
            if reference_class is not None
            else self.config.green_path_half_width_mm
        )
        if (
            fresh
            and not consumed
            and relative is not None
            and reference is not None
        ):
            reference_range_mm = math.hypot(reference.x, reference.y)
            geometrically_blocked = (
                0.0 <= relative[0] < reference_range_mm
                and abs(relative[1]) <= threshold_mm
            )
        blocked_text = "false"
        return (
            f"track={other.track_id},class={other.target_class.value},"
            f"xy={point_text},fresh={fresh},"
            f"aligned_forward={forward_text},aligned_lateral={lateral_text},"
            f"threshold_lateral_mm={threshold_mm:.1f},"
            f"consumed={consumed},"
            f"contact_possible={geometrically_blocked},navigation_contact_allowed=true,blocked={blocked_text}",
            False,
        )

    def green_isolation_diagnostic(self, timestamp_ns: int) -> str:
        """记录绿色候选与相对物块；可能接触不代表导航被阻挡。"""

        tracks = self._tracker.tracks
        green_tracks = tuple(
            target
            for target in tracks
            if target.target_class is TargetClass.GREEN_SUPPLY
        )
        if not green_tracks:
            other_entries = ",".join(
                (
                    f"track={other.track_id},class={other.target_class.value},"
                    f"xy={'unknown' if other.ground_point is None else f'({other.ground_point.x:.1f},{other.ground_point.y:.1f})'},"
                    f"fresh={self._target_is_fresh(other, timestamp_ns)},"
                    "aligned_forward=unknown,aligned_lateral=unknown,blocked=false"
                )
                for other in tracks
            )
            return "green=none;others=" + (other_entries or "none")

        entries: list[str] = []
        for target in green_tracks:
            point = target.ground_point
            point_text = "unknown" if point is None else f"({point.x:.1f},{point.y:.1f})"
            fresh = self._target_is_fresh(target, timestamp_ns)
            if not fresh:
                reason = "stale"
            elif not self._green_target_is_usable(target):
                reason = "not_usable"
            elif point is None:
                reason = "ground_missing"
            elif point.x <= 0.0:
                reason = "not_ahead"
            else:
                reason = "path_clear"

            other_entries: list[str] = []
            if point is not None:
                for other in tracks:
                    if other.track_id == target.track_id:
                        continue
                    detail, blocked = self._format_path_target_diagnostic(
                        point,
                        other,
                        timestamp_ns,
                        target.target_class,
                    )
                    other_entries.append(detail)
                    if reason == "path_clear" and blocked:
                        reason = f"path_track_{other.track_id}"
            entries.append(
                f"green_track={target.track_id},class={target.target_class.value},"
                f"xy={point_text},fresh={fresh},status={target.status.value},"
                f"path={reason},others=[{'|'.join(other_entries) or 'none'}]"
            )
        return ";".join(entries)

    def green_target_diagnostic(self, timestamp_ns: int) -> str:
        """返回绿/黑物资轨迹、选中标记及实时坐标和新鲜度。"""

        targets = tuple(
            target
            for target in self._tracker.tracks
            if target.target_class in {
                TargetClass.GREEN_SUPPLY,
                TargetClass.BLACK_CORE,
            }
        )
        if not targets:
            return "none"
        entries: list[str] = []
        for target in targets:
            point = target.ground_point
            point_text = (
                "unknown"
                if point is None
                else f"({point.x:.1f},{point.y:.1f})"
            )
            selected = "*" if target.track_id == self._selected_track_id else ""
            entries.append(
                f"{selected}track={target.track_id},xy_mm={point_text},"
                f"fresh={self._target_is_fresh(target, timestamp_ns)},"
                f"status={target.status.value}"
            )
        return ";".join(entries)

    def _find_preclose_green_target(
        self,
        timestamp_ns: int,
    ) -> TrackedTarget | None:
        """查找车体原点近距离范围内、尚未收入的绿色物块。

        复核发生在当前物块已经到达 ``green_grab_offset_mm`` 后。由于物块
        可能被夹爪接触、推动或遮挡，物块之间的相对位置不再适合作为稳定
        判据；这里恢复使用当前机器人地面坐标的原点半径。候选可以位于
        车前、侧方或车后；复核阶段不主动转向搜索，只把当前视野中通过门禁
        的观测交给已有绿色对准动作。目标路径仍须通过安全区和其它未收入
        目标的阻挡检查。
        """

        frame_floor = self._green_preclose_frame_floor
        candidates: list[TrackedTarget] = []
        for target in self._tracker.tracks:
            if (
                target.track_id == self._selected_track_id
                or target.track_id in self._green_preclose_consumed_track_ids
                or not self._target_is_fresh(target, timestamp_ns)
                or not self._green_target_is_usable(target)
                or target.ground_point is None
            ):
                continue
            if frame_floor is not None and target.frame_sequence <= frame_floor:
                # 到位前的旧地面坐标不能用于判断邻域；等待停车后的新帧，
                # 也给刚露出的目标留出 tracker 确认时间。
                continue
            point = target.ground_point
            target_range_mm = math.hypot(point.x, point.y)
            if target_range_mm > self.config.green_preclose_recheck_range_mm:
                continue
            if not self._green_path_is_clear_for_point(target, point, timestamp_ns, allow_behind=True):
                continue
            candidates.append(target)
        return min(
            candidates,
            key=lambda item: (
                math.hypot(item.ground_point.x, item.ground_point.y)
                if item.ground_point is not None
                else math.inf,
                abs(item.ground_point.y)
                if item.ground_point is not None
                else math.inf,
                item.track_id,
            ),
            default=None,
        )

    def _begin_preclose_green_realign(
        self,
        timestamp_ns: int,
    ) -> MatchDecision | None:
        """发现新的近距离绿块时，切回绿色对准并保留已收入物块计数。"""

        if (
            self._green_preclose_carried_count
            >= min(1 if self._needs_first_green else self._supply_capacity(),
                   self.config.green_preclose_max_carried_blocks)
        ):
            return None
        target = self._find_preclose_green_target(timestamp_ns)
        if target is None or target.ground_point is None:
            return None
        if self._selected_track_id is not None:
            self._green_preclose_consumed_track_ids.add(
                self._selected_track_id
            )
        self._green_preclose_carried_count += 1
        self._selected_track_id = target.track_id
        self._selected_green_ground = target.ground_point
        self._green_preclose_realign_active = True
        self._green_realign_pending = False
        self._green_realign_done = True
        self._green_align_lost_since_ns = None
        self._green_approach_base_distance_m = None
        self._green_approach_distance_m = None
        self._green_reference_samples = []
        self._green_reference_last_seen_ns = None
        self._green_reference = None
        self._green_reference_heading_rad = None
        self._green_reference_distance_m = None
        self._reset_green_alignment_gate()
        self._green_preclose_frame_floor = None
        self._green_preclose_recheck_started_ns = None
        self.state = MatchState.TRANSPORT_ALIGN_GREEN
        self._begin_action_settle(timestamp_ns, "green_preclose_realign")
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            f"green_preclose_green_found_realign:{target.track_id}",
            posture=GripperPosture.TRANSPORT,
        )

    def _begin_green_preclose_recheck(
        self,
        timestamp_ns: int,
    ) -> MatchDecision:
        """到达抓取偏移后停车，开始一段可确认新目标的复核窗口。"""

        # `_find_preclose_green_target()` intentionally uses the current robot
        # origin.  Only the frame floor is locked here, so the candidate's
        # ground point comes from a post-stop frame rather than a moving-frame
        # estimate.
        # 当前 step 已经把最新感知帧送入 tracker；复核必须从下一帧开始，
        # 避免把仍对应于行进过程的旧地面坐标当成停车后的邻居位置。
        self._green_preclose_frame_floor = self._last_tracker_frame_sequence
        self._green_preclose_recheck_started_ns = None
        self.state = MatchState.TRANSPORT_PRE_CLOSE_RECHECK
        self._begin_action_settle(timestamp_ns, "green_preclose_recheck")
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            "green_grab_offset_reached_start_preclose_recheck",
            posture=GripperPosture.TRANSPORT,
        )

    def _finish_green_preclose_recheck(
        self,
        timestamp_ns: int,
    ) -> MatchDecision:
        """复核窗口结束后锁存闭爪动作。"""

        self._green_preclose_frame_floor = None
        self._green_preclose_recheck_started_ns = None
        self.state = MatchState.TRANSPORT_CLOSE_GRIPPER
        self._gripper_phase_started_ns = timestamp_ns
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            "green_preclose_recheck_complete_close_gripper",
            posture=GripperPosture.CLOSED,
        )

    def _step_preclose_recheck(self, timestamp_ns: int) -> MatchDecision:
        """只在当前视野停车观察邻域，不做原地搜索转向。"""

        settling = self._consume_action_settle(
            timestamp_ns,
            "green_preclose_recheck",
            posture=GripperPosture.TRANSPORT,
            reason="green_preclose_waiting_for_vehicle_stop",
        )
        if settling is not None:
            return settling
        if self._green_preclose_recheck_started_ns is None:
            self._green_preclose_recheck_started_ns = timestamp_ns

        preclose_realign = self._begin_preclose_green_realign(timestamp_ns)
        if preclose_realign is not None:
            return preclose_realign

        started_ns = self._green_preclose_recheck_started_ns
        assert started_ns is not None
        if (
            timestamp_ns - started_ns
            < self._green_preclose_recheck_hold_ns
        ):
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_preclose_rechecking_neighbor",
                posture=GripperPosture.TRANSPORT,
            )
        return self._finish_green_preclose_recheck(timestamp_ns)

    def _step_approach_green(
        self,
        timestamp_ns: int,
        cumulative_distance_m: float | None,
    ) -> MatchDecision:
        """按编码器距离接近绿色目标，并在闭爪前复核近距离绿色物块。"""

        if self._near_field_pickup is not None:
            return self._step_formal_green_approach(
                timestamp_ns,
                cumulative_distance_m,
            )

        settling = self._consume_action_settle(
            timestamp_ns,
            "green_before_approach",
            posture=GripperPosture.TRANSPORT,
            reason="green_waiting_after_alignment",
        )
        if settling is not None:
            return settling
        if self._action_settle_phase == "green_before_close":
            settling = self._consume_action_settle(
                timestamp_ns,
                "green_before_close",
                posture=GripperPosture.TRANSPORT,
                reason="green_waiting_before_close_gripper",
            )
            if settling is not None:
                return settling
            return self._finish_green_preclose_recheck(timestamp_ns)
        if cumulative_distance_m is None or self._green_approach_distance_m is None:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_approach_waiting_for_odometry",
                posture=GripperPosture.TRANSPORT,
            )
        self._green_align_lost_since_ns = None
        if self._green_approach_base_distance_m is None:
            self._green_approach_base_distance_m = cumulative_distance_m
        travelled = cumulative_distance_m - self._green_approach_base_distance_m
        if travelled >= self._green_approach_distance_m - 1e-9:
            if self._green_realign_pending:
                self._green_realign_pending = False
                self._green_realign_done = True
                self._green_reference_samples = []
                self._green_reference_last_seen_ns = None
                self._green_reference = None
                self._green_reference_heading_rad = None
                self._green_reference_distance_m = None
                self._reset_green_alignment_gate()
                self._green_align_lost_since_ns = None
                self._green_approach_base_distance_m = None
                self._green_approach_distance_m = None
                self.state = MatchState.TRANSPORT_ALIGN_GREEN
                self._begin_action_settle(
                    timestamp_ns,
                    "green_realign",
                )
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "green_near_standoff_reached_start_realign",
                    posture=GripperPosture.TRANSPORT,
                )
            if self._near_field_pickup is not None:
                # 近场流程的接近终点就是 handoff range。到达这里后必须把
                # 选择、张爪、定距前进和合爪交给近场状态机，不能落入旧的
                # green_grab_offset/pre-close 合爪路径，否则物块尚未揽入时
                # 就会被当作已抓取并进入运输。
                return self._begin_near_field_grasp(
                    timestamp_ns,
                    handoff_prior=self._selected_handoff_prior(timestamp_ns),
                )
            if (
                self._green_preclose_carried_count
                >= self.config.green_preclose_max_carried_blocks
            ):
                if self._begin_action_settle(timestamp_ns, "green_before_close"):
                    return self._decision(
                        timestamp_ns,
                        0.0,
                        0.0,
                        "green_grab_offset_reached_wait_before_close",
                        posture=GripperPosture.TRANSPORT,
                    )
                return self._finish_green_preclose_recheck(timestamp_ns)
            return self._begin_green_preclose_recheck(timestamp_ns)
        reference = self._green_reference
        alignment_tolerance_mm = self._active_target_alignment_tolerance_mm()
        heading_tolerance = (
            math.atan2(
                alignment_tolerance_mm,
                max(math.hypot(reference.x, reference.y), 1e-6),
            )
            if reference is not None
            else 0.0
        )
        angular = self._heading_hold_angular_velocity(
            self._green_reference_heading_rad,
            kp_rad_s=self.config.green_alignment_kp_rad_s,
            max_angular_velocity_rad_s=(
                self.config.green_alignment_max_angular_velocity_rad_s
            ),
            tolerance_rad=heading_tolerance,
        )
        if angular is None:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_approach_waiting_for_heading",
                posture=GripperPosture.TRANSPORT,
            )
        return self._decision(
            timestamp_ns,
            self.config.limit_far_approach_speed(self.config.green_approach_speed_m_s),
            angular,
            (
                "approach_green_to_near_standoff_before_realign"
                if self._green_realign_pending
                else "approach_green_x_minus_150_no_realign"
            ),
            posture=GripperPosture.TRANSPORT,
        )

    def _current_ground_point_for_track(
        self,
        target: TrackedTarget,
        timestamp_ns: int,
    ) -> GroundPoint | None:
        point = target.ground_point
        if point is None or not self._target_is_fresh(target, timestamp_ns):
            return None
        if target.last_seen_timestamp_ns == timestamp_ns:
            return point
        return self._ground_point_at_now(
            point,
            target.last_seen_timestamp_ns,
            timestamp_ns,
        )

    def _green_path_is_clear_at_now(
        self,
        point: GroundPoint,
        timestamp_ns: int,
    ) -> bool:
        """用实际接近航向检查到近场交接点的车心路径。"""

        if point.x <= 0.0:
            return False
        bearing = self._formal_green_target_heading(timestamp_ns, point)
        return bearing is not None and self._near_field_segment_clear(
            bearing, self._near_field_approach_distance_m(point), grasping=True,
        ) is not False

    def _formal_green_target_heading(
        self,
        timestamp_ns: int,
        point: GroundPoint,
    ) -> float | None:
        """Return the field heading to the target from measured pose."""

        position = self.estimated_field_position
        if position is None:
            return None
        if self._green_target_field_point is None:
            pose = self._pose_at(timestamp_ns)
            if pose is None:
                # A caller may provide a current-frame diagnostic reference
                # without a capture history.  It is safe to anchor that one
                # point at the current pose; later stale captures still return
                # ``None`` and cannot be time-compensated.
                if self._latest_heading_rad is None:
                    return None
                position = self.estimated_field_position
                if position is None:
                    return None
                self._green_target_field_point = FieldPoint(
                    position.x
                    + math.cos(self._latest_heading_rad) * point.x
                    - math.sin(self._latest_heading_rad) * point.y,
                    position.y
                    + math.sin(self._latest_heading_rad) * point.x
                    + math.cos(self._latest_heading_rad) * point.y,
                )
            else:
                self._green_target_field_point = self._field_point_from_pose(
                    pose,
                    point,
                )
        return math.atan2(
            self._green_target_field_point.y - position.y,
            self._green_target_field_point.x - position.x,
        )

    def interrupt_side_grasp_for_motion_loss(self, timestamp_ns: int) -> MatchDecision | None:
        task = self._grasp_task
        if task is None or task.side_grasp is None:
            return None
        attempt = task.side_grasp
        if attempt.route is None and attempt.phase != "pre_x_backoff":
            return None
        if self.state is MatchState.TRANSPORT_SIDE_GRASP or (
            self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
            and self._near_field_pickup.state in {
                GripperWidthPickupState.SEARCH, GripperWidthPickupState.VERIFYING, GripperWidthPickupState.ALIGNING,
                GripperWidthPickupState.OPENING_RETREAT, GripperWidthPickupState.OPENING,
                GripperWidthPickupState.FORWARD,
            }
        ):
            return self._abort_side_grasp(timestamp_ns, "critical_motion_feedback_unavailable")
        return None

    def configure_side_grasp(self, selector: NearFieldGraspSelector) -> None:
        self._side_grasp_selector = selector

    def _side_grasp_scene(self, timestamp_ns: int, frozen: SideGraspScene | None = None) -> SideGraspScene:
        assert self._breakup_static_map is not None
        snapshot = self._latest_perception
        danger = () if frozen is None else frozen.danger
        if snapshot is not None and self._fresh_perception(snapshot, timestamp_ns):
            pose = self._pose_at(snapshot.capture_timestamp_ns)
            if pose is not None:
                _, radius = physical_radii(
                    self._breakup_target_geometry.geometry_for(TargetClass.BLUE_DANGER))
                perceived = tuple(
                    (self._field_point_from_pose(pose, item.ground_point), radius)
                    for item in snapshot.observations
                    if item.ground_point is not None
                    and TargetClass.BLUE_DANGER in (item.target_class, item.model_target_class)
                )
                if frozen is None:
                    danger = perceived
                else:
                    # A new dangerous object invalidates the remaining route;
                    # a missing detection does not clear its earlier footprint.
                    danger = (*frozen.danger, *perceived)
        opponent = self._opponent
        if (self._opponent_config.switch_empty_target and opponent is not None
                and opponent.active(timestamp_ns)):
            danger = (*danger, (opponent.predict((timestamp_ns-opponent.captured_ns)/1e9),
                                self._opponent_config.opponent_radius_mm))
        zone = self._complete_observed_grasp_zone()
        return SideGraspScene(
            self._breakup_static_map, self._physical_field_bounds(),
            zone if zone is not None or frozen is None else frozen.observed_zone,
            self.config.side_grasp_clearance_mm, 1000*self.config.noncontact_distance_tolerance_m, danger,
            max(self.config.robot_footprint_radius_mm, GripperKinematics().left_tip_position(0.0).x)
            + self.config.safety_margin_mm,
            safe_zone_margin_mm=self.config.side_grasp_safe_zone_margin_mm,
        )

    def _side_grasp_failed_here(self, target_class: TargetClass, target: FieldPoint | None) -> bool:
        start = self.estimated_field_position
        if target is None or start is None or not self._side_grasp_failures:
            return False
        tolerance = self._same_target_identity_tolerance_mm()
        for failed_class, failed_target, failed_start in self._side_grasp_failures:
            if failed_class is not target_class or distance(target, failed_target) > tolerance:
                continue
            origin = local(start, target, bearing(failed_target, failed_start))
            if abs(origin.y) <= tolerance and origin.x >= -tolerance:
                return True
        return False

    def _maybe_begin_side_grasp(
        self, timestamp_ns: int, target: TrackedTarget, point: GroundPoint, *,
        plan: NearFieldGraspPlan | None = None, observed_blocked: bool = False,
    ) -> MatchDecision | None:
        selector = self._side_grasp_selector
        task, snapshot = self._grasp_task, self._latest_perception
        position, heading = self.estimated_field_position, self._latest_heading_rad
        if (not self._dynamic_breakup_enabled or selector is None
                or self._near_field_pickup is None or snapshot is None
                or self._breakup_static_map is None or self._breakup_target_geometry is None
                or position is None or heading is None or self._greedy_active
                or self._transport_target_classes or (task is not None and task.side_grasp is not None)
                or target.target_class not in self.near_field_policy.allowed_classes
                or not self._target_is_fresh(target, timestamp_ns)
                or not self._graspable_target_is_usable(target)
                or not self._transport_orange_isolation_clear(target, timestamp_ns)):
            return None
        if plan is not None:
            member = None if task is None else next(
                (member for member in plan.members
                 if self._member_continues_grasp_entry(member, task, timestamp_ns)), None)
            if (member is None or not self._stationary_motion.capture_valid(
                    plan.capture_timestamp_ns, timestamp_ns,
                    max_age_ns=round(self._near_field_handoff_timeout_ms()*1e6))):
                return None
            item = member.observation
            pose = self._pose_at(item.capture_timestamp_ns)
            if pose is None or item.ground_point is None:
                return None
            field_target = self._field_point_from_pose(pose, item.ground_point)
        else:
            item = next((item for item in snapshot.observations
                         if item.frame_sequence == target.frame_sequence and item.box == target.box), None)
            field_target = self._field_point_for_target(target)
            if item is None or field_target is None:
                return None
        if self._side_grasp_failed_here(item.target_class, field_target):
            return None
        if snapshot.capture_timestamp_ns != self._side_grasp_frame:
            self._side_grasp_frame = snapshot.capture_timestamp_ns
            self._side_grasp_checked.clear()
        key = (target.track_id, plan is not None)
        if key in self._side_grasp_checked:
            return None
        self._side_grasp_checked.add(key)
        scene = self._side_grasp_scene(timestamp_ns)
        if scene.target_in_front_of_safe_zone(field_target, self.config.edge_grasp_margin_y_mm):
            return None
        handoff_range = min(self._near_field_handoff_range_mm()-2*scene.tolerance_mm,
                            selector.config.max_forward_distance_mm)
        if plan is None:
            forward_mm = direct_grasp_stroke_mm(selector, item, self.near_field_policy, handoff_range)
            if forward_mm is None:
                return None
            target_heading = bearing(position, field_target)
            stroke_mm = max(0.0, distance(position, field_target)-(handoff_range-forward_mm))
            check_safe_zone = task is None or task.outside_zone_track_id != target.track_id
        else:
            target_heading = heading+plan.alignment_angle_rad
            stroke_mm = plan.forward_distance_mm
            check_safe_zone = not self._plan_grasps_outside_zone_target(plan)
        path = self._near_field_static_path(
            target_heading, stroke_mm/1000, grasping=True, check_safe_zone=check_safe_zone,
        )
        if path is None or (path.clear is not False and not observed_blocked):
            return None
        labels = []
        if path.safe_zone or observed_blocked:
            labels.append("safe_zone")
        if path.field_boundary:
            labels.append("field_boundary")
        if not labels:
            return None
        trigger = "+".join(labels)
        self._adopt_grasp_task(timestamp_ns, track_id=target.track_id, target_class=item.target_class,
                              point=point, field=field_target)
        task = self._grasp_task
        assert task is not None
        task.entry_field = field_target
        self._selected_track_id = target.track_id
        _, extent = physical_radii(selector.target_geometry.geometry_for(item.target_class))
        task.side_grasp = SideGraspAttempt(
            field_target, position, scene, item.capture_timestamp_ns,
            min(task.deadline_ns, timestamp_ns+self._near_field_pickup.stationary_wait_timeout_ns),
            trigger, handoff_range, scene.danger_clearance_mm+extent,
        )
        task.alignment_used = False
        self._finish_noncontact()
        self.state = MatchState.TRANSPORT_SIDE_GRASP
        return self._side_grasp_wait(timestamp_ns, task.side_grasp, "approach_selected")

    def _side_grasp_wait(self, timestamp_ns: int, attempt: SideGraspAttempt, reason: str) -> MatchDecision:
        age_ms = (None if attempt.prepared_ns is None else (timestamp_ns-attempt.prepared_ns)/1e6)
        return self._decision(
            timestamp_ns, 0., 0.,
            f"side_grasp:{attempt.phase}:{reason}:trigger={attempt.trigger},"
            f"capture_age_ms={(timestamp_ns-(attempt.last_target_capture_ns or attempt.capture_ns))/1e6:.1f},"
            f"preparation_age_ms={age_ms},"
            f"stationary_since_ns={self._stationary_motion.stationary_since(timestamp_ns)},"
            f"confirmation={int(attempt.route is not None)}/1,deadline_ns={attempt.deadline_ns}",
            posture=GripperPosture.CLOSED, soft_brake=True,
        )

    def _abort_side_grasp(self, timestamp_ns: int, reason: str) -> MatchDecision:
        task = self._grasp_task
        assert task is not None and task.side_grasp is not None
        attempt = task.side_grasp
        if task.entry_class is not None:
            entry_pose = self._pose_at(task.started_ns)
            positions = {attempt.start, self.estimated_field_position or attempt.start,
                         attempt.start if entry_pose is None else entry_pose.position}
            for target in {attempt.target, task.entry_field or attempt.target}:
                self._side_grasp_failures.extend((task.entry_class, target, position) for position in positions)
        self._finish_noncontact()
        self._grasp_task = None
        self._near_field_handoff_prior = None
        return replace(self._start_path_reselection(
            timestamp_ns, posture=GripperPosture.CLOSED, wait_for_new_scene=False,
            reason=f"side_grasp_aborted:{attempt.phase}:{reason}:trigger={attempt.trigger}",
        ), soft_brake=True)

    def _try_side_grasp_handoff(
        self, timestamp_ns: int, task: GraspTask, scene: SideGraspScene,
    ) -> MatchDecision | None:
        attempt = task.side_grasp
        assert attempt is not None and attempt.route is not None and attempt.drive_heading_rad is not None
        snapshot, position = self._latest_perception, self.estimated_field_position
        if snapshot is None or position is None or not self._fresh_perception(snapshot, timestamp_ns):
            return None
        tolerance = self._same_target_identity_tolerance_mm()
        axis = attempt.drive_heading_rad
        candidates = [
            (item, field, point) for item in self._tracker.tracks
            if item.target_class is task.entry_class
            and item.last_seen_timestamp_ns == snapshot.capture_timestamp_ns
            and self._selected_green_is_usable(item) and not self._candidate_in_safe_zone(item)
            and (field := self._field_point_for_target(item)) is not None
            and abs(field.x-attempt.route.waypoint.x) <= tolerance
            and local(field, position, axis).x > 0
            and (point := self._current_ground_point_for_track(item, timestamp_ns)) is not None
            and point.x > 0
        ]
        if not candidates:
            return None
        # The far estimate sets the lane; optical range changes along it are
        # resolved from the current K0. Tracker IDs are only a tie-breaker.
        target, field, point = min(candidates, key=lambda match: (
            distance(match[1], task.entry_field or attempt.target),
            match[0].track_id != task.entry_track_id))
        attempt.last_target_capture_ns = target.last_seen_timestamp_ns
        grasp_range = (attempt.handoff_range_mm if attempt.phase == "y_drive"
                       else self._near_field_handoff_range_mm())
        if math.hypot(point.x, point.y) <= grasp_range:
            task.entry_track_id, task.entry_field = target.track_id, field
            self._selected_track_id = target.track_id
            task.last_progress_ns = timestamp_ns
            attempt.phase = "handoff"
            self._finish_noncontact()
            return replace(self._begin_near_field_grasp(
                timestamp_ns, handoff_prior=NearFieldHandoffPrior(target.target_class, point, target.track_id)),
                reason="side_grasp_handoff_same_target")

        if attempt.phase != "handoff" or attempt.extended_handoff is not None:
            return None
        task.entry_track_id, task.entry_field = target.track_id, field
        lane_point = local(field, position, axis)
        stand_off = math.sqrt(max(0.0, attempt.handoff_range_mm**2-lane_point.y**2))
        _, _, ymin, ymax = scene.bounds
        margin = scene.field_clearance_mm
        goal_y = advance(position, axis, lane_point.x-stand_off).y
        end = FieldPoint(position.x, _clamp(goal_y, ymin+margin, ymax-margin))
        progress = local(end, position, axis).x
        if (progress <= scene.tolerance_mm
                or scene.travel_blocker(position, end, allow_exit=True) is not None
                or segment_gap_mm(field, position, end) < attempt.target_clearance_mm):
            return None
        attempt.extended_handoff = end
        attempt.drive_distance_m = progress/1000
        attempt.phase = "y_drive"
        attempt.deadline_ns = task.deadline_ns
        return self._side_grasp_wait(timestamp_ns, attempt, "extend_y_to_near_range")

    def _side_handoff_blocker(
        self, timestamp_ns: int, task: GraspTask, plan: NearFieldGraspPlan, heading: float,
        *, remaining_mm: float | None = None,
    ) -> str | None:
        attempt = task.side_grasp
        assert attempt is not None and attempt.route is not None
        if not any(self._member_continues_grasp_entry(member, task, timestamp_ns) for member in plan.members):
            return "handoff_target_changed"
        position = self.estimated_field_position
        if position is None:
            return "handoff_pose_unavailable"
        scene = self._side_grasp_scene(timestamp_ns, attempt.scene)
        forward = plan.forward_distance_mm if remaining_mm is None else remaining_mm
        end = advance(position, heading, forward)
        blocker = scene.travel_blocker(position, end, check_danger=False)
        if blocker is not None:
            return blocker

        # Use the jaw corridor for danger. For the zone boundary use the
        # physical jaw opening, without the detector's lateral allowance.
        c, s = math.cos(plan.alignment_angle_rad), math.sin(plan.alignment_angle_rad)
        corridor = tuple(GroundPoint(c*p.x+s*p.y, -s*p.x+c*p.y) for p in plan.regions[0])
        xmax = max(p.x for p in corridor)-plan.forward_distance_mm+forward
        ymin, ymax = min(p.y for p in corridor), max(p.y for p in corridor)
        assert self._side_grasp_selector is not None
        lateral_pad = self._side_grasp_selector.config.corridor_lateral_margin_mm
        corners = tuple(
            advance(advance(position, heading+math.pi/2, y), heading, x)
            for x, y in ((0.0, ymin+lateral_pad), (xmax, ymin+lateral_pad),
                         (xmax, ymax-lateral_pad), (0.0, ymax-lateral_pad))
        )
        if any(safe_zone_intersection(
                scene.static_map, a, b, scene.safe_zone_margin_mm, observed_zone=scene.observed_zone)
               for a, b in zip(corners, (*corners[1:], corners[0]))):
            return "safe_zone_jaw_sweep"
        padding = self.config.safety_margin_mm
        for point, radius in scene.danger:
            relative = local(point, position, heading)
            x = min(xmax+padding, max(-padding, relative.x))
            y = min(ymax+padding, max(ymin-padding, relative.y))
            if (math.hypot(relative.x-x, relative.y-y) <= radius
                    or segment_gap_mm(point, position, end) <= self.config.robot_footprint_radius_mm+padding+radius):
                return "danger_sweep"
        return None

    def _fit_side_grasp_at_field_edge(
        self, timestamp_ns: int, task: GraspTask, plan: NearFieldGraspPlan, heading: float,
    ) -> NearFieldGraspPlan:
        """Use a slightly shorter stroke if both actual jaw tips can still reach each K0."""
        attempt, selector = task.side_grasp, self._side_grasp_selector
        position = self.estimated_field_position
        assert attempt is not None and selector is not None and position is not None
        forward = math.nextafter(attempt.scene.forward_field_room_mm(position, heading), 0.0)
        shortfall = plan.forward_distance_mm-forward
        if forward <= 0 or shortfall <= 0 or shortfall > self.config.side_grasp_max_field_trim_mm:
            return plan
        left, right = plan.opening_servo_angles_deg
        reach = min(selector.kinematics.left_tip_position(selector.closed_angles[0]-left).x,
                    selector.kinematics.right_tip_position(right-selector.closed_angles[1]).x)
        pose = self._pose_at(plan.capture_timestamp_ns)
        if pose is None or any(
                member.observation.ground_point is None or local(
                    self._field_point_from_pose(pose, member.observation.ground_point),
                    position, heading).x > forward+reach for member in plan.members):
            return plan
        # A zero-angle plan has one axis-aligned corridor. Retract only its
        # front edge so the rolling sweep check uses the same shortened stroke.
        corridor = plan.regions[0]
        front = max(point.x for point in corridor)
        clipped = tuple(GroundPoint(min(point.x, front-shortfall), point.y) for point in corridor)
        return replace(plan, forward_distance_mm=forward, regions=(clipped,))

    def _step_side_grasp(self, timestamp_ns: int) -> MatchDecision:
        task = self._grasp_task
        assert task is not None and task.side_grasp is not None
        attempt = task.side_grasp
        position, heading = self.estimated_field_position, self._latest_heading_rad
        if timestamp_ns >= task.deadline_ns:
            return self._abort_side_grasp(timestamp_ns, "task_deadline")
        if position is None or heading is None or self._latest_cumulative_distance_m is None:
            return self._abort_side_grasp(timestamp_ns, "critical_motion_pose_unavailable")

        scene = self._side_grasp_scene(timestamp_ns, attempt.scene)
        if attempt.phase == "pre_x_backoff":
            command = self._noncontact_motion(
                timestamp_ns, "side_grasp_pre_x_backoff", target=-attempt.pre_x_backoff_m,
                speed=self.config.misgrasp_recheck_speed_m_s, target_heading_rad=attempt.drive_heading_rad,
                stop_on_arrival=True,
            )
            end = advance(position, heading, -max(command.position_error, command.braking_distance)*1000)
            blocker = scene.travel_blocker(position, end, allow_exit=True, retreating=True)
            if (blocker is not None or command.timed_out
                    or command.reason.startswith("critical_motion_feedback_unavailable")):
                return self._abort_side_grasp(timestamp_ns, blocker or command.reason)
            if not command.complete:
                return self._noncontact_decision(timestamp_ns, command)
            self._finish_noncontact()
            attempt.phase = "stop"
            attempt.drive_heading_rad = None
            attempt.deadline_ns = min(
                task.deadline_ns, timestamp_ns+self._near_field_pickup.stationary_wait_timeout_ns)

        if attempt.phase == "stop":
            if self._stationary_motion.stationary_since(timestamp_ns) is None:
                if timestamp_ns >= attempt.deadline_ns:
                    return self._abort_side_grasp(timestamp_ns, "approach_not_stopped")
                return self._side_grasp_wait(timestamp_ns, attempt, "waiting_for_continuous_stationarity")
            route = axis_side_grasp_route(scene, position, attempt.target, attempt.handoff_range_mm)
            for start, end in ((position, route.waypoint), (route.waypoint, route.handoff)):
                blocker = scene.travel_blocker(start, end, allow_exit=True, check_danger=False)
                if blocker is not None:
                    return self._abort_side_grasp(timestamp_ns, f"route:{blocker}")
            if (route.waypoint != position
                    and segment_gap_mm(attempt.target, position, route.waypoint) < attempt.target_clearance_mm):
                # Back straight away while closed to clear the transverse
                # sweep. The approach after this local retreat stays X then Y.
                y_gap = attempt.target.y-position.y
                reverse_gain = math.sin(heading) * (-1.0 if y_gap < 0 else 1.0)
                if y_gap == 0.0:
                    reverse_gain = abs(reverse_gain)
                needed = attempt.target_clearance_mm+scene.tolerance_mm-abs(y_gap)
                if attempt.pre_x_backoff_m != 0.0 or reverse_gain <= needed/attempt.handoff_range_mm:
                    return self._abort_side_grasp(timestamp_ns, "x_target_clearance")
                backup_mm = needed/reverse_gain
                end = advance(position, heading, -backup_mm)
                if (local(attempt.target, position, heading).x <= 0
                        or scene.travel_blocker(position, end, allow_exit=True, retreating=True) is not None):
                    return self._abort_side_grasp(timestamp_ns, "x_target_clearance")
                attempt.pre_x_backoff_m = backup_mm/1000
                attempt.drive_heading_rad = heading
                attempt.phase = "pre_x_backoff"
                return self._side_grasp_wait(timestamp_ns, attempt, f"backoff_to_clear_x_mm={backup_mm:.1f}")
            attempt.route = route
            attempt.phase = "x_turn" if route.waypoint != position else "y_turn"
            attempt.deadline_ns = task.deadline_ns
            attempt.prepared_ns = timestamp_ns
            return self._side_grasp_wait(
                timestamp_ns, attempt, f"commit:waypoint={route.waypoint},handoff={route.handoff},"
                f"field_clearance_mm={scene.field_clearance_mm:g}",
            )

        route = attempt.route
        assert route is not None
        if attempt.phase in {"y_drive", "handoff"}:
            handoff = self._try_side_grasp_handoff(timestamp_ns, task, scene)
            if handoff is not None:
                return handoff
            if attempt.phase == "handoff":
                if timestamp_ns >= attempt.deadline_ns:
                    return self._abort_side_grasp(timestamp_ns, "handoff_geometry_unavailable")
                return self._side_grasp_wait(timestamp_ns, attempt, "waiting_for_target_geometry")

        first = attempt.phase.startswith("x_")
        turning = attempt.phase.endswith("_turn")
        destination = route.waypoint if first else attempt.extended_handoff or route.handoff
        if attempt.drive_heading_rad is None:
            attempt.drive_heading_rad = ((0.0 if destination.x > position.x else math.pi) if first
                else math.copysign(math.pi/2, attempt.target.y-route.waypoint.y))
        desired = attempt.drive_heading_rad
        offset = local(destination, position, desired)
        if turning:
            blocker = scene.travel_blocker(position, destination, allow_exit=True, check_danger=False)
            blocker = blocker or scene.travel_blocker(position, position)
            if blocker is not None:
                return self._abort_side_grasp(timestamp_ns, blocker)
            command = self._noncontact_motion(
                timestamp_ns, f"side_grasp_{attempt.phase}", target=normalize_angle(desired-heading), turn=True,
                speed=min(self._motion_max_angular_rad_s,
                          self.config.green_alignment_max_angular_velocity_rad_s),
            )
        else:
            # Correct cross-track drift toward the existing line. Brake sweep
            # uses measured heading and feedback, including during arrival.
            lookahead_mm = 400.0
            steer = _clamp(math.atan2(offset.y, lookahead_mm), -0.25, 0.25)
            command = self._noncontact_motion(
                timestamp_ns, f"side_grasp_{attempt.phase}", target=attempt.drive_distance_m,
                speed=self.config.limit_far_approach_speed(
                    min(self.config.cluster_approach_speed_m_s, self.config.green_approach_speed_m_s)
                ),
                target_heading_rad=desired, straight_steering_offset_rad=steer, stop_on_arrival=True,
                tolerance=self.config.noncontact_distance_tolerance_m / 2,
            )
            correction_end = advance(position, desired+steer, min(lookahead_mm, max(0.0, command.position_error)*1000))
            brake_end = advance(position, heading, command.braking_distance*1000)
            for end in (destination, correction_end, brake_end):
                if end == position:
                    continue
                blocker = scene.travel_blocker(position, end, allow_exit=True)
                if blocker is not None:
                    return self._abort_side_grasp(timestamp_ns, blocker)
                if first and segment_gap_mm(attempt.target, position, end) < attempt.target_clearance_mm:
                    return self._abort_side_grasp(timestamp_ns, "x_target_clearance")
        if command.timed_out or command.reason.startswith("critical_motion_feedback_unavailable"):
            return self._abort_side_grasp(timestamp_ns, command.reason)
        if not command.complete:
            return self._noncontact_decision(timestamp_ns, command)
        self._finish_noncontact()
        task.last_progress_ns = timestamp_ns
        if turning and offset.x > scene.tolerance_mm:
            attempt.drive_distance_m = offset.x/1000
            attempt.phase = "x_drive" if first else "y_drive"
        elif first:
            attempt.phase = "y_turn"
            attempt.drive_heading_rad = None
        else:
            attempt.phase = "handoff"
            budget_ms = max(self._near_field_no_plan_wait_ms(), self._grasp_observation_window_ms())
            attempt.deadline_ns = min(task.deadline_ns, timestamp_ns+round(budget_ms*1e6))
            return self._step_side_grasp(timestamp_ns)
        return self._side_grasp_wait(timestamp_ns, attempt, "phase_complete")

    def _begin_formal_green_approach(
        self,
        timestamp_ns: int,
        point: GroundPoint,
    ) -> MatchDecision:
        self._green_approach_base_distance_m = self._latest_cumulative_distance_m
        self._green_approach_distance_m = self._near_field_approach_distance_m(point)
        self._green_realign_pending = False
        self._green_realign_done = True
        self.state = MatchState.TRANSPORT_APPROACH_GREEN
        self._action_settle_phase = None
        self._action_settle_until_ns = None
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            "green_aligned_start_imu_approach",
            posture=GripperPosture.TRANSPORT,
        )

    def _step_formal_green_align(self, timestamp_ns: int) -> MatchDecision:
        """Track the target heading continuously until forward approach is possible."""

        target = self._selected_target()
        point = None if target is None else self._selected_green_point(timestamp_ns)
        if (point is None and target is None and self._selected_track_id is None
                and self._grasp_task is None and self._green_reference is not None):
            # This fallback serves pure-logic callers that seed a reference
            # directly.  Production match always has a selected tracker target.
            point = self._green_reference
        if point is None:
            return self._hold_or_restart_green_target(timestamp_ns)
        if target is not None:
            self._remember_outside_zone_target(target)
        range_mm = math.hypot(point.x, point.y)
        if self._near_field_pickup is not None and range_mm <= self._near_field_handoff_range_mm():
            return self._begin_near_field_grasp(
                timestamp_ns,
                handoff_prior=self._selected_handoff_prior(timestamp_ns),
            )
        if target is not None and range_mm > self._near_field_handoff_range_mm():
            detour = self._maybe_begin_side_grasp(timestamp_ns, target, point)
            if detour is not None:
                return detour
        if target is not None and not self._green_path_is_clear_at_now(point, timestamp_ns):
            if self._dynamic_breakup_enabled and not self._candidate_path_blocked(point, breakup=False):
                return self._enter_breakup_only_search(timestamp_ns)
            self._selected_track_id = None
            self._selected_green_ground = None
            self._begin_cluster_search()
            self.state = MatchState.SEARCH_CLUSTER
            return self._decision(
                timestamp_ns,
                0.0,
                self._cluster_search_angular_velocity_rad_s,
                "green_current_path_blocked_restart_search",
                posture=GripperPosture.CLOSED,
            )
        current_heading = self._latest_heading_rad
        if current_heading is None:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_alignment_waiting_for_imu_heading",
                posture=GripperPosture.TRANSPORT,
            )
        target_heading = self._formal_green_target_heading(timestamp_ns, point)
        if target_heading is None:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_alignment_waiting_for_pose_history",
                posture=GripperPosture.TRANSPORT,
            )
        self._green_align_lost_since_ns = None
        self._green_reference = point
        self._green_reference_heading_rad = target_heading
        self._green_reference_distance_m = max(
            0.0,
            (range_mm - self._near_field_handoff_range_mm()) / 1000.0,
        )
        heading_error = normalize_angle(target_heading - current_heading)
        alignment_tolerance_mm = self._active_target_alignment_tolerance_mm()
        tolerance_rad = math.atan2(
            alignment_tolerance_mm,
            max(range_mm, 1e-6),
        )
        feedback = self._noncontact_feedback(timestamp_ns, 0.0)
        measured_angular = feedback.angular_velocity_rad_s or 0.0
        profile = self._motion_profile
        response_s = (
            (feedback.telemetry_age_s or 0.0) + profile.command_wait_s + profile.execution_response_s
        )
        braking_arc = measured_angular * (
            response_s + abs(measured_angular) / (2.0 * profile.angular_deceleration_rad_s2)
        )
        predicted_error = normalize_angle(heading_error - braking_arc)
        if abs(heading_error) <= tolerance_rad and abs(predicted_error) <= tolerance_rad:
            return self._begin_formal_green_approach(timestamp_ns, point)

        if self._green_alignment_started_ns is None:
            self._green_alignment_started_ns = timestamp_ns
        deadline_ns = self._green_alignment_started_ns + round(self.config.green_alignment_timeout_ms * 1e6)
        if timestamp_ns >= deadline_ns:
            return self._return_to_near_field_search(timestamp_ns, "green_alignment_timeout")
        angular = alignment_angular_velocity_rad_s(
            heading_error, measured_angular,
            tolerance_rad=tolerance_rad,
            max_rad_s=self.config.green_alignment_max_angular_velocity_rad_s,
            min_rad_s=2.0 * self.config.green_alignment_min_wheel_velocity_m_s / self._motion_wheel_track_m,
            gain_s_inv=min(self.config.green_alignment_kp_rad_s, 0.5 / response_s),
            deceleration_rad_s2=profile.angular_deceleration_rad_s2,
            response_delay_s=response_s,
        )
        reason = "green_alignment_imu_closed_loop"
        if angular == 0.0:
            capture_ns = self._green_geometry_capture_ns
            perception = self._latest_perception
            reason = (
                "green_alignment_shedding_rotation:"
                f"error_rad={heading_error:.4f},landing_error_rad={predicted_error:.4f},"
                f"capture_age_ms={None if capture_ns is None else (timestamp_ns - capture_ns) / 1e6},"
                f"preparation_age_ms={None if perception is None else (timestamp_ns - perception.result_timestamp_ns) / 1e6},"
                f"stationary_since_ns={feedback.stationary_since_ns},confirmation=0/1,deadline_ns={deadline_ns}"
            )
        return self._decision(
            timestamp_ns,
            0.0,
            angular,
            reason,
            posture=GripperPosture.TRANSPORT,
            min_wheel_velocity_m_s=0.0,
        )

    def _step_formal_green_approach(
        self,
        timestamp_ns: int,
        cumulative_distance_m: float | None,
    ) -> MatchDecision:
        if cumulative_distance_m is None:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_approach_waiting_for_odometry",
                posture=GripperPosture.TRANSPORT,
            )
        target = self._selected_target()
        point = None if target is None else self._selected_green_point(
            timestamp_ns, allow_cached_geometry=True,
        )
        if self._candidate_in_safe_zone(target):
            return self._start_path_reselection(
                timestamp_ns, posture=GripperPosture.CLOSED,
                reason="approach_target_in_safe_zone_reselect",
            )
        if (point is None and self._green_geometry_deadline_ns is not None
                and timestamp_ns > self._green_geometry_deadline_ns):
            return self._return_to_near_field_search(timestamp_ns, "target_geometry_lost")
        if point is None and self._selected_track_id is not None:
            # 正常远场接近以及补夹都只在当前目标真正失鲜/消失后接管
            # 其它候选；补夹一旦选定目标仍在，就不能被旁边新出现的目标替换。
            lost_since = self._green_align_lost_since_ns
            if lost_since is None or timestamp_ns - lost_since < self._green_align_hold_ns:
                return self._hold_or_restart_green_target(timestamp_ns)
            target_missing = (
                self._greedy_selected_target_missing(timestamp_ns)
                if self._greedy_active
                else True
            )
            if not target_missing:
                return self._hold_or_restart_green_target(timestamp_ns)
            alternative = self._find_approach_seed(
                timestamp_ns,
                minimum_last_seen_ns=(
                    self._greedy_started_ns if self._greedy_active else None
                ),
                prefer_nearest=self._greedy_active,
            )
            if (alternative is not None
                    and self._current_ground_point_for_track(alternative, timestamp_ns) is not None):
                self._near_field_handoff_prior = None
                return self._begin_green_transport(timestamp_ns, alternative, group_preview=True)
            return self._hold_or_restart_green_target(timestamp_ns)
        if (point is None and target is None and self._selected_track_id is None
                and self._grasp_task is None and self._green_reference is not None):
            if self._greedy_active:
                return self._hold_or_restart_green_target(timestamp_ns)
            point = self._green_reference
            if self._green_approach_base_distance_m is not None and self._green_approach_distance_m is not None:
                if cumulative_distance_m is not None and cumulative_distance_m - self._green_approach_base_distance_m >= self._green_approach_distance_m - 1e-9:
                    return self._begin_near_field_grasp(timestamp_ns)
        if point is None:
            return self._hold_or_restart_green_target(timestamp_ns)
        if target is None or target.ground_point is not None:
            self._green_align_lost_since_ns = None
        if target is not None and not self._green_path_is_clear_at_now(point, timestamp_ns):
            detour = self._maybe_begin_side_grasp(timestamp_ns, target, point)
            if detour is not None:
                return detour
            if self._dynamic_breakup_enabled and not self._candidate_path_blocked(point, breakup=False):
                return self._enter_breakup_only_search(timestamp_ns)
            return self._start_path_reselection(
                timestamp_ns,
                posture=GripperPosture.TRANSPORT,
                reason="green_current_path_blocked_restart_search",
            )
        if target is not None:
            self._remember_outside_zone_target(target)
        range_mm = math.hypot(point.x, point.y)
        remaining_m = self._near_field_approach_distance_m(point)
        if target is not None:
            self._green_approach_distance_m = remaining_m
            self._green_approach_base_distance_m = cumulative_distance_m
        if range_mm <= self._near_field_handoff_range_mm():
            return self._begin_near_field_grasp(
                timestamp_ns,
                handoff_prior=self._selected_handoff_prior(timestamp_ns),
            )
        target_heading = self._formal_green_target_heading(timestamp_ns, point)
        if target_heading is None or self._latest_heading_rad is None:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_approach_waiting_for_pose_history",
                posture=GripperPosture.TRANSPORT,
            )
        heading_error = normalize_angle(target_heading - self._latest_heading_rad)
        angular = _clamp(
            self.config.green_alignment_kp_rad_s * heading_error,
            -self.config.green_alignment_max_angular_velocity_rad_s,
            self.config.green_alignment_max_angular_velocity_rad_s,
        )
        speed = approach_speed_m_s(
                remaining_m,
                self.config.green_approach_speed_m_s,
                self.config.pickup_cruise_speed_scale,
                self._near_field_pickup.deceleration_m_s2,
                precision_approach=True,
                terminal_speed_gain_s_inv=(
                    self.config.pickup_terminal_speed_gain_s_inv
                ),
            )
        speed = self.config.limit_far_approach_speed(speed)
        # Leave 20% of center speed on the inner wheel, so the driver's minimum
        # speed cannot turn a low-speed approach into an opposite-wheel pivot.
        curvature_bound = 1.6 * speed / self._motion_wheel_track_m
        angular = _clamp(angular, -curvature_bound, curvature_bound)
        geometry_capture_ns = self._green_geometry_capture_ns
        cached_geometry = target is not None and target.ground_point is None
        reason = "approach_green_with_capture_pose_alignment"
        if cached_geometry and geometry_capture_ns is not None:
            reason = (
                "approach_green_with_recent_geometry:"
                f"capture_age_ms={(timestamp_ns - geometry_capture_ns) / 1e6:.1f},"
                f"deadline_ns={self._green_geometry_deadline_ns}"
            )
        return self._decision(
            timestamp_ns,
            speed,
            angular,
            reason,
            posture=GripperPosture.TRANSPORT,
        )

    def _step_align_green(self, timestamp_ns: int) -> MatchDecision:
        """正式流程直接对准当前目标，独立旧入口仍使用参考帧流程。"""

        if self._near_field_pickup is not None:
            return self._step_formal_green_align(timestamp_ns)
        return self._align_green_legacy(timestamp_ns)

    def _align_green_legacy(self, timestamp_ns: int) -> MatchDecision:
        """无近场序列时的历史对准路径。

        变体的蓝色运输在真机验证过这条路径，因此保留为可显式调用的方法，
        而不是让它被 ``_step_formal_green_align`` 静默替换。
        """

        settling = self._consume_action_settle(
            timestamp_ns,
            "green_reference",
            posture=GripperPosture.TRANSPORT,
            reason="green_waiting_before_reference_collection",
        )
        if settling is not None:
            return settling
        settling = self._consume_action_settle(
            timestamp_ns,
            "green_realign",
            posture=GripperPosture.TRANSPORT,
            reason="green_waiting_after_near_standoff",
        )
        if settling is not None:
            return settling
        settling = self._consume_action_settle(
            timestamp_ns,
            "green_preclose_realign",
            posture=GripperPosture.TRANSPORT,
            reason="green_waiting_before_preclose_realign",
        )
        if settling is not None:
            return settling

        if self._green_reference is None:
            self._reset_green_alignment_gate()

        # 目标已经在近场时，直接把同一目标交给近场唯一确认窗口。
        # 不再先做远场十帧均值，再重复一次近场旋转/收集。
        if self._near_field_pickup is not None:
            target_point = self._selected_green_point(timestamp_ns)
            if (
                target_point is not None
                and math.hypot(target_point.x, target_point.y)
                <= self._near_field_handoff_range_mm()
            ):
                return self._begin_near_field_grasp(
                    timestamp_ns,
                    handoff_prior=self._selected_handoff_prior(timestamp_ns),
                )

        if (
            self._near_field_pickup is not None
            and self._green_reference is not None
            and math.hypot(
                self._green_reference.x,
                self._green_reference.y,
            ) <= self._near_field_handoff_range_mm()
        ):
            return self._begin_near_field_grasp(
                timestamp_ns,
                handoff_prior=self._selected_handoff_prior(timestamp_ns),
            )

        if self._green_reference is None:
            target = self._selected_target()
            target_point = self._selected_green_point(timestamp_ns)
            if target is None or target_point is None:
                return self._hold_or_restart_green_target(timestamp_ns)
            if (
                target.last_seen_timestamp_ns
                != self._green_reference_last_seen_ns
            ):
                self._green_reference_samples.append(target_point)
                self._green_reference_last_seen_ns = (
                    target.last_seen_timestamp_ns
                )
            # 主跟踪器已经确认身份；正式近场还会复核，不重复停车等十帧。
            required_samples = 1 if self._near_field_pickup is not None else 10
            if len(self._green_reference_samples) < required_samples:
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "green_collecting_10_point_reference",
                    posture=GripperPosture.TRANSPORT,
                )
            self._green_reference = GroundPoint(
                sum(point.x for point in self._green_reference_samples)
                / len(self._green_reference_samples),
                sum(point.y for point in self._green_reference_samples)
                / len(self._green_reference_samples),
            )
            if self._latest_heading_rad is None:
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "green_reference_waiting_for_heading",
                    posture=GripperPosture.TRANSPORT,
                )
            reference_range_mm = math.hypot(
                self._green_reference.x,
                self._green_reference.y,
            )
            if (
                self._near_field_pickup is not None
                and reference_range_mm <= self._near_field_handoff_range_mm()
            ):
                return self._begin_near_field_grasp(
                    timestamp_ns,
                    handoff_prior=self._selected_handoff_prior(timestamp_ns),
                )
            path_clear = self._green_path_is_clear_for_point(target, self._green_reference, timestamp_ns, allow_behind=self._green_preclose_realign_active)
            singleton_clear = (
                self._green_preclose_realign_active
                or self._near_field_group_preview
                or not self._opportunistic_single_green
                or self._opportunistic_single_green_is_clear(
                    target,
                    timestamp_ns,
                    reference=self._green_reference,
                )
            )
            if not path_clear or not singleton_clear:
                safe_zone_blocked = self._candidate_path_blocked(
                    self._green_reference,
                    breakup=False,
                )
                if safe_zone_blocked:
                    return self._start_path_reselection(
                        timestamp_ns,
                        posture=GripperPosture.TRANSPORT,
                        reason="target_path_intersects_safe_zone_stop_and_reselect",
                    )
                self._selected_track_id = None
                self._selected_green_ground = None
                self._begin_cluster_search()
                self.state = MatchState.SEARCH_CLUSTER
                return self._decision(
                    timestamp_ns,
                    0.0,
                    self._cluster_search_angular_velocity_rad_s,
                    (
                        "green_reference_path_blocked_restart_breakup_search"
                        if not path_clear
                        else "green_reference_not_singleton_restart_breakup_search"
                    ),
                )
            self._selected_green_ground = self._green_reference
            self._green_reference_heading_rad = normalize_angle(
                self._latest_heading_rad
                + math.atan2(
                    self._green_reference.y,
                    self._green_reference.x,
                )
            )
            near_realign_standoff_mm = (
                self._near_field_handoff_range_mm()
                if self._near_field_pickup is not None
                else self.config.opportunistic_single_green_realign_standoff_mm
            )
            # 二次对准适用于所有绿色目标；opportunistic 标志只控制
            # 搜索态的单物块净空门禁，不应决定目标距离校正是否生效。
            if (
                not self._green_realign_done
                and reference_range_mm > near_realign_standoff_mm
            ):
                self._green_realign_pending = True
                approach_standoff_mm = near_realign_standoff_mm
            else:
                self._green_realign_pending = False
                self._green_realign_done = True
                approach_standoff_mm = (
                    self.config.green_grab_offset_mm
                    if self._near_field_pickup is None
                    else self._near_field_handoff_range_mm()
                )
            self._green_reference_distance_m = max(
                0.0,
                (reference_range_mm - approach_standoff_mm) / 1000.0,
            )
        if (
            self._green_reference is None
            or self._green_reference_heading_rad is None
            or self._green_reference_distance_m is None
            or self._latest_heading_rad is None
        ):
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_reference_waiting_for_heading",
                posture=GripperPosture.TRANSPORT,
            )
        if self._green_alignment_started_ns is None:
            self._green_alignment_started_ns = timestamp_ns
        elif (
            timestamp_ns - self._green_alignment_started_ns
            >= round(self.config.green_alignment_timeout_ms * 1_000_000)
        ):
            self._selected_track_id = None
            self._selected_green_ground = None
            self._begin_cluster_search()
            self.state = MatchState.SEARCH_CLUSTER
            return self._decision(
                timestamp_ns,
                0.0,
                self._cluster_search_angular_velocity_rad_s,
                "green_alignment_timeout_restart_search",
                posture=GripperPosture.TRANSPORT,
            )
        self._green_align_lost_since_ns = None
        heading_error = normalize_angle(
            self._green_reference_heading_rad
            - self._latest_heading_rad
        )
        reference_range_mm = math.hypot(
            self._green_reference.x,
            self._green_reference.y,
        )
        alignment_tolerance_mm = self._active_target_alignment_tolerance_mm()
        heading_tolerance = math.atan2(
            alignment_tolerance_mm,
            max(reference_range_mm, 1e-6),
        )
        hysteresis_tolerance = math.atan2(
            alignment_tolerance_mm
            + self.config.green_alignment_hysteresis_mm,
            max(reference_range_mm, 1e-6),
        )
        error_abs = abs(heading_error)
        frame_sequence = self._last_tracker_frame_sequence
        new_frame = (
            frame_sequence is not None
            and frame_sequence != self._green_alignment_last_frame_sequence
        )
        within_tolerance = error_abs <= heading_tolerance
        within_hysteresis = error_abs <= hysteresis_tolerance
        if new_frame:
            if within_tolerance or (
                self._green_alignment_stable_count > 0
                and within_hysteresis
            ):
                self._green_alignment_stable_count += 1
            else:
                self._green_alignment_stable_count = 0
            self._green_alignment_last_frame_sequence = frame_sequence
        if (
            self._green_alignment_stable_count
            >= self.config.green_alignment_stable_frames
        ):
            self.state = MatchState.TRANSPORT_APPROACH_GREEN
            self._green_approach_base_distance_m = None
            self._green_approach_distance_m = max(
                0.0,
                self._green_reference_distance_m,
            )
            self._begin_action_settle(
                timestamp_ns,
                "green_before_approach",
            )
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_aligned_y_zero_start_approach",
                posture=GripperPosture.TRANSPORT,
            )
        if within_tolerance or (
            self._green_alignment_stable_count > 0 and within_hysteresis
        ):
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_alignment_stabilizing",
                posture=GripperPosture.TRANSPORT,
            )
        if not within_hysteresis:
            self._green_alignment_stable_count = 0
        return self._decision(
            timestamp_ns,
            0.0,
            _clamp(
                self.config.green_alignment_kp_rad_s * heading_error,
                -self.config.green_alignment_max_angular_velocity_rad_s,
                self.config.green_alignment_max_angular_velocity_rad_s,
            ),
            "align_green_relative_y_to_zero",
            posture=GripperPosture.TRANSPORT,
            min_wheel_velocity_m_s=(
                self.config.green_alignment_min_wheel_velocity_m_s
            ),
        )

    def _near_field_handoff_range_mm(self) -> float:
        config = self._near_field_grasp_config
        return (
            450.0
            if config is None
            else float(config.max_range_mm)
        )

    def _near_field_approach_distance_m(self, point: GroundPoint) -> float:
        return max(0.0, math.hypot(point.x, point.y) - self._near_field_handoff_range_mm()) / 1000.0

    def _selected_handoff_prior(
        self,
        timestamp_ns: int,
    ) -> NearFieldHandoffPrior | None:
        """把当前远场已选目标压缩为近场决策使用的静态先验。"""

        target = self._selected_target()
        if (
            target is None
            or not self._target_is_fresh(target, timestamp_ns)
            or not self._selected_green_is_usable(target)
            or self._candidate_in_safe_zone(target)
            or target.ground_point is None
            or (
                self._needs_first_green
                and target.target_class is not TargetClass.GREEN_SUPPLY
            )
        ):
            return None
        point = self._current_ground_point_for_track(target, timestamp_ns)
        if point is None:
            return None
        return NearFieldHandoffPrior(
            target.target_class,
            point,
            target.track_id,
        )

    def _begin_near_field_grasp(
        self,
        timestamp_ns: int,
        *,
        handoff_prior: NearFieldHandoffPrior | None = None,
    ) -> MatchDecision:
        """在绿色目标进入近场后开启一次独立的近场选组会话。"""

        assert self._near_field_pickup is not None
        if handoff_prior is not None and not isinstance(
            handoff_prior, NearFieldHandoffPrior
        ):
            raise TypeError(
                "handoff_prior must be a NearFieldHandoffPrior or None."
            )
        if (self.state in {MatchState.TRANSPORT_ALIGN_GREEN, MatchState.TRANSPORT_APPROACH_GREEN}
                and (self._selected_track_id is not None or self._grasp_task is not None)):
            # 远场入口始终使用同一目标的当前 K0。空 prior、旧 prior 和
            # 缺 K0 的缓存终点不能把生产任务转进零速近场等待。
            handoff_prior = self._selected_handoff_prior(timestamp_ns)
            if handoff_prior is None:
                return self._hold_or_restart_green_target(timestamp_ns)
        if (handoff_prior is not None
                and math.hypot(handoff_prior.ground_point.x, handoff_prior.ground_point.y)
                    > self._near_field_handoff_range_mm()):
            target = next((item for item in self._tracker.tracks
                           if item.track_id == handoff_prior.source_track_id
                           and item.target_class is handoff_prior.target_class), None)
            if target is not None:
                point = self._current_ground_point_for_track(target, timestamp_ns)
                if (point is not None and not self._candidate_path_blocked(point, breakup=False)
                        and self._green_path_is_clear_at_now(point, timestamp_ns)):
                    decision = self._begin_green_transport(timestamp_ns, target, group_preview=True)
                    self.state = MatchState.TRANSPORT_APPROACH_GREEN
                    return replace(decision, state=self.state, reason="far_target_continue_checked_approach")
            return self._return_to_near_field_search(timestamp_ns, "far_target_approach_blocked")
        if self._grasp_task is None and handoff_prior is not None:
            self._adopt_grasp_task(
                timestamp_ns, track_id=handoff_prior.source_track_id,
                target_class=handoff_prior.target_class, point=handoff_prior.ground_point,
                field=self._field_point_from_ground(handoff_prior.ground_point),
            )
        task = self._grasp_task
        if task is not None:
            task.outside_zone_grasp = False
            task.outside_zone_handoff = (
                self._field_point_from_ground(handoff_prior.ground_point)
                if task.side_grasp is None and handoff_prior is not None and task.outside_zone_track_id is not None
                and handoff_prior.source_track_id == task.outside_zone_track_id
                else None
            )
        self._greedy_scan_last_ns = None
        self._near_field_session_id += 1
        self._near_field_pickup.reset()
        self._near_field_handoff_prior = handoff_prior
        self._near_field_last_failure_diagnostic = None
        if not self._greedy_active:
            self._transport_target_classes = ()
            self._supply_cargo_peak.reset()
            self._edge_grasp_delivery_committed = False
            self._delivery_route_locked = False
            self._cargo_capture_floor_ns = None
        self._selected_track_id = None
        self._selected_green_ground = None
        self._green_reference_samples = []
        self._green_reference_last_seen_ns = None
        self._green_reference = None
        self._green_reference_heading_rad = None
        self._green_reference_distance_m = None
        self._reset_green_alignment_gate()
        self._green_approach_base_distance_m = None
        self._green_approach_distance_m = None
        self._green_preclose_consumed_track_ids.clear()
        self._green_preclose_carried_count = 0
        self._green_preclose_realign_active = False
        self._green_preclose_frame_floor = None
        self._green_preclose_recheck_started_ns = None
        self._near_field_group_preview = False
        self._breakup_only = False
        # 新会话重新推导结论；上一次解团的冻结计划不能跨会话沿用。
        self._breakup_frozen_plan = None
        self._near_field_route = GraspRoute.DECIDING
        # 窗口计时在停车后的 observation window 打开时才开始。
        self._near_field_confirmation_started_ns = None
        self._near_field_no_plan_budget_ms = None
        self._near_field_stop_deadline_ns = timestamp_ns + self._near_field_pickup.stationary_wait_timeout_ns
        self._near_field_route_rejections = ()
        self._near_field_route_elapsed_ms = 0.0
        self._near_field_route_candidate_count = 0
        self.state = MatchState.TRANSPORT_NEAR_FIELD_GRASP
        # 停稳由编码器/IMU维护；固定零速计时不提供额外证据。
        self._action_settle_phase = None
        self._action_settle_until_ns = None
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            "green_near_field_handoff_started",
            posture=GripperPosture.CLOSED,
            soft_brake=True,
        )

    def _plan_grasps_outside_zone_target(self, plan: NearFieldGraspPlan) -> bool:
        task = self._grasp_task
        if (self.state is not MatchState.TRANSPORT_NEAR_FIELD_GRASP
                or task is None or task.outside_zone_handoff is None):
            return False
        pose = self._pose_at(plan.capture_timestamp_ns)
        if pose is None:
            return False
        handoff = task.outside_zone_handoff
        for member in plan.members:
            point = member.observation.ground_point
            if member.handoff_matched and point is not None:
                field = self._field_point_from_pose(pose, point)
                if math.hypot(field.x - handoff.x, field.y - handoff.y) <= self._same_target_identity_tolerance_mm():
                    return True
        return False

    def _near_field_path_clear(
        self,
        plan: NearFieldGraspPlan,
        heading_rad: float | None,
    ) -> bool | None:
        """检查冻结近场计划的完整前进行程是否仍在场内且避开双方安全区。"""

        position = self.estimated_field_position
        if position is None or heading_rad is None:
            return None
        plan_heading = normalize_angle(heading_rad + plan.alignment_angle_rad)
        task = self._grasp_task
        if (self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
                and task is not None and task.side_grasp is not None):
            assert self._last_timestamp_ns is not None
            return self._side_handoff_blocker(self._last_timestamp_ns, task, plan, plan_heading) is None
        distance_m = plan.forward_distance_mm / 1000.0
        return self._near_field_segment_clear(plan_heading, distance_m, grasping=True,
            check_safe_zone=not self._plan_grasps_outside_zone_target(plan))

    def _observed_grasp_path_blocked(self, timestamp_ns: int, heading: float, forward_mm: float,
                                     *, allow_partial_exemption: bool = False) -> bool:
        zone = self._observed_grasp_zone(self._latest_perception, timestamp_ns)
        start = self.estimated_field_position
        if zone is None or start is None or (allow_partial_exemption and zone.entrance is None):
            return False
        extension_mm = self.config.grasp_observed_safe_zone_forward_extension_mm
        end = self._field_point_along_heading(forward_mm + extension_mm, heading)
        assert end is not None
        return zone.intersects(start, end, self.config.grasp_observed_safe_zone_margin_mm)

    def _opening_retreat_path_clear(self, distance_m: float) -> bool | None:
        """后退只检查车体路径的场界与安全区，不以物块阻挡退离。"""
        if self._latest_heading_rad is None:
            return None
        return self._near_field_segment_clear(
            normalize_angle(self._latest_heading_rad + math.pi), distance_m, grasping=True)

    def _preparation_with_current_alignment(
        self,
        preparation: GraspPreparation | None,
        timestamp_ns: int,
    ) -> tuple[GraspPreparation | None, bool]:
        """Express a delayed plan angle relative to the current IMU heading.

        The plan's opening geometry remains tied to its capture frame and is
        still age/stop validated before opening.  Only the remaining heading
        error is updated from the recorded capture pose, so a delayed result
        cannot command the old visual angle after the vehicle has moved.
        """

        if preparation is None or preparation.selection.plan is None:
            return preparation, False
        plan = preparation.selection.plan
        if abs(plan.alignment_angle_rad) <= 1e-9:
            return preparation, True
        capture_pose = self._pose_at(plan.capture_timestamp_ns)
        current_pose = self._pose_at(timestamp_ns)
        if capture_pose is None or current_pose is None:
            return preparation, False
        remaining = normalize_angle(
            capture_pose.heading_rad
            + plan.alignment_angle_rad
            - current_pose.heading_rad
        )
        updated_plan = replace(plan, alignment_angle_rad=remaining)
        updated_selection = replace(preparation.selection, plan=updated_plan)
        return replace(preparation, selection=updated_selection), True

    def _near_field_segment_clear(
        self,
        heading_rad: float,
        distance_m: float,
        *, grasping: bool = False,
        allow_safe_zone_exit: bool = False,
        check_safe_zone: bool = True,
    ) -> bool | None:
        path = self._near_field_static_path(
            heading_rad, distance_m, grasping=grasping, check_safe_zone=check_safe_zone)
        if path is None or path.safe_zone is None:
            return None
        if path.safe_zone and allow_safe_zone_exit:
            position = self.estimated_field_position
            end = self._field_point_along_heading(distance_m * 1000, heading_rad)
            return not path.field_boundary and relocation_segment_clear(
                self._breakup_static_map, position, end, self._physical_field_bounds(),
                self.config.grasp_field_clearance_mm if grasping else self._robot_path_clearance_mm(),
                zone_margin_mm=(self.config.grasp_safe_zone_margin_mm if grasping
                                else self._safe_zone_path_margin_mm),
                observed_zone=self._complete_observed_grasp_zone(),
            )
        return path.clear

    def _near_field_static_path(
        self, heading_rad: float, distance_m: float, *, grasping: bool,
        check_safe_zone: bool = True,
    ) -> StaticPathCheck | None:
        position = self.estimated_field_position
        if position is None or not math.isfinite(distance_m) or distance_m < 0.0:
            return None
        end = self._field_point_along_heading(distance_m * 1000, heading_rad)
        assert end is not None
        return check_static_path(
            self._breakup_static_map, position, end, self._physical_field_bounds(),
            self.config.grasp_field_clearance_mm if grasping else self._robot_path_clearance_mm(),
            self.config.grasp_safe_zone_margin_mm if grasping else self._safe_zone_path_margin_mm,
            observed_zone=self._complete_observed_grasp_zone(),
            check_safe_zone=check_safe_zone,
        )

    @property
    def carried_target_classes(self) -> tuple[TargetClass, ...]:
        """Load currently tracked by match, including pending pickup estimates."""
        return self._transport_target_classes

    @property
    def carried_target_count(self) -> int:
        """本趟载荷数，使用闭爪已确认库存或同趟的有效载荷观测。"""
        return len(self.carried_target_classes)

    def _cargo_is_legal(self) -> bool:
        cargo = self._transport_target_classes
        if not self.config.grasp_load_violation_checks_enabled:
            return bool(cargo) and TargetClass.BLUE_DANGER not in cargo
        if self._needs_first_green:
            return cargo == (TargetClass.GREEN_SUPPLY,)
        return cargo == (TargetClass.ORANGE_INJURED,) or (
            1 <= len(cargo) <= self._supply_capacity()
            and all(c in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE} for c in cargo)
        )

    def _observe_supply_entries(self, observation: NearCameraObservation, now_ns: int) -> None:
        if not self.config.near_supply_inventory_enabled:
            return
        window = self._supply_entries
        max_gap_ns = round(self.config.green_max_age_ms * 1e6)
        if window is None or now_ns - observation.captured_timestamp_ns > max_gap_ns:
            return
        closed_floor = self._near_gripper_closed_floor_ns
        if closed_floor is None or observation.captured_timestamp_ns < closed_floor:
            window.observe(observation, max_gap_ns)
        elif window.close_command_ns is not None:
            effective = self._near_cargo_observation()
            assert effective is not None
            cargo = observe_near_cargo(effective)
            if not cargo.present_classes.issubset(SUPPLIES):
                window.closed_hits = 0
                if any(t.inside_closed_gripper and t.appearance_class not in SUPPLIES for t in cargo.targets):
                    self._supply_entries = None
                return
            before = window.frozen
            capacity = None
            if self.config.grasp_load_violation_checks_enabled:
                capacity = 1 if self._needs_first_green else self._supply_capacity()
            confirmed = self._uses_supply_votes(observation)
            if confirmed and (not cargo.present_classes or self._confirmed_supply_frame(
                    observation, now_ns, floor_ns=closed_floor, enclosed=True) is None):
                return
            window.reconcile(observation, cargo, closed_floor, max_gap_ns, capacity, confirmed=confirmed)
            if window.frozen and not before:
                self._supply_cargo_peak.reset()

    def _record_supply_overload_gripper_command(self, timestamp_ns: int, closed: bool,
                                              angles: tuple[float, float] | None, linear_m_s: float) -> None:
        if not (self.config.supply_entry_overload_enabled and self.config.grasp_load_violation_checks_enabled):
            return
        window = self._supply_overload
        if closed:
            if window is not None and window.near.close_command_ns is None:
                window.near.close_command_ns = timestamp_ns
            return
        pickup = self._near_field_pickup
        gathering = (self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP and pickup is not None
                     and pickup.state in {GripperWidthPickupState.OPENING, GripperWidthPickupState.FORWARD,
                                          GripperWidthPickupState.STOPPING})
        releasing = (self.state is MatchState.NEAR_CARGO_ADJUST
                     or (window is not None and self._misgrasp_recheck_phase != "idle"))
        if not (gathering or releasing):
            return
        if window is None or window.near.close_command_ns is not None:
            near = SupplyEntryWindow(timestamp_ns, (), retain_entries=True)
            window = self._supply_overload = SupplyOverloadCount(
                near, 0 if window is None else window.count,
                prior_closed_counts=(0, 0) if window is None else window.confirmed_closed_counts)
        if releasing and linear_m_s < 0 and window.near.exit_motion_ns is None:
            window.near.exit_motion_ns = timestamp_ns
        if linear_m_s > 0 and angles is not None and pickup is not None and window.forward_ns is None:
            jaws = GripperKinematics(max_inward_angle_deg=pickup.max_inward_angle_deg)
            window.mouth = (jaws.left_tip_position(pickup.closed_angles[0] - angles[0]),
                            jaws.right_tip_position(angles[1] - pickup.closed_angles[1]))
            window.pivot_x_mm = jaws.pivot_x_mm
            window.forward_ns = max(timestamp_ns, window.near.opened_ns + pickup.travel_ns)

    def _observe_supply_overload(self, timestamp_ns: int, perception: PerceptionSnapshot | None) -> None:
        window = self._supply_overload
        pickup = self._near_field_pickup
        if (window is None or self._delivery_cargo_checks_paused()
                or (self.state is MatchState.MISGRASP_OPEN and self._misgrasp_recheck_phase == "idle")):
            return
        max_gap_ns = round(self.config.green_max_age_ms * 1e6)
        if window.mouth is not None and pickup is not None:
            self._observe_far_supply_entries(window, pickup, perception, timestamp_ns, max_gap_ns)
        observation = self._latest_near_observation
        if (observation is None or observation.safe_zone_border_visible
                or timestamp_ns - observation.captured_timestamp_ns > max_gap_ns):
            return
        capture = observation.captured_timestamp_ns
        if window.near.close_command_ns is None or capture < window.near.close_command_ns:
            window.near.observe(observation, max_gap_ns)
            return
        floor = self._near_gripper_closed_floor_ns
        if floor is not None and capture >= floor and capture > window.last_closed_capture_ns:
            window.last_closed_capture_ns = capture
            # Current result must already be fresh. Compare the preceding
            # frames to its capture time, without charging inference delay twice.
            if (self._uses_supply_votes(observation)
                    and self._confirmed_supply_frame(observation, timestamp_ns, floor_ns=floor,
                        max_age_ns=max_gap_ns + timestamp_ns - capture) is not None):
                window.observe_closed(observation)

    def _observe_far_supply_entries(self, window: SupplyOverloadCount, pickup: GripperWidthPickupSequence,
                                    perception: PerceptionSnapshot | None, timestamp_ns: int,
                                    max_gap_ns: int) -> None:
        if perception is None or not self._fresh_perception(perception, timestamp_ns):
            return
        capture = perception.capture_timestamp_ns
        tracks = self._preview_target_history.get((perception.frame_sequence, capture), ())
        if (window.forward_ns is None or capture < window.forward_ns or capture <= window.far_capture_ns
                or (window.near.close_command_ns is not None and capture >= window.near.close_command_ns)):
            return
        pose = self._pose_at(capture)
        if pose is None:
            return
        radii = {kind: physical_radii(pickup.target_geometry.geometry_for(kind))[1] for kind in SUPPLIES}
        classes = {item.box: item.model_target_class for item in perception.observations}
        points = []
        for track in tracks:
            kind = classes.get(track.box)
            if track.last_seen_timestamp_ns == capture and track.ground_point is not None and kind in radii:
                points.append((track.track_id, track.ground_point, radii[kind]))
        window.observe_far(capture, pose.cumulative_distance_m, tuple(points), max_gap_ns)

    def _supply_overload_reason(self, timestamp_ns: int, *, handing_off: bool = False) -> str | None:
        window = self._supply_overload
        floor = self._near_gripper_closed_floor_ns
        if (window is None or window.near.close_command_ns is None or floor is None
                or (not handing_off and timestamp_ns < floor) or self._delivery_cargo_checks_paused()):
            return None
        count = len(window.far_entries) if self._near_safe_zone_border_visible(timestamp_ns) else window.count
        if count > 3:
            return f"near_cargo_capacity_exceeded:{count}>3:entry_count"
        return None

    def _entry_counts(self, observation: NearCameraObservation | None) -> tuple[int, int]:
        if not self.config.near_supply_inventory_enabled or self._supply_entries is None or observation is None:
            return (0, 0)
        return self._supply_entries.closed_counts(observation.captured_timestamp_ns,
            self._near_gripper_closed_floor_ns, round(self.config.green_max_age_ms * 1e6))

    def _closed_transport_cargo(self, cargo: NearCargo) -> NearCargo:
        # A new acquisition owns its first observations. Only a load already
        # measured after this closure can constrain later unresolved area growth.
        floor = max(self._near_gripper_closed_floor_ns or 0, self._cargo_capture_floor_ns or 0)
        if (self._near_gripper_command_closed
                and self.state not in {MatchState.TRANSPORT_NEAR_FIELD_GRASP, MatchState.NEAR_CARGO_ADJUST}
                and self._near_cargo_last_reconciled_ns >= floor):
            cargo = self._supply_cargo_peak.reconcile_closed(cargo)
        return cargo.with_entry_counts(self._entry_counts(self._latest_near_observation))

    def _cargo_for_recovery(self, cargo: NearCargo) -> NearCargo:
        return cargo.for_recovery(known_black=self._transport_target_classes.count(TargetClass.BLACK_CORE))

    def _near_cargo_interrupt_reason(self, cargo: NearCargo) -> str | None:
        if not self._near_cargo_checks_enabled():
            return None
        return near_cargo_violation(
            self._cargo_for_recovery(self._closed_transport_cargo(cargo)),
            first_delivery=self._needs_first_green, capacity=self._supply_capacity(),
            load_violation_checks_enabled=self.config.grasp_load_violation_checks_enabled,
            expected_classes=self._transport_target_classes,
        )

    def _near_cargo_recovery_suspended_en_route(self) -> bool:
        # D3 uses the same transport phases as D2, including the dogleg.
        return (self.config.suspend_near_cargo_recovery_en_route
                and self.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
                and self._safe_zone_phase in {"align_d1_line", "forward_d1_line",
                                               "align_d2_line", "forward_d2_line"})

    def _near_cargo_recovery_floor_ns(self) -> int:
        # The camera remains live during approach. Recovery can resume on
        # captures taken once the approach ends.
        return max(self._near_gripper_closed_floor_ns or 0, self._cargo_capture_floor_ns or 0,
                   self._near_cargo_approach_exit_ns)

    def _observe_d3_arrival(self, distance_m: float | None) -> None:
        session = self._d3_delivery
        if (session is None or session.endpoint_reached or session.approach_point is not None
                or self.state is not MatchState.TRANSPORT_FORWARD
                or self._safe_zone_phase != "forward_d2_line" or distance_m is None):
            return
        start_m = self._transport_forward_base_distance_m
        target_m = self._transport_forward_distance_m
        if start_m is not None and target_m is not None:
            # Entering the final position band takes precedence over a delayed
            # cargo observation, including while the chassis is still braking.
            remaining_m = target_m - (distance_m - start_m)
            session.endpoint_reached = remaining_m <= self.config.transport_d2_tolerance_mm / 1000.0

    def _delivery_cargo_checks_paused(self) -> bool:
        return (self.state is MatchState.RETURN_BACKUP
                or self._safe_zone_phase in self._D2_DELIVERY_PHASES
                or (self._d3_delivery is not None and self._d3_delivery.endpoint_reached))

    def _near_cargo_checks_enabled(self) -> bool:
        # 开场没有抓取任务；准备期/开场的爪内投影不能打断开场并张爪。
        # 到达投递点后由投递动作接管；退区完成前暂停全部爪内复核。
        return (self.near_detection_gate.snapshot()[0] is not None
                and self.state not in self._OPENING_STATES
                and not self._delivery_cargo_checks_paused())

    def _near_safe_zone_border_visible(self, timestamp_ns: int) -> bool:
        observation = self._latest_near_observation
        return (observation is not None and observation.safe_zone_border_visible
                and 0 <= timestamp_ns - observation.captured_timestamp_ns <= self.config.green_max_age_ms * 1e6)

    def _uses_supply_votes(
        self, observation: NearCameraObservation | None, *, half_clamp: bool = False,
    ) -> bool:
        if self._near_supply_confirmation is None:
            return False
        if any(kind not in SUPPLIES for kind in self._transport_target_classes):
            return False
        pickup = self._near_field_pickup
        if (self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP and pickup is not None
                and pickup.active_plan is not None
                and any(member.observation.target_class not in SUPPLIES for member in pickup.active_plan.members)):
            return False
        if observation is None:
            return True
        if half_clamp and any(t.appearance_class not in SUPPLIES for t in usable_half_clamped_targets(observation)):
            return False
        return all(target.appearance_class in SUPPLIES for target in near_cargo_presence_targets(observation))

    def _supply_vote_progress(
        self, observation: NearCameraObservation, timestamp_ns: int, *, floor_ns: int = 0,
        max_age_ns: int | None = None, enclosed: bool = False,
    ) -> tuple[int, int]:
        window = self._near_supply_confirmation
        gate_floor_ns, _ = self.near_detection_gate.snapshot()
        if window is None or gate_floor_ns is None:
            return 0, 0
        return window.progress(
            observation, timestamp_ns, floor_ns=max(floor_ns, gate_floor_ns),
            max_age_ns=round(self.config.green_max_age_ms * 1e6) if max_age_ns is None else max_age_ns,
            enclosed=enclosed,
        )

    def _confirmed_supply_frame(
        self, observation: NearCameraObservation | None, timestamp_ns: int, *, floor_ns: int = 0,
        max_age_ns: int | None = None, half_clamp: bool = False, enclosed: bool = False,
    ) -> NearCameraObservation | None:
        window = self._near_supply_confirmation
        if observation is None or window is None or not self._uses_supply_votes(observation, half_clamp=half_clamp):
            return observation
        votes, _ = self._supply_vote_progress(
            observation, timestamp_ns, floor_ns=floor_ns, max_age_ns=max_age_ns,
            enclosed=enclosed,
        )
        return observation if votes >= window.required else None

    def _supply_vote_diagnostic(
        self, observation: NearCameraObservation | None, timestamp_ns: int, *, floor_ns: int,
        half_clamp: bool = False,
    ) -> str | None:
        window = self._near_supply_confirmation
        if window is None or not self._uses_supply_votes(observation, half_clamp=half_clamp):
            return None
        votes, frames = (0, 0) if observation is None else self._supply_vote_progress(
            observation, timestamp_ns, floor_ns=floor_ns)
        return (f"near_supply_votes={votes}/{window.required},"
                f"near_supply_window_frames={frames}/{window.frames.maxlen}")

    def _empty_near_cargo_confirmed(
        self, observation: NearCameraObservation | None, timestamp_ns: int, *, floor_ns: int, max_age_ns: int,
    ) -> bool:
        if self._uses_supply_votes(observation):
            confirmed = self._confirmed_supply_frame(
                observation, timestamp_ns, floor_ns=floor_ns, max_age_ns=max_age_ns)
            return confirmed is not None and not near_cargo_presence_targets(confirmed)
        return self._empty_cargo_confirmation.observe(
            observation, timestamp_ns, floor_ns=floor_ns, max_age_ns=max_age_ns)

    def near_cargo_diagnostic(self, timestamp_ns: int) -> str:
        observation = self._latest_near_observation
        delivery_pause_phase = "disabled_at_d3" if self._d3_delivery is not None else "disabled_after_d2"
        overload = self._supply_overload
        overload_log = ("" if overload is None else
            f"supply_entry_overload_count={overload.count},supply_entry_carried={overload.carried_count},"
            f"supply_entry_near={sum(overload.near.counts)},supply_entry_far={len(overload.far_entries)},"
            f"supply_entry_exits={sum(overload.near.exits.values())},"
            f"supply_entry_closed_green_black={overload.confirmed_closed_counts},")
        if observation is None:
            phase = ("disabled_by_speed" if self.near_detection_gate.snapshot()[0] is None
                     else "disabled_during_opening" if self.state in self._OPENING_STATES
                     else "recovery_disabled_en_route" if self._near_cargo_recovery_suspended_en_route()
                     else "enabled" if self._near_cargo_checks_enabled() else delivery_pause_phase)
            return (f"check_phase={phase},evidence=unavailable,{overload_log}"
                    f"near_detection_wheel_speeds_m_s={self._latest_speed_feedback},"
                    f"near_detection_max_wheel_speed_m_s={self.config.near_detection_max_wheel_speed_m_s},"
                    f"near_detection_capture_floor_ns={self.near_detection_gate.snapshot()[0]}")
        cancelled = self._near_adjust_cancelled_observation
        cargo = observe_near_cargo(observation)
        effective = self._near_cargo_observation()
        assert effective is not None
        effective_cargo = observe_near_cargo(effective)
        transport_cargo = self._closed_transport_cargo(effective_cargo)
        during_grasp = self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP
        pickup = self._near_field_pickup
        checking_closed = during_grasp and pickup is not None and pickup.state is GripperWidthPickupState.VERIFY_CARGO
        gathering = (during_grasp and pickup is not None and pickup.state in {
            GripperWidthPickupState.OPENING, GripperWidthPickupState.FORWARD,
            GripperWidthPickupState.STOPPING,
            GripperWidthPickupState.CLOSING})
        phase = ("disabled_during_opening" if self.state in self._OPENING_STATES
                 else "disabled_by_speed" if self.near_detection_gate.snapshot()[0] is None
                 else "recovery_disabled_en_route" if self._near_cargo_recovery_suspended_en_route()
                 else "disabled_by_safe_zone_border" if not self.config.finals_single_pickup and self._near_safe_zone_border_visible(timestamp_ns)
                 else delivery_pause_phase if not self._near_cargo_checks_enabled()
                 else "deferred_until_close" if gathering or self._near_gripper_closed_floor_ns is None
                 else "post_close")
        floor = max(self._near_cargo_recovery_floor_ns(),
                    pickup._phase_ns if checking_closed else 0)
        half_candidates = tuple((t.appearance_class.value, t.tip_front_fraction, t.tip_rear_fraction,
                                 t.half_clamp_boundary_source)
                                for t in observation.targets if t.half_clamped)
        half_geometry = tuple((t.appearance_class.value, t.tip_front_fraction, t.tip_rear_fraction,
                               t.half_clamp_boundary_source) for t in observation.targets)
        measured_tips = tuple(None if tip is None else (tip.point.u, tip.point.v)
                              for tip in (observation.left_tip, observation.right_tip))
        black_confirmation = self._excess_black_confirmation
        supply_vote = self._supply_vote_diagnostic(observation, timestamp_ns, floor_ns=floor)
        if supply_vote is not None:
            confirmation_log = supply_vote + ","
        else:
            confirmation_log = (
                f"excess_black_candidate={bool(black_confirmation.frames and black_confirmation.frames[-1][2])},"
                f"excess_black_votes={black_confirmation.votes}/{black_confirmation.REQUIRED_VOTES},"
                f"excess_black_window_frames={len(black_confirmation.frames)}/{black_confirmation.WINDOW_FRAMES},"
                f"empty_confirmation={self._empty_cargo_confirmation.frames}/3,"
                f"half_forward_confirmation={self._near_adjust_forward_progress()},"
            )
        return (f"planned={tuple(c.value for c in self._transport_target_classes)},"
                f"load_violation_checks_enabled={self.config.grasp_load_violation_checks_enabled},"
                f"near_detection_allowed={near_detection_allowed(self._latest_speed_feedback, self.config.near_detection_max_wheel_speed_m_s)},"
                f"near_detection_wheel_speeds_m_s={self._latest_speed_feedback},"
                f"near_detection_max_wheel_speed_m_s={self.config.near_detection_max_wheel_speed_m_s},"
                f"near_detection_capture_floor_ns={self.near_detection_gate.snapshot()[0]},"
                f"cargo_count_uncertain={self._near_cargo_count_uncertain},"
                f"closed_transport_observed={tuple(c.value for c in transport_cargo.classes)},"
                f"closed_transport_area_growth_ignored={any(n > transport_cargo.supply_counts[k] for k, n in effective_cargo.supply_counts.items())},"
                f"near_supply_inventory_enabled={self.config.near_supply_inventory_enabled},"
                f"closed_supply_inventory_green_black={self._entry_counts(observation)},"
                f"{overload_log}"
                f"supply_peak={tuple(c.value for c in self._supply_cargo_peak.classes)},"
                f"{confirmation_log}"
                f"black_shadow_ignored={any(t.appearance_class is TargetClass.BLACK_CORE for t in observation.targets) and not any(t.appearance_class is TargetClass.BLACK_CORE for t in effective.targets)},"
                f"safe_zone_background_orange_ignored={any(t.appearance_class is TargetClass.ORANGE_INJURED for t in observation.targets) and not any(t.appearance_class is TargetClass.ORANGE_INJURED for t in effective.targets)},"
                f"greedy_trip_scan_started={self._greedy_trip_scan_started},"
                f"supply_load_full={bool(self._full_supply_load)},"
                f"planned_full_supply_load={tuple(c.value for c in self._planned_full_supply_load)},"
                f"remaining_supplies={{{','.join(f'{c.value}:{n}' for c,n in self._remaining_supplies().items())}}},"
                f"greedy_scan_attempted={self._greedy_scan_attempted},spin_angle_rad={self.config.spin_angle_rad},"
                f"observed={tuple(c.value for c in cargo.classes)},count_resolved={cargo.count_resolved},"
                f"present_classes={tuple(c.value for c in TargetClass if c in cargo.present_classes)},"
                f"blue_visible={observation.danger_present},"
                f"safe_zone_border_visible={observation.safe_zone_border_visible},"
                f"supply_count_method=resolved_instances_then_unresolved_area,"
                f"supply_area_basis=visible_area_px*closed_overlap_fraction,"
                f"supply_area_ratios={cargo.supply_area_ratios},"
                f"supply_count_round_up_fraction={cargo.supply_count_round_up_fraction},"
                f"single_supply_area_px={observation.single_supply_area_px},"
                f"raw_components={tuple(t.appearance_class.value for t in observation.targets if t.inside_closed_gripper)},"
                f"frame={observation.frame_sequence},capture_age_ms={(timestamp_ns-observation.captured_timestamp_ns)/1e6:.1f},"
                f"result_age_ms={(timestamp_ns-observation.published_timestamp_ns)/1e6:.1f},"
                f"capture_confirmed={None if pickup is None or pickup.result is None else pickup.result.capture_confirmed},"
                f"check_phase={phase},floor_ns={floor},quality={observation.quality},"
                f"cargo_quality={tuple((t.appearance_class.value, t.instances_resolved, t.quality) for t in cargo.targets)},"
                f"half_candidates={half_candidates},half_geometry={half_geometry},"
                f"half_near_endpoints={tuple(t.appearance_class.value for t in observation.targets if t.near_half_clamp_endpoint)},"
                f"half_cancelled_reference_frame={cancelled.frame_sequence if cancelled is not None else None},"
                f"half_adjustment_count={self._near_adjust_count}/{self._NEAR_ADJUST_MAX_COUNT},"
                f"half_illegal_retreat_distance_m={self.config.half_clamp_illegal_retreat_distance_m},"
                f"half_open_angles_deg={self._near_adjust_half_open_angles_deg},"
                f"gripper_closed_floor_ns={self._near_gripper_closed_floor_ns},measured_tips={measured_tips}")

    def _near_adjust_forward_progress(self) -> str:
        confirmation = self._near_adjust_forward_confirmation
        return f"{confirmation.frames}/{confirmation.REQUIRED_FRAMES}"

    def _maybe_adjust_half_clamped(self, timestamp_ns: int) -> MatchDecision | None:
        confirmation = self._near_adjust_forward_confirmation
        if not self._near_cargo_checks_enabled() or self._near_cargo_recovery_suspended_en_route():
            confirmation.reset()
            return None
        floor = self._near_gripper_closed_floor_ns
        pickup = self._near_field_pickup
        if self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            if pickup is None or pickup.state in {
                GripperWidthPickupState.OPENING, GripperWidthPickupState.FORWARD,
                GripperWidthPickupState.STOPPING,
                GripperWidthPickupState.CLOSING,
            }:
                confirmation.reset()
                return None
            if pickup.state is GripperWidthPickupState.VERIFY_CARGO:
                floor = max(floor or 0, pickup._near_capture_floor_ns)
        if floor is None or self._near_adjust_half_open_angles_deg is None:
            confirmation.reset()
            return None
        floor = max(floor, self._near_cargo_recovery_floor_ns(), self._near_adjust_retry_floor_ns)
        max_age_ns = round(self.config.green_max_age_ms * 1e6)
        observation = self._latest_near_observation
        if not near_observation_current(observation, timestamp_ns, floor_ns=floor, max_age_ns=max_age_ns,
                                        allow_border=self.config.finals_single_pickup):
            confirmation.reset()
            return None
        observation = self._near_cargo_observation()
        assert observation is not None
        # Fully enclosed illegal cargo needs the established release recovery.
        if self._near_cargo_interrupt_reason(observe_near_cargo(
                observation, exclude_half_clamped_blue=True)):
            confirmation.observe(observation, forward=False, floor_ns=floor, max_gap_ns=max_age_ns)
            return None
        # A blue straddler can still require a release stroke at the limit.
        if self._near_adjust_count >= self._NEAR_ADJUST_MAX_COUNT and not has_usable_blue_half(observation):
            return None
        distance = half_clamped_adjustment(observation, entry_counts=self._entry_counts(observation),
            known_black=self._transport_target_classes.count(TargetClass.BLACK_CORE),
            first_delivery=self._needs_first_green, capacity=self._supply_capacity(),
            illegal_retreat_distance_m=self.config.half_clamp_illegal_retreat_distance_m)
        confirmed = confirmation.observe(
            observation, forward=distance is not None and distance > 0,
            floor_ns=floor, max_gap_ns=max_age_ns)
        if distance is None or (distance > 0 and not confirmed):
            return None
        cancelled = self._near_adjust_cancelled_observation
        if distance > 0 and cancelled is not None:
            confirmed_targets = tuple(t for t, count in confirmation.candidates
                                      if count >= confirmation.REQUIRED_FRAMES)
            if unchanged_cancelled_half(confirmed_targets, cancelled, self.config.half_clamp_retry_min_overlap_gain):
                return None
        self._near_adjust_phase = "stop"
        self._near_adjust_phase_ns = timestamp_ns
        self._near_adjust_distance_m = distance
        self._near_adjust_heading_rad = None
        self._near_adjust_observation = observation
        self._near_adjust_geometry_deadline_ns = None
        self._near_adjust_missing_capture_ns = 0
        processing = observation.published_timestamp_ns - observation.captured_timestamp_ns
        interval = pickup._near_interval_ns if pickup is not None else 400_000_000
        # One fixed deadline owns stop, half-open servo travel, timed motion and
        # post-close observation. Control polling and repeated frames cannot renew it.
        self._near_adjust_deadline_ns = timestamp_ns + (
            self._gripper_full_travel_time_ns + processing + 2 * interval
            + round((max(abs(distance), self.config.half_clamp_illegal_retreat_distance_m)
                     / self._near_adjust_speed_m_s + 2.0) * 1e9))
        self._near_cargo_route_changed = False
        self._near_adjust_interrupted_state = self.state
        self.state = MatchState.NEAR_CARGO_ADJUST
        return self._step_near_cargo_adjustment(timestamp_ns)

    def _gripper_swept_classes(self, timestamp_ns: int, forward_mm: float,
                              angles: tuple[float,float] | None, heading: float | None = None) -> tuple[TargetClass,...]:
        snapshot = self._latest_perception
        pickup = self._near_field_pickup
        if (snapshot is None or not self._fresh_perception(snapshot, timestamp_ns)
                or angles is None or pickup is None):
            return ()
        geometry = pickup.target_geometry
        jaws = GripperKinematics()
        left = jaws.left_tip_position(abs(angles[0]-pickup.closed_angles[0]))
        right = jaws.right_tip_position(abs(angles[1]-pickup.closed_angles[1]))
        reach = max(left.x, right.x) + forward_mm
        classes = []
        relative = 0. if heading is None or self._latest_heading_rad is None else normalize_angle(heading-self._latest_heading_rad)
        c, sn = math.cos(relative), math.sin(relative)
        for target in snapshot.observations:
            if target.ground_point is None:
                continue
            point = self._ground_point_at_now(target.ground_point, snapshot.capture_timestamp_ns, timestamp_ns)
            if point is None:
                continue
            point = GroundPoint(c*point.x+sn*point.y,-sn*point.x+c*point.y)
            contact_radius, radius = physical_radii(geometry.geometry_for(target.target_class))
            if target.target_class is TargetClass.BLACK_CORE:
                # A core touching the mouth is
                # collision evidence, not evidence that a second block will
                # be captured. Count its bottom contact disk only when the
                # full core fits this short regrip region. Actual near cargo
                # and usable near half-clamps still join the load separately.
                if (jaws.pivot_x_mm + contact_radius <= point.x <= reach - contact_radius
                        and right.y + contact_radius <= point.y <= left.y - contact_radius):
                    classes.append(target.target_class)
                continue
            # Circle/rectangle intersection avoids padding the four corners
            # into additional cargo beside the narrow regrip opening.
            gap_x = max(jaws.pivot_x_mm - point.x, 0.0, point.x - reach)
            gap_y = max(right.y - point.y, 0.0, point.y - left.y)
            if math.hypot(gap_x, gap_y) <= radius:
                classes.append(target.target_class)
        return tuple(classes)

    def _near_adjust_remaining_distance_mm(self, timestamp_ns: int) -> float:
        distance_mm = self._near_adjust_distance_m * 1000.0
        if self._near_adjust_phase != "move":
            return distance_mm
        # Current-frame geometry has already moved to the present pose. Do
        # not append the full stroke again to every acquisition/path check.
        remaining_mm = min(abs(distance_mm), max(0, self._near_adjust_move_until_ns - timestamp_ns)
                           / 1e9 * self._near_adjust_speed_m_s * 1000.0)
        return math.copysign(remaining_mm, distance_mm)

    def _near_adjust_path_clear(self, timestamp_ns: int) -> bool | None:
        self._near_adjust_path_blocker = None
        heading = self._near_adjust_heading_rad
        if heading is None:
            return None
        distance_mm = self._near_adjust_remaining_distance_mm(timestamp_ns)
        return self._open_gripper_stroke_path_clear(timestamp_ns,heading,distance_mm,
            self._near_adjust_half_open_angles_deg)

    def _open_gripper_stroke_path_clear(self, timestamp_ns: int, heading: float, distance_mm: float,
                                       angles: tuple[float, float] | None) -> bool | None:
        """Share measured body/jaw/entity sweep checks with open-jaw entry correction."""
        self._near_adjust_path_blocker = None
        clear = self._near_field_segment_clear(
            normalize_angle(heading + (math.pi if distance_mm < 0 else 0)), abs(distance_mm) / 1000.0)
        if clear is not True:
            self._near_adjust_path_blocker = "field_boundary_or_safe_zone" if clear is False else "pose_unavailable"
            return clear
        if distance_mm < 0.0:
            return True
        snapshot = self._latest_perception
        pickup = self._near_field_pickup
        if snapshot is None or not self._fresh_perception(snapshot, timestamp_ns):
            return True
        if angles is None or pickup is None or self._latest_heading_rad is None:
            return None
        # The breakup rectangle includes empty space beside the fingertips.
        # Check the two actual arms for this short stroke.
        jaws = GripperKinematics()
        left = jaws.left_tip_position(pickup.closed_angles[0] - angles[0])
        right = jaws.right_tip_position(angles[1] - pickup.closed_angles[1])
        arm_regions = []
        for pivot, tip in ((GroundPoint(jaws.pivot_x_mm, jaws.pivot_half_spacing_mm), left),
                           (GroundPoint(jaws.pivot_x_mm, -jaws.pivot_half_spacing_mm), right)):
            arm_regions.append((pivot, tip, GroundPoint(tip.x + distance_mm, tip.y),
                                GroundPoint(pivot.x + distance_mm, pivot.y)))
            # Opening arc lies within the existing safety allowance of this
            # closed-to-open triangle for the calibrated micro opening.
            arm_regions.append((pivot, GroundPoint(jaws.left_tip_position(0).x, 0.0), tip))
        relative = normalize_angle(heading - self._latest_heading_rad)
        c, sn = math.cos(relative), math.sin(relative)
        for target in snapshot.observations:
            if target.target_class is not TargetClass.BLUE_DANGER or target.ground_point is None:
                continue
            point = self._ground_point_at_now(target.ground_point, snapshot.capture_timestamp_ns, timestamp_ns)
            if point is None:
                continue
            point = GroundPoint(c * point.x + sn * point.y, -sn * point.x + c * point.y)
            # Direct centre-to-arm-sweep threshold; no blue radius or safety margin.
            threshold = self.config.half_clamp_blue_sweep_threshold_mm
            if any(polygon_distance((point,), region) <= threshold for region in arm_regions):
                self._near_adjust_path_blocker = f"blue_arm_sweep:xy_mm=({point.x:.1f},{point.y:.1f}),remaining_mm={distance_mm:.1f},threshold_mm={threshold:g}"
                return False
        return True

    def _near_field_motion_clear(self, heading: float, distance: float) -> bool | None:
        """普通前进/退离只检查场界与安全区；实际抓取另行检查。"""
        travel_heading = normalize_angle(heading + (math.pi if distance < 0 else 0))
        return self._near_field_segment_clear(travel_heading, abs(distance))

    def _step_near_cargo_adjustment(self, timestamp_ns: int) -> MatchDecision:
        phase = self._near_adjust_phase
        confirmation = self._near_adjust_forward_confirmation
        max_age_ns = round(self.config.green_max_age_ms * 1e6)
        forward_cancel_reason = None
        if timestamp_ns >= self._near_adjust_deadline_ns and phase != "verify":
            self._finish_noncontact()
            return self._begin_misgrasp_recovery(timestamp_ns, "near_half_adjustment_deadline:" + phase, breakup=False)
        stationary = self._stationary_motion.stationary_since(timestamp_ns)
        recheck = None
        if self._near_adjust_distance_m > 0 and phase in {"stop", "open", "move"}:
            observation = self._latest_near_observation
            previous = self._near_adjust_observation
            # Closed geometry can arrive late after opening. Consume it by
            # capture time; half-open frames cannot establish a new closed
            # jaw-straddling load.
            closed_until_ns = timestamp_ns if phase == "stop" else self._near_adjust_phase_ns
            if (previous is not None and observation is not None
                    and near_observation_current(observation, timestamp_ns,
                        floor_ns=max(previous.captured_timestamp_ns, self._near_adjust_missing_capture_ns) + 1,
                        max_age_ns=max_age_ns)
                    and observation.captured_timestamp_ns <= closed_until_ns
                    and (self._near_adjust_geometry_deadline_ns is None
                         or observation.published_timestamp_ns <= self._near_adjust_geometry_deadline_ns)):
                if phase in {"stop", "open"}:
                    observation, recheck = recheck_half_clamp(observation, previous,
                        classes=(TargetClass.ORANGE_INJURED,))
                else:
                    observation = self._confirmed_supply_frame(observation, timestamp_ns,
                        floor_ns=self._near_cargo_recovery_floor_ns(), max_age_ns=max_age_ns, half_clamp=True)
            else:
                observation = None
            if observation is not None:
                violation = self._near_cargo_interrupt_reason(observe_near_cargo(
                    observation, exclude_half_clamped_blue=True))
                if violation:
                    return self._begin_misgrasp_recovery(timestamp_ns, violation)
                distance = half_clamped_adjustment(observation, entry_counts=self._entry_counts(observation),
                    known_black=self._transport_target_classes.count(TargetClass.BLACK_CORE),
                    first_delivery=self._needs_first_green, capacity=self._supply_capacity(),
                    illegal_retreat_distance_m=self.config.half_clamp_illegal_retreat_distance_m)
                if distance is not None and distance < 0:
                    self._near_adjust_geometry_deadline_ns = None
                    self._near_adjust_observation = observation
                    if phase == "move":
                        self._near_adjust_phase = phase = "stop"
                        self._near_adjust_phase_ns = timestamp_ns
                    self._near_adjust_distance_m = distance
                elif recheck == "missing_geometry":
                    self._near_adjust_missing_capture_ns = observation.captured_timestamp_ns
                    if self._near_adjust_geometry_deadline_ns is None:
                        pickup = self._near_field_pickup
                        interval_ns = pickup._near_interval_ns if pickup is not None else 400_000_000
                        processing_ns = observation.published_timestamp_ns - observation.captured_timestamp_ns
                        self._near_adjust_geometry_deadline_ns = min(
                            self._near_adjust_deadline_ns - self._gripper_full_travel_time_ns,
                            previous.captured_timestamp_ns + max_age_ns,
                            observation.published_timestamp_ns + interval_ns + processing_ns)
                elif recheck == "supported" and distance is not None:
                    self._near_adjust_geometry_deadline_ns = None
                    self._near_adjust_observation = observation
                elif recheck in {"cleared", "supported"}:
                    forward_cancel_reason = "new_closed_frame_lacks_confirmed_half"
                elif distance is not None:
                    self._near_adjust_observation = observation
            reference = self._near_adjust_observation
            if (phase in {"stop", "open"} and self._near_adjust_distance_m > 0
                    and reference is not None and timestamp_ns - reference.captured_timestamp_ns > max_age_ns):
                forward_cancel_reason = "half_capture_expired"
            if (self._near_adjust_geometry_deadline_ns is not None
                    and timestamp_ns >= self._near_adjust_geometry_deadline_ns):
                forward_cancel_reason = "half_geometry_recheck_expired"
                self._near_adjust_retry_floor_ns = timestamp_ns
            if forward_cancel_reason is not None:
                if forward_cancel_reason in {"new_closed_frame_lacks_confirmed_half", "half_geometry_recheck_expired"}:
                    self._near_adjust_cancelled_observation = reference
                confirmation.reset()
                self._near_adjust_geometry_deadline_ns = None
                if phase == "stop":
                    reason = f"near_half_adjustment_forward_cancelled:{forward_cancel_reason}"
                    interrupted_state = self._near_adjust_interrupted_state
                    if interrupted_state is None:
                        return self._finish_near_cargo_adjustment(timestamp_ns, reason)
                    self.state = interrupted_state
                    self._near_adjust_interrupted_state = None
                    self._near_adjust_phase = "idle"
                    return self._decision(timestamp_ns, 0, 0, reason, soft_brake=True)
                self._near_adjust_phase = phase = "close"
                self._near_adjust_phase_ns = timestamp_ns
        awaiting_geometry = self._near_adjust_geometry_deadline_ns is not None
        if phase == "stop" and stationary is not None and not awaiting_geometry:
            self._finish_noncontact()
            self._near_adjust_interrupted_state = None
            self._near_adjust_phase = phase = "open"
            self._near_adjust_phase_ns = timestamp_ns
        if phase == "open" and not awaiting_geometry and (stationary is not None
                and timestamp_ns - self._near_adjust_phase_ns >= self._gripper_full_travel_time_ns // 2):
            self._near_adjust_heading_rad = self._latest_heading_rad
            clear = self._near_adjust_path_clear(timestamp_ns)
            if clear is False:
                return self._begin_misgrasp_recovery(timestamp_ns, "near_half_adjustment_path_blocked:" + str(self._near_adjust_path_blocker))
            if clear is True:
                self._near_adjust_phase = phase = "move"
                self._near_adjust_move_until_ns = timestamp_ns + round(
                    abs(self._near_adjust_distance_m) / self._near_adjust_speed_m_s * 1e9)
        if phase == "move":
            clear = self._near_adjust_path_clear(timestamp_ns)
            if clear is False:
                self._finish_noncontact()
                return self._begin_misgrasp_recovery(timestamp_ns, "near_half_adjustment_path_blocked:" + str(self._near_adjust_path_blocker))
            latest_motion = self._stationary_motion.latest
            valid_motion = (latest_motion is not None and self._stationary_motion._data_valid(latest_motion)
                            and 0 <= timestamp_ns - latest_motion.received_timestamp_ns
                            <= self._stationary_motion.max_gap_ns)
            if timestamp_ns >= self._near_adjust_move_until_ns:
                # Count the timed stroke once, after it runs. Braking and
                # cancelling before the stroke leave the allowance available.
                reference = self._near_adjust_observation
                if reference is None or not has_usable_blue_half(reference):
                    self._near_adjust_count += 1
                    self._near_adjust_cancelled_observation = None
                self._near_adjust_phase = phase = "settle"
                self._near_adjust_phase_ns = timestamp_ns
            elif clear is True and valid_motion:
                # Fixed duration and direction: encoder overshoot never requests
                # fine correction or reverses this regrip action.
                velocity = math.copysign(self._near_adjust_speed_m_s, self._near_adjust_distance_m)
                return self._decision(timestamp_ns, velocity, 0.0,
                    f"near_half_adjustment:open_loop_move,distance_m={self._near_adjust_distance_m},"
                    f"move_until_ns={self._near_adjust_move_until_ns},deadline_ns={self._near_adjust_deadline_ns}",
                    posture=GripperPosture.OPEN, gripper_angles_deg=self._near_adjust_half_open_angles_deg,
                    min_wheel_velocity_m_s=0.0)
        if phase == "settle" and stationary is not None:
            self._near_adjust_phase = phase = "close"
            self._near_adjust_phase_ns = timestamp_ns
        if phase == "close" and timestamp_ns - self._near_adjust_phase_ns >= self._gripper_full_travel_time_ns // 2:
            self._near_adjust_phase = phase = "verify"
            self._near_adjust_phase_ns = timestamp_ns
            self._cargo_capture_floor_ns = timestamp_ns
        if phase == "verify":
            if not self.config.finals_single_pickup and self._near_safe_zone_border_visible(timestamp_ns):
                return self._finish_near_cargo_adjustment(
                    timestamp_ns, "near_half_adjustment_skipped_safe_zone_border")
            raw = self._near_cargo_observation() if self.config.finals_single_pickup else self._latest_near_observation
            observation = self._confirmed_supply_frame(
                raw, timestamp_ns, floor_ns=self._near_adjust_phase_ns, max_age_ns=max_age_ns, half_clamp=True)
            if self._greedy_active or self.config.finals_single_pickup:
                self._empty_cargo_confirmation.reset()
                empty_confirmed = False
            else:
                empty_confirmed = self._empty_near_cargo_confirmed(
                    raw, timestamp_ns, floor_ns=self._near_adjust_phase_ns,
                    max_age_ns=max_age_ns,
                )
            if near_observation_current(observation, timestamp_ns, floor_ns=self._near_adjust_phase_ns,
                    max_age_ns=max_age_ns, allow_border=self.config.finals_single_pickup):
                assert observation is not None
                if self.config.finals_single_pickup:
                    if not observation.targets:
                        return self._finish_near_cargo_adjustment(timestamp_ns, "blue_half_cleared")
                    if not has_usable_blue_half(observation):
                        return self._begin_misgrasp_recovery(timestamp_ns, "near_cargo_blue_danger")
                reference = self._near_adjust_observation
                if reference is not None and self._near_adjust_distance_m < 0:
                    observation, _ = recheck_half_clamp(
                        observation, reference, classes=(TargetClass.BLUE_DANGER,))
                cargo = self._cargo_for_recovery(
                    observe_near_cargo(observation, exclude_half_clamped_blue=True).with_entry_counts(
                        self._entry_counts(observation)))
                violation = self._near_cargo_interrupt_reason(cargo)
                if violation:
                    return self._begin_misgrasp_recovery(timestamp_ns, violation)
                distance = half_clamped_adjustment(observation, entry_counts=self._entry_counts(observation),
                    known_black=self._transport_target_classes.count(TargetClass.BLACK_CORE),
                    first_delivery=self._needs_first_green, capacity=self._supply_capacity(),
                    illegal_retreat_distance_m=self.config.half_clamp_illegal_retreat_distance_m)
                if (distance is not None and distance < 0 and self._near_adjust_distance_m < 0
                        and not has_usable_blue_half(observation)):
                    # The release stroke is complete and actual enclosed cargo
                    # is legal. A remaining outside straddler is not evidence
                    # for dropping the carried injured object or supplies.
                    distance = None
                if (distance is not None and self._near_adjust_count >= self._NEAR_ADJUST_MAX_COUNT
                        and not has_usable_blue_half(observation)):
                    return self._finish_near_cargo_adjustment(timestamp_ns, "near_half_adjustment_limit_reached")
                confirmed = confirmation.observe(
                    observation, forward=distance is not None and distance > 0,
                    floor_ns=self._near_adjust_phase_ns, max_gap_ns=max_age_ns)
                if distance is not None and (distance < 0 or confirmed):
                    if (timestamp_ns < self._near_adjust_deadline_ns
                            and (distance > 0 or self._near_adjust_distance_m > 0
                                 or has_usable_blue_half(observation))):
                        # A fresh post-close view can show that one pulse did
                        # not gather the whole legal body. Continue the same
                        # attempt, retaining its original deadline and checking
                        # the complete next stroke before opening/moving.
                        self._near_adjust_phase = "stop"
                        self._near_adjust_phase_ns = timestamp_ns
                        self._near_adjust_distance_m = distance
                        self._near_adjust_heading_rad = None
                        self._near_adjust_observation = observation
                        self._near_adjust_geometry_deadline_ns = None
                        self._near_adjust_missing_capture_ns = 0
                        self._empty_cargo_confirmation.reset()
                        return self._step_near_cargo_adjustment(timestamp_ns)
                    return self._begin_misgrasp_recovery(timestamp_ns,
                        "near_half_adjustment_illegal_or_deadline", breakup=False)
                if distance is None:
                    known_orange = (self._transport_target_classes == (TargetClass.ORANGE_INJURED,)
                                    and cargo.classes == self._transport_target_classes)
                    if cargo.count_resolved or known_orange:
                        actual = cargo.classes
                        if not actual and empty_confirmed:
                            return self._restart_after_empty_cargo(timestamp_ns)
                        if actual:
                            self._transport_target_classes = self._retain_full_supply_load(self._supply_cargo_peak.retain(actual))
                            self._near_cargo_count_uncertain = not cargo.count_resolved
                            self._near_cargo_last_reconciled_ns = observation.captured_timestamp_ns
                            return self._finish_near_cargo_adjustment(timestamp_ns,
                                "near_half_adjustment_actual_cargo_verified")
                    if cargo.present_classes:
                        return self._finish_near_cargo_adjustment(timestamp_ns,
                            "near_half_adjustment_continue_task")
        if timestamp_ns >= self._near_adjust_deadline_ns:
            if phase == "verify":
                return self._finish_near_cargo_adjustment(timestamp_ns,
                    "near_half_adjustment_continue_task")
            self._finish_noncontact()
            return self._begin_misgrasp_recovery(timestamp_ns, "near_half_adjustment_deadline:" + phase, breakup=False)
        observation = self._latest_near_observation
        age = None if observation is None else (timestamp_ns - observation.captured_timestamp_ns) / 1e6
        ready_age = None if observation is None else (timestamp_ns - observation.published_timestamp_ns) / 1e6
        reference = self._near_adjust_observation
        reference_age_ms = None if reference is None else (timestamp_ns - reference.captured_timestamp_ns) / 1e6
        vote = self._supply_vote_diagnostic(
            observation, timestamp_ns,
            floor_ns=self._near_adjust_phase_ns if phase == "verify" else self._near_cargo_recovery_floor_ns(),
            half_clamp=True)
        if vote is None:
            vote = (f"forward_confirmation={self._near_adjust_forward_progress()},"
                    f"empty_confirmation={self._empty_cargo_confirmation.frames}/3")
        return self._decision(timestamp_ns, 0, 0,
            f"near_half_adjustment:{phase},distance_m={self._near_adjust_distance_m},"
            f"capture_age_ms={age},stationary_since_ns={stationary},"
            f"ready_age_ms={ready_age},{vote},"
            f"forward_cancel_reason={forward_cancel_reason},"
            f"half_geometry_recheck={'missing_geometry' if awaiting_geometry else recheck},"
            f"geometry_deadline_ns={self._near_adjust_geometry_deadline_ns},"
            f"reference_frame={None if reference is None else reference.frame_sequence},"
            f"reference_capture_age_ms={reference_age_ms},"
            f"preparation_age_ms={(timestamp_ns-self._near_adjust_phase_ns)/1e6},"
            f"confirmation={phase},motion_evidence={self._stationary_motion.invalid_reason},"
            f"deadline_ns={self._near_adjust_deadline_ns}",
            posture=GripperPosture.OPEN if phase in {"open", "move", "settle"} else GripperPosture.CLOSED,
            gripper_angles_deg=(self._near_adjust_half_open_angles_deg
                               if phase in {"open", "move", "settle"} else None),
            soft_brake=True)

    def _finish_near_cargo_adjustment(self, timestamp_ns: int, reason: str) -> MatchDecision:
        """Resume transport after reclosure; unresolved observations add no failure."""
        self._near_adjust_forward_confirmation.reset()
        self._near_cargo_route_changed = False
        self._greedy_active = False
        retreat = None
        if self._grasp_task is not None and self._transport_target_classes:
            plan = self.near_field_active_plan
            retreat = self._edge_grasp_retreat_for(
                timestamp_ns, self._near_gripper_closed_floor_ns or timestamp_ns, None,
                plan.members if plan is not None else (),
            )
        self._grasp_task = None
        self._near_field_handoff_prior = None
        if self._near_field_pickup is not None:
            self._near_field_pickup.reset()
            self._near_field_session_id += 1
        if retreat is not None:
            return self._begin_edge_grasp_retreat(timestamp_ns, retreat)
        if self.config.finals_single_pickup and not self._transport_target_classes:
            return self._resume_dynamic_search(timestamp_ns, reason)
        return self._start_safe_zone_transport(timestamp_ns, transport_opened=False,
            posture=GripperPosture.CLOSED, reason=reason)

    def _restart_after_empty_cargo(self, timestamp_ns: int) -> MatchDecision:
        """连续三帧有效合爪后空载证据取消本趟运输，重新选择可执行抓取。"""
        self._edge_grasp_retreat = None
        self._edge_grasp_delivery_committed = False
        self._delivery_route_locked = False
        self._empty_cargo_confirmation.reset()
        self._finish_noncontact()
        self._transport_target_classes = ()
        self._planned_full_supply_load = ()
        self._near_cargo_count_uncertain = False
        self._supply_entries = None
        self._supply_overload = None
        self._supply_cargo_peak.reset()
        self._cargo_capture_floor_ns = None
        self._near_cargo_route_changed = False
        self._greedy_active = False
        self._greedy_static_path_blocked = False
        self._greedy_scan_attempted = False
        self._greedy_opportunity_frame = None
        self._safe_zone_phase = "idle"
        return self._return_to_near_field_search(timestamp_ns, "near_closed_cargo_empty")

    def _maybe_restart_empty_grasp(self, timestamp_ns: int) -> MatchDecision | None:
        if self.config.finals_single_pickup:
            return None
        # Supplementary pickup owns its scan, alignment and committed action.
        # Empty cargo cannot cancel it or reset its original rotation budget.
        if (self._greedy_active or not self._near_cargo_checks_enabled()
                or any(self._entry_counts(self._latest_near_observation))):
            self._empty_cargo_confirmation.reset()
            return None
        pickup = self._near_field_pickup
        floor = self._near_gripper_closed_floor_ns
        max_age_ns = round(self.config.green_max_age_ms * 1e6)
        if self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP:
            if pickup is None or pickup.state is not GripperWidthPickupState.VERIFY_CARGO:
                self._empty_cargo_confirmation.reset()
                return None
            floor = max(floor or 0, pickup._phase_ns)
            max_age_ns = pickup.age_ns
        elif not self._transport_target_classes:
            self._empty_cargo_confirmation.reset()
            return None
        if floor is None:
            self._empty_cargo_confirmation.reset()
            return None
        if not self._empty_near_cargo_confirmed(
            self._latest_near_observation, timestamp_ns,
            floor_ns=max(floor, self._cargo_capture_floor_ns or 0), max_age_ns=max_age_ns,
        ):
            return None
        return self._restart_after_empty_cargo(timestamp_ns)

    def _near_cargo_conflict(self, timestamp_ns: int) -> str | None:
        black_confirmation = self._excess_black_confirmation
        gate_floor_ns, _ = self.near_detection_gate.snapshot()
        if gate_floor_ns is None or not self._near_cargo_checks_enabled():
            black_confirmation.reset()
            return None
        self._observe_delivery_background(timestamp_ns)
        # 机械合爪后持续核对载荷，投递阶段由专用动作接管。
        floor = self._near_gripper_closed_floor_ns
        pickup = self._near_field_pickup
        gathering = (self.state is MatchState.TRANSPORT_NEAR_FIELD_GRASP and pickup is not None
                     and pickup.state in {GripperWidthPickupState.OPENING, GripperWidthPickupState.FORWARD,
                         GripperWidthPickupState.STOPPING,
                         GripperWidthPickupState.CLOSING, GripperWidthPickupState.VERIFY_CARGO})
        capture_floor_ns = max(self._near_cargo_recovery_floor_ns(), gate_floor_ns)
        max_age_ns = round(self.config.green_max_age_ms * 1e6)
        if (floor is None or gathering
                or not near_observation_current(self._latest_near_observation, timestamp_ns,
                    floor_ns=capture_floor_ns, max_age_ns=max_age_ns, allow_border=self.config.finals_single_pickup)):
            black_confirmation.reset()
            return None
        if self.config.finals_single_pickup:
            observation = self._near_cargo_observation()
            return "near_cargo_blue_danger" if observation and observation.targets else None
        if self._confirmed_supply_frame(self._latest_near_observation, timestamp_ns,
                                        floor_ns=capture_floor_ns, max_age_ns=max_age_ns) is None:
            return None
        observation = self._near_cargo_observation()
        assert observation is not None
        raw_cargo = observe_near_cargo(observation)
        entry_counts = self._entry_counts(observation)
        entry_cargo = raw_cargo.with_entry_counts(entry_counts)
        cargo = self._cargo_for_recovery(self._closed_transport_cargo(raw_cargo))
        violation = self._near_cargo_interrupt_reason(cargo)
        if (not self._uses_supply_votes(self._latest_near_observation) and not any(entry_counts)
                and self._supply_cargo_peak.classes and self._cargo_is_legal()
                and self._transport_target_classes != (TargetClass.ORANGE_INJURED,)):
            expected_black = self._transport_target_classes.count(TargetClass.BLACK_CORE)
            capacity = self._supply_capacity()
            if violation is None:
                # At capacity, a green miss can hide an extra black in the total.
                excess_black = (len(self._transport_target_classes) == capacity
                                and cargo.supply_counts[TargetClass.BLACK_CORE] > expected_black)
            else:
                excess_black = excess_black_causes_violation(
                    cargo, expected_black=expected_black, first_delivery=self._needs_first_green,
                    capacity=capacity)
            confirmed = black_confirmation.observe(
                observation, excess_black, floor_ns=capture_floor_ns, expected_black=expected_black,
                max_gap_ns=max_age_ns)
            if excess_black and not confirmed:
                # Keep the established load while the current frame casts just one vote.
                return None
        else:
            black_confirmation.reset()
        if violation is None and self._near_cargo_checks_enabled():
            actual = cargo.classes if cargo.count_resolved else ()
            if actual and self._latest_near_observation.captured_timestamp_ns > self._near_cargo_last_reconciled_ns:
                self._near_cargo_last_reconciled_ns = self._latest_near_observation.captured_timestamp_ns
                was_injured = self._transport_target_classes == (TargetClass.ORANGE_INJURED,)
                had_cargo = bool(self._transport_target_classes)
                observed = self._supply_cargo_peak.observe(cargo)
                if (len(observed) >= self._supply_capacity()
                        or any(c not in SUPPLIES for c in observed)):
                    self._planned_full_supply_load = ()
                # Correct an unconfirmed full plan from actual near counts;
                # other pending supplementary loads retain their expectation.
                supply_classes = {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE}
                if not (self._near_cargo_count_uncertain
                        and not self._planned_full_supply_load
                        and not any(entry_counts)
                        and len(observed) < len(self._transport_target_classes)
                        and all(c in supply_classes for c in observed + self._transport_target_classes)):
                    self._transport_target_classes = self._retain_full_supply_load(observed)
                self._near_cargo_count_uncertain = Counter(entry_cargo.classes) != Counter(self._transport_target_classes)
                self._near_cargo_route_changed = (
                    not had_cargo or was_injured != (actual == (TargetClass.ORANGE_INJURED,))
                    or (self._greedy_active and not self._can_greedy_pickup()))
            if (self._near_field_pickup is not None and cargo.supply_counts
                    == entry_cargo.supply_counts):
                self._near_field_pickup.confirm_observed_cargo(timestamp_ns, observation, entry_counts=entry_counts,
                    first_delivery=self._needs_first_green, capacity=self._supply_capacity(),
                    expected_classes=self._transport_target_classes,
                    load_violation_checks_enabled=self.config.grasp_load_violation_checks_enabled)
        return violation

    def _near_cargo_observation(self) -> NearCameraObservation | None:
        observation = self._latest_near_observation
        if observation is not None and self.config.finals_single_pickup:
            return finals_enclosed_blue(observation)
        if (observation is None or self.state in {MatchState.TRANSPORT_NEAR_FIELD_GRASP,
                MatchState.NEAR_CARGO_ADJUST} or not self._near_gripper_command_closed):
            return observation
        observation = self._supply_cargo_peak.filter_unexpected_black(
            observation, carried_classes=self._transport_target_classes)
        # An uninterrupted closed supply load cannot acquire an already
        # delivered injured object just because its projection enters the near
        # pixel enclosure. Require both cameras' zone evidence after D1; actual
        # new acquisitions, uncorroborated orange and blue remain checked.
        delivering_supplies = (self._delivery_route_locked
                and self.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE,MatchState.TRANSPORT_FORWARD,MatchState.TRANSPORT_RELEASE}
                and self._transport_target_classes
                and all(c in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE} for c in self._transport_target_classes))
        if (delivering_supplies and self._near_gripper_closed_floor_ns is not None
                and self._delivery_background_close_floor_ns == self._near_gripper_closed_floor_ns):
            return replace(observation, targets=tuple(t for t in observation.targets
                if t.appearance_class is not TargetClass.ORANGE_INJURED))
        return observation

    def _observe_delivery_background(self, timestamp_ns: int) -> None:
        """Consume static zone evidence in the task loop; diagnostics remain read-only."""
        snapshot = self._latest_perception
        floor = self._near_gripper_closed_floor_ns
        if (self._delivery_route_locked and self._near_gripper_command_closed and floor is not None
                and self.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE,MatchState.TRANSPORT_FORWARD,MatchState.TRANSPORT_RELEASE}
                and self._transport_target_classes
                and all(c in {TargetClass.GREEN_SUPPLY,TargetClass.BLACK_CORE} for c in self._transport_target_classes)
                and snapshot is not None and self._fresh_perception(snapshot,timestamp_ns)
                and snapshot.capture_timestamp_ns >= floor
                and any(item.target_class is TargetClass.ORANGE_INJURED
                        and self._ground_in_safe_zone(item.ground_point,item.capture_timestamp_ns)
                        and self._target_overlaps_safe_zone_bbox(item,snapshot)
                        for item in snapshot.observations)):
            self._delivery_background_close_floor_ns = floor

    def _target_in_misgrasp_release(self, target: BreakupTarget) -> bool:
        """Associate fresh K0 with the fixed release footprint; never invent K0."""
        release = self._misgrasp_release_pose
        field = self._field_point_from_ground(target.center)
        if release is None or field is None:
            return False
        dx, dy = field.x - release.position.x, field.y - release.position.y
        c, s = math.cos(release.heading_rad), math.sin(release.heading_rad)
        x, y = c * dx + s * dy, -s * dx + c * dy
        jaws = GripperKinematics()
        margin = target.safety_radius_mm + self.config.safety_margin_mm
        return (jaws.pivot_x_mm - margin <= x <= jaws.left_tip_position(0).x + margin
                and abs(y) <= jaws.pivot_half_spacing_mm + margin)

    def _misgrasp_breakup_heading_allowed(self, plan: BreakupPlan) -> bool:
        release = self._misgrasp_release_pose
        # Compare against the fixed release heading, not the latest adjustment:
        # repeated small corrections cannot accumulate into a large turn.
        return (release is not None
                and abs(normalize_angle(plan.heading_rad - release.heading_rad))
                <= self.config.misgrasp_breakup_max_heading_change_rad)

    def _begin_misgrasp_recovery(
        self, timestamp_ns: int, reason: str, *, breakup: bool = True,
    ) -> MatchDecision:
        # Only actual cargo violations get a retaining retreat. Failed half-
        # clamp motion/path recovery keeps its established release semantics.
        if (self._near_adjust_half_open_angles_deg is None
                or not (reason.startswith("near_cargo_") or reason == "invalid_cargo_count_or_classes")):
            return self._release_misgrasp(timestamp_ns, reason, breakup=breakup)
        self._finish_noncontact()
        self.state = MatchState.MISGRASP_OPEN
        self._near_cargo_route_changed = False
        self._misgrasp_breakup_active = False
        self._misgrasp_breakup_requested = breakup
        self._misgrasp_recheck_phase = "stop"
        self._misgrasp_recheck_phase_ns = timestamp_ns
        self._misgrasp_recheck_reason = reason
        self._misgrasp_recheck_supply_votes = self._uses_supply_votes(self._latest_near_observation)
        self._misgrasp_recheck_breakup = breakup
        self._misgrasp_recheck_base_m = None
        observation = self._latest_near_observation
        # Speed gating can discard the cache during retreat. Preserve the
        # triggering frame's measured latency for the stopped recheck budget.
        self._misgrasp_recheck_processing_ns = (round(self.config.green_max_age_ms * 1e6)
            if observation is None else observation.published_timestamp_ns - observation.captured_timestamp_ns)
        self._misgrasp_heading_rad = self._latest_heading_rad
        self._misgrasp_recheck_deadline_ns = timestamp_ns + round((
            self._motion_profile.action_timeout_s + self.config.misgrasp_recheck_distance_m
            / self.config.misgrasp_recheck_speed_m_s
            + self._gripper_full_travel_time_ns / 1e9) * 1e9)
        self._empty_cargo_confirmation.reset()
        return self._decision(timestamp_ns, 0, 0,
            "misgrasp_open:" + reason + ";retaining_recheck=True;" + self.near_cargo_diagnostic(timestamp_ns),
            posture=GripperPosture.OPEN, gripper_angles_deg=self._near_adjust_half_open_angles_deg,
            soft_brake=True)

    def _step_misgrasp_recheck(self, timestamp_ns: int, distance_m: float | None) -> MatchDecision:
        phase = self._misgrasp_recheck_phase
        stationary = self._stationary_motion.stationary_since(timestamp_ns)
        angles = self._near_adjust_half_open_angles_deg
        failure = None
        if phase == "stop" and stationary is not None and (
                timestamp_ns - self._misgrasp_recheck_phase_ns >= self._gripper_full_travel_time_ns // 2
                and distance_m is not None and self._latest_heading_rad is not None):
            self._misgrasp_heading_rad = self._latest_heading_rad
            self._misgrasp_recheck_base_m = distance_m
            self._misgrasp_recheck_phase = phase = "move"
        if phase == "move":
            base, heading = self._misgrasp_recheck_base_m, self._misgrasp_heading_rad
            assert base is not None and heading is not None
            remaining_m = self.config.misgrasp_recheck_distance_m if distance_m is None else max(
                0.0, self.config.misgrasp_recheck_distance_m - (base - distance_m))
            clear = self._near_field_segment_clear(normalize_angle(heading + math.pi), remaining_m,
                allow_safe_zone_exit=True)
            if clear is False:
                failure = "path_blocked:field_boundary_or_safe_zone"
            elif clear is True:
                command = self._noncontact_motion(timestamp_ns, "misgrasp_retaining_retreat",
                    target=-self.config.misgrasp_recheck_distance_m,
                    speed=self.config.misgrasp_recheck_speed_m_s, target_heading_rad=heading,
                    tolerance=min(.003, self.config.misgrasp_recheck_distance_m / 10))
                if command.timed_out:
                    failure = "motion_timeout"
                elif (command.complete or remaining_m <= 0) and stationary is not None:
                    self._finish_noncontact()
                    self._misgrasp_recheck_phase = phase = "close"
                    self._misgrasp_recheck_phase_ns = timestamp_ns
                    observation = self._latest_near_observation
                    delay_ns = max(self._misgrasp_recheck_processing_ns, 0 if observation is None else (
                        observation.published_timestamp_ns - observation.captured_timestamp_ns))
                    interval_ns = (self._near_field_pickup._near_interval_ns
                                   if self._near_field_pickup is not None else 400_000_000)
                    self._misgrasp_recheck_deadline_ns = timestamp_ns + self._gripper_full_travel_time_ns + max(
                        round(self.config.breakup_no_plan_reobserve_ms * 1e6), delay_ns + 2 * interval_ns)
                else:
                    if remaining_m <= 0:
                        # A retreat that overshoots must stop, not drive back
                        # into the released cargo to correct a few millimetres.
                        return self._decision(timestamp_ns, 0, 0,
                            "misgrasp_recheck:retreat_complete_wait_stop;" + self._stationary_motion.diagnostic(timestamp_ns),
                            posture=GripperPosture.OPEN, gripper_angles_deg=angles, soft_brake=True)
                    decision = self._noncontact_decision(timestamp_ns, command, GripperPosture.OPEN)
                    return replace(decision, gripper_angles_deg=angles)
        # Close immediately after the retreat stops, even with no new image.
        # Only captures taken after the mechanical closure can verify cargo.
        if phase == "close" and timestamp_ns - self._misgrasp_recheck_phase_ns >= self._gripper_full_travel_time_ns:
            self._misgrasp_recheck_phase = phase = "verify"
            self._misgrasp_recheck_phase_ns = timestamp_ns
        if phase == "verify" and not self.config.finals_single_pickup and self._near_safe_zone_border_visible(timestamp_ns):
            self._misgrasp_recheck_phase = "idle"
            self._cargo_capture_floor_ns = timestamp_ns
            reason = "misgrasp_recheck_skipped_safe_zone_border"
            if not self._transport_target_classes:
                return self._return_to_near_field_search(timestamp_ns, reason)
            return self._finish_near_cargo_adjustment(timestamp_ns, reason)
        raw = self._near_cargo_observation() if self.config.finals_single_pickup else self._latest_near_observation
        floor = max(self._misgrasp_recheck_phase_ns + 1, stationary or 0)
        observation = self._confirmed_supply_frame(raw, timestamp_ns, floor_ns=floor)
        if phase == "verify" and stationary is not None and self._near_cargo_checks_enabled() and near_observation_current(
                observation, timestamp_ns, floor_ns=floor, max_age_ns=round(self.config.green_max_age_ms * 1e6),
                allow_border=self.config.finals_single_pickup):
            assert observation is not None
            if self.config.finals_single_pickup:
                self._misgrasp_recheck_phase = "idle"
                if observation.targets:
                    return self._release_misgrasp(timestamp_ns, "near_cargo_blue_danger",
                                                  breakup=self._misgrasp_recheck_breakup)
                if not self._transport_target_classes:
                    return self._return_to_near_field_search(timestamp_ns, "blue_cleared_resume_search")
                return self._finish_near_cargo_adjustment(timestamp_ns, "blue_cleared_resume_transport")
            cargo = self._cargo_for_recovery(observe_near_cargo(observation))
            failure = near_cargo_violation(cargo, first_delivery=self._needs_first_green,
                capacity=self._supply_capacity(), expected_classes=self._transport_target_classes,
                load_violation_checks_enabled=self.config.grasp_load_violation_checks_enabled
            ) or self._supply_overload_reason(timestamp_ns)
            if failure is None:
                empty = self._empty_near_cargo_confirmed(observation, timestamp_ns,
                    floor_ns=floor,
                    max_age_ns=round(self.config.green_max_age_ms * 1e6))
                if empty:
                    self._misgrasp_recheck_phase = "idle"
                    return self._restart_after_empty_cargo(timestamp_ns)
                if cargo.classes:
                    self._misgrasp_recheck_phase = "idle"
                    self._supply_cargo_peak.reset()
                    self._transport_target_classes = self._retain_full_supply_load(self._supply_cargo_peak.observe(cargo))
                    self._near_cargo_count_uncertain = not cargo.count_resolved
                    self._near_cargo_last_reconciled_ns = observation.captured_timestamp_ns
                    self._cargo_capture_floor_ns = timestamp_ns
                    self._delivery_route_locked = False
                    return self._finish_near_cargo_adjustment(timestamp_ns, "misgrasp_recheck_legal_continue")
        if timestamp_ns >= self._misgrasp_recheck_deadline_ns:
            if (failure is None and phase == "verify"
                    and self._supply_overload_reason(timestamp_ns) is None
                    and self._misgrasp_recheck_supply_votes and self._uses_supply_votes(raw)):
                self._misgrasp_recheck_phase = "idle"
                self._cargo_capture_floor_ns = timestamp_ns
                return self._finish_near_cargo_adjustment(timestamp_ns, "misgrasp_recheck_supply_unconfirmed")
            failure = failure or "timeout:" + phase
        if failure is not None:
            return self._release_misgrasp(timestamp_ns,
                self._misgrasp_recheck_reason + ";recheck_failed=" + failure,
                breakup=self._misgrasp_recheck_breakup)
        age_ms = None if observation is None else (timestamp_ns - observation.captured_timestamp_ns) / 1e6
        wait_reason = ("stationary_evidence" if stationary is None
                       else "transport_servo_travel" if phase == "stop" and timestamp_ns
                       - self._misgrasp_recheck_phase_ns < self._gripper_full_travel_time_ns // 2
                       else "odometry_or_heading" if phase == "stop"
                       else "closed_servo_travel" if phase == "close"
                       else "post_close_near_capture" if phase == "verify"
                       else "path_geometry_unavailable")
        vote = self._supply_vote_diagnostic(raw, timestamp_ns, floor_ns=floor)
        if vote is None:
            vote = f"confirmation={self._empty_cargo_confirmation.frames}/3_empty"
        return self._decision(timestamp_ns, 0, 0,
            f"misgrasp_recheck:{phase},waiting={wait_reason},capture_age_ms={age_ms},"
            f"stationary_since_ns={stationary},{vote},"
            f"prepare_age_ms=none,deadline_ns={self._misgrasp_recheck_deadline_ns}",
            posture=GripperPosture.CLOSED if phase in {"close", "verify"} else GripperPosture.OPEN,
            gripper_angles_deg=None if phase in {"close", "verify"} else angles, soft_brake=True)

    def _release_misgrasp(
        self,
        timestamp_ns: int,
        reason: str,
        *,
        breakup: bool = True,
    ) -> MatchDecision:
        self._misgrasp_recheck_phase = "idle"
        self._near_cargo_route_changed = False
        self._finish_noncontact()
        self._misgrasp_release_pose = None
        self._misgrasp_breakup_requested = breakup
        if not breakup:
            self._remember_near_field_failure(timestamp_ns, reason, self._breakup_grasp_preparation)
        self._misgrasp_breakup_active = False
        self._misgrasp_forward_distance_m = None
        self._misgrasp_reverse_distance_m = self.config.misgrasp_backup_distance_m
        self.state = MatchState.MISGRASP_OPEN
        self._misgrasp_started_ns = timestamp_ns
        self._misgrasp_base_distance_m = None
        self._misgrasp_heading_rad = self._latest_heading_rad
        self._safe_zone_stop_since_ns = None
        self._grasp_task = None
        self._safe_zone_final_forward_until_ns = None
        self._greedy_active = False
        self._near_field_handoff_prior = None
        if self._near_field_pickup is not None:
            self._near_field_pickup.reset()
            self._near_field_session_id += 1
        decision = self._decision(
            timestamp_ns,
            0.0,
            0.0,
            "misgrasp_open:"
            + reason
            + f";breakup_requested={breakup};"
            + self.near_cargo_diagnostic(timestamp_ns),
            posture=GripperPosture.OPEN,
            soft_brake=True,
        )
        self._supply_overload = None
        return decision

    def _step_misgrasp_recovery(self, timestamp_ns: int, distance_m: float | None) -> MatchDecision:
        if self._misgrasp_recheck_phase != "idle":
            return self._step_misgrasp_recheck(timestamp_ns, distance_m)
        heading = self._misgrasp_heading_rad
        if self.state is MatchState.MISGRASP_OPEN:
            # 开爪必须完成实际机械行程；不能复用当前被跳过的通用舵机等待。
            stationary_since = self._stationary_motion.stationary_since(timestamp_ns)
            if (timestamp_ns - self._misgrasp_started_ns < self._gripper_full_travel_time_ns
                    or stationary_since is None):
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"misgrasp_wait_open_stop:stationary_since_ns={stationary_since},"
                    f"open_deadline_ns={self._misgrasp_started_ns + self._gripper_full_travel_time_ns}",
                    posture=GripperPosture.OPEN, soft_brake=True)
            heading = self._latest_heading_rad
            if distance_m is None or heading is None:
                return self._decision(timestamp_ns, 0.0, 0.0, "misgrasp_backup_requires_odometry_heading", posture=GripperPosture.OPEN)
            self._misgrasp_heading_rad = heading
            position = self.estimated_field_position
            self._misgrasp_release_pose = (None if position is None else FieldPose2D(position, heading))
            self._transport_target_classes = ()
            self._supply_cargo_peak.reset()
            self._greedy_trip_scan_started = False
            self._greedy_static_path_blocked = False
            self._full_supply_load = ()
            self._planned_full_supply_load = ()
            self._cargo_capture_floor_ns = None
            self._misgrasp_base_distance_m = distance_m
            self._greedy_scan_attempted = False
            self._greedy_opportunity_frame = None
            self.state = MatchState.MISGRASP_BACKUP
        if self.state is MatchState.MISGRASP_BACKUP:
            evidence = self._stationary_motion
            latest = evidence.latest
            if (latest is None
                    or not evidence._data_valid(latest)
                    or not 0 <= timestamp_ns - latest.received_timestamp_ns <= evidence.max_gap_ns
                    or evidence.invalid_reason in {
                        "sensor_invalid", "sample_overrun_or_gyro_saturated",
                        "host_sample_gap", "device_sample_gap", "duplicate_or_reversed_device_sample",
                    }):
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "misgrasp_backup_control_state_invalid:" + evidence.diagnostic(timestamp_ns),
                    posture=GripperPosture.OPEN, soft_brake=True)
            base = self._misgrasp_base_distance_m
            if distance_m is None or base is None or heading is None:
                return self._decision(timestamp_ns, 0.0, 0.0, "misgrasp_backup_requires_odometry_heading", posture=GripperPosture.OPEN)
            forward_m = self._misgrasp_forward_distance_m
            if forward_m is not None:
                travelled_m = distance_m - base
                remaining_forward_m = max(0.0, forward_m - travelled_m)
                if self._near_field_motion_clear(heading, remaining_forward_m) is not True:
                    return self._decision(timestamp_ns, 0.0, 0.0,
                        f"misgrasp_boundary_forward_obstructed:remaining_mm={remaining_forward_m * 1000:.1f}",
                        posture=GripperPosture.OPEN, soft_brake=True)
                command = self._noncontact_motion(timestamp_ns, "misgrasp_boundary_forward",
                    target=forward_m, speed=min(self.config.misgrasp_backup_speed_m_s, 0.1),
                    target_heading_rad=heading, tolerance=min(self.config.noncontact_distance_tolerance_m, 0.01))
                if command.timed_out:
                    self._finish_noncontact()
                    self._misgrasp_forward_distance_m = None
                    return self._resume_dynamic_search(timestamp_ns, "misgrasp_boundary_forward_timeout")
                if not command.complete:
                    decision = self._noncontact_decision(timestamp_ns, command, GripperPosture.OPEN)
                    return replace(decision, reason=decision.reason +
                        f",boundary_forward_mm={forward_m * 1000:.1f},remaining_forward_mm={remaining_forward_m * 1000:.1f},"
                        f"reverse_mm={self._misgrasp_reverse_distance_m * 1000:.1f}")
                self._finish_noncontact()
                self._misgrasp_forward_distance_m = None
                self._misgrasp_base_distance_m = base = distance_m
            remaining_m = max(0.0, self._misgrasp_reverse_distance_m - (base - distance_m))
            if remaining_m <= 1e-9:
                self.state = MatchState.MISGRASP_SETTLE
                return self._decision(timestamp_ns, 0.0, 0.0,
                                      "misgrasp_backup_distance_reached_stop",
                                      posture=GripperPosture.OPEN, soft_brake=True)
            if self._near_field_segment_clear(heading + math.pi, remaining_m,
                    allow_safe_zone_exit=True) is not True:
                position = self.estimated_field_position
                shift_mm = (None if position is None or self._breakup_static_map is None else
                    forward_shift_for_reverse_path_mm(self._breakup_static_map, position, heading,
                        remaining_m * 1000, self._physical_field_bounds(), self._robot_path_clearance_mm(),
                        self._safe_zone_path_margin_mm,
                        min(self.config.noncontact_distance_tolerance_m, 0.01) * 1000 + self.config.safety_margin_mm))
                if shift_mm is None:
                    return self._resume_dynamic_search(timestamp_ns,
                        f"misgrasp_boundary_forward_unavailable:position={position},heading_rad={heading:.4f},"
                        f"reverse_remaining_mm={remaining_m * 1000:.1f},field_bounds={self._physical_field_bounds()},"
                        f"field_margin_mm={self._robot_path_clearance_mm()},zone_margin_mm={self._safe_zone_path_margin_mm}")
                self._misgrasp_forward_distance_m = shift_mm / 1000
                self._misgrasp_reverse_distance_m = remaining_m
                self._misgrasp_base_distance_m = distance_m
                # Submit the correction now; repeated camera frames cannot
                # hold back an encoder-controlled escape.
                return self._step_misgrasp_recovery(timestamp_ns, distance_m)
            angular = self._heading_hold_angular_velocity(
                heading, kp_rad_s=self.config.safe_zone_fallback_heading_kp_rad_s,
                max_angular_velocity_rad_s=self.config.safe_zone_fallback_max_angular_velocity_rad_s,
                tolerance_rad=self.config.safe_zone_fallback_heading_tolerance_rad,
            )
            if angular is None:
                return self._decision(timestamp_ns, 0.0, 0.0, "misgrasp_backup_requires_heading", posture=GripperPosture.OPEN)
            deceleration = self._near_field_pickup.deceleration_m_s2 if self._near_field_pickup is not None else 0.5
            # 与接近曲线相同地预留 150 ms 响应路程，再按实际减速度收速；
            # 退出不是夹取精对准，不套用最后 50 mm 的一秒比例爬行。
            reaction_velocity = deceleration * 0.15
            braking_speed = math.sqrt(reaction_velocity**2 + 2 * deceleration * remaining_m) - reaction_velocity
            speed = min(self.config.misgrasp_backup_speed_m_s, max(0.005, braking_speed))
            return self._decision(timestamp_ns, -speed, angular,
                                  f"misgrasp_backup:remaining_mm={remaining_m * 1000:.1f}", posture=GripperPosture.OPEN)
        if self._stationary_motion.stationary_since(timestamp_ns) is None:
            return self._decision(timestamp_ns, 0.0, 0.0, "misgrasp_wait_reverse_stop:" + self._stationary_motion.diagnostic(timestamp_ns), posture=GripperPosture.OPEN, soft_brake=True)
        self._reset_tracker_for_new_preview_epoch()
        self._selected_track_id = None
        self._reset_rotation_budget()
        breakup_requested = self._dynamic_breakup_enabled and self._misgrasp_breakup_requested
        if breakup_requested and self._breakup_start_blocked(timestamp_ns):
            return self._resume_dynamic_search(timestamp_ns, "breakup_origin_in_safe_zone_margin")
        self._begin_cluster_search()
        if breakup_requested:
            # Confirmed misgrasp owns the front release area, including the
            # first single-green trip. Do not rerun search/grasp arbitration.
            self._misgrasp_breakup_active = True
            self._near_field_route_rejections = ()
            self._start_breakup_attempt(timestamp_ns)
            self._settle_until_ns = timestamp_ns + self._gripper_full_travel_time_ns
            return self._decision(timestamp_ns, 0.0, 0.0,
                "misgrasp_released_backed_breakup_locked_group",
                posture=GripperPosture.CLOSED, soft_brake=True)
        self.state = MatchState.SEARCH_CLUSTER
        # 不开放解团的独立入口继续原有重选流程。
        return self._decision(timestamp_ns, 0.0, self.config.cluster_search_angular_velocity_rad_s,
                              "misgrasp_released_backed_reselect", posture=GripperPosture.OPEN)

    _greedy_pickup_enabled = True

    def _supply_capacity(self) -> int:
        config = self._near_field_grasp_config
        return 3 if config is None else min(3, config.max_targets)

    def _retain_full_supply_load(self, classes: tuple[TargetClass, ...]) -> tuple[TargetClass, ...]:
        """保留实际判满；计划三件仍允许近场按实测数量纠正。"""
        supplies = {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE}
        if not self._planned_full_supply_load:
            for load in (self._transport_target_classes, classes):
                if len(load) == self._supply_capacity() and all(c in supplies for c in load):
                    self._full_supply_load = load
        if self._full_supply_load and classes and all(c in supplies for c in classes):
            if len(classes) < len(self._full_supply_load):
                return self._full_supply_load
        return classes

    def _can_greedy_pickup(self) -> bool:
        """按剩余容量补夹；计划满载未夹够时检查全场绿黑合计余量。"""

        if self._supply_capacity() == 1:
            return False
        self._retain_full_supply_load(self._transport_target_classes)
        return (
            self._greedy_pickup_enabled
            and not self._edge_grasp_delivery_committed
            and not self._greedy_static_path_blocked
            and not self._full_supply_load
            and not self._needs_first_green
            and self._near_field_pickup is not None
            and 0 < len(self._transport_target_classes) < self._supply_capacity()
            and (not self._planned_full_supply_load
                 or sum(self._remaining_supplies().values())
                 >= self._supply_capacity() - len(self._transport_target_classes))
            and all(
                item in (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)
                for item in self._transport_target_classes
            )
        )

    def _record_supply_delivery(self, timestamp_ns: int) -> None:
        """Move the task load to delivered cargo without another visual count."""
        self._delivered_supply_counts.update(self._transport_target_classes)
        self._inventory_last_delivery_ns = timestamp_ns
        self._edge_grasp_delivery_committed = False
        self._transport_target_classes = ()
        self._supply_entries = None
        self._supply_overload = None
        self._supply_cargo_peak.reset()
        self._full_supply_load = ()
        self._planned_full_supply_load = ()
        self._cargo_capture_floor_ns = None

    def field_inventory_diagnostic(self) -> str:
        """Report all four classes using only task cargo and completed deliveries."""
        def counts(values: dict[TargetClass, int]) -> str:
            return "{" + ",".join(f"{kind.value}:{values.get(kind, 0)}" for kind in TargetClass) + "}"

        return (f"remaining={counts(self._remaining_field_target_counts())},"
                f"carried={counts(Counter(self._transport_target_classes))},"
                f"delivered={counts(self._delivered_supply_counts)},"
                f"last_delivery_ns={self._inventory_last_delivery_ns}")

    def _remaining_field_target_counts(self) -> dict[TargetClass, int]:
        """Subtract completed deliveries and the current load from configured totals."""
        carried = Counter(self._transport_target_classes)
        totals = {
            TargetClass.GREEN_SUPPLY: self.config.green_supply_total,
            TargetClass.BLACK_CORE: self.config.black_core_total,
            TargetClass.ORANGE_INJURED: self.config.orange_injured_total,
            TargetClass.BLUE_DANGER: self.config.blue_danger_total,
        }
        return {
            target_class: max(
                0,
                total - self._delivered_supply_counts[target_class] - carried[target_class],
            )
            for target_class, total in totals.items()
        }

    def _remaining_supplies(self) -> dict[TargetClass, int]:
        """Return the green/black inventory used by supply-only decisions."""

        remaining = self._remaining_field_target_counts()
        allowed = collectible_classes(self._near_field_grasp_config)
        return {
            target_class: remaining[target_class]
            for target_class in (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)
            if target_class in allowed
        }

    def _maybe_begin_greedy_opportunity(self, timestamp_ns: int) -> MatchDecision | None:
        # After D1 calibration the delivery owns its route; nearby zone cargo
        # cannot interrupt it as another collection opportunity.
        if (self._greedy_active or self.state not in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
                or self._safe_zone_phase not in {"align_d1_line", "forward_d1_line"}
                or self._d1_waypoint is not None or self._d1_return_leg
                or self._delivery_route_locked
                or not self._can_greedy_pickup()):
            return None
        assert self._near_field_pickup is not None
        floor = max(self._near_gripper_closed_floor_ns or 0, self._cargo_capture_floor_ns or 0)
        observation = self._confirmed_supply_frame(
            self._latest_near_observation, timestamp_ns, floor_ns=floor, max_age_ns=self._near_field_pickup.age_ns)
        if not near_observation_current(observation, timestamp_ns, floor_ns=floor,
                                        max_age_ns=self._near_field_pickup.age_ns):
            return None
        assert observation is not None
        actual = legal_observed_cargo(observation, first_delivery=False, capacity=self._supply_capacity(),
                                      entry_counts=self._entry_counts(observation),
                                      expected_classes=self._transport_target_classes)
        if Counter(actual) != Counter(self._transport_target_classes):
            return None
        if not self._greedy_scan_attempted:
            self._finish_noncontact()
            return self._begin_greedy_scan(timestamp_ns)
        perception = self._latest_perception
        if perception is None or not self._fresh_perception(perception, timestamp_ns):
            return None
        frame = (perception.frame_sequence, perception.capture_timestamp_ns)
        if frame == self._greedy_opportunity_frame:
            return None
        self._greedy_opportunity_frame = frame
        self._greedy_active = True
        target = self._find_approach_seed(timestamp_ns, prefer_nearest=True)
        if target is None:
            self._greedy_active = False
            return None
        self._finish_noncontact()
        self._greedy_started_ns = timestamp_ns
        self._greedy_scan_elapsed_ns = 0
        # The sweep was already used; failure may reselect a visible candidate,
        # but cannot restart an empty rotation on the way to delivery.
        self._greedy_progress_rad = self.config.spin_angle_rad
        direct = self._transport_group_size(target, timestamp_ns) is not None
        return replace(self._begin_green_transport(timestamp_ns, target, opportunistic=direct, group_preview=not direct),
                       soft_brake=True)

    def _begin_greedy_scan(self, timestamp_ns: int) -> MatchDecision:
        if self._supply_capacity() == 1:
            return self._finish_greedy_pickup(timestamp_ns, "capacity_or_carried_member")
        self._retain_full_supply_load(self._transport_target_classes)
        if self._full_supply_load:
            return self._finish_greedy_pickup(timestamp_ns, "capacity_or_carried_member")
        self._greedy_scan_attempted = True
        # This budget belongs to the physical delivery trip. Empty-cargo
        # reselect and later reconciliation cannot grant another blind sweep.
        if self._greedy_trip_scan_started:
            self._greedy_active = True
            perception = self._latest_perception
            target = (self._find_approach_seed(timestamp_ns, prefer_nearest=True)
                      if perception is not None and self._fresh_perception(perception, timestamp_ns)
                      else None)
            self._greedy_started_ns = timestamp_ns
            self._greedy_scan_elapsed_ns = 0
            self._greedy_scan_last_ns = None
            self._greedy_progress_rad = self.config.spin_angle_rad
            if target is None:
                self._greedy_active = False
                return self._finish_greedy_pickup(timestamp_ns, "scan_already_used")
            self._finish_noncontact()
            direct = self._transport_group_size(target, timestamp_ns) is not None
            return self._begin_green_transport(
                timestamp_ns, target, opportunistic=direct, group_preview=not direct,
            )
        self._greedy_trip_scan_started = True
        self._greedy_active = True
        self._greedy_started_ns = timestamp_ns
        self._greedy_scan_elapsed_ns = 0
        self._greedy_scan_last_ns = None
        self._greedy_last_heading = self._latest_heading_rad
        self._greedy_progress_rad = 0.0
        self.state = MatchState.TRANSPORT_GREEDY_SCAN
        self._selected_track_id = None
        return self._decision(
            timestamp_ns, 0.0, 0.0, "greedy_scan_started",
            posture=GripperPosture.CLOSED,
        )

    def _supplementary_failure_unchanged(self, target: TrackedTarget, timestamp_ns: int) -> bool:
        """Do not restart the same blocked supplementary core while delivery is stationary."""
        position = self.estimated_field_position
        point = self._field_point_for_target(target)
        geometry = self._breakup_target_geometry
        if position is None or point is None or geometry is None:
            return False
        _, radius = physical_radii(geometry.geometry_for(target.target_class))
        for failure in reversed(self._near_field_failures):
            if (failure.timestamp_ns < (self._cargo_capture_floor_ns or 0)
                    or failure.reason not in {"no_safe_supplementary_grasp", "no_direct_plan",
                        "no_safe_grasp_or_recovery", "loaded_recovery_disabled",
                        "pickup_attempt_timeout", "breakup_reference_timeout_reselect"}
                    or failure.target_class is not target.target_class
                    or failure.field_point is None or failure.robot_position is None):
                continue
            if (math.hypot(point.x - failure.field_point.x, point.y - failure.field_point.y) <= radius
                    and math.hypot(position.x - failure.robot_position.x,
                                   position.y - failure.robot_position.y) <= radius):
                return True
        return False

    def _finish_greedy_pickup(self, timestamp_ns: int, reason: str) -> MatchDecision:
        static_path_blocked = reason == "static_path_blocked"
        failed_candidate = (self._greedy_active
            and (self._selected_track_id is not None or self._near_field_handoff_prior is not None
                 or self._grasp_task is not None)
            and reason not in {
                "scan_timeout", "scan_complete", "heading_unavailable",
                "supplementary_pickup_complete", "capacity_or_carried_member",
                "carried_or_delivered_member",
            })
        if failed_candidate:
            self._remember_near_field_failure(timestamp_ns, reason, self._breakup_grasp_preparation)
        if (
            failed_candidate
            and not static_path_blocked
            and reason != "pickup_attempt_timeout"
            and self._greedy_progress_rad < self.config.spin_angle_rad
        ):
            self._near_field_last_failure_diagnostic = (
                f"greedy_scan_resume reason={reason} "
                f"scan_started_ns={self._greedy_started_ns} "
                f"scan_wall_age_ms={(timestamp_ns - self._greedy_started_ns) / 1e6:.1f} "
                f"scan_elapsed_ms={self._greedy_scan_elapsed_ns / 1e6:.1f} "
                f"scan_progress_rad={self._greedy_progress_rad:.3f} "
                f"{self._near_field_last_failure_diagnostic or ''}"
            )
            self._near_field_handoff_prior = None
            self._breakup_grasp_preparation = None
            if self._near_field_pickup is not None:
                self._near_field_pickup.reset()
                self._near_field_session_id += 1
            self._selected_track_id = None
            self._selected_green_ground = None
            self._near_field_confirmation_started_ns = None
            self._near_field_route = GraspRoute.DECIDING
            self._greedy_scan_last_ns = None
            self._greedy_last_heading = self._latest_heading_rad
            self.state = MatchState.TRANSPORT_GREEDY_SCAN
            alternative = self._find_approach_seed(
                timestamp_ns,
            )
            if alternative is not None:
                self._near_field_handoff_prior = None
                return replace(
                    self._begin_green_transport(
                        timestamp_ns,
                        alternative,
                        group_preview=True,
                    ),
                    reason=(
                        "greedy_reselect_after_plan_failure:"
                        f"{alternative.track_id}"
                    ),
                )
            # Preserve the scan deadline and swept angle; skip only the failed
            # input scene, allowing fresh geometry to participate immediately.
            return self._step_greedy_scan(timestamp_ns, self._latest_heading_rad)
        self._greedy_active = False
        self._grasp_task = None
        self._near_field_handoff_prior = None
        if (self._near_field_pickup is not None
                and self._near_field_pickup.state is not GripperWidthPickupState.VERIFY_CARGO
                and self._near_field_pickup.result is None):
            self._near_field_pickup.reset()
            self._near_field_session_id += 1
        if static_path_blocked:
            # A fresh frame can rediscover the same blocked target on the way to D1.
            self._greedy_static_path_blocked = True
        delivery = self._start_safe_zone_transport(
            timestamp_ns, transport_opened=False, posture=GripperPosture.CLOSED,
            reason=f"greedy_return:{reason}",
        )
        return replace(delivery, soft_brake=True) if static_path_blocked else delivery

    def _greedy_scan_angular_velocity_rad_s(self) -> float:
        """返回补夹扫描的当前角速度，单位 rad/s。

        当前帧没有可作为新物资的绿/黑信息（只有蓝色、已收拢或已交付物资）时
        使用全局空场搜索的快速角速度，避免在空场上慢速转满预算；出现可补夹
        信息后回到闭爪扫描角速度，不快速掠过刚出现的候选。方向沿用闭爪扫描
        方向，扫描过程中不换向。
        """

        perception = self._latest_perception
        allowed_classes = self.near_field_policy.allowed_classes
        has_supply_information = perception is not None and any(
            observation.target_class in allowed_classes
            and self._observation_is_selectable(
                observation,
                perception,
            )
            for observation in perception.observations
        )
        magnitude = abs(
            self.config.close_gripper_spin_angular_velocity_rad_s
            if has_supply_information
            else self.config.cluster_search_empty_angular_velocity_rad_s
        )
        return math.copysign(
            magnitude,
            self.config.close_gripper_spin_angular_velocity_rad_s,
        )

    def _step_greedy_scan(
        self, timestamp_ns: int, heading_rad: float | None,
    ) -> MatchDecision:
        if self._supply_capacity() == 1 or self.carried_target_count >= self._supply_capacity():
            return self._finish_greedy_pickup(timestamp_ns, "capacity_or_carried_member")
        if self._greedy_scan_last_ns is not None:
            self._greedy_scan_elapsed_ns += max(0, timestamp_ns - self._greedy_scan_last_ns)
        self._greedy_scan_last_ns = timestamp_ns
        angular = self._greedy_scan_angular_velocity_rad_s()
        # 转速随当前帧信息量变化，时间上限必须按两者中较慢的一个计算，
        # 否则慢速段会被上限提前截断；完成仍以实际转角进度为准。
        slowest_angular_velocity_rad_s = min(
            abs(self.config.close_gripper_spin_angular_velocity_rad_s),
            abs(self.config.cluster_search_empty_angular_velocity_rad_s),
        )
        timeout_ns = round(
            (self.config.spin_angle_rad / slowest_angular_velocity_rad_s
             + self._near_field_handoff_timeout_ms() / 1000.0) * 1e9
        )
        if self._greedy_scan_elapsed_ns >= timeout_ns:
            return self._finish_greedy_pickup(timestamp_ns, "scan_timeout")
        if heading_rad is None:
            return self._finish_greedy_pickup(timestamp_ns, "heading_unavailable")
        previous = self._greedy_last_heading
        self._greedy_last_heading = heading_rad
        if previous is not None:
            self._greedy_progress_rad += self._directional_delta(
                previous, heading_rad, angular,
            )
        if self._greedy_progress_rad >= self.config.spin_angle_rad:
            return self._finish_greedy_pickup(timestamp_ns, "scan_complete")
        # 补夹与普通搜索共用入口候选门禁；这里只额外限制为本次扫描开始
        # 后的新观测，并按全场距离优先，不把近场交接半径当作发现范围。
        target = self._find_approach_seed(
            timestamp_ns,
            minimum_last_seen_ns=self._greedy_started_ns,
            prefer_nearest=True,
        )
        if target is not None:
            # 命中即进入全局夹取前置链：与搜索阶段找到目标走同一条
            # 对准—接近—近场唯一确认窗口，目标同时成为近场交接先验，
            # 由实际几何决定所需转角（需要反向时反向），不再重开一次
            # 自由选组会话。
            direct = self._transport_group_size(target, timestamp_ns) is not None
            return self._begin_green_transport(
                timestamp_ns,
                target,
                opportunistic=direct,
                group_preview=not direct,
            )
        return self._decision(
            timestamp_ns, 0.0, angular, "greedy_scan_supplies",
            posture=GripperPosture.CLOSED,
        )

    def _near_field_decision(
        self,
        timestamp_ns: int,
        decision: GripperWidthPickupDecision,
    ) -> MatchDecision:
        if self._near_field_pickup is None:
            return self._decision(
                timestamp_ns, 0.0, 0.0, "near_field_unavailable", posture=GripperPosture.CLOSED
            )
        pickup = self._near_field_pickup
        empty_cargo = self._maybe_restart_empty_grasp(timestamp_ns)
        if empty_cargo is not None:
            return empty_cargo
        observation = None if self.config.finals_single_pickup else self._confirmed_supply_frame(
            self._latest_near_observation, timestamp_ns,
            floor_ns=pickup._near_capture_floor_ns, max_age_ns=pickup.age_ns)
        if (decision.state is GripperWidthPickupState.VERIFY_CARGO and pickup.result is not None
                and near_observation_current(observation, timestamp_ns,
                    floor_ns=pickup._near_capture_floor_ns, max_age_ns=pickup.age_ns)):
            adjustment = self._maybe_adjust_half_clamped(timestamp_ns)
            if adjustment is not None:
                return adjustment
            assert observation is not None
            violation = self._near_cargo_interrupt_reason(observe_near_cargo(observation))
            if violation:
                return self._begin_misgrasp_recovery(timestamp_ns, violation)
            pickup.confirm_observed_cargo(timestamp_ns, observation,
                entry_counts=self._entry_counts(observation),
                first_delivery=self._needs_first_green, capacity=self._supply_capacity(),
                expected_classes=self._transport_target_classes + tuple(
                    TargetClass(kind) for kind in pickup.result.member_classes),
                load_violation_checks_enabled=self.config.grasp_load_violation_checks_enabled)
        if (decision.state is GripperWidthPickupState.COMPLETE
                or (decision.state is GripperWidthPickupState.VERIFY_CARGO
                    and self._near_field_pickup.result is not None)):
            result = self._near_field_pickup.result
            if result is None:
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "near_field_complete_missing_result",
                    posture=GripperPosture.CLOSED,
                    soft_brake=True,
                )
            overload = self._supply_overload_reason(timestamp_ns, handing_off=True)
            if overload:
                return self._begin_misgrasp_recovery(timestamp_ns, overload)
            edge_retreat = self._edge_grasp_retreat_for(
                timestamp_ns, result.completed_timestamp_ns+self._gripper_full_travel_time_ns,
                result.final_servo_angles_deg,
                pickup.active_plan.members if pickup.active_plan is not None else (),
            )
            self._grasp_task = None
            self._near_field_handoff_prior = None
            self._near_field_far_reapproach_used = False
            picked_classes = tuple(TargetClass(item) for item in result.member_classes)
            if self._counted_pickup_session != self._near_field_session_id:
                expected = self._transport_target_classes + picked_classes
                if (not self._full_supply_load and len(expected) == self._supply_capacity()
                        and all(c in SUPPLIES for c in expected)):
                    self._planned_full_supply_load = expected
                self._retain_full_supply_load(expected)
                self._supply_cargo_peak.note_completed_pickup(picked_classes + result.observed_classes)
                if result.observed_classes:
                    observed = self._supply_cargo_peak.retain(result.observed_classes)
                    self._transport_target_classes = (expected if self._greedy_active and result.observed_count_resolved
                        and not self._planned_full_supply_load
                        and not any(self._entry_counts(self._latest_near_observation))
                        and len(observed) < len(expected) else observed)
                    self._near_cargo_count_uncertain = (not result.observed_count_resolved
                        or Counter(observed) != Counter(self._transport_target_classes))
                else:
                    self._transport_target_classes = expected
                    self._near_cargo_count_uncertain = self._greedy_active
                if (result.observed_count_resolved and len(result.observed_classes) >= self._supply_capacity()):
                    self._planned_full_supply_load = ()
                self._transport_target_classes = self._retain_full_supply_load(self._transport_target_classes)
                self._counted_pickup_session = self._near_field_session_id
                self._cargo_capture_floor_ns = result.completed_timestamp_ns
            if not self._cargo_is_legal():
                return self._begin_misgrasp_recovery(timestamp_ns, "invalid_cargo_count_or_classes")
            if edge_retreat is not None:
                return self._begin_edge_grasp_retreat(timestamp_ns, edge_retreat)
            if self._greedy_active:
                # 本次收拢结束先交接运输；未满仍可接管新的补夹机会，
                # 不重复启动空场扫描。
                return replace(self._finish_greedy_pickup(
                    timestamp_ns,
                    "supplementary_pickup_complete",
                ), gripper_angles_deg=result.final_servo_angles_deg)
            if self._can_greedy_pickup():
                return replace(self._begin_greedy_scan(timestamp_ns),
                    gripper_angles_deg=result.final_servo_angles_deg)
            self._greedy_active = False
            return replace(self._start_safe_zone_transport(
                timestamp_ns,
                transport_opened=False,
                posture=GripperPosture.CLOSED,
                reason="near_field_grasp_complete_start_safe_zone_d1_line",
            ), gripper_angles_deg=result.final_servo_angles_deg)
        if self._near_field_pickup.active_plan is not None:
            self._selected_track_id = self._near_field_pickup.active_plan.member_ids[0]
            # 已经提交了可执行计划：这次不再是"没有动作"的退出。
            self._near_field_reobserve_retries = 0
        elif self._near_field_pickup.locked_ids:
            self._selected_track_id = self._near_field_pickup.locked_ids[0]
        # 近场尚未形成可执行计划时继续闭爪；只有下面携带显式
        # ``gripper_angles_deg`` 的 OPENING/FORWARD 决策才会按实际
        # 目标包络映射张开角度。
        posture = GripperPosture.CLOSED
        if decision.state in {
            GripperWidthPickupState.CLOSING,
            GripperWidthPickupState.VERIFY_CARGO,
            GripperWidthPickupState.COMPLETE,
        }:
            posture = GripperPosture.CLOSED
        angles = decision.gripper_angles_deg
        if (
            angles is None
            and self._near_field_pickup.active_plan is not None
            and decision.state in {
                GripperWidthPickupState.OPENING,
                GripperWidthPickupState.FORWARD,
                GripperWidthPickupState.STOPPING,
            }
        ):
            angles = self._near_field_pickup.active_plan.opening_servo_angles_deg
        if (
            angles is not None
            and decision.state
            in {
                GripperWidthPickupState.OPENING,
                GripperWidthPickupState.FORWARD,
                GripperWidthPickupState.STOPPING,
            }
        ):
            posture = (GripperPosture.CLOSED if angles == self._near_field_pickup.closed_angles
                       else GripperPosture.TRANSPORT)
        return self._decision(
            timestamp_ns,
            decision.linear_velocity_m_s,
            decision.angular_velocity_rad_s,
            f"near_field_{decision.state.value}:{decision.reason}",
            posture=posture,
            gripper_angles_deg=angles,
            soft_brake=decision.soft_brake,
            min_wheel_velocity_m_s=decision.min_wheel_velocity_m_s,
        )

    def _near_field_plan_has_delivered_member(
        self,
        plan: NearFieldGraspPlan | None,
    ) -> bool:
        """返回近场计划是否包含已经放入安全区的物资。

        蓝色危险证据不参与本判定：危险物进入安全区仍然要能阻挡夹爪扫掠。
        """

        if plan is None:
            return False
        return any(
            member.observation.target_class is not TargetClass.BLUE_DANGER
            and member.observation.model_target_class is not TargetClass.BLUE_DANGER
            and not self._observation_is_selectable(
                member.observation,
                self._latest_perception,
            )
            for member in plan.members
        )

    def _latest_scene_preserves_grasp(self, plan: NearFieldGraspPlan, timestamp_ns: int) -> bool:
        """Cheap risk/core check against a newer scene while full planning runs."""
        scene = self._latest_perception
        if scene is None or scene.capture_timestamp_ns <= plan.capture_timestamp_ns:
            return True
        observations = tuple(
            replace(item, ground_point=self._ground_point_at_now(
                item.ground_point, scene.capture_timestamp_ns, plan.capture_timestamp_ns))
            if item.ground_point is not None and self._pose_history else item
            for item in scene.observations
        )
        task = self._grasp_task
        identity_tolerance = (self._same_target_identity_tolerance_mm()
                              if task is not None and task.side_grasp is not None else math.inf)
        matched: set[int] = set()
        supply_group = (
            len(plan.members) > 1
            and all(part.observation.target_class in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE}
                    for part in plan.members)
        )
        for member in plan.members:
            center = member.observation.ground_point
            if center is None:
                return False
            candidates = [(item.target_class is not member.observation.target_class,
                           math.hypot(item.ground_point.x-center.x, item.ground_point.y-center.y), index)
                          for index, item in enumerate(observations)
                          if index not in matched
                          and (item.target_class is member.observation.target_class
                               or (supply_group and item.target_class in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE}))
                          and item.model_target_class is not TargetClass.BLUE_DANGER
                          and item.ground_point is not None
                          and math.hypot(item.ground_point.x-center.x, item.ground_point.y-center.y)
                              <= identity_tolerance]
            if not candidates:
                return False
            matched.add(min(candidates)[2])
        for index, item in enumerate(observations):
            if index in matched:
                continue
            if item.ground_point is None:
                if item.target_class is TargetClass.BLUE_DANGER or item.model_target_class is TargetClass.BLUE_DANGER:
                    return False
                continue
            radius = 0.0
            if (
                item.target_class is TargetClass.BLUE_DANGER
                or item.model_target_class is TargetClass.BLUE_DANGER
            ):
                if self._breakup_target_geometry is None:
                    return False
                radius, _ = physical_radii(
                    self._breakup_target_geometry.geometry_for(TargetClass.BLUE_DANGER)
                )
            if any(polygon_distance((item.ground_point,), region) <= radius for region in plan.regions):
                return False
        return True

    def _pickup_plan_allowed(self, plan: NearFieldGraspPlan) -> bool:
        policy = self.near_field_policy
        return len(plan.members) <= policy.max_targets and all(
            member.observation.target_class in policy.allowed_classes for member in plan.members
        )

    def _step_near_field_grasp(
        self,
        timestamp_ns: int,
        cumulative_distance_m: float | None,
        preparation: GraspPreparation | None,
        path_clear: bool | None,
    ) -> MatchDecision:
        assert self._near_field_pickup is not None
        pickup = self._near_field_pickup
        if pickup.state is GripperWidthPickupState.VERIFY_CARGO and pickup.result is not None:
            # A submitted closure no longer needs main-camera planning.
            # Hand off the frozen load immediately; verify post-close frames
            # passively during transport or supplementary scanning.
            return self._near_field_decision(timestamp_ns,
                pickup._decision(timestamp_ns, "near_post_close_check", brake=True))
        self._near_field_pickup.account_alignment_stop(timestamp_ns)
        post_settle = self._near_field_pickup.post_settle_started_ns
        if post_settle is not None and not (
                self._grasp_planning_result_consumed
                and self._grasp_planning_session_id == self._near_field_session_id
                and self._grasp_planning_scene_floor_ns >= post_settle):
            self._near_field_confirmation_started_ns = post_settle
        if (self._near_field_pickup.active_plan is None
                and self._stationary_motion.latest is not None
                and self._near_field_pickup.state is not GripperWidthPickupState.ALIGNING
                and not self.near_field_observation_window_open(timestamp_ns)):
            stop_deadline = self._near_field_stop_deadline_ns
            if self.grasp_planning_pending and self.grasp_planning_deadline_ns is not None:
                # A transient invalid telemetry sample blocks submission, but
                # must not cancel accepted work using the pre-capture stop timer.
                stop_deadline = max(stop_deadline or 0, self.grasp_planning_deadline_ns)
            if stop_deadline is not None and timestamp_ns >= stop_deadline:
                return self._return_to_near_field_search(timestamp_ns, "stationary_evidence_timeout")
            return self._decision(timestamp_ns, 0.0, 0.0,
                "grasp_task_waiting_stationary_scene:" + self.near_field_confirmation_diagnostic(timestamp_ns, preparation),
                soft_brake=True)
        self._near_field_evidence_rejection = "none"
        if self._near_field_pickup.active_plan is not None:
            preparation = None
        elif preparation is not None and preparation.session_id != self._near_field_session_id:
            self._near_field_evidence_rejection = f"session_mismatch:{preparation.session_id}"
            preparation = None
        task = self._grasp_task
        if task is not None and preparation is not None:
            if preparation.capture_timestamp_ns <= task.scene_floor_ns:
                self._near_field_evidence_rejection = "capture_before_scene_floor"
                preparation = None
        if (self._supply_capacity() == 1
                and preparation is not None and preparation.selection.plan is not None
                and not self._pickup_plan_allowed(preparation.selection.plan)):
            self._near_field_evidence_rejection = "plan_outside_pickup_policy"
            preparation = None
        if (preparation is not None and preparation.selection.plan is not None
                and self._near_field_pickup.active_plan is None
                and not self._latest_scene_preserves_grasp(preparation.selection.plan, timestamp_ns)):
            self._near_field_evidence_rejection = "current_scene_changed_or_unsafe"
            preparation = None
        if preparation is not None and self._near_field_plan_has_delivered_member(
            preparation.selection.plan
        ):
            # 送入 worker 的观测过滤基于采集时刻位姿；消费层再按当前位姿
            # 复核一次。已交付物资不能重新成为候选，也不能冻结成执行计划。
            if self._greedy_active:
                return self._finish_greedy_pickup(
                    timestamp_ns,
                    "carried_or_delivered_member",
                )
            preparation = None
        if self._greedy_active and preparation is not None:
            plan = preparation.selection.plan
            if plan is not None and (
                len(plan.members) > self._supply_capacity() - len(self._transport_target_classes)
                or any(
                    member.observation.target_class not in self.near_field_policy.allowed_classes
                    or member.observation.ground_point is None
                    or not self._observation_is_selectable(
                        member.observation,
                        self._latest_perception,
                    )
                    for member in plan.members
                )
            ):
                return self._finish_greedy_pickup(timestamp_ns, "capacity_or_carried_member")
        if (task is not None and preparation is not None
                and preparation.selection.plan is not None):
            members = preparation.selection.plan.members
            if task.side_grasp is not None:
                matching = next((member for member in members
                                 if self._member_continues_grasp_entry(member, task, timestamp_ns)), None)
                if matching is None:
                    return self._abort_side_grasp(timestamp_ns, "handoff_target_changed")
            else:
                matching = members[0]
            # 首个可执行核心按场地坐标判定是否仍是入口的同一物理目标：
            # 机器人系坐标被接近/制动位移整体污染，不能用来判断换目标。
            if (not task.core and preparation.ready and path_clear is True
                    and self._stationary_motion.capture_valid(preparation.capture_timestamp_ns, timestamp_ns,
                        max_age_ns=round(self._near_field_handoff_timeout_ms()*1e6))
                    and not any(self._member_continues_grasp_entry(member, task, timestamp_ns)
                                for member in members)):
                # 采用另一可执行核心不等于原入口物理失败；保留截止时间和会话。
                task.failure_recorded_revision = -1
                task.last_progress_ns = timestamp_ns
                self._near_field_handoff_prior = None
            if not task.core:
                self._refresh_grasp_task_entry(matching)
            task.core = members
            task.blocking = preparation.selection.rejections
        if (preparation is not None
                and preparation.action in {GraspSceneAction.GRASP, GraspSceneAction.MOTION, GraspSceneAction.RECOVERY}
                and self.grasp_planning_deadline_ns is not None
                and not self._grasp_planning_result_consumed):
            # 23:26: computing the first plan had already consumed the old
            # confirmation window. Start confirmation on its usable return,
            # once; subsequent frames and repeated reads cannot renew it.
            self._grasp_planning_result_consumed = True
            self._near_field_confirmation_started_ns = timestamp_ns
        if (task is not None and task.side_grasp is not None
                and preparation is not None
                and preparation.selection.plan is None):
            if preparation.action in {GraspSceneAction.RECOVERY, GraspSceneAction.EXIT}:
                return self._abort_side_grasp(timestamp_ns, "handoff_no_grasp")
        if preparation is not None and preparation.action is GraspSceneAction.RECOVERY:
            if self._breakup_start_blocked(timestamp_ns):
                self._near_field_last_failure_diagnostic = (
                    "grasp_scene_exit reason=breakup_origin_in_safe_zone_margin "
                    f"origin={self.estimated_field_position} "
                    f"margin_mm={self.config.breakup_safe_zone_start_margin_mm}"
                )
                return self._return_to_near_field_search(timestamp_ns, "no_safe_grasp_or_recovery")
            candidate = preparation.recovery_plan
            assert candidate is not None
            age_ns = preparation.preparation_age_ns(timestamp_ns)
            if (age_ns is None or age_ns > self.config.green_max_age_ms * 1e6
                    or not self._stationary_motion.capture_valid(
                        preparation.capture_timestamp_ns, timestamp_ns,
                        max_age_ns=round(self._near_field_handoff_timeout_ms() * 1e6))):
                started = self._near_field_confirmation_started_ns
                if started is not None and timestamp_ns-started >= self._near_field_no_plan_wait_ms()*1e6:
                    return self._return_to_near_field_search(timestamp_ns, "recovery_scene_invalid")
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "recovery_waiting_valid_scene:" + self.near_field_confirmation_diagnostic(timestamp_ns, preparation),
                    soft_brake=True)
            if ((self._transport_target_classes and not self._greedy_active)
                    or (self._greedy_active and not self._can_greedy_pickup())):
                return self._finish_greedy_pickup(timestamp_ns, "loaded_recovery_disabled")
            if self._latest_heading_rad is None or cumulative_distance_m is None:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"recovery_missing_control_state:heading_rad={self._latest_heading_rad},distance_m={cumulative_distance_m},"
                    + self.near_field_confirmation_diagnostic(timestamp_ns, preparation), soft_brake=True)
            if not preparation.ready:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "grasp_recovery_confirmation:" + self.near_field_confirmation_diagnostic(timestamp_ns, preparation),
                    soft_brake=True)
            if not self._mark_breakup_targets(preparation):
                return self._return_to_near_field_search(timestamp_ns, "breakup_missing_scoring_target")
            task = self._grasp_task
            if task is not None:
                task.blocking = preparation.selection.rejections
                task.recovery_aim = candidate.aim_field
            error = normalize_angle(candidate.heading_rad-self._latest_heading_rad)
            if abs(error) > self._breakup_alignment_tolerance(candidate):
                self._breakup_proposal = candidate
                # 近场已经判定当前目标抓不了，这份接触计划就是结论本身；
                # 对准转向只修正接触射线，不能让计划失效。
                self._breakup_frozen_plan = candidate
                self._breakup_alignment_done = False
                # Frozen turn is executed by the existing IMU action path;
                # after it ends, the same task requests a new stable scene.
                self._breakup_phase_started_ns = timestamp_ns
                self._breakup_observation_deadline_ns = None
                self._breakup_alignment_allowance_ns = round(self._breakup_alignment_time_s(candidate)*1e9)
                self.state = MatchState.BREAKUP_SETTLE
                return self._decision(timestamp_ns, 0.0, 0.0, "grasp_recovery_turn_frozen", soft_brake=True)
            self._breakup_plan = candidate
            self._breakup_forward_base_distance_m = cumulative_distance_m
            self._breakup_segment_stop_started_ns = None
            self._breakup_segment_stop_deadline_ns = None
            self._breakup_retreat_mm = candidate.backward_distance_mm
            self._breakup_actual_forward_mm = self._breakup_actual_backward_mm = 0.0
            self._safe_zone_stop_since_ns = None
            self.state = MatchState.BREAKUP_FORWARD
            return self._decision(timestamp_ns, 0.0, 0.0, "grasp_recovery_frozen", soft_brake=True)
        if preparation is not None and preparation.action is GraspSceneAction.EXIT:
            self._near_field_last_failure_diagnostic = (
                f"grasp_scene_exit rejections={preparation.selection.rejections} "
                f"recovery_rejections={preparation.recovery_rejections} "
                + self.near_field_confirmation_diagnostic(timestamp_ns, preparation)
            )
            return self._return_to_near_field_search(timestamp_ns, "no_safe_grasp_or_recovery")
        if (self._greedy_active and preparation is not None
                and preparation.action is GraspSceneAction.OBSERVE
                and any(reason.startswith((
                    "blocked_target:", "incidental_capacity_exceeded",
                    "maximum_opening_exceeded", "side_adjacent_incompatible",
                    "left_tip_y_mm", "right_tip_y_mm",
                )) for reason in preparation.selection.rejections)):
            return self._finish_greedy_pickup(timestamp_ns, "no_safe_supplementary_grasp")
        # A returned conclusion outranks a newer pending request. Only an
        # accepted request with no usable result owns the computation window;
        # missing input and completed OBSERVE results keep the short window.
        if (preparation is None and pickup.active_plan is None
                and pickup.state is not GripperWidthPickupState.ALIGNING
                and self.grasp_planning_pending
                and (planning_deadline := self.grasp_planning_deadline_ns) is not None):
            if timestamp_ns >= planning_deadline:
                return self._return_to_near_field_search(timestamp_ns, "planning_timeout")
            return self._decision(timestamp_ns, 0.0, 0.0,
                "grasp_scene_computing:" + self.near_field_confirmation_diagnostic(timestamp_ns, None),
                soft_brake=True)
        if task is not None and self._near_field_pickup.active_plan is None:
            if preparation is None or preparation.action is GraspSceneAction.OBSERVE:
                started = self._near_field_confirmation_started_ns
                if started is None:
                    self._near_field_confirmation_started_ns = timestamp_ns
                    started = timestamp_ns
                # A frozen IMU turn keeps its progress when no new plan is ready.
                # 对准转向有自己的预算，也存在可执行计划；此时既不能判定
                # "没有方案"，也不能把转向时长算进那个短窗口。
                if self._near_field_pickup.state is not GripperWidthPickupState.ALIGNING:
                    waiting_ms = (timestamp_ns-started)/1e6
                    # "完全没有方案"才用短窗口；已经定下路由或锁定成员的会话
                    # 处于提交阶段，用独立的提交窗口，否则一次瞬时丢帧就会在
                    # 提交前把整个近场会话判死。
                    budget_ms = (
                        self._near_field_handoff_timeout_ms()
                        if self._near_field_has_executable_plan()
                        else self._near_field_no_plan_wait_ms()
                    )
                    if waiting_ms >= budget_ms:
                        return self._return_to_near_field_search(timestamp_ns, "scene_evidence_unavailable")
                    return self._decision(timestamp_ns, 0.0, 0.0,
                                          ("grasp_scene_computing:" if self.grasp_planning_pending
                                           else "grasp_scene_evidence_pending:")
                                          + self.near_field_confirmation_diagnostic(timestamp_ns, preparation),
                                          soft_brake=True)
            elif preparation.action in {GraspSceneAction.GRASP, GraspSceneAction.MOTION}:
                self._near_field_route = GraspRoute.DIRECT_NEAR
        if self._near_field_handoff_target_missing(preparation):
            if task is not None and task.side_grasp is not None:
                return self._abort_side_grasp(timestamp_ns, "handoff_target_missing")
            next_target = self._find_approach_seed(
                timestamp_ns,
                minimum_last_seen_ns=self._greedy_started_ns,
                prefer_nearest=True,
            )
            if next_target is not None:
                self._near_field_handoff_prior = None
                decision = self._begin_green_transport(
                    timestamp_ns,
                    next_target,
                    group_preview=True,
                )
                return replace(
                    decision,
                    reason=(
                        "greedy_target_disappeared_next:"
                        f"{next_target.track_id}"
                    ),
                )
        step_preparation = preparation
        if (
            self._near_field_pickup.active_plan is None
            and self._near_field_pickup.locked_ids is None
            and self._near_field_route is GraspRoute.DECIDING
        ):
            route = self._near_field_route_decision(timestamp_ns, preparation)
            if route is None:
                step_preparation = None
            elif route.route is GraspRoute.DIRECT_NEAR:
                # 路由只决定一次候选入口；真正的确认由准备器的唯一窗口
                # 完成，计划几何仍随同一目标 ID 更新到最新有效帧。
                step_preparation = preparation
            elif route.route is GraspRoute.FAR_REAPPROACH:
                if task is not None and task.side_grasp is not None:
                    return self._abort_side_grasp(timestamp_ns, "handoff_no_grasp")
                assert route.target is not None
                self._near_field_handoff_prior = None
                decision = self._begin_green_transport(
                    timestamp_ns,
                    route.target,
                    group_preview=True,
                )
                return replace(
                    decision,
                    reason=f"near_field_route:far_reapproach:{route.target.track_id}",
                )
            elif route.route is GraspRoute.RESELECT:
                return self._return_to_near_field_search(
                    timestamp_ns,
                    "confirmation_timeout",
                )
            elif route.route is GraspRoute.BREAKUP:
                return self._enter_breakup_only_search(timestamp_ns)
        if (
            self._near_field_route is GraspRoute.DIRECT_NEAR
            and self._near_field_pickup.active_plan is None
            and self._near_field_pickup.state is not GripperWidthPickupState.ALIGNING
            and not self._near_field_pickup.can_commit_preparation(timestamp_ns, preparation)
            and self._near_field_confirmation_started_ns is not None
            and timestamp_ns - self._near_field_confirmation_started_ns
            >= round(self._near_field_handoff_timeout_ms() * 1_000_000.0)
        ):
            timeout_reason = "confirmation_timeout"
            if (
                self._near_field_pickup.locked_ids is not None
                and self._near_field_scene_evidence_unavailable(timestamp_ns)
            ):
                timeout_reason = "stationary_evidence_timeout"
            return self._return_to_near_field_search(
                timestamp_ns,
                timeout_reason,
            )
        step_preparation, _ = self._preparation_with_current_alignment(
            step_preparation,
            timestamp_ns,
        )
        plan = step_preparation.selection.plan if step_preparation is not None else None
        outside_zone_grasp = plan is not None and self._plan_grasps_outside_zone_target(plan)
        opening_sweep = (step_preparation is not None and step_preparation.ready
                         and pickup.can_commit_preparation(timestamp_ns, step_preparation)
                         and pickup.opening_sweep_target_ids(step_preparation))
        clipped_stroke_mm = 0.0
        if plan is not None and pickup.active_plan is None and self._latest_heading_rad is not None:
            heading = self._latest_heading_rad + plan.alignment_angle_rad
            if task is not None and task.side_grasp is not None:
                original = preparation.selection.plan if preparation is not None else plan
                blocked = self._side_handoff_blocker(timestamp_ns, task, original or plan, heading)
                if (blocked == "field_boundary" and not opening_sweep and original is not None
                        and original.alignment_angle_rad == 0.0 and plan.alignment_angle_rad == 0.0
                        and pickup.can_commit_preparation(timestamp_ns, step_preparation)):
                    fitted = self._fit_side_grasp_at_field_edge(timestamp_ns, task, plan, heading)
                    if fitted is not plan:
                        clipped_stroke_mm = plan.forward_distance_mm-fitted.forward_distance_mm
                        plan = fitted
                        step_preparation = replace(step_preparation, selection=replace(
                            step_preparation.selection, plan=plan))
                        blocked = self._side_handoff_blocker(timestamp_ns, task, plan, heading)
                if blocked is not None and not opening_sweep:
                    return self._abort_side_grasp(timestamp_ns, blocked)
                # Pickup must take the closed-jaw retreat when opening_sweep
                # is present. It validates a new forward plan after the retreat.
                path_clear = True
            else:
                observed_blocked = self._observed_grasp_path_blocked(
                    timestamp_ns, heading, plan.forward_distance_mm,
                    allow_partial_exemption=outside_zone_grasp,
                )
                static = self._near_field_static_path(
                    heading, plan.forward_distance_mm/1000, grasping=True,
                    check_safe_zone=not outside_zone_grasp,
                )
                if observed_blocked or (static is not None and static.clear is False):
                    prior = self._near_field_handoff_prior
                    target = (self._track_for_id(prior.source_track_id) if prior is not None else None)
                    if target is None:
                        target = self._selected_target()
                    if target is not None:
                        point = self._current_ground_point_for_track(target, timestamp_ns)
                        if point is not None:
                            detour = self._maybe_begin_side_grasp(
                                timestamp_ns, target, point, plan=plan,
                                observed_blocked=observed_blocked,
                            )
                            if detour is not None:
                                return detour
                if observed_blocked:
                    return self._return_to_near_field_search(timestamp_ns, "grasp_observed_safe_zone_blocked")
        if (path_clear is False and plan is not None and pickup.active_plan is None
                and self._complete_observed_grasp_zone() is not None):
            # Runtime may have checked the path before this tick ingested a clearer entrance.
            path_clear = self._near_field_path_clear(plan, self._latest_heading_rad)
        if (
            plan is not None
            and preparation is not None
            and self._near_field_route is not GraspRoute.DECIDING
            and plan.alignment_angle_rad == 0.0
            and path_clear is None
            and (
                self._near_field_pickup.locked_ids is None
                or self._near_field_pickup.locked_ids == plan.member_ids
            )
            and not self._near_field_pickup.alignment_timeout_reached(
                timestamp_ns
            )
        ):
            self._near_field_pickup.hold_for_static_path_validation(
                timestamp_ns,
                plan.member_ids,
            )
            return self._decision(
                timestamp_ns, 0.0, 0.0,
                "near_field_waiting_for_static_path_validation",
                posture=GripperPosture.TRANSPORT,
                soft_brake=True,
            )
        retreat_clear = True
        if pickup.state is GripperWidthPickupState.OPENING_RETREAT or opening_sweep:
            retreat_distance = (max(0.0, pickup.retreat_distance_m
                    - ((pickup._distance_start or 0.0) - (cumulative_distance_m or 0.0)))
                if pickup.state is GripperWidthPickupState.OPENING_RETREAT
                else pickup.opening_retreat_required_distance_m(step_preparation))
            if task is not None and task.side_grasp is not None:
                position, heading = self.estimated_field_position, self._latest_heading_rad
                if position is None or heading is None:
                    return self._abort_side_grasp(timestamp_ns, "opening_retreat_path_unavailable")
                scene = self._side_grasp_scene(timestamp_ns, task.side_grasp.scene)
                retreat_clear = scene.travel_blocker(
                    position, advance(position, heading, -retreat_distance*1000),
                    allow_exit=True, retreating=True) is None
            else:
                retreat_clear = self._opening_retreat_path_clear(retreat_distance)
            if retreat_clear is None:
                # 关键定位状态不足，退出当前动作，沿用任务层换目标策略。
                return self._return_to_near_field_search(timestamp_ns, "opening_retreat_path_unavailable")
        observation = self._latest_near_observation
        if self.config.finals_single_pickup:
            observation = None
        elif self._near_field_pickup.state is GripperWidthPickupState.VERIFY_CARGO:
            observation = self._confirmed_supply_frame(
                observation, timestamp_ns, floor_ns=self._near_field_pickup._near_capture_floor_ns,
                max_age_ns=self._near_field_pickup.age_ns)
        try:
            decision = self._near_field_pickup.step(
                timestamp_ns,
                step_preparation,
                cumulative_distance_m=cumulative_distance_m,
                path_clear=True if path_clear is None else path_clear,
                opening_retreat_path_clear=retreat_clear,
                heading_rad=self._latest_heading_rad,
                near_observation=observation,
                entry_counts=self._entry_counts(observation),
                carried_classes=self._transport_target_classes,
                first_delivery=self._needs_first_green,
                capacity=self._supply_capacity(),
                load_violation_checks_enabled=self.config.grasp_load_violation_checks_enabled,
                wheel_speeds_m_s=self._latest_speed_feedback,
                near_detection_max_wheel_speed_m_s=self.config.near_detection_max_wheel_speed_m_s,
            )
        except ValueError as exc:
            if "servo commands outside [0,180]" not in str(exc):
                raise
            self._near_field_last_failure_diagnostic = (
                "servo_command_out_of_range "
                f"session={self._near_field_session_id} error={exc}"
            )
            return self._return_to_near_field_search(
                timestamp_ns,
                "servo_command_out_of_range",
            )
        if clipped_stroke_mm > 0.0 and pickup.active_plan is plan:
            decision = replace(decision, reason=f"{decision.reason}:side_grasp_field_trim_mm={clipped_stroke_mm:.1f}")
        if decision.reason == "align_group_envelope" and self._grasp_task is not None:
            self._grasp_task.alignment_used = True
        if outside_zone_grasp and pickup.active_plan is plan and self._grasp_task is not None:
            self._grasp_task.outside_zone_grasp = True
        if decision.reason == "opening_retreat_settled_reobserve":
            # 给后退后的真实静止场景独立观察窗口；整个抓取任务截止时间不变。
            self._near_field_confirmation_started_ns = timestamp_ns
            self._near_field_stop_deadline_ns = timestamp_ns + self._near_field_pickup.stationary_wait_timeout_ns
            if task is not None:
                task.scene_floor_ns = pickup._rejected_capture_ns
                if task.side_grasp is not None:
                    self._near_field_route = GraspRoute.DECIDING
                    self._near_field_confirmation_started_ns = None
        if decision.reason.startswith("near_cargo_"):
            return self._begin_misgrasp_recovery(timestamp_ns, decision.reason)
        if decision.reason.startswith("opening_retreat_orange_followed_robot:"):
            return self._release_misgrasp(timestamp_ns, decision.reason, breakup=False)
        if (
            decision.state is GripperWidthPickupState.ABORTED
            and decision.reason != "near_field_path_blocked"
        ):
            self._near_field_last_failure_diagnostic = (
                "near_field_motion_failure "
                f"session={self._near_field_session_id} "
                f"reason={decision.reason} "
                f"progress_mm={self._near_field_pickup.progress_mm(cumulative_distance_m):.1f} "
                f"observation_age_ms={self._preparation_observation_age_ms(step_preparation, timestamp_ns)} "
                f"preparation_age_ms={self._preparation_result_age_ms(step_preparation, timestamp_ns)}"
            )
            if decision.reason in {
                "critical_odometry_unavailable",
                "encoder_direction_mismatch",
                "encoder_no_forward_progress",
                "near_endpoint_stop_unconfirmed",
            }:
                self._remember_near_field_failure(
                    timestamp_ns,
                    decision.reason,
                    step_preparation,
                )
                return self._return_to_near_field_search(
                    timestamp_ns,
                    f"near_field_motion_failure:{decision.reason}",
                )
            return self._return_to_near_field_search(
                timestamp_ns,
                f"pickup_aborted:{decision.reason}",
            )
        if decision.reason == "near_field_path_blocked":
            if task is not None and task.side_grasp is not None:
                return self._return_to_near_field_search(
                    timestamp_ns,
                    "static_path_blocked",
                    static_diagnostic=(
                        "near_field_route_failure "
                        f"kind={decision.reason} route=side_grasp session={self._near_field_session_id} "
                        f"field_clearance_mm={self.config.side_grasp_clearance_mm} "
                        f"safe_zone_margin_mm={self.config.side_grasp_safe_zone_margin_mm}"
                    ),
                )
            plan_heading = (
                None if plan is None or self._latest_heading_rad is None
                else self._latest_heading_rad + plan.alignment_angle_rad
            )
            static_path = (
                None if plan is None or plan_heading is None
                else self._near_field_static_path(
                    plan_heading, plan.forward_distance_mm / 1000.0, grasping=True,
                    check_safe_zone=not outside_zone_grasp)
            )
            static_diagnostic = (
                "near_field_route_failure "
                f"kind={decision.reason} session={self._near_field_session_id} "
                f"field_position={self.estimated_field_position} "
                f"heading_rad={self._latest_heading_rad} "
                f"plan_heading_rad={plan_heading} "
                f"safe_zone_blocked={None if static_path is None else static_path.safe_zone} "
                f"field_boundary_blocked={None if static_path is None else static_path.field_boundary} "
                f"forward_distance_mm={None if plan is None else plan.forward_distance_mm} "
                f"field_bounds_mm={self._physical_field_bounds()} "
                f"field_clearance_mm={self.config.grasp_field_clearance_mm}"
            )
            # Moving objects cannot resolve a field boundary or safe-zone
            # intersection. Keep searching for a statically valid approach.
            return self._return_to_near_field_search(
                timestamp_ns,
                "static_path_blocked",
                static_diagnostic=static_diagnostic,
            )
        if decision.reason.startswith("candidate_replan:"):
            self._near_field_last_failure_diagnostic = (
                "near_field_route_failure "
                f"kind={decision.reason} session={self._near_field_session_id}"
            )
            geometric_block = any(
                token in decision.reason
                for token in (
                    "blocked_target:",
                    "side_adjacent_incompatible",
                    "orange_not_isolated_track:",
                    "maximum_opening_exceeded",
                    "left_tip_y_mm",
                    "right_tip_y_mm",
                )
            )
            return self._route_after_near_field_failure(
                timestamp_ns,
                reason="candidate_replan",
                geometric_block=geometric_block,
            )
        if decision.reason in {"candidate_replan_exhausted", "alignment_timeout", "stationary_stop_timeout"}:
            self._near_field_last_failure_diagnostic = (
                "near_field_route_failure "
                f"kind={decision.reason} session={self._near_field_session_id}"
            )
            return self._route_after_near_field_failure(
                timestamp_ns,
                reason=(
                    "confirmation_timeout"
                    if decision.reason == "alignment_timeout"
                    else "candidate_replan_exhausted"
                ),
            )
        return self._near_field_decision(timestamp_ns, decision)

    def _hold_or_restart_green_target(
        self,
        timestamp_ns: int,
    ) -> MatchDecision:
        """目标短时失鲜先停车等待，超时后重新解团，禁止旧坐标驱动旋转。"""

        lost_since = self._green_align_lost_since_ns
        if lost_since is None:
            lost_since = timestamp_ns
            self._green_align_lost_since_ns = timestamp_ns
        if timestamp_ns - lost_since < self._green_align_hold_ns:
            target = self._selected_target()
            cause = ("target_missing" if target is None else
                     "ground_point_missing" if target.ground_point is None else
                     "target_excluded_or_pose_unavailable")
            scene = self._latest_perception
            capture_age_ms = None if scene is None else (timestamp_ns - scene.capture_timestamp_ns) / 1e6
            ready_age_ms = None if scene is None else (timestamp_ns - scene.result_timestamp_ns) / 1e6
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "green_align_waiting_for_current_ground_point:"
                f"cause={cause},confirmation=not_required,capture_age_ms={capture_age_ms},"
                f"stationary_since_ns={self.grasp_stationary_since_ns(timestamp_ns)},"
                f"ready_age_ms={ready_age_ms},preparation_age_ms=none,"
                f"geometry_capture_ns={self._green_geometry_capture_ns},"
                f"geometry_deadline_ns={self._green_geometry_deadline_ns},"
                f"deadline_ns={lost_since + self._green_align_hold_ns}",
                posture=GripperPosture.TRANSPORT,
            )
        if self._greedy_active:
            if self._greedy_selected_target_missing(timestamp_ns):
                alternative = self._find_approach_seed(
                    timestamp_ns,
                    minimum_last_seen_ns=self._greedy_started_ns,
                    prefer_nearest=True,
                )
                if alternative is not None:
                    self._near_field_handoff_prior = None
                    return self._begin_green_transport(
                        timestamp_ns,
                        alternative,
                        group_preview=True,
                    )
                return self._finish_greedy_pickup(
                    timestamp_ns,
                    "target_disappeared_no_next_target",
                )
            return self._finish_greedy_pickup(
                timestamp_ns,
                "target_geometry_unavailable",
            )
        self._green_align_lost_since_ns = None
        return self._return_to_near_field_search(timestamp_ns, "target_geometry_lost")

    def _greedy_selected_target_missing(self, timestamp_ns: int) -> bool:
        """判断补夹锁定入口是否真的不再可跟踪。"""

        target = self._selected_target()
        # A visible track with a temporarily missing K0/class-quality
        # measurement is not a disappearance.  Keep its identity fixed and
        # let the normal geometry/confirmation path hold or finish the load.
        return target is None or not self._target_is_fresh(target, timestamp_ns)

    def _selected_green_point(
        self, timestamp_ns: int, *, allow_cached_geometry: bool = False,
    ) -> GroundPoint | None:
        """Return the selected target in the current robot frame.

        A target observation is expressed at its camera capture time.  When
        there is enough recorded encoder/IMU history, transform it through
        that capture pose and the current pose. During approach only, missing
        K0 may use the last reliable field anchor until its fixed deadline.
        This never creates a new measurement or a near-field grasp plan.
        """

        # Leave map-only obstruction of an already selected target to the path check.
        target = self._selected_target()
        if (target is None or not self._selected_green_is_usable(target)
                or self._candidate_in_safe_zone(target, use_field_fallback=False)):
            return None
        if (
            self._target_is_fresh(target, timestamp_ns)
            and target.ground_point is not None
        ):
            current = self._ground_point_at_now(
                target.ground_point,
                target.last_seen_timestamp_ns,
                timestamp_ns,
            )
            if current is None:
                # A capture at this exact control time is valid even when the
                # history has only one sample; no motion compensation is then
                # needed.
                if target.last_seen_timestamp_ns == timestamp_ns:
                    current = target.ground_point
                else:
                    return None
            self._selected_green_ground = current
            if (self._green_geometry_capture_ns != target.last_seen_timestamp_ns
                    or self._green_geometry_deadline_ns is None):
                self._green_geometry_capture_ns = target.last_seen_timestamp_ns
                pose = self._pose_at(timestamp_ns)
                self._green_geometry_field_point = (
                    None if pose is None else self._field_point_from_pose(pose, current)
                )
                scene = self._latest_perception
                delay_ns = (0 if scene is None else
                            max(0, scene.result_timestamp_ns - scene.capture_timestamp_ns))
                interval_ns = self._perception_interval_ns or 250_000_000
                self._green_geometry_deadline_ns = target.last_seen_timestamp_ns + max(
                    round(self.config.green_max_age_ms * 1e6), delay_ns + 2 * interval_ns,
                )
            if self._green_target_field_point is None:
                pose = self._pose_at(target.last_seen_timestamp_ns)
                if pose is not None:
                    self._green_target_field_point = self._field_point_from_pose(
                        pose,
                        target.ground_point,
                    )
            return current
        if (allow_cached_geometry and target.ground_point is None
                and self._green_geometry_capture_ns is not None
                and self._green_geometry_deadline_ns is not None
                and self._green_geometry_capture_ns <= timestamp_ns <= self._green_geometry_deadline_ns
                and self._green_geometry_field_point is not None):
            pose = self._pose_at(timestamp_ns)
            if pose is not None:
                dx = self._green_geometry_field_point.x - pose.position.x
                dy = self._green_geometry_field_point.y - pose.position.y
                cosine, sine = math.cos(pose.heading_rad), math.sin(pose.heading_rad)
                return GroundPoint(cosine * dx + sine * dy, -sine * dx + cosine * dy)
        return None

    def _step_transport_close(self, timestamp_ns: int) -> MatchDecision:
        """合爪完成后直接进入场地坐标运输，不扫描安全区。"""

        if not self._gripper_action_completed(timestamp_ns):
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "closing_gripper_for_transport",
                posture=GripperPosture.CLOSED,
            )
        self._transport_target_classes = (TargetClass.GREEN_SUPPLY,) * max(1, self._green_preclose_carried_count)
        self._cargo_capture_floor_ns = timestamp_ns
        if not self._cargo_is_legal():
            return self._begin_misgrasp_recovery(timestamp_ns, "invalid_cargo_count_or_classes")
        retreat = self._edge_grasp_retreat_for(
            timestamp_ns, (self._gripper_phase_started_ns or timestamp_ns)+self._gripper_full_travel_time_ns,
            None, ())
        if retreat is not None:
            return self._begin_edge_grasp_retreat(timestamp_ns, retreat)
        return self._start_safe_zone_transport(
            timestamp_ns,
            transport_opened=False,
            posture=GripperPosture.CLOSED,
            reason="gripper_closed_start_safe_zone_d1_line",
        )

    def _edge_grasp_retreat_for(
        self, timestamp_ns: int, close_ready_ns: int, angles_deg: tuple[float, float] | None,
        members: tuple[GraspTarget, ...],
    ) -> EdgeGraspRetreat | None:
        static_map = self._breakup_static_map
        if (not self._dynamic_breakup_enabled or self.config.edge_grasp_retreat_distance_m == 0.0
                or static_map is None):
            return None
        zone = self._complete_observed_grasp_zone()
        task = self._grasp_task
        if task is None or not task.outside_zone_grasp:
            # Use the captured K0 of every picked member. An updated tracker
            # position after closing could already belong to carried cargo.
            points = []
            for member in members:
                item = member.observation
                pose = self._pose_at(item.capture_timestamp_ns)
                if pose is not None and item.ground_point is not None:
                    points.append(self._field_point_from_pose(pose, item.ground_point))
            if not points:
                point = task.entry_field if task is not None else self._green_target_field_point
                if point is not None:
                    points.append(point)
            if not any(safe_zone_intersection(
                    static_map, point, point, self.config.edge_grasp_margin_x_mm,
                    observed_zone=zone, margin_y_mm=self.config.edge_grasp_margin_y_mm)
                    is True for point in points):
                return None
        return EdgeGraspRetreat(max(timestamp_ns, close_ready_ns), angles_deg, zone)

    def _begin_edge_grasp_retreat(self, timestamp_ns: int, retreat: EdgeGraspRetreat) -> MatchDecision:
        self._finish_noncontact()
        self._greedy_active = False
        self._grasp_task = None
        self._edge_grasp_retreat = retreat
        self._edge_grasp_delivery_committed = True
        self.state = MatchState.TRANSPORT_EDGE_RETREAT
        return self._decision(timestamp_ns, 0.0, 0.0,
            f"edge_grasp_retreat_start:distance_m={self.config.edge_grasp_retreat_distance_m:g}",
            gripper_angles_deg=retreat.angles_deg, soft_brake=True)

    def _step_edge_grasp_retreat(self, timestamp_ns: int) -> MatchDecision:
        retreat = self._edge_grasp_retreat
        assert retreat is not None
        if timestamp_ns < retreat.close_ready_ns:
            return self._decision(timestamp_ns, 0.0, 0.0,
                f"edge_grasp_retreat_wait_close:deadline_ns={retreat.close_ready_ns}",
                gripper_angles_deg=retreat.angles_deg, soft_brake=True)
        if retreat.finish_reason is None:
            distance_m = self.config.edge_grasp_retreat_distance_m
            command = self._noncontact_motion(
                timestamp_ns, "edge_grasp_retreat", target=-distance_m,
                speed=self.config.misgrasp_recheck_speed_m_s, stop_on_arrival=True,
                tolerance=min(self.config.noncontact_distance_tolerance_m, distance_m/10),
            )
            if command.complete:
                retreat.finish_reason = "complete"
            elif command.timed_out:
                retreat.finish_reason = command.reason
            else:
                if command.linear_velocity_m_s < 0.0:
                    position, heading = self.estimated_field_position, self._latest_heading_rad
                    static_map = self._breakup_static_map
                    if position is None or heading is None or static_map is None:
                        retreat.finish_reason = "path_geometry_unavailable"
                    else:
                        sweep_m = max(command.position_error, command.braking_distance)
                        end = advance(position, heading, -sweep_m*1000)
                        zone = self._complete_observed_grasp_zone() or retreat.observed_zone
                        if not relocation_segment_clear(
                                static_map, position, end, self._physical_field_bounds(),
                                self.config.edge_grasp_retreat_field_clearance_mm,
                                zone_margin_mm=self.config.edge_grasp_retreat_safe_zone_margin_mm,
                                observed_zone=zone):
                            retreat.finish_reason = "path_blocked"
                if retreat.finish_reason is None:
                    return replace(self._noncontact_decision(timestamp_ns, command),
                                   gripper_angles_deg=retreat.angles_deg)

        if retreat.finish_reason != "complete" and not self._safe_zone_vehicle_stopped(timestamp_ns):
            return self._decision(timestamp_ns, 0.0, 0.0,
                f"edge_grasp_retreat_braking:{retreat.finish_reason}",
                gripper_angles_deg=retreat.angles_deg, soft_brake=True)
        self._finish_noncontact()
        self._near_cargo_route_changed = False
        reason = f"edge_grasp_retreat_{retreat.finish_reason}_start_d1"
        delivery = self._start_safe_zone_transport(timestamp_ns, transport_opened=False,
            posture=GripperPosture.CLOSED, reason=reason)
        return replace(delivery, gripper_angles_deg=retreat.angles_deg, soft_brake=True,
                       reason=reason if delivery.reason == reason else f"{reason}:{delivery.reason}")

    def _start_safe_zone_transport(
        self,
        timestamp_ns: int,
        *,
        transport_opened: bool,
        posture: GripperPosture,
        reason: str,
    ) -> MatchDecision:
        """初始化 d1 安全区运输路线并返回首个路线意图。"""

        self._edge_grasp_retreat = None
        self._reset_d1_detour()

        self._d3_delivery = None
        self._safe_zone_nominal_observation_pending = False
        # Legal closed cargo hands ownership to transport, including recovery
        # after a failed pickup. Its old grasp deadline cannot cancel delivery.
        self._grasp_task = None
        self._safe_zone_final_forward_until_ns = None
        if self._transport_target_classes and self._cargo_capture_floor_ns is None:
            self._cargo_capture_floor_ns = timestamp_ns
        self.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
        self._transport_opened = transport_opened
        self._gripper_phase_started_ns = None
        self._safe_zone_phase = "align_d1_line"
        self._safe_zone_calibration_deadline_ns = None
        self._safe_zone_calibration_relocated = False
        self._safe_zone_calibration_reposition_target = None
        self._safe_zone_calibration_retreat_base_distance_m = None
        self._safe_zone_search_failed_reposition_targets.clear()
        self._safe_zone_identity_turn_attempted = False
        self._safe_zone_observation_frame = None
        self._safe_zone_observation_deadline_ns = None
        self._safe_zone_confirmation_deadline_ns = None
        self._action_settle_phase = None
        self._action_settle_until_ns = None
        self._transport_forward_base_distance_m = None
        self._transport_forward_distance_m = None
        self._safe_zone_key_samples = []
        self._safe_zone_key_last_frame = None
        self._safe_zone_key_reobserve_until_ns = None
        self._safe_zone_key_reobserve_frame_floor = None
        self._safe_zone_keypoint_reverse_base_distance_m = None
        self._safe_zone_keypoint_reverse_attempted = False
        self._safe_zone_calibration_snapshot = None
        self._safe_zone_calibration_zone = None
        self._safe_zone_keys = None
        self._safe_zone_calibration_pose = None
        self._safe_zone_d1_opposite_fit = None
        self._safe_zone_calibration_heading_rad = None
        self._safe_zone_calibration_prior = None
        self._safe_zone_d1_capture_floor_ns = None
        self._safe_zone_d2_capture_floor_ns = None
        self._delivery_background_close_floor_ns = None
        self._safe_zone_calibration_last_failure = None
        self._safe_zone_stop_since_ns = None
        self._safe_zone_bbox_turn_direction = None
        self._return_phase = "idle"
        self._safe_zone_exit_base_distance_m = None
        self._d1_line_heading_rad = None
        self._d1_line_distance_m = None
        self._d1_line_start_position = None
        self._d1_calibration_offset_mm = (
            self.config.safe_zone_calibration_start_offset_mm
        )
        self._d2_line_heading_rad = None
        self._d2_line_distance_m = None
        self._d2_line_start_position = None
        self._search_frame_floor = None
        severe_route_invalid = (self._last_severe_yaw is not None
                                and self._last_severe_yaw[0] > self._heading_anchor_ns)
        if self._heading_requires_visual_correction or severe_route_invalid:
            self._begin_safe_zone_acquisition(timestamp_ns)
            cause = "severe_yaw" if severe_route_invalid else "heading_gap"
            return self._decision(timestamp_ns, 0.0, 0.0,
                f"safe_zone_{cause}_start_nominal_reacquisition", posture=GripperPosture.CLOSED)
        position = self.estimated_field_position
        d1_target = self._safe_zone_d1_target()
        if position is not None and self._safe_zone_forward_y_sign * (
            position.y - d1_target.y
        ) >= -self.config.transport_align_tolerance_mm:
            minimum_target = self._safe_zone_d1_target_for_offset(
                self.config.safe_zone_calibration_min_offset_mm
            )
            if self._safe_zone_forward_y_sign * (
                position.y - minimum_target.y
            ) > self.config.transport_align_tolerance_mm:
                self._d1_calibration_offset_mm = (
                    self.config.safe_zone_calibration_min_offset_mm
                )
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "gripper_closed_too_close_for_d1_calibration_reposition",
                    posture=posture,
                )
            half_width_mm = self.config.safe_zone_d1_calibration_x_half_width_mm
            if abs(position.x - d1_target.x) > half_width_mm:
                return self._decision(
                    timestamp_ns, 0.0, 0.0,
                    f"gripper_closed_d1_x_outside_calibration_range:"
                    f"x_mm={position.x:.1f},target_x_mm={d1_target.x:.1f},half_width_mm={half_width_mm:g}",
                    posture=posture,
                )
            self._safe_zone_phase = "stopping_before_calibration"
            self.state = MatchState.TRANSPORT_RELEASE
            return self._decision(
                timestamp_ns, 0.0, 0.0,
                "gripper_closed_already_beyond_d1_start_calibration",
                posture=posture,
            )
        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            reason,
            posture=posture,
        )

    def _transport_safe_zone_color(self) -> SafeZoneColor:
        return SafeZoneColor(self._team_color.value)

    def _delivery_entrance(self, timestamp_ns: int) -> SafeZoneEntrance | None:
        scene = self._latest_perception
        if scene is None or scene.field_features is None or not self._fresh_perception(scene, timestamp_ns):
            return None
        expected = self._transport_safe_zone_color()
        zones = sorted(scene.field_features.safe_zones, key=lambda zone: zone.confidence, reverse=True)
        for zone in zones:
            if (zone.physical_color is expected or (
                    zone.physical_color is SafeZoneColor.UNKNOWN
                    and scene is self._safe_zone_calibration_snapshot and zone is self._safe_zone_calibration_zone)):
                entrance = self._visible_safe_zone_entrance(zone, scene, color=self._team_color)
                if entrance is not None:
                    return entrance
        return None

    def _own_safe_zone_observation(self):
        perception = self._latest_perception
        if (
            perception is None
            or perception.dropped_stale_age_ms is not None
            or perception.field_features is None
        ):
            return None
        expected = self._transport_safe_zone_color()
        frame = (perception.frame_sequence, perception.capture_timestamp_ns, expected)
        if (self._safe_zone_observation_frame == frame
                and self._safe_zone_observation_zones is perception.field_features.safe_zones):
            return self._safe_zone_selected_observation
        self._safe_zone_observation_frame = frame
        self._safe_zone_observation_zones = perception.field_features.safe_zones
        own = tuple(zone for zone in perception.field_features.safe_zones if zone.physical_color is expected)
        unknown = tuple(zone for zone in perception.field_features.safe_zones
                        if zone.physical_color is SafeZoneColor.UNKNOWN)
        complete = (tuple(zone for zone in own if self._safe_zone_bbox_fully_visible(zone))
                    or tuple(zone for zone in unknown if self._safe_zone_bbox_fully_visible(zone)))
        candidates = complete or own or unknown
        selected = max(candidates, key=lambda zone: zone.confidence, default=None)
        # 多个框时先选能解出目的区的几何；不能一直追最高分的错误身份框。
        prior = self._pose_at(perception.capture_timestamp_ns)
        position, heading = self.estimated_field_position, self._latest_heading_rad
        prior_pose = (FieldPose2D(prior.position, prior.heading_rad) if prior is not None
                      else FieldPose2D(position, heading) if position is not None and heading is not None
                      else None)
        if len(complete) > 1 and self._safe_zone_corner_localizer is not None and prior_pose is not None:
            for candidate in sorted(candidates, key=lambda zone: zone.confidence, reverse=True):
                if not any(self._safe_zone_pair_points_visible(candidate, pair)
                           for pair in ((0, 1), (0, 2))):
                    continue
                localization = self._safe_zone_corner_localizer.localize(
                    replace(perception.field_features, safe_zones=(candidate,)),
                    prior_pose=prior_pose, current_timestamp_ns=perception.result_timestamp_ns,
                    approach_from_field=True)
                if localization.observation is not None and localization.observation.physical_color is expected:
                    selected = candidate
                    break
        self._safe_zone_selected_observation = selected
        return selected

    def _safe_zone_required_indices(self) -> tuple[int, int]:
        """优先对侧点；首帧改用实际可定位的点对，采样期间锁定。"""
        if self._safe_zone_key_samples:
            return (0, 2) if self._safe_zone_key_samples[0][2] is not None else (0, 1)
        zone = self._own_safe_zone_observation()
        perception = self._latest_perception
        if zone is None or perception is None or perception.field_features is None:
            return (0, 1)
        frame = (perception.frame_sequence, perception.capture_timestamp_ns)
        if frame == self._safe_zone_pair_frame:
            return self._safe_zone_pair_indices
        width, _ = perception.field_features.image_size
        preferred = (0, 2) if zone.box.x_min + zone.box.x_max < width else (0, 1)
        alternate = (0, 1) if preferred == (0, 2) else (0, 2)
        self._safe_zone_pair_frame = frame
        self._safe_zone_pair_indices = preferred
        if not self._safe_zone_bbox_fully_visible(zone):
            return preferred
        localizer = self._safe_zone_corner_localizer
        position, heading = self.estimated_field_position, self._latest_heading_rad
        for indices in (preferred, alternate):
            if not self._safe_zone_pair_points_visible(zone, indices):
                continue
            points = (zone.ground_anchor, zone.image_left_landmark, zone.image_right_landmark)
            if any(points[index].ground is None for index in indices):
                continue
            if localizer is None or position is None or heading is None:
                self._safe_zone_pair_indices = indices
                break
            unused = 1 if indices == (0, 2) else 2
            cleared = replace(points[unused], ground=None, undistorted=None, confidence=0.0)
            candidate = replace(zone, **{
                "image_left_landmark" if unused == 1 else "image_right_landmark": cleared})
            localization = localizer.localize(
                replace(perception.field_features, safe_zones=(candidate,)),
                prior_pose=FieldPose2D(position, heading),
                current_timestamp_ns=perception.result_timestamp_ns,
                approach_from_field=True)
            if (localization.observation is not None
                    and localization.observation.physical_color is self._transport_safe_zone_color()):
                self._safe_zone_pair_indices = indices
                break
        return self._safe_zone_pair_indices

    def _safe_zone_required_keypoints(self, zone: SafeZoneObservation):
        points = (zone.ground_anchor, zone.image_left_landmark, zone.image_right_landmark)
        return tuple(points[index] for index in self._safe_zone_required_indices())

    def _safe_zone_has_required_ground_keypoints(self, zone: SafeZoneObservation | None) -> bool:
        return zone is not None and all(
            point.undistorted is not None and point.ground is not None
            for point in self._safe_zone_required_keypoints(zone)
        )

    @staticmethod
    def _safe_zone_keypoint_count(zone: SafeZoneObservation | None) -> int:
        """返回当前帧同时具有像素和地面坐标的安全区关键点数量。"""

        if zone is None:
            return 0
        return sum(
            keypoint.undistorted is not None and keypoint.ground is not None
            for keypoint in (
                zone.ground_anchor,
                zone.image_left_landmark,
                zone.image_right_landmark,
            )
        )

    def _safe_zone_bbox_center_text(self) -> str:
        """返回当前安全区 bbox 与图像水平中心，供现场诊断使用。"""

        perception = self._latest_perception
        zone = self._own_safe_zone_observation()
        if perception is None or perception.field_features is None or zone is None:
            return "none"
        image_width, _ = perception.field_features.image_size
        bbox_center_u = 0.5 * (zone.box.x_min + zone.box.x_max)
        box = zone.box
        return (f"bbox_u={bbox_center_u:.1f},image_center_u={image_width / 2.0:.1f},"
                f"bbox_xyxy=({box.x_min:.1f},{box.y_min:.1f},{box.x_max:.1f},{box.y_max:.1f}),"
                f"bbox_fully_visible={self._safe_zone_bbox_fully_visible(zone)}")

    def _safe_zone_bbox_fully_visible(self, zone: SafeZoneObservation | None) -> bool:
        """上沿允许贴到 0 px，左右和下沿保留配置余量。"""
        perception = self._latest_perception
        if zone is None or perception is None or perception.field_features is None:
            return False
        return self._safe_zone_box_inside_image(zone, perception.field_features.image_size)

    def _safe_zone_box_inside_image(self, zone: SafeZoneObservation, image_size: tuple[int, int]) -> bool:
        width, height = image_size
        margin = self.config.safe_zone_bbox_edge_margin_px
        box = zone.box
        return (margin <= box.x_min < box.x_max <= width - margin
                and 0.0 <= box.y_min < box.y_max <= height - margin)

    def _visible_safe_zone_entrance(
        self, zone: SafeZoneObservation, perception: PerceptionSnapshot, *, color: TeamColor,
    ) -> SafeZoneEntrance | None:
        features = perception.field_features
        localizer, static_map = self._safe_zone_corner_localizer, self._breakup_static_map
        if (features is None or localizer is None or static_map is None
                or features.frame_sequence != perception.frame_sequence
                or features.capture_timestamp_ns != perception.capture_timestamp_ns
                or not self._safe_zone_box_inside_image(zone, features.image_size)):
            return None
        if features is not self._safe_zone_entrance_frame:
            self._safe_zone_entrance_frame = features
            self._safe_zone_entrances.clear()
        key = (id(zone), color)
        if key in self._safe_zone_entrances:
            return self._safe_zone_entrances[key]
        width, height = features.image_size
        margin = self.config.safe_zone_bbox_edge_margin_px
        points = (zone.image_left_landmark, zone.image_right_landmark, zone.ground_anchor)
        if any(point.undistorted is None or not (
                margin <= point.undistorted.u <= width - margin
                and 0.0 <= point.undistorted.v <= height - margin) for point in points):
            return None
        left, right, divider = (point.ground for point in points)
        if left is None or right is None or divider is None:
            return None
        landmarks = static_map.safe_zone_landmarks_for(color)
        polygon = static_map.safe_zone_polygon_field(color)
        if landmarks is None or not landmarks.measured or not landmarks.usable or polygon is None:
            return None
        entrance = SafeZoneEntrance.from_points(left, right, divider, landmarks, polygon, localizer.config)
        self._safe_zone_entrances[key] = entrance
        return entrance

    def _safe_zone_snapshot_recent(self, perception: PerceptionSnapshot, timestamp_ns: int) -> bool:
        localizer = self._safe_zone_corner_localizer
        max_age_ms = localizer.config.max_observation_age_ms if localizer is not None else self.config.green_max_age_ms
        return (perception.dropped_stale_age_ms is None
                and 0 <= timestamp_ns - perception.capture_timestamp_ns <= round(max_age_ms * 1e6))

    def _safe_zone_required_points_visible(
        self,
        zone: SafeZoneObservation | None,
    ) -> bool:
        """D1 需要完整框和所选两点，未用的角点可缺失。"""

        return (self._safe_zone_bbox_fully_visible(zone)
                and self._safe_zone_pair_points_visible(zone, self._safe_zone_required_indices()))

    def _safe_zone_pair_points_visible(
        self, zone: SafeZoneObservation | None, indices: tuple[int, int],
    ) -> bool:

        perception = self._latest_perception
        if zone is None or perception is None or perception.field_features is None:
            return False
        width, height = perception.field_features.image_size
        margin = self.config.safe_zone_bbox_edge_margin_px
        return all(
            point.undistorted is not None
            and margin <= point.undistorted.u <= width - margin
            and 0.0 <= point.undistorted.v <= height - margin
            for point in ((zone.ground_anchor, zone.image_left_landmark, zone.image_right_landmark)[index]
                          for index in indices)
        )

    def _safe_zone_forward_heading_rad(self) -> float:
        """返回从 d2 驶入己方安全区的场地航向。"""

        return self._safe_zone_forward_y_sign * math.pi / 2.0

    def _safe_zone_view_heading_rad(self) -> float:
        """从当前车心指向本趟安全区的场地中心。"""
        position = self.estimated_field_position
        static_map = self._breakup_static_map
        if position is None or static_map is None:
            return self._safe_zone_forward_heading_rad()
        polygon = static_map.safe_zone_polygon_field(TeamColor(self._transport_safe_zone_color().value))
        if polygon is None:
            return self._safe_zone_forward_heading_rad()
        lower, _, upper, _ = polygon
        return math.atan2((lower.y + upper.y) / 2 - position.y,
                          (lower.x + upper.x) / 2 - position.x)

    def _safe_zone_calibration_turn_speed(self) -> float:
        """大角度视野调整的速度上限；实际指令由反馈控制器收速。"""
        return self.config.safe_zone_fallback_max_angular_velocity_rad_s

    def _safe_zone_heading_label(self) -> str:
        """返回当前投递方向的诊断标签。"""

        if self._d3_delivery is not None:
            return f"d3_{math.degrees(self._d3_delivery.push_heading_rad):g}"
        return "90" if self._safe_zone_forward_y_sign > 0.0 else "minus_90"

    def _stop_safe_zone_view_turn_if_visible(self, timestamp_ns: int) -> MatchDecision | None:
        """目的区框完整入镜即收转；运动帧不提交位置纠偏。"""
        snapshot = self._latest_perception
        if (snapshot is None or not self._safe_zone_snapshot_recent(snapshot, timestamp_ns)
                or (self._noncontact_started_ns is not None
                    and snapshot.capture_timestamp_ns < self._noncontact_started_ns)):
            return None
        expected = self._transport_safe_zone_color()
        for zone in self._safe_zone_search_observations(timestamp_ns):
            if zone.physical_color is expected:
                break
            if zone.physical_color is SafeZoneColor.UNKNOWN:
                pose = self._localize_search_safe_zone(timestamp_ns, zone, require_stationary=False)
                if pose is not None and pose.physical_color is expected:
                    break
        else:
            return None
        self._finish_noncontact()
        self._safe_zone_phase = "stopping_after_bbox_keypoints"
        self._safe_zone_observation_deadline_ns = None
        self._safe_zone_confirmation_deadline_ns = None
        return self._decision(timestamp_ns, 0.0, 0.0,
            self._safe_zone_calibration_wait_reason(timestamp_ns, "valid_zone_brake_before_calibration"),
            posture=GripperPosture.CLOSED, soft_brake=True)

    def _step_safe_zone_bbox_key_search(
        self,
        timestamp_ns: int,
    ) -> MatchDecision:
        """己方框完整即收转；裁切时先朝目的区，再调整缺失的一侧。"""

        posture = (
            GripperPosture.CLOSED
        )
        perception = self._latest_perception
        zone = self._own_safe_zone_observation()
        if zone is None or zone.physical_color is SafeZoneColor.UNKNOWN:
            self._begin_safe_zone_acquisition(timestamp_ns, aim=zone is None)
            return self._step_safe_zone_acquisition(timestamp_ns)
        stopped = self._stop_safe_zone_view_turn_if_visible(timestamp_ns)
        if stopped is not None:
            return stopped
        # 仅缺视野才调整；框内缺点先等一轮新证据，不追两点中点。
        if (perception is not None and perception.field_features is not None
                and self._safe_zone_snapshot_recent(perception, timestamp_ns)):
            width, height = perception.field_features.image_size
            margin = self.config.safe_zone_bbox_edge_margin_px
            left_clipped = zone.box.x_min < margin
            right_clipped = zone.box.x_max > width - margin
            vertical_clipped = zone.box.y_max > height - margin
            heading = self._latest_heading_rad
            if ((left_clipped or right_clipped or vertical_clipped) and heading is not None
                    and abs(normalize_angle(self._safe_zone_view_heading_rad() - heading)) >= 0.25):
                self._safe_zone_phase = "turning_for_safe_zone_calibration"
                return self._step_safe_zone_calibration_recovery(timestamp_ns)
            if ((left_clipped and right_clipped) or vertical_clipped):
                if not self._safe_zone_keypoint_reverse_attempted:
                    self._begin_safe_zone_observation_window(timestamp_ns)
                    if timestamp_ns >= self._safe_zone_observation_deadline_ns:
                        self._begin_safe_zone_keypoint_reverse()
                        return self._step_safe_zone_keypoint_reverse(timestamp_ns)
            elif left_clipped or right_clipped:
                self._safe_zone_observation_deadline_ns = None
                self._safe_zone_confirmation_deadline_ns = None
                self._safe_zone_bbox_turn_direction = 1.0 if left_clipped else -1.0
                self._safe_zone_phase = "scanning_safe_zone_keypoints"
                return self._step_safe_zone_keypoint_scan(timestamp_ns)
        self._begin_safe_zone_keypoint_reobserve(timestamp_ns)
        return self._decision(timestamp_ns, 0.0, 0.0,
                              "safe_zone_keypoints_missing_start_reobserve", posture=posture)

    def _transport_cruise_speed(self, target: FieldPoint, start: FieldPoint | None, baseline: float) -> float:
        position = self._fallback_field_position
        if position is None or start is None or self.config.pickup_cruise_speed_scale == 1.0:
            return baseline
        dx, dy = target.x - start.x, target.y - start.y
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            return baseline
        # Along-line distance matches the coordinate crossing stop gate; a
        # lateral offset must not keep cruise speed active past the endpoint.
        remaining = ((target.x - position.x) * dx + (target.y - position.y) * dy) / length
        remaining = (remaining - self.config.transport_align_tolerance_mm) / 1000.0
        deceleration = self._near_field_pickup.deceleration_m_s2 if self._near_field_pickup is not None else 0.5
        return approach_speed_m_s(remaining, baseline, self.config.pickup_cruise_speed_scale, deceleration, precision_approach=False)

    def _check_d1_opponent(self, timestamp_ns: int) -> MatchDecision | None:
        track = self._opponent
        start, heading = self.estimated_field_position, self._latest_heading_rad
        if start is None or heading is None:
            return None
        goal = self._safe_zone_d1_target_for_offset(self._d1_calibration_offset_mm)
        waypoint = self._d1_waypoint
        live = track is not None and track.active(timestamp_ns)
        if not live and waypoint is None and not self._d1_return_leg:
            self._d1_blocker = None
            return None

        def path_clear(a: FieldPoint, b: FieldPoint) -> bool:
            return self._transport_path_clear(b, start=a)

        scene = self._latest_perception
        # 两路观测独立更新，按最新时刻重新估计对车的让行情况。
        key = (track.captured_ns if live else None,
               scene.capture_timestamp_ns if scene and self._safe_zone_snapshot_recent(scene, timestamp_ns) else None,
               round(start.x/30), round(start.y/30), round(heading/.1), goal, waypoint)
        if key != self._d1_route_checked:
            self._d1_route_checked = key
            self._d1_blocker = None
            target = waypoint or goal
            current_clear = True
            if waypoint is not None or self._d1_return_leg:
                current_clear = path_clear(start, target)
            if live:
                age = (timestamp_ns - track.captured_ns) / 1e9
                speed = self.config.safe_zone_grab_to_d1_speed_m_s * 1000
                turn = self.config.safe_zone_fallback_max_angular_velocity_rad_s
                clearance = self._robot_path_clearance_mm() + self._opponent_config.opponent_radius_mm
                if current_clear and track.travel(start, target, heading, age, speed, turn, clearance)[0]:
                    return None
                direct_clear = (waypoint is not None and path_clear(start, goal)
                                and track.travel(start, goal, heading, age, speed, turn, clearance)[0])
                if direct_clear:
                    waypoint = None
                else:
                    waypoint = track.detour(start, goal, heading, age, speed, turn, clearance, path_clear)
                    if waypoint is None:
                        self._d1_blocker = "opponent_d1_no_clear_path"
            elif current_clear:
                return None
            elif waypoint is not None and path_clear(start, goal):
                waypoint = None
            else:
                self._d1_blocker = self._last_relocation_path_blocker
            if self._d1_blocker is None:
                self._restart_d1_line(waypoint)
                self._d1_return_leg = waypoint is None
                return self._decision(timestamp_ns, 0., 0.,
                    f"opponent_d1_realign,waypoint={waypoint},opponent={track.center if live else None},"
                    f"capture_age_ms={(timestamp_ns-track.captured_ns)/1e6 if live else None}", soft_brake=True)
            # 保留绕行点以便恢复，但直线里程必须在重新对准后起算。
            self._restart_d1_line(self._d1_waypoint)
        if self._d1_blocker:
            age_ms = None if track is None else (timestamp_ns-track.captured_ns)/1e6
            deadline = None if not live else track.captured_ns + round(track.max_age_s*1e9)
            return self._decision(timestamp_ns, 0., 0.,
                f"{self._d1_blocker},capture_age_ms={age_ms},ready_age_ms={(timestamp_ns-self._opponent_published_ns)/1e6:.0f},"
                f"stationary_since_ns={self.grasp_stationary_since_ns(timestamp_ns)},confirmation=not_required,"
                f"deadline_ns={deadline}", soft_brake=True)
        return None

    def _reset_d1_detour(self) -> None:
        self._d1_waypoint = None
        self._d1_route_checked = None
        self._d1_return_leg = False
        self._d1_blocker = None

    def _restart_d1_line(self, waypoint: FieldPoint | None) -> None:
        self._finish_noncontact()
        self._d1_waypoint = waypoint
        self._action_settle_phase = None
        self._action_settle_until_ns = None
        self._safe_zone_phase = "align_d1_line"
        self.state = MatchState.TRANSPORT_ALIGN_RED_ZONE

    def _safe_zone_d1_target(self) -> FieldPoint:
        """返回本趟选定的 d1 场地停车目标。"""

        return self._d1_waypoint or self._safe_zone_d1_target_for_offset(
            self._d1_calibration_offset_mm
        )

    def _safe_zone_d1_target_for_offset(self, offset_mm: float) -> FieldPoint:
        """D1 使用独立配置的 x；y 按本方方向减去校准偏移。"""

        endpoint = self._safe_zone_transport_endpoint()
        x_mm = (
            self.config.safe_zone_d1_injured_x_mm
            if self._transport_target_classes == (TargetClass.ORANGE_INJURED,)
            else self.config.safe_zone_d1_fallback_x_mm
        )
        return FieldPoint(
                x_mm,
                endpoint.y
                - self._safe_zone_forward_y_sign
                * offset_mm,
        )

    def _safe_zone_d2_target(self) -> FieldPoint:
        """返回应用刹车过冲补偿后的 d2 场地停车目标。"""

        if self._d3_delivery is not None:
            return self._d3_delivery.approach_point or self._d3_delivery.point
        endpoint = self._safe_zone_transport_endpoint()
        return FieldPoint(
                endpoint.x,
                endpoint.y
                - self._safe_zone_forward_y_sign
                * self.config.safe_zone_open_offset_mm,
        )

    def _safe_zone_transport_endpoint(self) -> FieldPoint:
        """按本趟抓取类别返回物资区或伤员区推进终点。"""

        if self._transport_target_classes == (TargetClass.ORANGE_INJURED,):
            return self.config.safe_zone_injured_target_field
        return self.config.safe_zone_fallback_target_field

    def _begin_safe_zone_keypoint_reverse(self) -> None:
        """在 bbox 居中但关键点不足时开始一次有界的小距离倒车。"""

        self._safe_zone_observation_deadline_ns = None
        self._safe_zone_confirmation_deadline_ns = None
        self._safe_zone_phase = "reversing_for_safe_zone_keypoints"
        self._safe_zone_keypoint_reverse_base_distance_m = (
            self._latest_cumulative_distance_m
        )
        self._safe_zone_keypoint_reverse_attempted = True
        self._safe_zone_stop_since_ns = None

    def _step_safe_zone_keypoint_reverse(self, timestamp_ns: int) -> MatchDecision:
        command = self._noncontact_motion(timestamp_ns, "keypoint_reverse",
            target=-self.config.safe_zone_keypoint_reverse_max_distance_m,
            speed=self.config.safe_zone_keypoint_reverse_speed_m_s)
        if not command.complete:
            return self._noncontact_decision(timestamp_ns, command)
        self._finish_noncontact()
        self._safe_zone_phase = "stopping_after_bbox_keypoints"
        self._safe_zone_keypoint_reverse_base_distance_m = None
        return self._decision(timestamp_ns, 0.0, 0.0, "safe_zone_keypoint_reverse_limit_reached")

    def _begin_safe_zone_keypoint_reobserve(self, timestamp_ns: int) -> None:
        """在关键点短缺后开启一次固定时限的静止新帧等待。"""

        self._safe_zone_phase = "reobserving_safe_zone_keypoints"
        self._begin_safe_zone_observation_window(timestamp_ns)
        self._safe_zone_key_reobserve_until_ns = self._safe_zone_observation_deadline_ns
        perception = self._latest_perception
        self._safe_zone_key_reobserve_frame_floor = (
            None if perception is None else perception.frame_sequence
        )
        self._safe_zone_key_samples = []
        self._safe_zone_key_last_frame = None
        self._safe_zone_calibration_snapshot = None
        self._safe_zone_calibration_zone = None

    def _begin_safe_zone_observation_window(self, timestamp_ns: int) -> None:
        """固定为处理延迟加约两帧间隔；从连续真实停稳起点计时。"""
        if self._safe_zone_observation_deadline_ns is not None:
            return
        since = self._stationary_motion.stationary_since(timestamp_ns)
        if since is None:
            since = self._safe_zone_stop_since_ns
        self._safe_zone_observation_deadline_ns = (
            timestamp_ns if since is None else since) + self._safe_zone_observation_window_ns()

    def _safe_zone_observation_window_ns(self) -> int:
        snapshot = self._latest_perception
        latency_ns = (max(0, snapshot.result_timestamp_ns - snapshot.capture_timestamp_ns)
                      if snapshot is not None else round(
                          self._safe_zone_corner_localizer.config.max_observation_age_ms * 1e6)
                      if self._safe_zone_corner_localizer is not None else 0)
        interval_ns = self._perception_interval_ns
        if interval_ns is None:
            interval_ns = round(self.config.safe_zone_keypoint_reobserve_timeout_s * 1e9 / 2)
        return latency_ns + 2 * interval_ns

    def _safe_zone_rejected_plan_recovery(self, timestamp_ns: int) -> MatchDecision:
        failure = self._safe_zone_calibration_last_failure or "required_pair_unavailable"
        # 拟合没有形成合法计划，不能占用多帧确认窗口继续等；首帧窗口不续期。
        self._safe_zone_confirmation_deadline_ns = None
        observation_expired = (self._safe_zone_observation_deadline_ns is not None
                               and timestamp_ns >= self._safe_zone_observation_deadline_ns)
        if failure.startswith("destination_identity_mismatch:"):
            heading = self._latest_heading_rad
            if (not self._safe_zone_identity_turn_attempted and heading is not None
                    and abs(normalize_angle(self._safe_zone_view_heading_rad() - heading))
                    > self.config.noncontact_heading_tolerance_rad):
                self._safe_zone_phase = "turning_for_safe_zone_calibration"
                return self._step_safe_zone_calibration_recovery(timestamp_ns)
            # 正确朝向仍解出对方身份：换地点，不继续小角度偏转同一框。
            self._finish_noncontact()
            self._safe_zone_phase = "stopping_before_calibration_reposition"
            return self._step_transport_release(timestamp_ns)
        if observation_expired and self._safe_zone_bbox_fully_visible(self._own_safe_zone_observation()):
            # 新帧有点却始终拟合失败，也不能绕过无方案观察截止。
            self._safe_zone_key_samples = []
            self._safe_zone_calibration_snapshot = None
            self._safe_zone_calibration_zone = None
            self._finish_noncontact()
            self._safe_zone_phase = "stopping_before_calibration_reposition"
            return self._step_transport_release(timestamp_ns)
        heading = self._latest_heading_rad
        if (not self._safe_zone_bbox_fully_visible(self._own_safe_zone_observation())
                and heading is not None and abs(normalize_angle(
                self._safe_zone_view_heading_rad() - heading)) >= 0.25):
            self._safe_zone_phase = "turning_for_safe_zone_calibration"
            return self._step_safe_zone_calibration_recovery(timestamp_ns)
        self._begin_safe_zone_keypoint_reobserve(timestamp_ns)
        return self._decision(timestamp_ns, 0.0, 0.0,
            "safe_zone_calibration_rejected:" + failure, posture=GripperPosture.CLOSED)

    def _transport_path_clear(self, end: FieldPoint, *, start: FieldPoint | None = None,
                              observed_zone: ObservedSafeZone | None = None) -> bool:
        """检查行驶路线与场界和安全区的静态净空。"""
        position = start or self.estimated_field_position
        if position is None or self._breakup_static_map is None:
            self._last_relocation_path_blocker = "calibration_motion_pose_unavailable"
            return False
        clearance = self._robot_path_clearance_mm()
        if not relocation_segment_clear(self._breakup_static_map, position, end,
                                        self._physical_field_bounds(), clearance, observed_zone=observed_zone):
            self._last_relocation_path_blocker = "field_boundary_or_safe_zone"
            return False
        self._last_relocation_path_blocker = "clear"
        return True

    def _safe_zone_keypoint_reobserve_scan_direction(self) -> float:
        """返回关键点缺失时沿用的扫描方向。"""

        direction = self._safe_zone_bbox_turn_direction
        if direction is not None:
            return direction
        heading = self._latest_heading_rad
        if heading is None:
            direction = -1.0
        else:
            heading_error = normalize_angle(
                self._safe_zone_view_heading_rad() - heading
            )
            direction = 1.0 if heading_error > 1e-6 else -1.0
        self._safe_zone_bbox_turn_direction = direction
        return direction

    def _step_safe_zone_keypoint_reobserve(
        self,
        timestamp_ns: int,
    ) -> MatchDecision:
        """固定窗口重观测，失败退出纠偏，不重启追框。"""

        deadline = self._safe_zone_key_reobserve_until_ns
        if self._safe_zone_confirmation_deadline_ns is not None:
            deadline = self._safe_zone_confirmation_deadline_ns
        if (self._safe_zone_confirmation_deadline_ns is None
                and deadline is not None and self._safe_zone_observation_deadline_ns is not None):
            deadline = min(deadline, self._safe_zone_observation_deadline_ns)
        if deadline is None:
            self._safe_zone_phase = "searching_safe_zone_keypoints"
            return self._step_safe_zone_bbox_key_search(timestamp_ns)
        perception = self._latest_perception
        floor = self._safe_zone_key_reobserve_frame_floor
        is_new_frame = (
            perception is not None
            and (floor is None or perception.frame_sequence > floor)
        )
        if is_new_frame:
            zone = self._own_safe_zone_observation()
            if (timestamp_ns >= deadline
                    and zone is not None and zone.physical_color is not SafeZoneColor.UNKNOWN
                    and not self._safe_zone_bbox_fully_visible(zone)
                    and not self._safe_zone_required_points_visible(zone)
                    and self._safe_zone_capture_valid(perception.capture_timestamp_ns, timestamp_ns)):
                return self._step_safe_zone_bbox_key_search(timestamp_ns)
            if (
                self._safe_zone_required_points_visible(zone)
                and self._safe_zone_has_required_ground_keypoints(zone)
            ):
                if self._safe_zone_vehicle_stopped(timestamp_ns):
                    self._safe_zone_phase = "collecting_safe_zone_keys_closed"
                    return self._step_transport_release(timestamp_ns)
                self._safe_zone_phase = "stopping_after_bbox_keypoints"
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "safe_zone_keypoints_reobserved_stop_before_calibration",
                    posture=GripperPosture.CLOSED)
        if timestamp_ns < deadline:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                self._safe_zone_calibration_wait_reason(timestamp_ns, "required_pair_missing"),
                posture=(
                    GripperPosture.CLOSED
                ),
            )

        if (self._stationary_motion.latest is not None
                and not self._safe_zone_vehicle_stopped(timestamp_ns)):
            return self._decision(timestamp_ns, 0.0, 0.0,
                self._safe_zone_calibration_wait_reason(timestamp_ns, "control_state_unavailable"),
                posture=GripperPosture.CLOSED)
        self._safe_zone_key_reobserve_until_ns = None
        self._safe_zone_key_reobserve_frame_floor = None
        self._safe_zone_key_samples = []
        self._safe_zone_key_last_frame = None
        self._safe_zone_calibration_snapshot = None
        self._safe_zone_calibration_zone = None
        self._safe_zone_calibration_last_failure = (
            self._safe_zone_calibration_last_failure or "required_pair_unavailable")
        failure = self._safe_zone_calibration_last_failure
        heading = self._latest_heading_rad
        zone = self._own_safe_zone_observation()
        bbox_visible = self._safe_zone_bbox_fully_visible(zone)
        if (not bbox_visible and zone is not None and zone.physical_color is SafeZoneColor.UNKNOWN
                and perception is not None
                and self._safe_zone_capture_valid(perception.capture_timestamp_ns, timestamp_ns)):
            return self._turn_to_restore_d1_view(timestamp_ns)
        if (not bbox_visible and heading is not None and abs(normalize_angle(
                self._safe_zone_view_heading_rad() - heading)) >= 0.25):
            self._safe_zone_phase = "turning_for_safe_zone_calibration"
            return self._step_safe_zone_calibration_recovery(timestamp_ns)
        if not self._safe_zone_keypoint_reverse_attempted:
            self._begin_safe_zone_keypoint_reverse()
            retry = self._step_safe_zone_keypoint_reverse(timestamp_ns)
            return replace(retry,
                reason="safe_zone_calibration_retry_reverse:" + failure + ":" + retry.reason)
        # One actual viewpoint change has already been attempted. Keep cargo
        # until new reliable visual evidence arrives; do not drive D2 from a
        # pose that this calibration has failed to establish.
        self._safe_zone_phase = "calibration_unavailable"
        self._safe_zone_observation_deadline_ns = None
        self._safe_zone_confirmation_deadline_ns = None
        return self._decision(timestamp_ns, 0.0, 0.0,
            self._safe_zone_calibration_wait_reason(timestamp_ns,
                "localization_unavailable_requires_new_valid_pair:" + failure),
            posture=GripperPosture.CLOSED)

    def _begin_safe_zone_acquisition(self, timestamp_ns: int, *, aim: bool = True) -> None:
        self._finish_noncontact()
        self.state = MatchState.TRANSPORT_RELEASE
        self._safe_zone_phase = "aligning_to_safe_zone_nominal"
        self._safe_zone_acquisition_floor_ns = timestamp_ns
        if not aim:
            self._safe_zone_phase = "observing_d1_safe_zone"
            self._safe_zone_acquisition_floor_ns = self._safe_zone_stop_since_ns or timestamp_ns
        self._safe_zone_search_last_heading = self._raw_heading_rad
        self._safe_zone_search_progress_rad = 0.0
        self._safe_zone_search_deadline_ns = None
        self._safe_zone_search_rejected_heading = None
        self._safe_zone_nominal_observation_pending = False
        self._safe_zone_calibration_pose = None
        self._safe_zone_d1_opposite_fit = None
        self._safe_zone_observation_deadline_ns = None
        self._safe_zone_confirmation_deadline_ns = None
        self._safe_zone_key_samples = []
        self._safe_zone_key_last_frame = None
        self._safe_zone_calibration_snapshot = None
        self._safe_zone_calibration_zone = None
        self._safe_zone_final_forward_until_ns = None
        self._delivery_route_locked = True

    def _safe_zone_search_observations(self, timestamp_ns: int) -> tuple[SafeZoneObservation, ...]:
        snapshot = self._latest_perception
        if (snapshot is None or snapshot.field_features is None
                or snapshot.capture_timestamp_ns < self._safe_zone_acquisition_floor_ns
                or not self._safe_zone_snapshot_recent(snapshot, timestamp_ns)):
            return ()
        expected = self._transport_safe_zone_color()
        return tuple(sorted((zone for zone in snapshot.field_features.safe_zones
                             if zone.physical_color in {expected, SafeZoneColor.UNKNOWN}
                             and self._safe_zone_bbox_fully_visible(zone)),
                            key=lambda zone: (zone.physical_color is not expected, -zone.confidence)))

    def _safe_zone_search_observation_window(self, timestamp_ns: int) -> None:
        if self._safe_zone_observation_deadline_ns is not None:
            return
        self._begin_safe_zone_observation_window(timestamp_ns)
        snapshot = self._latest_perception
        latency_ns = (max(0, snapshot.result_timestamp_ns - snapshot.capture_timestamp_ns)
                      if snapshot is not None else round(self.config.green_max_age_ms * 1e6))
        interval_ns = self._perception_interval_ns or round(
            self.config.safe_zone_keypoint_reobserve_timeout_s * 1e9 / 2)
        self._safe_zone_observation_deadline_ns = max(
            self._safe_zone_observation_deadline_ns,
            self._safe_zone_acquisition_floor_ns + latency_ns + 2 * interval_ns)

    def _localize_search_safe_zone(
        self, timestamp_ns: int, zone: SafeZoneObservation, *,
        require_stationary: bool = True,
    ) -> SafeZoneCornerPoseObservation | None:
        """同帧复用几何检查；运动时的预检结果只供选择刹车时机。"""
        snapshot = self._latest_perception
        position, heading = self.estimated_field_position, self._latest_heading_rad
        localizer = self._safe_zone_corner_localizer
        if (localizer is None or snapshot is None or position is None or heading is None
                or not self._safe_zone_snapshot_recent(snapshot, timestamp_ns)
                or (require_stationary
                    and not self._safe_zone_capture_valid(snapshot.capture_timestamp_ns, timestamp_ns))):
            return None
        frame = snapshot.frame_sequence, snapshot.capture_timestamp_ns
        if frame != self._safe_zone_search_pose_frame:
            self._safe_zone_search_pose_frame = frame
            self._safe_zone_search_pose_cache = {}
        index = snapshot.field_features.safe_zones.index(zone)
        if index in self._safe_zone_search_pose_cache:
            return self._safe_zone_search_pose_cache[index]
        points = zone.ground_anchor, zone.image_left_landmark, zone.image_right_landmark
        for indices in ((0, 1), (0, 2)):
            if (not self._safe_zone_pair_points_visible(zone, indices)
                    or any(points[i].ground is None for i in indices)):
                continue
            unused = 3 - indices[1]
            candidate = replace(zone, **{
                "image_left_landmark" if unused == 1 else "image_right_landmark":
                replace(points[unused], ground=None, undistorted=None, confidence=0.0)})
            result = localizer.localize(replace(snapshot.field_features, safe_zones=(candidate,)),
                prior_pose=FieldPose2D(position, heading), current_timestamp_ns=timestamp_ns,
                approach_from_field=True)
            if result.observation is not None:
                self._safe_zone_search_pose_cache[index] = result.observation
                return result.observation
            self._safe_zone_calibration_last_failure = result.rejection.value
        self._safe_zone_search_pose_cache[index] = None
        return None

    def _step_safe_zone_acquisition(self, timestamp_ns: int) -> MatchDecision:
        """Aim from the current field pose and observe the delivery zone."""
        posture = GripperPosture.CLOSED
        phase = self._safe_zone_phase
        if phase == "aligning_to_safe_zone_nominal":
            stopped = self._stop_safe_zone_view_turn_if_visible(timestamp_ns)
            if stopped is not None:
                self._safe_zone_nominal_observation_pending = True
                return stopped
            heading = self._latest_heading_rad
            if heading is None:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "search_heading_unavailable"),
                    posture=posture)
            command = self._noncontact_motion(timestamp_ns, "safe_zone_nominal_heading",
                target=normalize_angle(self._safe_zone_view_heading_rad() - heading),
                speed=self._safe_zone_calibration_turn_speed(),
                turn=True)
            if not (command.complete or command.timed_out):
                return self._noncontact_decision(timestamp_ns, command, posture=posture)
            self._finish_noncontact()
            self._safe_zone_phase = "stopping_after_bbox_keypoints"
            self._safe_zone_nominal_observation_pending = True
            self._safe_zone_observation_deadline_ns = None
            return self._decision(timestamp_ns, 0.0, 0.0,
                "safe_zone_viewpoint_changed_stop_before_calibration", posture=posture)

        if phase in {"observing_d1_safe_zone", "observing_nominal_safe_zone",
                     "stopping_at_search_zone", "waiting_for_safe_zone_search_path"}:
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "search_wait_real_stop"),
                    posture=posture)
            waiting_for_path = phase == "waiting_for_safe_zone_search_path"
            if not waiting_for_path:
                self._safe_zone_search_observation_window(timestamp_ns)
            snapshot = self._latest_perception
            zones = (
                self._safe_zone_search_observations(timestamp_ns)
                if snapshot is not None
                and self._safe_zone_capture_valid(snapshot.capture_timestamp_ns, timestamp_ns)
                else ()
            )
            for zone in zones:
                pose = self._localize_search_safe_zone(timestamp_ns, zone)
                if pose is None or pose.physical_color is not self._transport_safe_zone_color():
                    continue
                self._safe_zone_phase = "collecting_safe_zone_keys_closed"
                self._safe_zone_key_last_frame = None
                self._safe_zone_key_samples = []
                return self._step_transport_release(timestamp_ns)
            if not waiting_for_path:
                deadline = self._safe_zone_observation_deadline_ns
                assert deadline is not None
                needs_viewpoint_turn = phase == "observing_d1_safe_zone" and not zones
                if timestamp_ns < deadline:
                    failure = ("no_complete_own_zone_bbox" if needs_viewpoint_turn else
                        self._safe_zone_calibration_last_failure or "own_zone_not_visible_or_pair_missing")
                    return self._decision(timestamp_ns, 0.0, 0.0,
                        self._safe_zone_calibration_wait_reason(timestamp_ns,
                            "search_observing_own_zone:" + failure), posture=posture)
                if needs_viewpoint_turn:
                    return self._turn_to_restore_d1_view(timestamp_ns)
                self._safe_zone_phase = "searching_any_safe_zone"
                self._safe_zone_search_rejected_heading = self._raw_heading_rad if zones else None
                self._safe_zone_acquisition_floor_ns = timestamp_ns
                self._safe_zone_observation_deadline_ns = None
                phase = self._safe_zone_phase

        if phase == "searching_any_safe_zone":
            raw = self._raw_heading_rad
            if raw is None:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "search_heading_unavailable"),
                    posture=posture)
            speed = min(1.6, self._motion_max_angular_rad_s,
                        self.config.safe_zone_fallback_max_angular_velocity_rad_s)
            if self._safe_zone_search_deadline_ns is None:
                self._safe_zone_search_deadline_ns = timestamp_ns + round(
                    (2 * math.pi / speed + self.config.safe_zone_calibration_attempt_timeout_s) * 1e9)
                self._safe_zone_search_last_heading = raw
            previous = self._safe_zone_search_last_heading
            if previous is not None:
                self._safe_zone_search_progress_rad += normalize_angle(raw - previous)
            self._safe_zone_search_last_heading = raw
            zones = self._safe_zone_search_observations(timestamp_ns)
            rejected = self._safe_zone_search_rejected_heading
            if rejected is None or abs(normalize_angle(raw - rejected)) >= 0.25:
                for zone in zones:
                    pose = self._localize_search_safe_zone(timestamp_ns, zone, require_stationary=False)
                    if pose is None or pose.physical_color is not self._transport_safe_zone_color():
                        continue
                    self._safe_zone_phase = "stopping_at_search_zone"
                    self._safe_zone_acquisition_floor_ns = timestamp_ns
                    self._safe_zone_observation_deadline_ns = None
                    return self._decision(timestamp_ns, 0.0, 0.0,
                        f"safe_zone_search_seen_stop:color={zone.physical_color.value},"
                        f"progress_rad={self._safe_zone_search_progress_rad:.3f}", posture=posture, soft_brake=True)
            if (self._safe_zone_search_progress_rad >= 2 * math.pi
                    or timestamp_ns >= self._safe_zone_search_deadline_ns):
                self._safe_zone_phase = "waiting_for_safe_zone_search_path"
                if self.estimated_field_position is not None:
                    self._safe_zone_search_failed_reposition_targets.add(self.estimated_field_position)
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "search_exhausted_stop_before_reposition"),
                    posture=posture)
            return self._decision(timestamp_ns, 0.0, speed,
                self._safe_zone_calibration_wait_reason(timestamp_ns,
                    f"search_own_zone:progress_rad={self._safe_zone_search_progress_rad:.3f},"
                    f"search_deadline_ns={self._safe_zone_search_deadline_ns}"), posture=posture)

        assert phase == "waiting_for_safe_zone_search_path"
        position = self.estimated_field_position
        if position is None:
            return self._decision(timestamp_ns, 0.0, 0.0,
                self._safe_zone_calibration_wait_reason(timestamp_ns, "search_reposition_pose_unavailable"),
                posture=posture)
        targets = sorted((self._safe_zone_d1_target_for_offset(offset) for offset in (
            self.config.safe_zone_calibration_min_offset_mm, self.config.safe_zone_calibration_start_offset_mm)),
            key=lambda point: math.hypot(point.x - position.x, point.y - position.y), reverse=True)
        step_mm = max(self.config.safe_zone_calibration_start_offset_mm - self.config.safe_zone_calibration_min_offset_mm,
                      self.config.safe_zone_keypoint_reverse_max_distance_m * 1000)
        targets.extend((FieldPoint(position.x - step_mm, position.y),
                        FieldPoint(position.x + step_mm, position.y),
                        FieldPoint(position.x, position.y - self._safe_zone_forward_y_sign * step_mm)))
        self._last_relocation_path_blocker = "no_different_reposition_target"
        tolerance = self.config.transport_align_tolerance_mm
        for target in targets:
            if (all(math.hypot(target.x - failed.x, target.y - failed.y) > tolerance
                    for failed in self._safe_zone_search_failed_reposition_targets)
                    and math.hypot(target.x - position.x, target.y - position.y) > tolerance
                    and self._transport_path_clear(target)):
                self._safe_zone_calibration_reposition_target = target
                self._safe_zone_phase = "repositioning_for_safe_zone_search"
                self._safe_zone_calibration_deadline_ns = None
                return self._step_transport_release(timestamp_ns)
        return self._start_transport_center_retry(timestamp_ns, position,
            "search_reposition_path_blocked:" + self._last_relocation_path_blocker)

    def _start_transport_center_retry(
        self, timestamp_ns: int, position: FieldPoint, cause: str,
    ) -> MatchDecision:
        center = FieldPoint(0.0, 0.0)
        tolerance = self.config.noncontact_distance_tolerance_m * 1000
        if math.hypot(position.x, position.y) <= tolerance:
            self._finish_noncontact()
            return self._start_safe_zone_transport(timestamp_ns, transport_opened=False,
                posture=GripperPosture.CLOSED, reason="safe_zone_center_resume_transport:" + cause)
        target = center
        if not self._transport_path_clear(center):
            # A straight diagonal can cut a safe-zone corner. Try the two
            # orthogonal routes whose remaining leg can also reach the center.
            target = next((point for point in (FieldPoint(position.x, 0.0), FieldPoint(0.0, position.y))
                if math.hypot(point.x - position.x, point.y - position.y) > tolerance
                and self._transport_path_clear(point)
                and self._transport_path_clear(center, start=point)), None)
            if target is None:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns,
                        "center_route_blocked:" + self._last_relocation_path_blocker),
                    posture=GripperPosture.CLOSED, soft_brake=True)
        self._finish_noncontact()
        self._safe_zone_calibration_reposition_target = target
        self._safe_zone_calibration_deadline_ns = None
        self._safe_zone_phase = "repositioning_to_retry_transport"
        decision = self._step_transport_release(timestamp_ns)
        return replace(decision, reason=f"safe_zone_center_retry_start:{cause},{decision.reason}")

    def _safe_zone_reposition_motion(
        self, timestamp_ns: int, target: FieldPoint,
    ) -> RelativeActionCommand:
        """Align in place, then use the same fixed-heading travel as D1/D2."""
        position, heading = self.estimated_field_position, self._latest_heading_rad
        assert position is not None  # Checked by the route clearance check.
        deadline = self._safe_zone_calibration_deadline_ns
        expired = deadline is not None and timestamp_ns >= deadline
        if expired or heading is None:
            return RelativeActionCommand(
                0.0, 0.0, RelativeActionPhase.TIMEOUT if expired else RelativeActionPhase.WAITING_FEEDBACK,
                False, expired, "reposition_deadline" if expired else "critical_motion_pose_unavailable",
                0.0, None, 0.0, 0.0, True,
            )

        drive_key = "safe_zone_calibration_reposition"
        speed = self.config.safe_zone_d1_to_d2_speed_m_s
        distance_tolerance = self.config.transport_align_tolerance_mm / 1000.0
        heading_tolerance = self.config.noncontact_heading_tolerance_rad
        dx, dy = target.x - position.x, target.y - position.y
        distance = math.hypot(dx, dy) / 1000.0
        bearing = heading if distance <= distance_tolerance else math.atan2(dy, dx)
        if self._noncontact_key != drive_key:
            turn_speed = min(self._motion_max_angular_rad_s, self.config.safe_zone_fallback_max_angular_velocity_rad_s)
            error = normalize_angle(bearing - heading)
            if deadline is None:
                budget_s = self._noncontact_time_budget_s(
                    distance / speed + abs(error) / turn_speed, speed, self._motion_profile.linear_deceleration_m_s2,
                )
                self._safe_zone_calibration_deadline_ns = timestamp_ns + round(budget_s * 1e9)
            align_key = "safe_zone_calibration_reposition_align"
            if self._noncontact_key == align_key or abs(error) > heading_tolerance:
                command = self._noncontact_motion(timestamp_ns, align_key, target=error, speed=turn_speed,
                    turn=True, tolerance=heading_tolerance, target_heading_rad=bearing, continuous_alignment=True)
                if not command.complete:
                    return command
                self._finish_noncontact()
        return self._noncontact_motion(timestamp_ns, drive_key, target=max(distance, 1e-9), speed=speed,
            tolerance=distance_tolerance, heading_tolerance=heading_tolerance,
            target_heading_rad=bearing, stop_on_arrival=True)

    def _turn_to_restore_d1_view(self, timestamp_ns: int) -> MatchDecision:
        """调整一次视角，停稳后重新观察，仍失败则进入扫视。"""
        self._safe_zone_phase = "turning_for_safe_zone_calibration"
        self._safe_zone_acquisition_floor_ns = timestamp_ns
        self._safe_zone_nominal_observation_pending = True
        self._safe_zone_calibration_last_failure = "no_complete_own_zone_bbox"
        return self._step_safe_zone_calibration_recovery(timestamp_ns)

    def _step_safe_zone_calibration_recovery(self, timestamp_ns: int) -> MatchDecision:
        """Keep cargo, consume bounded new evidence, then change the actual viewpoint."""
        if self._safe_zone_phase == "calibration_evidence_required":
            self._begin_safe_zone_acquisition(timestamp_ns)
            return self._step_safe_zone_acquisition(timestamp_ns)
        if self._safe_zone_phase == "turning_for_safe_zone_calibration":
            identity_conflict = (self._safe_zone_calibration_last_failure or "").startswith(
                "destination_identity_mismatch:")
            if not identity_conflict:
                stopped = self._stop_safe_zone_view_turn_if_visible(timestamp_ns)
                if stopped is not None:
                    return stopped
            heading = self._latest_heading_rad
            if heading is None:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "heading_unavailable"),
                    posture=GripperPosture.CLOSED)
            turn = normalize_angle(self._safe_zone_view_heading_rad() - heading)
            if identity_conflict:
                self._safe_zone_identity_turn_attempted = True
            elif abs(turn) < 0.25:
                # 已朝向目的区但几何仍无解，才做局部视角修正。
                turn = self._safe_zone_keypoint_reobserve_scan_direction() * 0.25
            command = self._noncontact_motion(timestamp_ns, "safe_zone_calibration_viewpoint",
                target=turn, speed=self._safe_zone_calibration_turn_speed(),
                turn=True)
            if not (command.complete or command.timed_out):
                return self._noncontact_decision(timestamp_ns, command)
            self._finish_noncontact()
            self._safe_zone_phase = "stopping_after_bbox_keypoints"
            # 小转向不能清除同一区域的失败预算；只有实际换地点才重试。
            self._safe_zone_observation_deadline_ns = None
            self._safe_zone_confirmation_deadline_ns = None
            return self._decision(timestamp_ns, 0.0, 0.0,
                "safe_zone_viewpoint_changed_stop_before_calibration", posture=GripperPosture.CLOSED)

        stopped = self._safe_zone_vehicle_stopped(timestamp_ns)
        snapshot = self._latest_perception
        if stopped:
            self._begin_safe_zone_observation_window(timestamp_ns)
        zone = self._own_safe_zone_observation()
        if (stopped and timestamp_ns >= self._safe_zone_observation_deadline_ns
                and zone is not None and zone.physical_color is not SafeZoneColor.UNKNOWN
                and not self._safe_zone_bbox_fully_visible(zone)
                and not self._safe_zone_required_points_visible(zone)
                and snapshot is not None
                and self._safe_zone_capture_valid(snapshot.capture_timestamp_ns, timestamp_ns)):
            return self._step_safe_zone_bbox_key_search(timestamp_ns)
        if stopped and self._collect_safe_zone_key_sample(timestamp_ns):
            if self._safe_zone_confirmation_deadline_ns is None:
                self._safe_zone_confirmation_deadline_ns = timestamp_ns + round(
                    self.config.safe_zone_keypoint_reobserve_timeout_s * 1e9)
            if len(self._safe_zone_key_samples) >= self.config.safe_zone_calibration_confirmation_frames:
                if self._lock_safe_zone_calibration_plan(timestamp_ns):
                    self.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
                    self._safe_zone_phase = "align_d2_line"
                    return self._decision(timestamp_ns, 0.0, 0.0,
                        "safe_zone_visual_recovered_start_d2_line", posture=GripperPosture.CLOSED)
                self._safe_zone_key_samples = []
                return self._safe_zone_rejected_plan_recovery(timestamp_ns)
        deadline = (self._safe_zone_confirmation_deadline_ns
                    if self._safe_zone_confirmation_deadline_ns is not None
                    else self._safe_zone_observation_deadline_ns)
        if deadline is not None and timestamp_ns >= deadline and stopped:
            self._safe_zone_key_samples = []
            self._safe_zone_calibration_snapshot = None
            self._safe_zone_calibration_zone = None
            if self._safe_zone_bbox_fully_visible(zone):
                # 入镜后仍无定位解，改实际地点；不为几何失败再追名义航向。
                self._safe_zone_phase = "stopping_before_calibration_reposition"
                return self._step_transport_release(timestamp_ns)
            return self._turn_to_restore_d1_view(timestamp_ns)
        return self._decision(timestamp_ns, 0.0, 0.0,
            self._safe_zone_calibration_wait_reason(timestamp_ns,
                "localization_unavailable_requires_new_valid_pair:" +
                str(self._safe_zone_calibration_last_failure)), posture=GripperPosture.CLOSED)

    def _step_safe_zone_keypoint_scan(
        self,
        timestamp_ns: int,
    ) -> MatchDecision:
        """完整入镜即收转，否则按IMU完成有界局部视角修正。"""

        posture = GripperPosture.CLOSED
        stopped = self._stop_safe_zone_view_turn_if_visible(timestamp_ns)
        if stopped is not None:
            return stopped
        command = self._noncontact_motion(
            timestamp_ns, "safe_zone_bbox_viewpoint",
            target=self._safe_zone_keypoint_reobserve_scan_direction() * 0.25,
            speed=self.config.safe_zone_bbox_turn_max_angular_velocity_rad_s, turn=True,
        )
        if not command.complete:
            decision = self._noncontact_decision(timestamp_ns, command, posture=posture)
            return replace(decision, reason="safe_zone_keypoint_reobserve_scan:" + decision.reason)
        self._finish_noncontact()
        self._safe_zone_phase = "stopping_after_bbox_keypoints"
        return self._decision(timestamp_ns, 0.0, 0.0,
            "safe_zone_bbox_viewpoint_complete_reobserve", posture=posture)

    def _collect_safe_zone_key_sample(self, timestamp_ns: int) -> bool:
        """从最新独立帧收集所选两点，不重复使用同一帧。"""

        perception = self._latest_perception
        zone = self._own_safe_zone_observation()
        previous = self._safe_zone_calibration_snapshot
        if previous is not None and not self._safe_zone_capture_valid(previous.capture_timestamp_ns, timestamp_ns, retained_sample=True):
            self._safe_zone_key_samples = []
            self._safe_zone_calibration_snapshot = None
            self._safe_zone_calibration_zone = None
        if perception is None or zone is None:
            self._safe_zone_calibration_last_failure = "safe_zone_not_detected"
            return False
        if not self._safe_zone_required_points_visible(zone):
            bbox_visible = self._safe_zone_bbox_fully_visible(zone)
            self._safe_zone_calibration_last_failure = (
                "required_pair_missing_or_clipped" if bbox_visible else "safe_zone_bbox_clipped")
            width, height = perception.field_features.image_size
            margin = self.config.safe_zone_bbox_edge_margin_px
            if not bbox_visible or any(point.undistorted is not None and not (
                    margin <= point.undistorted.u <= width - margin
                    and 0.0 <= point.undistorted.v <= height - margin)
                   for point in self._safe_zone_required_keypoints(zone)):
                self._safe_zone_key_samples = []
                self._safe_zone_calibration_snapshot = None
                self._safe_zone_calibration_zone = None
            return False
        if not self._safe_zone_has_required_ground_keypoints(zone):
            self._safe_zone_calibration_last_failure = "required_pair_missing_or_clipped"
            return False
        if not self._safe_zone_capture_valid(perception.capture_timestamp_ns, timestamp_ns):
            self._safe_zone_calibration_last_failure = "capture_outside_stationary_interval_or_stale"
            return False
        if (self._safe_zone_key_last_frame is not None
                and perception.frame_sequence <= self._safe_zone_key_last_frame):
            return False
        if not self._safe_zone_has_required_ground_keypoints(zone):
            return False
        if (self._safe_zone_calibration_snapshot is not None and
                perception.capture_timestamp_ns <= self._safe_zone_calibration_snapshot.capture_timestamp_ns):
            return False
        required = self._safe_zone_required_indices()
        points = (zone.ground_anchor, zone.image_left_landmark, zone.image_right_landmark)
        self._safe_zone_key_samples.append(tuple(
            point.ground if index in required else None for index, point in enumerate(points)
        ))
        self._safe_zone_calibration_last_failure = None
        self._safe_zone_key_last_frame = perception.frame_sequence
        self._safe_zone_calibration_snapshot = perception
        self._safe_zone_calibration_zone = zone
        return True

    def _lock_safe_zone_calibration_plan(self, timestamp_ns: int) -> bool:
        """用配置帧数的实测两点拟合位姿；首个有效帧即可提交，不补造角点。"""

        if not self._safe_zone_required_points_visible(self._own_safe_zone_observation()):
            self._safe_zone_calibration_last_failure = "bbox_or_required_points_clipped"
            return False
        if len(self._safe_zone_key_samples) < self.config.safe_zone_calibration_confirmation_frames:
            return False
        required = self._safe_zone_required_indices()
        means: list[GroundPoint | None] = [None, None, None]
        for index in required:
            points = [sample[index] for sample in self._safe_zone_key_samples]
            if any(point is None for point in points):
                self._safe_zone_calibration_last_failure = "required_pair_missing"
                return False
            means[index] = GroundPoint(
                sum(point.x for point in points) / len(points),
                sum(point.y for point in points) / len(points),
            )
        k0, k1, k2 = means
        other = means[required[1]]
        assert k0 is not None and other is not None
        if math.hypot(other.x - k0.x, other.y - k0.y) <= 1e-6:
            self._safe_zone_calibration_last_failure = "zero_key_baseline"
            return False

        localizer = self._safe_zone_corner_localizer
        snapshot = self._safe_zone_calibration_snapshot
        zone = self._safe_zone_calibration_zone
        position = self._fallback_field_position
        heading = self._latest_heading_rad
        raw_heading = self._raw_heading_rad
        if localizer is None:
            self._safe_zone_calibration_last_failure = "localizer_missing"
            return False
        if snapshot is None or snapshot.field_features is None or zone is None:
            self._safe_zone_calibration_last_failure = "feature_snapshot_missing"
            return False
        if position is None or heading is None or raw_heading is None:
            self._safe_zone_calibration_last_failure = "prior_pose_missing"
            return False
        if timestamp_ns < snapshot.field_features.result_timestamp_ns:
            self._safe_zone_calibration_last_failure = "feature_timestamp_in_future"
            return False

        # 配置多帧时各帧必须稳定，避免误差相反的点被均值掩盖。
        for index in required:
            mean = means[index]
            assert mean is not None
            for sample in self._safe_zone_key_samples:
                point = sample[index]
                assert point is not None
                if math.hypot(point.x - mean.x, point.y - mean.y) > localizer.config.max_fit_residual_mm:
                    self._safe_zone_calibration_last_failure = "unstable_required_pair"
                    return False

        averaged_zone = replace(
            zone,
            ground_anchor=replace(zone.ground_anchor, ground=k0),
            image_left_landmark=replace(zone.image_left_landmark, ground=k1,
                undistorted=zone.image_left_landmark.undistorted if k1 is not None else None,
                confidence=zone.image_left_landmark.confidence if k1 is not None else 0.0),
            image_right_landmark=replace(zone.image_right_landmark, ground=k2,
                undistorted=zone.image_right_landmark.undistorted if k2 is not None else None,
                confidence=zone.image_right_landmark.confidence if k2 is not None else 0.0),
        )
        averaged_features: FieldFeatureDetectionResult = replace(
            snapshot.field_features,
            safe_zones=(averaged_zone,),
        )
        # FieldPoseKeypoint.ground 已由 detector 通过 GroundProjector 生成；这里
        # 只把多帧均值交回同一套安全区静态地标/外参几何拟合，不复制投影矩阵。
        localization = localizer.localize(
            averaged_features,
            prior_pose=FieldPose2D(position, heading),
            current_timestamp_ns=timestamp_ns,
            approach_from_field=True,
        )
        calibration = localization.observation
        if calibration is None:
            # 直接落定位器的拒绝原因：观测年龄门和两点几何门必须可区分。
            assert localization.rejection is not None
            self._safe_zone_calibration_last_failure = localization.rejection.value
            return False

        if calibration.physical_color is not self._transport_safe_zone_color():
            self._safe_zone_calibration_last_failure = (
                "destination_identity_mismatch:" + calibration.physical_color.value)
            return False

        self._safe_zone_keys = (k0, k1, k2)
        self._delivery_route_locked = True
        self._apply_safe_zone_pose(calibration, raw_heading)
        self._safe_zone_d1_opposite_fit = None
        if self.config.safe_zone_opponent_relocalization_enabled:
            color = SafeZoneColor.BLUE if calibration.physical_color is SafeZoneColor.RED else SafeZoneColor.RED
            pose = calibration.pose
            # The half-turn is only a prior for candidate ranking. The fit uses
            # the opposite entrance's measured landmarks and the original D1 pair.
            opposite = localizer.localize(
                replace(averaged_features, safe_zones=(replace(averaged_zone, physical_color=color),)),
                prior_pose=FieldPose2D(FieldPoint(-pose.position.x, -pose.position.y), pose.heading_rad + math.pi),
                current_timestamp_ns=timestamp_ns,
                approach_from_field=True,
            ).observation
            if opposite is not None:
                self._safe_zone_d1_opposite_fit = _D1OppositeFit(timestamp_ns, opposite)
                self._record_pose_history(timestamp_ns, pose.heading_rad, self._latest_cumulative_distance_m)
        self._safe_zone_calibration_last_failure = None
        return True

    def _apply_safe_zone_pose(
        self, calibration: SafeZoneCornerPoseObservation, raw_heading: float, *,
        current_pose: FieldPose2D | None = None,
    ) -> None:
        position, heading = self._fallback_field_position, self._latest_heading_rad
        self._safe_zone_calibration_prior = (None if position is None or heading is None
                                           else FieldPose2D(position, heading))
        self._opponent = None
        self._opponent_capture_ns = self._last_timestamp_ns or 0
        self._grasp_zone_frame = None
        self._grasp_zone_observation = None
        self._reset_d1_detour()
        self._safe_zone_calibration_pose = calibration
        self._safe_zone_calibration_heading_rad = calibration.pose.heading_rad
        pose = current_pose or calibration.pose
        self._fallback_field_position = pose.position
        self._heading_offset_rad = normalize_angle(pose.heading_rad - raw_heading)
        self._latest_heading_rad = pose.heading_rad
        self._fallback_last_heading_rad = pose.heading_rad
        self._heading_requires_visual_correction = False
        self._heading_anchor_ns = self._last_timestamp_ns or 0
        self._severe_yaw.reset()
        if self._wheel_travel_trust is not None:
            self._wheel_travel_trust.reset(self._last_timestamp_ns or 0)

    def _recover_destination_from_d1(self, timestamp_ns: int) -> MatchDecision | None:
        fit, original = self._safe_zone_d1_opposite_fit, self._safe_zone_calibration_pose
        position, heading, raw = self._fallback_field_position, self._latest_heading_rad, self._raw_heading_rad
        if (fit is None or original is None or self._heading_requires_visual_correction
                or position is None or heading is None or raw is None or self._latest_cumulative_distance_m is None):
            return None
        origin, corrected = original.pose, fit.observation.pose
        rotation = normalize_angle(corrected.heading_rad - origin.heading_rad)
        cosine, sine = math.cos(rotation), math.sin(rotation)

        def rebase(point: FieldPoint) -> FieldPoint:
            dx, dy = point.x - origin.position.x, point.y - origin.position.y
            return FieldPoint(corrected.position.x + cosine * dx - sine * dy,
                              corrected.position.y + sine * dx + cosine * dy)

        # Keep delayed observations aligned with this same measured motion.
        self._pose_history[:] = [
            replace(sample, position=rebase(sample.position), heading_rad=normalize_angle(sample.heading_rad + rotation))
            for sample in self._pose_history
            if sample.timestamp_ns >= fit.applied_timestamp_ns
        ]
        pose = FieldPose2D(rebase(position), heading + rotation)
        self._apply_safe_zone_pose(fit.observation, raw, current_pose=pose)
        return self._start_safe_zone_transport(timestamp_ns, transport_opened=False, posture=GripperPosture.CLOSED,
            reason=(f"safe_zone_identity_relocalized:{fit.observation.physical_color.value},source=d1_odometry,"
                    f"d1_frame={fit.observation.frame_sequence},d1_own={origin},d1_opposite={corrected},"
                    f"prior={FieldPose2D(position, heading)},pose={pose}"))

    def _maybe_recover_destination_identity(self, timestamp_ns: int) -> MatchDecision | None:
        """Correct a calibrated D2 approach when the opposite zone is confirmed."""
        if self.safe_zone_final_push_active or not self.config.safe_zone_opponent_relocalization_enabled:
            return None
        recovering = self._safe_zone_phase == "stopping_for_destination_identity"
        snapshot = self._latest_perception
        fresh = (snapshot is not None and snapshot.field_features is not None
                 and self._fresh_perception(snapshot, timestamp_ns))
        expected = self._transport_safe_zone_color()
        if not recovering:
            floor = self._safe_zone_d2_capture_floor_ns
            if (floor is None or not fresh
                    or self._safe_zone_phase != "forward_d2_line"
                    or self._safe_zone_calibration_pose is None
                    or self._safe_zone_calibration_pose.physical_color is not expected
                    or snapshot.capture_timestamp_ns < floor):
                return None
            zones = snapshot.field_features.safe_zones
            if any(z.physical_color is expected for z in zones):
                return None
            opposed = next((z for z in zones if z.physical_color not in {expected, SafeZoneColor.UNKNOWN}
                            and self._localize_search_safe_zone(timestamp_ns, z, require_stationary=False)
                            is not None), None)
            if opposed is None:
                return None
            self._observe_delivery_background(timestamp_ns)
            self._finish_noncontact()
            self.state = MatchState.TRANSPORT_RELEASE
            self._safe_zone_phase = "stopping_for_destination_identity"
            self._safe_zone_key_samples = []
            self._safe_zone_key_last_frame = None
            self._safe_zone_calibration_snapshot = None
            self._safe_zone_calibration_zone = None
            self._safe_zone_observation_deadline_ns = None
            self._safe_zone_confirmation_deadline_ns = None
            self._safe_zone_calibration_last_failure = "destination_identity_mismatch:" + opposed.physical_color.value
            self._safe_zone_calibration_deadline_ns = timestamp_ns + round(self.config.safe_zone_calibration_attempt_timeout_s * 1e9)
            self._greedy_active = False
        stopped = self._safe_zone_vehicle_stopped(timestamp_ns)
        if stopped:
            recovered = self._recover_destination_from_d1(timestamp_ns)
            if recovered is not None:
                return recovered
        deadline = self._safe_zone_calibration_deadline_ns
        assert deadline is not None
        conflict_ns = deadline - round(self.config.safe_zone_calibration_attempt_timeout_s * 1e9)
        if stopped:
            new_window = self._safe_zone_observation_deadline_ns is None
            self._begin_safe_zone_observation_window(timestamp_ns)
            if new_window:
                # Observation starts with this conflict, independently of a
                # possibly much older continuous stationary interval.
                latency = 0 if snapshot is None else snapshot.result_timestamp_ns-snapshot.capture_timestamp_ns
                interval = self._perception_interval_ns or round(self.config.safe_zone_keypoint_reobserve_timeout_s*1e9/2)
                self._safe_zone_observation_deadline_ns = max(
                    self._safe_zone_observation_deadline_ns, conflict_ns + latency + 2 * interval)
        position, heading, raw = self._fallback_field_position, self._latest_heading_rad, self._raw_heading_rad
        own_seen = False
        if (stopped and fresh and position is not None and heading is not None and raw is not None
                and snapshot.capture_timestamp_ns >= conflict_ns
                and self._safe_zone_capture_valid(snapshot.capture_timestamp_ns, timestamp_ns)
                and (self._safe_zone_key_last_frame is None or snapshot.frame_sequence > self._safe_zone_key_last_frame)):
            self._safe_zone_key_last_frame = snapshot.frame_sequence
            for zone in sorted(snapshot.field_features.safe_zones,
                               key=lambda z: (z.physical_color is not expected, -z.confidence)):
                if zone.physical_color is SafeZoneColor.UNKNOWN:
                    continue
                pose = self._localize_search_safe_zone(timestamp_ns, zone)
                if pose is None:
                    continue
                if pose.physical_color is expected:
                    own_seen = True
                    break
                prior = FieldPose2D(position, heading)
                self._apply_safe_zone_pose(pose, raw)
                return self._start_safe_zone_transport(timestamp_ns, transport_opened=False,
                    posture=GripperPosture.CLOSED,
                    reason=(f"safe_zone_identity_relocalized:{zone.physical_color.value},"
                            f"prior={prior},pose={pose.pose},point_roles={pose.used_roles},"
                            f"color_fractions={zone.color_fractions}"))
        observation_deadline = self._safe_zone_observation_deadline_ns
        if stopped and (own_seen or timestamp_ns >= deadline
                        or (observation_deadline is not None and timestamp_ns >= observation_deadline)):
            self._safe_zone_phase = "align_d2_line"
            self.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
            self._safe_zone_calibration_deadline_ns = None
            self._safe_zone_observation_deadline_ns = None
            self._safe_zone_calibration_last_failure = None
            return self._decision(timestamp_ns, 0.0, 0.0,
                "safe_zone_destination_conflict_unconfirmed_resume_d2", posture=GripperPosture.CLOSED)
        wait_reason = ("destination_conflict_waiting_stop_for_d1_odometry"
                       if not stopped and self._safe_zone_d1_opposite_fit is not None
                       else "destination_conflict_waiting_stop_and_new_pose")
        return self._decision(timestamp_ns, 0.0, 0.0,
            self._safe_zone_calibration_wait_reason(timestamp_ns, wait_reason),
            posture=GripperPosture.CLOSED, soft_brake=True)

    def _step_align_red_zone(
        self,
        timestamp_ns: int,
        perception,
        heading_rad: float | None,
        cumulative_distance_m: float | None,
    ) -> MatchDecision:
        """执行 d1/d2 直线段和 d2 后的 +90° 对准。"""

        for phase, posture, reason in (
            (
                "safe_before_d1_line",
                GripperPosture.CLOSED,
                "safe_zone_waiting_before_d1_line_alignment",
            ),
            (
                "safe_before_d2_align_y",
                GripperPosture.OPEN,
                "safe_zone_waiting_before_d2_y_alignment,open_wait_ms=100,"
                f"deadline_ns={self._action_settle_until_ns}",
            ),
        ):
            settling = self._consume_action_settle(
                timestamp_ns,
                phase,
                posture=posture,
                reason=reason,
            )
            if settling is not None:
                return settling
        del perception
        position = self._fallback_field_position
        if position is None or heading_rad is None or cumulative_distance_m is None:
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "safe_zone_route_waiting_for_field_odometry",
                posture=GripperPosture.CLOSED,
            )
        if self._safe_zone_phase in {"align_d1_line", "align_d2_line"}:
            is_d1_line = self._safe_zone_phase == "align_d1_line"
            target = (
                self._safe_zone_d1_target()
                if is_d1_line
                else self._safe_zone_d2_target()
            )
            delta_x = target.x - position.x
            delta_y = target.y - position.y
            distance_mm = math.hypot(delta_x, delta_y)
            tolerance = self.config.transport_align_tolerance_mm
            x_tolerance = (
                min(tolerance, self.config.safe_zone_d1_calibration_x_half_width_mm)
                if is_d1_line else tolerance
            )
            if is_d1_line:
                self._d1_line_start_position = position
            else:
                self._d2_line_start_position = position
            if distance_mm <= 1e-6 or (
                abs(delta_x) <= x_tolerance and abs(delta_y) <= tolerance
            ):
                if is_d1_line:
                    self._d1_line_heading_rad = heading_rad
                    self._d1_line_distance_m = 0.0
                    forward_phase = "forward_d1_line"
                    settle_phase = "safe_before_d1_forward"
                    reason = "safe_zone_d1_coordinates_within_threshold_start_d1_pause"
                else:
                    self._d2_line_heading_rad = heading_rad
                    self._d2_line_distance_m = 0.0
                    forward_phase = "forward_d2_line"
                    settle_phase = "safe_before_d2_forward"
                    reason = "safe_zone_d2_coordinates_within_threshold_start_d2_pause"
                self._transport_forward_base_distance_m = cumulative_distance_m
                self._transport_forward_distance_m = 0.0
                self._safe_zone_stop_since_ns = None
                self._safe_zone_phase = forward_phase
                if is_d1_line:
                    self._safe_zone_d1_capture_floor_ns = timestamp_ns
                else:
                    self._safe_zone_d2_capture_floor_ns = timestamp_ns
                self.state = MatchState.TRANSPORT_FORWARD
                self._begin_action_settle(
                    timestamp_ns,
                    settle_phase,
                )
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    reason,
                    posture=GripperPosture.CLOSED,
                )

            target_heading = math.atan2(delta_y, delta_x)
            if is_d1_line:
                self._d1_line_heading_rad = target_heading
                turn_reason = "safe_zone_turn_to_d1_line"
                forward_phase = "forward_d1_line"
                settle_phase = "safe_before_d1_forward"
                start_reason = "safe_zone_d1_line_heading_reached_start_forward"
            else:
                self._d2_line_heading_rad = target_heading
                turn_reason = "safe_zone_turn_to_d2_line"
                forward_phase = "forward_d2_line"
                settle_phase = "safe_before_d2_forward"
                start_reason = "safe_zone_d2_line_heading_reached_start_forward"
            heading_error = normalize_angle(target_heading - heading_rad)
            alignment_key = (
                "safe_zone_d1_line_align"
                if is_d1_line
                else "safe_zone_d2_line_align"
            )
            command = self._noncontact_motion(
                timestamp_ns,
                alignment_key,
                target=heading_error,
                speed=self.config.safe_zone_fallback_max_angular_velocity_rad_s,
                turn=True,
                tolerance=self.config.safe_zone_fallback_heading_tolerance_rad,
                target_heading_rad=target_heading,
                continuous_alignment=True,
            )
            if not command.complete:
                decision = self._noncontact_decision(
                    timestamp_ns,
                    command,
                    posture=GripperPosture.CLOSED,
                )
                return replace(
                    decision,
                    reason=f"{turn_reason},{decision.reason}",
                )

            self._finish_noncontact()
            # The live bearing above already uses the pose at completion.
            if is_d1_line:
                self._d1_line_distance_m = distance_mm / 1000.0
                line_distance_m = self._d1_line_distance_m
            else:
                self._d2_line_distance_m = distance_mm / 1000.0
                line_distance_m = self._d2_line_distance_m
            self._transport_forward_base_distance_m = cumulative_distance_m
            self._transport_forward_distance_m = line_distance_m
            self._safe_zone_stop_since_ns = None
            self._safe_zone_phase = forward_phase
            if is_d1_line:
                self._safe_zone_d1_capture_floor_ns = timestamp_ns
            else:
                self._safe_zone_d2_capture_floor_ns = timestamp_ns
            self.state = MatchState.TRANSPORT_FORWARD
            self._begin_action_settle(
                timestamp_ns,
                settle_phase,
            )
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                start_reason,
                posture=GripperPosture.CLOSED,
            )

        if self._safe_zone_phase in {"align_y_at_d2", "align_d3_visual_heading"}:
            target_heading = (self._safe_zone_forward_heading_rad() if self._d3_delivery is None
                              else self._d3_delivery.push_heading_rad)
            turn_posture = (GripperPosture.OPEN if self._d3_delivery is None and self._transport_opened
                            else GripperPosture.CLOSED)
            heading_error = normalize_angle(
                target_heading - heading_rad
            )
            command = self._noncontact_motion(
                timestamp_ns,
                "safe_zone_final_heading_align",
                target=heading_error,
                speed=self.config.safe_zone_fallback_max_angular_velocity_rad_s,
                turn=True,
                tolerance=self.config.safe_zone_fallback_heading_tolerance_rad,
                target_heading_rad=target_heading,
                continuous_alignment=True,
            )
            if not command.complete:
                decision = self._noncontact_decision(
                    timestamp_ns,
                    command,
                    posture=turn_posture,
                )
                return replace(
                    decision,
                    reason=(
                        "safe_zone_d2_turn_to_"
                        f"{self._safe_zone_heading_label()},"
                        f"{decision.reason}"
                    ),
                )
            self._finish_noncontact()
            if self._safe_zone_phase == "align_y_at_d2" and self._d3_delivery is not None:
                self._d3_delivery.centering_capture_floor_ns = timestamp_ns
            self._safe_zone_phase = "stopping_after_d2_heading"
            self._safe_zone_stop_since_ns = None
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "safe_zone_d2_heading_"
                f"{self._safe_zone_heading_label()}_reached_stop_before_forward",
                posture=turn_posture,
            )

        if self._safe_zone_phase == "stopping_after_d2_heading":
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "safe_zone_waiting_for_vehicle_stop_after_d2_heading",
                    posture=(GripperPosture.OPEN if self._d3_delivery is None and self._transport_opened
                             else GripperPosture.CLOSED),
                )
            centering = step_d3_push_centering(self, timestamp_ns)
            if centering is not None:
                return centering
            self._transport_forward_base_distance_m = cumulative_distance_m
            self._transport_forward_distance_m = max(
                0.0,
                self._safe_zone_forward_y_sign
                * (self._safe_zone_final_target_y_mm() - position.y)
                / 1000.0,
            )
            self._gripper_phase_started_ns = timestamp_ns
            self._safe_zone_phase = "closing_before_final_forward"
            self.state = MatchState.TRANSPORT_RELEASE
            return self._step_transport_release(timestamp_ns)

        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            "safe_zone_route_unknown_phase_hold",
            posture=(
                GripperPosture.OPEN
                if self._transport_opened
                else GripperPosture.CLOSED
            ),
        )

    def safe_zone_diagnostic(self, perception) -> str:
        """记录安全区路线和 d1 视觉校正结果。"""

        del perception
        position = self._fallback_field_position
        calibration_heading = self._safe_zone_calibration_heading_rad
        left_speed, right_speed = self._latest_speed_feedback
        stop_feedback_text = "(" + ",".join(
            "none" if speed is None else f"{speed:.3f}"
            for speed in (left_speed, right_speed)
        ) + ")"
        calibration_heading_text = (
            "none"
            if calibration_heading is None
            else f"{math.degrees(calibration_heading):.1f}"
        )
        calibration_pose = self._safe_zone_calibration_pose
        calibration_pose_text = (
            "none"
            if calibration_pose is None
            else (
                f"({calibration_pose.pose.position.x:.1f},"
                f"{calibration_pose.pose.position.y:.1f},"
                f"{math.degrees(calibration_pose.pose.heading_rad):.1f}),"
                f"residual_mm={calibration_pose.fit_residual_mm:.1f}"
            )
        )
        current_heading_text = (
            "none"
            if self._latest_heading_rad is None
            else f"{math.degrees(self._latest_heading_rad):.1f}"
        )
        d1_target = self._safe_zone_d1_target()
        d1_line_heading_text = (
            "none"
            if self._d1_line_heading_rad is None
            else f"{math.degrees(self._d1_line_heading_rad):.1f}"
        )
        d1_line_distance_text = (
            "none"
            if self._d1_line_distance_m is None
            else f"{self._d1_line_distance_m:.3f}"
        )
        d2_target = self._safe_zone_d2_target()
        final_speed = self._safe_zone_d2_to_final_speed_m_s()
        d2_line_heading_text = (
            "none"
            if self._d2_line_heading_rad is None
            else f"{math.degrees(self._d2_line_heading_rad):.1f}"
        )
        d2_line_distance_text = (
            "none"
            if self._d2_line_distance_m is None
            else f"{self._d2_line_distance_m:.3f}"
        )
        calibration_y_offset_text = (
            "-d1" if self._safe_zone_forward_y_sign > 0.0 else "+d1"
        )
        bbox_turn_direction_text = (
            "none"
            if self._safe_zone_bbox_turn_direction is None
            else (
                "left"
                if self._safe_zone_bbox_turn_direction > 0.0
                else "right"
            )
        )
        keypoint_count = self._safe_zone_keypoint_count(
            self._own_safe_zone_observation()
        )
        bbox_center_text = self._safe_zone_bbox_center_text()
        transport_endpoint = self._safe_zone_transport_endpoint()
        if position is None:
            return (
                f"route_phase={self._safe_zone_phase},"
                f"opponent_relocalization_enabled={self.config.safe_zone_opponent_relocalization_enabled},"
                f"key_samples={len(self._safe_zone_key_samples)},"
                "field_position=unknown,"
                f"visual_calibration_pose={calibration_pose_text},"
                f"calibration_failure={self._safe_zone_calibration_last_failure},"
                f"calibration_heading_deg={calibration_heading_text},"
                f"stop_feedback_m_s={stop_feedback_text},"
                f"current_heading_deg={current_heading_text},"
                f"safe_zone_keypoints={keypoint_count}/3,required={self._safe_zone_required_indices()},"
                f"safe_zone_bbox_center={bbox_center_text},"
                f"safe_zone_bbox_turn_direction={bbox_turn_direction_text},"
                f"transport_endpoint=({transport_endpoint.x:.1f},{transport_endpoint.y:.1f}),"
                f"d1_target=({d1_target.x:.1f},{d1_target.y:.1f}),"
                f"d2_target=({d2_target.x:.1f},{d2_target.y:.1f}),"
                f"delivery_route={'d3' if self._d3_delivery is not None else 'd2'},"
                f"final_nominal_y={transport_endpoint.y:.0f},"
                f"final_target_y={self._safe_zone_final_target_y_mm():.0f},"
                f"final_speed_m_s={final_speed:.3f},final_duration_s={self.config.safe_zone_d2_to_final_duration_s:g},"
                f"final_push_gripper={self._safe_zone_final_push_posture().value},"
                f"d1_line_heading_deg={d1_line_heading_text},"
                f"d1_line_distance_m={d1_line_distance_text},"
                f"d2_line_heading_deg={d2_line_heading_text},"
                f"d2_line_distance_m={d2_line_distance_text}"
            )
        return (
            f"route_phase={self._safe_zone_phase},"
            f"opponent_relocalization_enabled={self.config.safe_zone_opponent_relocalization_enabled},"
            f"field_position=({position.x:.1f},{position.y:.1f}),"
            f"transport_endpoint=({transport_endpoint.x:.1f},{transport_endpoint.y:.1f}),"
            f"d1_target=({d1_target.x:.1f},{d1_target.y:.1f}),"
            f"d2_target=({d2_target.x:.1f},{d2_target.y:.1f}),"
            f"delivery_route={'d3' if self._d3_delivery is not None else 'd2'},"
            f"visual_calibration_pose={calibration_pose_text},"
            f"calibration_prior={self._safe_zone_calibration_prior},"
            f"calibration_point_roles={None if calibration_pose is None else tuple(role.value for role in calibration_pose.used_roles)},"
            f"detected_zone_color_evidence={None if self._latest_perception is None or self._latest_perception.field_features is None else tuple((z.physical_color.value, z.color_fractions) for z in self._latest_perception.field_features.safe_zones)},"
            f"calibration_failure={self._safe_zone_calibration_last_failure},"
            f"calibration_heading_deg={calibration_heading_text},"
            f"stop_feedback_m_s={stop_feedback_text},"
            f"current_heading_deg={current_heading_text},"
            f"safe_zone_keypoints={keypoint_count}/3,required={self._safe_zone_required_indices()},"
            f"safe_zone_bbox_center={bbox_center_text},"
            f"safe_zone_bbox_turn_direction={bbox_turn_direction_text},"
            f"calibration_y={transport_endpoint.y:.1f}{calibration_y_offset_text},"
            f"d1_line_heading_deg={d1_line_heading_text},"
            f"d1_line_distance_m={d1_line_distance_text},"
            f"d2_line_heading_deg={d2_line_heading_text},"
            f"d2_line_distance_m={d2_line_distance_text},"
            f"final_nominal_y={transport_endpoint.y:.0f},"
            f"final_target_y={self._safe_zone_final_target_y_mm():.0f},"
            f"final_speed_m_s={final_speed:.3f},final_duration_s={self.config.safe_zone_d2_to_final_duration_s:g},"
            f"final_push_gripper={self._safe_zone_final_push_posture().value},"
            f"d1_offset_mm={self._d1_calibration_offset_mm:.1f},"
            f"d1_offset_bounds_mm=("
            f"{self.config.safe_zone_calibration_min_offset_mm:.1f},"
            f"{self.config.safe_zone_calibration_start_offset_mm:.1f}),"
            f"d2={self.config.safe_zone_open_offset_mm:.1f},"
            f"key_samples={len(self._safe_zone_key_samples)}"
        )

    def _safe_zone_forward_command(
        self,
        timestamp_ns: int,
        *,
        key: str,
        target_distance_m: float,
        speed_m_s: float,
        target_heading_rad: float | None,
        position_tolerance_mm: float,
    ) -> RelativeActionCommand:
        """Run one safe-zone line through the same feedback executor as match startup."""

        return self._noncontact_motion(
            timestamp_ns,
            key,
            target=max(target_distance_m, 1e-9),
            stop_on_arrival=key == "safe_zone_d1_forward",
            speed=speed_m_s,
            tolerance=position_tolerance_mm / 1000.0,
            heading_tolerance=self.config.safe_zone_fallback_heading_tolerance_rad,
            target_heading_rad=target_heading_rad,
        )

    def _step_transport_forward(
        self,
        timestamp_ns: int,
        cumulative_distance_m: float | None,
    ) -> MatchDecision:
        """执行夹取后 d1 直线段、视觉校准后的 d2 直线段和末段前进。"""

        settle_phase = self._action_settle_phase
        for phase, posture, reason in (
            (
                "safe_before_d1_forward",
                GripperPosture.CLOSED,
                "safe_zone_waiting_after_d1_line_alignment",
            ),
            (
                "safe_before_d2_forward",
                GripperPosture.CLOSED,
                "safe_zone_waiting_after_d2_line_alignment",
            ),
            (
                "safe_before_final_forward",
                self._safe_zone_final_push_posture(),
                "safe_zone_waiting_after_d2_heading_gripper_transport",
            ),
        ):
            settling = self._consume_action_settle(
                timestamp_ns,
                phase,
                posture=posture,
                reason=reason,
            )
            if settling is not None:
                return settling
        if settle_phase in {
            "safe_before_d1_forward",
            "safe_before_d2_forward",
            "safe_before_final_forward",
        }:
            self._refresh_forward_segment_after_settle(
                settle_phase,
                cumulative_distance_m,
            )
        if cumulative_distance_m is None or (
            self._transport_forward_distance_m is None
            and self._safe_zone_phase not in {"forward_final_closed", "forward_final_open"}
        ):
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "transport_forward_waiting_for_odometry",
                posture=(
                    self._safe_zone_final_push_posture()
                    if self._safe_zone_phase in {"forward_final_closed", "forward_final_open"}
                    else GripperPosture.CLOSED
                    if self._safe_zone_phase in {
                        "forward_d1_line",
                        "forward_d2_line",
                    }
                    else (
                        GripperPosture.OPEN
                        if self._transport_opened
                        else GripperPosture.CLOSED
                    )
                ),
            )

        if self._safe_zone_phase == "forward_d1_line":
            command = self._safe_zone_forward_command(
                timestamp_ns,
                key="safe_zone_d1_forward",
                target_distance_m=self._transport_forward_distance_m,
                speed_m_s=self._transport_cruise_speed(
                    self._safe_zone_d1_target(),
                    self._d1_line_start_position,
                    self.config.safe_zone_grab_to_d1_speed_m_s,
                ),
                target_heading_rad=self._d1_line_heading_rad,
                position_tolerance_mm=min(
                    self.config.transport_align_tolerance_mm,
                    self.config.safe_zone_d1_calibration_x_half_width_mm,
                ),
            )
            if not command.complete:
                return self._noncontact_decision(
                    timestamp_ns, command, posture=GripperPosture.CLOSED,
                )
            self._finish_noncontact()
            self._transport_forward_base_distance_m = None
            self._transport_forward_distance_m = None
            if self._d1_waypoint is not None:
                self._d1_waypoint = None
                self._d1_route_checked = None
                self._d1_return_leg = True
                self._safe_zone_phase = "align_d1_line"
                self.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
                return self._decision(timestamp_ns, 0., 0., "opponent_waypoint_reached_resume_d1")
            self._safe_zone_phase = "stopping_before_calibration"
            self._safe_zone_key_samples = []
            self._safe_zone_key_last_frame = None
            self._safe_zone_key_reobserve_until_ns = None
            self._safe_zone_key_reobserve_frame_floor = None
            self._safe_zone_stop_since_ns = None
            self.state = MatchState.TRANSPORT_RELEASE
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "safe_zone_d1_closed_loop_complete_stop_before_calibration",
                posture=GripperPosture.CLOSED,
            )

        if self._safe_zone_phase == "forward_d2_line":
            command = self._safe_zone_forward_command(
                timestamp_ns,
                key="safe_zone_d2_forward",
                target_distance_m=self._transport_forward_distance_m,
                speed_m_s=self.config.safe_zone_d1_to_d2_speed_m_s,
                target_heading_rad=self._d2_line_heading_rad,
                position_tolerance_mm=self.config.transport_d2_tolerance_mm,
            )
            if not command.complete:
                return self._noncontact_decision(
                    timestamp_ns, command, posture=GripperPosture.CLOSED,
                )
            self._finish_noncontact()
            self._transport_forward_base_distance_m = None
            self._transport_forward_distance_m = None
            if self._d3_delivery is not None and self._d3_delivery.approach_point is not None:
                self._d3_delivery.approach_point = None
                self._safe_zone_phase = "align_d2_line"
                self.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "d3_side_approach_complete_start_d3_line", posture=GripperPosture.CLOSED)
            self.state = MatchState.TRANSPORT_RELEASE
            self._d2_arrival_ns = timestamp_ns
            self._safe_zone_phase = "stopping_before_d2_opening"
            self._safe_zone_stop_since_ns = None
            if self._begin_action_settle(timestamp_ns, "safe_before_d2_opening"):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "safe_zone_d2_closed_loop_complete_wait_before_opening",
                    posture=GripperPosture.CLOSED,
                )
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "safe_zone_d2_closed_loop_complete_wait_before_opening",
                posture=GripperPosture.CLOSED,
            )

        if self._safe_zone_phase in {"forward_final_closed", "forward_final_open"}:
            retry = self.config.safe_zone_d2_retry
            posture = self._safe_zone_final_push_posture()
            heading = self._latest_heading_rad
            if heading is None:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "safe_zone_final_forward_critical_heading_unavailable", posture=posture)
            if self._safe_zone_final_forward_until_ns is None:
                self._safe_zone_final_feedback_gap_ns = None
                self._safe_zone_d2_retry_attempts = 0
                self._safe_zone_d2_observe_until_ns = None
                self._safe_zone_final_forward_until_ns = timestamp_ns + round(
                    self.config.safe_zone_d2_to_final_duration_s * 1e9
                )
                self._safe_zone_final_target_m_s = self.config.safe_zone_d2_to_final_speed_m_s
            feedback_gap_ns = self._safe_zone_final_feedback_gap_ns
            retry_result = None
            retry_key = self._noncontact_key or ""
            preparing_retry = retry_key.startswith("safe_zone_d2_retry_")
            retry_retreating = retry_key in {"safe_zone_d2_retry_retreat", "safe_zone_d2_retry_green_retreat"}
            if preparing_retry and feedback_gap_ns is None:
                preparation = self._safe_zone_d2_retry_pre_push_command(timestamp_ns, retry_key, heading)
                if preparation.complete:
                    self._finish_noncontact()
                    preparing_retry = False
                    self._safe_zone_final_forward_until_ns = timestamp_ns + round(retry.duration_s * 1e9)
                    self._safe_zone_final_target_m_s = retry.speed_m_s
                elif preparation.timed_out:
                    retry_result = "retreat_timeout" if retry_retreating else "green_turn_timeout"
                else:
                    return self._noncontact_decision(timestamp_ns, preparation, posture=posture)

            deadline_ns = self._safe_zone_final_forward_until_ns
            if not preparing_retry and feedback_gap_ns is None and timestamp_ns < deadline_ns:
                return self._command_safe_zone_final_push(timestamp_ns, heading, deadline_ns, posture)
            stopped = self._safe_zone_vehicle_stopped(timestamp_ns)
            if (not stopped
                    or (feedback_gap_ns is not None
                    and (self._stationary_motion.latest is None
                         or self._stationary_motion.latest.received_timestamp_ns - feedback_gap_ns
                         < round(self.config.safe_zone_calibration_stop_confirm_time_s * 1e9)))):
                perception = self._latest_perception
                capture_age_s = (None if perception is None else
                                 (timestamp_ns - perception.capture_timestamp_ns) / 1e9)
                ready_age_s = (None if perception is None else
                               (timestamp_ns - perception.result_timestamp_ns) / 1e9)
                return self._decision(
                    timestamp_ns, 0.0, 0.0,
                    "safe_zone_final_forward_waiting_for_stop,"
                    + f"progress=1/1,capture_age_s={capture_age_s},ready_age_s={ready_age_s},"
                    f"deadline_ns={deadline_ns},"
                    f"feedback_gap_ns={feedback_gap_ns},"
                    f"stationary_since_ns={self._safe_zone_stop_since_ns},"
                    + self._stationary_motion.diagnostic(timestamp_ns),
                    posture=posture,
                    soft_brake=feedback_gap_ns is not None,
                )
            if preparing_retry:
                self._finish_noncontact()
            if self._d3_delivery is None and retry_result is None:
                if feedback_gap_ns is not None:
                    retry_result = "feedback_gap"
                elif retry.enabled:
                    retry_status, retry_result = self._observe_safe_zone_d2_delivery(timestamp_ns, deadline_ns, posture)
                    if retry_status in {"waiting_for_post_stop_frame", "waiting_for_gripper_geometry"}:
                        return self._decision(timestamp_ns, 0.0, 0.0,
                            f"safe_zone_d2_retry_{retry_result}", posture=posture)
                    if retry_status == "objects_in_gripper":
                        self._safe_zone_d2_retry_attempts += 1
                        self._safe_zone_d2_observe_until_ns = None
                        retreat_key = "safe_zone_d2_retry_retreat"
                        if retry.green_turn_enabled:
                            observation = self._latest_near_observation
                            assert observation is not None
                            classes = observation.d2_in_gripper_below_fence_classes
                            assert classes is not None
                            if TargetClass.GREEN_SUPPLY in classes:
                                retreat_key = "safe_zone_d2_retry_green_retreat"
                        retreat = self._safe_zone_d2_retry_pre_push_command(timestamp_ns, retreat_key, heading)
                        decision = self._noncontact_decision(timestamp_ns, retreat, posture=posture)
                        return replace(decision, reason=f"{decision.reason},{retry_result}")
            self._safe_zone_final_forward_until_ns = None
            self._safe_zone_final_feedback_gap_ns = None
            self._transport_count += 1
            self._planned_full_supply_load = ()
            self._record_supply_delivery(timestamp_ns)
            self._transport_opened = True
            self._gripper_phase_started_ns = None
            if self._d3_delivery is None:
                release = feedback_gap_ns is None and not preparing_retry
                self._begin_d2_reposition(timestamp_ns, release=release)
                if preparing_retry and not retry_retreating:
                    # The retry already performed its short retreat. Realign before driving.
                    self._return_phase = "d2_reposition_align"
            else:
                self._return_phase = "exit_reverse"
            self._safe_zone_exit_base_distance_m = cumulative_distance_m
            self._safe_zone_exit_open_loop_until_ns = None
            self._safe_zone_stop_since_ns = None
            self._transport_forward_base_distance_m = None
            self._transport_forward_distance_m = None
            self._safe_zone_phase = "idle"
            self.state = MatchState.RETURN_BACKUP
            decision = self._step_return_backup(timestamp_ns, cumulative_distance_m)
            if retry_result is not None:
                return replace(decision, reason=f"{decision.reason},safe_zone_d2_retry_result={retry_result}")
            return decision

        return self._decision(timestamp_ns, 0.0, 0.0,
                              "safe_zone_forward_unknown_phase_hold",
                              posture=GripperPosture.CLOSED)

    def _safe_zone_d2_retry_pre_push_command(
        self, timestamp_ns: int, key: str, heading_rad: float,
    ) -> RelativeActionCommand:
        if key.endswith("_retreat"):
            retry = self.config.safe_zone_d2_retry
            command = self._noncontact_motion(
                timestamp_ns, key, target=-retry.retreat_distance_m,
                speed=retry.retreat_speed_m_s, constant_speed_until_brake=True,
            )
            if not command.complete or key == "safe_zone_d2_retry_retreat":
                return command
            self._finish_noncontact()
            key = "safe_zone_d2_retry_green_turn_left"

        for turn_key, next_key, angle in (
            ("safe_zone_d2_retry_green_turn_left", "safe_zone_d2_retry_green_turn_right", math.pi / 4),
            ("safe_zone_d2_retry_green_turn_right", "safe_zone_d2_retry_green_align", -math.pi / 2),
        ):
            if key == turn_key:
                command = self._noncontact_motion(
                    timestamp_ns, key, target=angle, turn=True, speed=self._motion_max_angular_rad_s,
                    constant_speed_until_brake=True,
                )
                if not command.complete:
                    return command
                self._finish_noncontact()
                key = next_key

        error = normalize_angle(self._safe_zone_forward_heading_rad() - heading_rad)
        return self._noncontact_motion(
            timestamp_ns, key, target=error, turn=True,
            speed=min(self._motion_max_angular_rad_s, self.config.safe_zone_fallback_max_angular_velocity_rad_s),
            tolerance=self.config.safe_zone_fallback_heading_tolerance_rad,
        )

    def _begin_d2_reposition(self, timestamp_ns: int, *, release: bool) -> None:
        self._return_phase = "d2_reposition_gripper"
        self._gripper_phase_started_ns = timestamp_ns
        self._d2_exit_posture = GripperPosture.PARALLEL if release else GripperPosture.CLOSED
        travel_ns = self._gripper_full_travel_time_ns if release or not self._near_gripper_command_closed else 0
        self._d2_exit_gripper_ready_ns = timestamp_ns + travel_ns

    def _step_d2_reposition(self, timestamp_ns: int) -> MatchDecision | None:
        """Set the exit posture, clear the ramp and align with the entry heading."""
        assert self._gripper_phase_started_ns is not None
        posture = self._d2_exit_posture
        if self._return_phase == "d2_reposition_gripper":
            ready_ns = self._d2_exit_gripper_ready_ns
            deadline_ns = ready_ns + self._d2_exit_stop_wait_ns
            stopped = self._safe_zone_vehicle_stopped(timestamp_ns)
            if timestamp_ns <= self._gripper_phase_started_ns or timestamp_ns < ready_ns or not stopped:
                if timestamp_ns >= deadline_ns:
                    return self._abort_d2_reposition(timestamp_ns, "gripper_stop_timeout")
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"safe_zone_d2_reposition_gripper,posture={posture.value},"
                    f"ready_ns={ready_ns},deadline_ns={deadline_ns},"
                    + self._stationary_motion.diagnostic(timestamp_ns), posture=posture)
            self._return_phase = "d2_reposition_retreat"
        retry = self.config.safe_zone_d2_retry
        if self._return_phase == "d2_reposition_retreat":
            command = self._noncontact_motion(timestamp_ns, "safe_zone_d2_exit_retreat",
                target=-self.config.d2_exit_first_retreat_distance_m,
                speed=retry.retreat_speed_m_s, constant_speed_until_brake=True)
            if command.timed_out:
                return self._abort_d2_reposition(timestamp_ns, "retreat_timeout")
            if not command.complete:
                return self._noncontact_decision(timestamp_ns, command, posture=posture)
            self._finish_noncontact()
            self._return_phase = "d2_reposition_align"

        heading = self._latest_heading_rad
        target_heading = self._safe_zone_forward_heading_rad()
        error = 0.0 if heading is None else normalize_angle(target_heading - heading)
        tolerance = self.config.safe_zone_fallback_heading_tolerance_rad
        if (self._noncontact_key is None and heading is not None and abs(error) <= tolerance
                and self._safe_zone_vehicle_stopped(timestamp_ns)):
            return None
        command = self._noncontact_motion(timestamp_ns, "safe_zone_d2_exit_align", target=error,
            speed=min(self._motion_max_angular_rad_s, self.config.safe_zone_fallback_max_angular_velocity_rad_s),
            tolerance=tolerance, turn=True)
        if command.timed_out:
            return self._abort_d2_reposition(timestamp_ns, "heading_timeout")
        if command.complete:
            self._finish_noncontact()
            return None
        return self._noncontact_decision(timestamp_ns, command, posture=posture)

    def _abort_d2_reposition(self, timestamp_ns: int, reason: str) -> MatchDecision:
        self._finish_noncontact()
        self._return_phase = "idle"
        self.state = MatchState.TERMINAL_STOP
        return self._decision(timestamp_ns, 0.0, 0.0,
            f"safe_zone_d2_reposition_aborted:{reason}," + self._stationary_motion.diagnostic(timestamp_ns),
            posture=self._d2_exit_posture, soft_brake=True)

    def _command_safe_zone_final_push(
        self, timestamp_ns: int, heading: float, deadline_ns: int, posture: GripperPosture,
    ) -> MatchDecision:
        attempts = self._safe_zone_d2_retry_attempts
        retry = self.config.safe_zone_d2_retry
        speed = retry.speed_m_s if attempts else self.config.safe_zone_d2_to_final_speed_m_s
        duration = retry.duration_s if attempts else self.config.safe_zone_d2_to_final_duration_s
        profile = self._motion_profile
        measured_ns = self._latest_wheel_feedback_timestamp_ns
        if measured_ns is None and self._stationary_motion.latest is not None:
            # Direct sequence callers pair their speeds with the observed motion sample.
            measured_ns = self._stationary_motion.latest.received_timestamp_ns
        age_s = None if measured_ns is None else (timestamp_ns - measured_ns) / 1e9
        left, right = self._latest_speed_feedback
        measured_m_s = (
            (left + right) / 2.0 if left is not None and right is not None
            and age_s is not None and 0.0 <= age_s <= profile.max_telemetry_age_s else None
        )
        if deadline_ns - timestamp_ns < round(duration * 1e9):
            self._safe_zone_final_target_m_s = timed_push_speed_m_s(
                (deadline_ns - timestamp_ns) / 1e9, speed, self._safe_zone_final_target_m_s,
                measured_m_s,
                self.config.safe_zone_d2_to_final_max_linear_deceleration_m_s2
                or profile.linear_deceleration_m_s2,
                profile.command_wait_s + profile.execution_response_s + (age_s or 0.0),
            )
        target_m_s = self._safe_zone_final_target_m_s
        retry_progress = f"retry_attempt={attempts}/{retry.max_attempts}," if attempts else ""
        angular = 0.0
        mode = "safe_zone_final_forward_open_loop"
        if self.config.safe_zone_d2_final_heading_hold_enabled and self._d3_delivery is None:
            target_heading = self._safe_zone_forward_heading_rad()
            angular = self._heading_hold_angular_velocity(
                target_heading,
                kp_rad_s=self._motion_profile.heading_kp_rad_s,
                max_angular_velocity_rad_s=self._motion_profile.heading_max_angular_velocity_rad_s,
                tolerance_rad=self.config.safe_zone_fallback_heading_tolerance_rad,
            )
            assert angular is not None
            mode = (
                "safe_zone_final_forward_heading_hold,"
                f"target_heading_rad={target_heading:.4f},"
                f"heading_error_rad={normalize_angle(target_heading - heading):.4f},"
                f"angular_velocity_rad_s={angular:.4f}"
            )
        return self._decision(
            timestamp_ns,
            target_m_s,
            angular if target_m_s > 0.0 else 0.0,
            f"{mode},{retry_progress}"
            f"duration_s={duration:g},deadline_ns={deadline_ns},"
            f"gripper={posture.value},"
            f"push_phase={'brake' if target_m_s < speed else 'cruise'},"
            f"target_m_s={target_m_s:.3f},measured_m_s={measured_m_s},feedback_age_s={age_s}",
            posture=posture,
        )

    def _observe_safe_zone_d2_delivery(
        self, timestamp_ns: int, push_deadline_ns: int, posture: GripperPosture,
    ) -> tuple[str, str]:
        retry = self.config.safe_zone_d2_retry
        if self._safe_zone_d2_observe_until_ns is None:
            self._safe_zone_d2_observe_until_ns = timestamp_ns + round(retry.observation_timeout_s * 1e9)
        deadline_ns = self._safe_zone_d2_observe_until_ns
        stationary_since_ns = self._safe_zone_stop_since_ns
        assert stationary_since_ns is not None  # The caller has confirmed continuous stationary feedback.
        capture_floor_ns = max(stationary_since_ns, push_deadline_ns)
        observation = self._latest_near_observation
        current = (observation is not None and observation.captured_timestamp_ns >= capture_floor_ns
                   and observation.published_timestamp_ns <= deadline_ns)
        classes = None if observation is None else observation.d2_in_gripper_below_fence_classes
        retry_classes = ({TargetClass.GREEN_SUPPLY, TargetClass.ORANGE_INJURED}
                         if self.config.finals_single_pickup else GRASPABLE_CLASSES)
        expired = timestamp_ns >= deadline_ns
        if not current:
            status = "observation_timeout" if expired else "waiting_for_post_stop_frame"
        elif classes is None:
            status = "fence_edge_unavailable" if observation.safe_zone_border_visible else "no_fence"
        elif posture is not GripperPosture.CLOSED and not observation.gripper_polygon:
            status = "gripper_geometry_timeout" if expired else "waiting_for_gripper_geometry"
        elif retry_classes.isdisjoint(classes):
            status = "clear"
        elif self._safe_zone_d2_retry_attempts >= retry.max_attempts:
            status = "attempt_limit"
        else:
            status = "objects_in_gripper"
        capture_age_ms = (None if observation is None else round(
            (timestamp_ns - observation.captured_timestamp_ns) / 1e6, 1))
        ready_age_ms = (None if observation is None else round(
            (timestamp_ns - observation.published_timestamp_ns) / 1e6, 1))
        class_labels = None if classes is None else [kind.value for kind in classes]
        return status, (
            f"{status},retry_progress={self._safe_zone_d2_retry_attempts}/{retry.max_attempts},"
            f"confirmation={int(current)}/1,near_classes={class_labels},"
            f"capture_age_ms={capture_age_ms},ready_age_ms={ready_age_ms},"
            f"stationary_since_ns={stationary_since_ns},capture_floor_ns={capture_floor_ns},"
            f"deadline_ns={deadline_ns}"
        )

    def _step_return_backup(
        self,
        timestamp_ns: int,
        cumulative_distance_m: float | None,
    ) -> MatchDecision:
        """开环倒车退区并确认停稳，再交接普通搜索或 D3 返回。"""

        exit_posture = self._d2_exit_posture if self._d3_delivery is None else GripperPosture.PARALLEL
        phase = self._return_phase
        if phase.startswith("d2_reposition_"):
            preparation = self._step_d2_reposition(timestamp_ns)
            if preparation is not None:
                return preparation
            self._gripper_phase_started_ns = None
            self._safe_zone_exit_base_distance_m = cumulative_distance_m
            phase = self._return_phase = "exit_reverse"
        if phase in {"d3_return_turn", "d3_forward_search"}:
            return step_d3_return(self, timestamp_ns)
        if phase == "d3_closing_before_return_turn":
            assert self._d3_delivery is not None and self._gripper_phase_started_ns is not None
            deadline_ns = self._gripper_phase_started_ns + self._gripper_full_travel_time_ns
            stopped = self._safe_zone_vehicle_stopped(timestamp_ns)
            if timestamp_ns < deadline_ns or not stopped:
                snapshot = self._latest_perception
                capture_age_ms = (None if snapshot is None else
                                  (timestamp_ns - snapshot.capture_timestamp_ns) / 1e6)
                ready_age_ms = (None if snapshot is None else
                                (timestamp_ns - snapshot.result_timestamp_ns) / 1e6)
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "d3_exit_wait_closed_before_turn,"
                    f"progress={int(timestamp_ns >= deadline_ns)}/1,"
                    f"capture_age_ms={capture_age_ms},ready_age_ms={ready_age_ms},"
                    f"stationary_since_ns={self._stationary_motion.stationary_since(timestamp_ns)},"
                    f"deadline_ns={deadline_ns}," + self._stationary_motion.diagnostic(timestamp_ns),
                    posture=GripperPosture.CLOSED)
            if self._latest_heading_rad is None:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "d3_exit_critical_heading_unavailable", posture=GripperPosture.CLOSED)
            self._gripper_phase_started_ns = None
            self._d3_delivery.return_heading_rad = -self._safe_zone_forward_heading_rad()
            self._return_phase = "d3_return_turn"
            return step_d3_return(self, timestamp_ns)
        if phase == "idle":
            self._return_phase = "stopping_before_exit"
            self._safe_zone_exit_base_distance_m = None
            self._safe_zone_stop_since_ns = None
            phase = self._return_phase

        if phase == "stopping_before_exit":
            if cumulative_distance_m is None:
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "safe_zone_exit_waiting_for_odometry",
                    posture=exit_posture,
                )
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "safe_zone_waiting_for_vehicle_stop_before_exit",
                    posture=exit_posture,
                )
            self._safe_zone_exit_base_distance_m = cumulative_distance_m
            self._safe_zone_stop_since_ns = None
            self._safe_zone_exit_open_loop_until_ns = None
            if self._d3_delivery is None:
                self._begin_d2_reposition(timestamp_ns, release=True)
                return self._step_return_backup(timestamp_ns, cumulative_distance_m)
            self._return_phase = "exit_reverse"
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "safe_zone_vehicle_stopped_start_exit",
                posture=exit_posture,
            )

        if phase == "exit_reverse":
            # This short safety-zone exit is deliberately open-loop: hold the
            # configured high reverse speed for distance/speed seconds.  The
            # following phase still requires real stationary feedback before
            # handing control back to search.
            if self._safe_zone_exit_open_loop_until_ns is None:
                if self.config.return_backup_speed_m_s <= 0.0:
                    return self._decision(
                        timestamp_ns,
                        0.0,
                        0.0,
                        "safe_zone_exit_open_loop_invalid_speed",
                        posture=exit_posture,
                    )
                duration_ns = round(
                    (self.config.safe_zone_exit_distance_m if self._d3_delivery is None
                     else self.config.d3_delivery.exit_distance_m)
                    / self.config.return_backup_speed_m_s
                    * 1_000_000_000
                )
                self._safe_zone_exit_open_loop_until_ns = timestamp_ns + duration_ns
            if timestamp_ns < self._safe_zone_exit_open_loop_until_ns:
                return self._decision(
                    timestamp_ns,
                    -self.config.return_backup_speed_m_s,
                    0.0,
                    "safe_zone_exit_reverse_open_loop",
                    posture=exit_posture,
                )
            self._safe_zone_exit_open_loop_until_ns = None
            self._return_phase = "stopping_after_exit"
            self._safe_zone_stop_since_ns = None
            return self._decision(timestamp_ns, 0.0, 0.0,
                "safe_zone_exit_distance_reached_wait_for_stop", posture=exit_posture)

        if phase == "stopping_after_exit":
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "safe_zone_waiting_for_vehicle_stop_after_exit",
                    posture=exit_posture,
                )
            if self._d3_delivery is not None:
                self._gripper_phase_started_ns = timestamp_ns
                self._return_phase = "d3_closing_before_return_turn"
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "d3_exit_stopped_start_closing,"
                    f"deadline_ns={timestamp_ns + self._gripper_full_travel_time_ns}",
                    posture=GripperPosture.CLOSED)
            if self._transport_count >= self.config.required_transports:
                self._d3_delivery = None
                self._d3_attempted = False
                self._transport_target_classes = ()
                self._supply_cargo_peak.reset()
                self._cargo_capture_floor_ns = None
                self._greedy_scan_attempted = False
                self._greedy_opportunity_frame = None
                self._greedy_active = False
                self._return_phase = "idle"
                self._search_frame_floor = None
                self.state = MatchState.FINISH_STOP
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "all_transports_complete",
                    posture=exit_posture,
                )
            return self._finish_safe_zone_exit(timestamp_ns)

        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            "safe_zone_exit_unknown_phase_hold",
            posture=exit_posture,
        )

    def _finish_safe_zone_exit(self, timestamp_ns: int) -> MatchDecision:
        """交付后清空本趟计数和旧候选，立即转向搜索。"""
        self._delivery_route_locked = False
        self._d3_delivery = None
        self._d3_attempted = False
        self._safe_zone_phase = "idle"
        self._safe_zone_stop_since_ns = None
        self._reset_tracker_for_new_preview_epoch()
        self._selected_track_id = None
        self._transport_target_classes = ()
        self._supply_entries = None
        self._supply_cargo_peak.reset()
        self._cargo_capture_floor_ns = None
        self._greedy_active = False
        self._greedy_trip_scan_started = False
        self._greedy_static_path_blocked = False
        self._full_supply_load = ()
        self._planned_full_supply_load = ()
        self._greedy_scan_attempted = False
        self._greedy_opportunity_frame = None
        self._return_backup_base_distance_m = None
        self._safe_zone_exit_open_loop_until_ns = None
        self._transport_forward_distance_m = None
        self._search_patrol_next_toward_own = None
        self._begin_cluster_search()
        self._reset_rotation_budget()
        self.state = MatchState.SEARCH_CLUSTER
        return self._decision(timestamp_ns, 0.0, self.config.cluster_search_angular_velocity_rad_s,
                              "safe_zone_exit_complete_start_search", posture=GripperPosture.OPEN)

    def _check_finals_cargo_at_d2(self, timestamp_ns: int) -> MatchDecision | None:
        """Use the stopped, still-loaded view at D2 before releasing the green block."""
        observation = self._latest_near_observation
        assert self._safe_zone_stop_since_ns is not None
        floor = max(self._d2_arrival_ns, self._safe_zone_stop_since_ns)
        deadline = floor + round(self.config.safe_zone_d2_retry.observation_timeout_s * 1e9)
        green_trip = self._transport_target_classes == (TargetClass.GREEN_SUPPLY,)
        if (observation is not None and floor <= observation.captured_timestamp_ns
                and observation.published_timestamp_ns <= deadline
                and (observation.gripper_polygon or observation.closure_polygon)):
            if finals_enclosed_blue(observation).targets:
                self._safe_zone_phase = "idle"
                return self._begin_misgrasp_recovery(timestamp_ns, "near_cargo_blue_danger", breakup=False)
            if not green_trip:
                return None
            measured = bool(observation.gripper_polygon)
            if any(t.appearance_class is TargetClass.GREEN_SUPPLY
                   and (t.gripper_overlap_fraction if measured else t.closed_overlap_fraction) > 0
                   for t in observation.targets):
                return None
            return replace(self._finish_safe_zone_exit(timestamp_ns),
                           reason=f"d2_empty_green_start_search:frame={observation.frame_sequence}")
        if not green_trip or timestamp_ns >= deadline:
            return None
        capture_age = None if observation is None else (timestamp_ns - observation.captured_timestamp_ns) / 1e6
        ready_age = None if observation is None else (timestamp_ns - observation.published_timestamp_ns) / 1e6
        return self._decision(timestamp_ns, 0, 0,
            f"d2_green_wait_post_arrival_envelope:confirmation=0/1,capture_age_ms={capture_age},"
            f"stationary_since_ns={self._safe_zone_stop_since_ns},ready_age_ms={ready_age},deadline_ns={deadline}",
            posture=GripperPosture.CLOSED)

    def _step_transport_release(self, timestamp_ns: int) -> MatchDecision:
        """处理 d2 张爪、转向、闭爪及配置选择的推进爪姿。"""

        calibration_posture = (
            GripperPosture.CLOSED
        )

        if self._safe_zone_phase in self._SAFE_ZONE_ACQUISITION_PHASES:
            return self._step_safe_zone_acquisition(timestamp_ns)
        if (self._safe_zone_phase == "stopping_after_bbox_keypoints"
                and self._safe_zone_nominal_observation_pending):
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "search_wait_real_stop"),
                    posture=calibration_posture)
            self._safe_zone_nominal_observation_pending = False
            self._safe_zone_phase = "observing_nominal_safe_zone"
            self._safe_zone_search_observation_window(timestamp_ns)
            return self._decision(timestamp_ns, 0.0, 0.0,
                "safe_zone_keypoints_stopped_start_calibration", posture=calibration_posture)
        if (self._safe_zone_phase in {
                "collecting_safe_zone_keys_closed", "reobserving_safe_zone_keypoints",
                "calibration_unavailable", "turning_for_safe_zone_calibration",
            } and not self._safe_zone_nominal_observation_pending):
            snapshot = self._latest_perception
            if (snapshot is not None and snapshot.field_features is not None
                    and self._safe_zone_snapshot_recent(snapshot, timestamp_ns)
                    and (not snapshot.field_features.safe_zones
                         or all(zone.physical_color not in {
                             self._transport_safe_zone_color(), SafeZoneColor.UNKNOWN,
                         } for zone in snapshot.field_features.safe_zones))):
                self._begin_safe_zone_acquisition(timestamp_ns)
                return self._step_safe_zone_acquisition(timestamp_ns)
        if self._safe_zone_phase == "aligning_after_calibration_failure":
            snapshot = self._latest_perception
            if (snapshot is None or snapshot.field_features is None
                    or not snapshot.field_features.safe_zones):
                self._begin_safe_zone_acquisition(timestamp_ns)
                return self._step_safe_zone_acquisition(timestamp_ns)

        if self._safe_zone_phase in {
            "stopping_before_calibration", "searching_safe_zone_keypoints",
            "stopping_after_bbox_keypoints", "collecting_safe_zone_keys_closed",
            "reobserving_safe_zone_keypoints", "scanning_safe_zone_keypoints",
            "reversing_for_safe_zone_keypoints", "calibration_unavailable",
            "turning_for_safe_zone_calibration",
        }:
            if self._safe_zone_calibration_deadline_ns is None:
                self._safe_zone_calibration_deadline_ns = timestamp_ns + round(
                    self.config.safe_zone_calibration_attempt_timeout_s * 1e9)
            if timestamp_ns >= self._safe_zone_calibration_deadline_ns:
                # 截止当轮已返回的有效帧优先提交；不可因截止丢弃可成立计划。
                if (self._safe_zone_vehicle_stopped(timestamp_ns)
                        and self._collect_safe_zone_key_sample(timestamp_ns)
                        and len(self._safe_zone_key_samples) >= self.config.safe_zone_calibration_confirmation_frames
                        and self._lock_safe_zone_calibration_plan(timestamp_ns)):
                    self._finish_noncontact()
                    self.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
                    self._safe_zone_phase = "align_d2_line"
                    return self._decision(timestamp_ns, 0.0, 0.0,
                        "safe_zone_visual_recovered_at_attempt_deadline", posture=calibration_posture)
                self._finish_noncontact()
                self._safe_zone_nominal_observation_pending = False
                self._safe_zone_phase = "stopping_before_calibration_reposition"

        if self._safe_zone_phase == "stopping_before_calibration_reposition":
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns,
                        "attempt_expired_waiting_for_stop_before_reposition"), posture=calibration_posture)
            if self._safe_zone_calibration_relocated:
                self._safe_zone_key_samples = []
                self._safe_zone_calibration_snapshot = None
                self._safe_zone_calibration_zone = None
                self._safe_zone_phase = "aligning_after_calibration_failure"
            else:
                position = self.estimated_field_position
                if position is None:
                    return self._decision(timestamp_ns, 0.0, 0.0,
                        self._safe_zone_calibration_wait_reason(timestamp_ns, "reposition_pose_unavailable"),
                        posture=calibration_posture)
                targets = tuple(self._safe_zone_d1_target_for_offset(offset) for offset in (
                    self.config.safe_zone_calibration_min_offset_mm,
                    self.config.safe_zone_calibration_start_offset_mm))
                candidates = sorted(targets,
                    key=lambda point: math.hypot(point.x - position.x, point.y - position.y), reverse=True)
                self._safe_zone_calibration_reposition_target = next((point for point in candidates
                    if math.hypot(point.x - position.x, point.y - position.y) > self.config.transport_align_tolerance_mm
                    and self._transport_path_clear(point)), None)
                target = self._safe_zone_calibration_reposition_target
                if target is None:
                    self._safe_zone_phase = "aligning_after_calibration_failure"
                else:
                    self._safe_zone_phase = "repositioning_for_calibration"
                    self._safe_zone_calibration_deadline_ns = None

        if self._safe_zone_phase == "repositioning_to_retry_transport":
            target = self._safe_zone_calibration_reposition_target
            assert target is not None
            position = self.estimated_field_position
            if not self._transport_path_clear(target):
                self._finish_noncontact()
                self._safe_zone_phase = "waiting_for_safe_zone_search_path"
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns,
                        "center_route_interrupted:" + self._last_relocation_path_blocker),
                    posture=calibration_posture, soft_brake=True)
            command = self._safe_zone_reposition_motion(timestamp_ns, target)
            if not (command.complete or command.timed_out):
                return self._noncontact_decision(timestamp_ns, command, posture=calibration_posture)
            self._finish_noncontact()
            if command.complete and target != FieldPoint(0.0, 0.0):
                assert position is not None
                return self._start_transport_center_retry(timestamp_ns, position, "center_waypoint_reached")
            if command.complete:
                self._d3_attempted = False
            return self._start_safe_zone_transport(timestamp_ns, transport_opened=False,
                posture=calibration_posture, reason=("safe_zone_center_resume_transport" if command.complete
                    else "safe_zone_center_timeout_retry_transport:" + command.reason))

        if self._safe_zone_phase in {"repositioning_for_calibration", "repositioning_for_safe_zone_search"}:
            search_reposition = self._safe_zone_phase == "repositioning_for_safe_zone_search"
            target = self._safe_zone_calibration_reposition_target
            assert target is not None
            if not self._transport_path_clear(target):
                if search_reposition:
                    self._safe_zone_search_failed_reposition_targets.add(target)
                self._finish_noncontact()
                self._safe_zone_calibration_deadline_ns = None
                self._safe_zone_phase = ("waiting_for_safe_zone_search_path" if search_reposition
                                         else "aligning_after_calibration_failure")
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns,
                        "reposition_path_blocked:" + self._last_relocation_path_blocker),
                    posture=calibration_posture)
            command = self._safe_zone_reposition_motion(timestamp_ns, target)
            if command.timed_out:
                if search_reposition:
                    self._safe_zone_search_failed_reposition_targets.add(target)
                self._finish_noncontact()
                self._safe_zone_phase = ("waiting_for_safe_zone_search_path" if search_reposition
                                         else "aligning_after_calibration_failure")
                reason = "search_reposition_timed_out" if search_reposition else "calibration_reposition_timed_out"
                wait_reason = self._safe_zone_calibration_wait_reason(timestamp_ns, f"{reason}:{command.reason}")
                self._safe_zone_calibration_deadline_ns = None
                return self._decision(timestamp_ns, 0.0, 0.0,
                    wait_reason, posture=calibration_posture, soft_brake=True)
            if not command.complete:
                decision = self._noncontact_decision(timestamp_ns, command, posture=calibration_posture)
                return replace(decision, reason=self._safe_zone_calibration_wait_reason(
                    timestamp_ns, "attempt_expired_reposition:" + decision.reason))
            self._finish_noncontact()
            self._safe_zone_calibration_deadline_ns = None
            self._safe_zone_calibration_relocated = True
            self._safe_zone_identity_turn_attempted = False
            if search_reposition:
                self._begin_safe_zone_acquisition(timestamp_ns)
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "safe_zone_reposition_complete_start_nominal_search", posture=calibration_posture)
            self._safe_zone_observation_deadline_ns = None
            self._safe_zone_confirmation_deadline_ns = None
            self._safe_zone_key_samples = []
            self._safe_zone_key_last_frame = None
            self._safe_zone_calibration_snapshot = None
            self._safe_zone_calibration_zone = None
            self._safe_zone_keypoint_reverse_attempted = True
            self._safe_zone_phase = "stopping_before_calibration"
            return self._decision(timestamp_ns, 0.0, 0.0,
                "safe_zone_reposition_complete_start_new_calibration", posture=calibration_posture)

        if self._safe_zone_phase == "aligning_after_calibration_failure":
            if (self._noncontact_key != "safe_zone_failed_retreat_heading"
                    and not self._safe_zone_vehicle_stopped(timestamp_ns)):
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "waiting_for_stop_before_retreat_heading"),
                    posture=calibration_posture)
            heading = self._latest_heading_rad
            if heading is None:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "retreat_heading_unavailable"),
                    posture=calibration_posture)
            command = self._noncontact_motion(timestamp_ns, "safe_zone_failed_retreat_heading",
                target=normalize_angle(self._safe_zone_forward_heading_rad() - heading),
                speed=self._safe_zone_calibration_turn_speed(), turn=True)
            if not command.complete:
                return self._noncontact_decision(timestamp_ns, command, posture=calibration_posture)
            self._finish_noncontact()
            self._safe_zone_phase = "retreating_after_calibration_failure"
            self._safe_zone_calibration_retreat_base_distance_m = self._latest_cumulative_distance_m

        if self._safe_zone_phase == "retreating_after_calibration_failure":
            position = self.estimated_field_position
            heading = self._latest_heading_rad
            distance = self._latest_cumulative_distance_m
            base = self._safe_zone_calibration_retreat_base_distance_m
            if position is None or heading is None or distance is None or base is None:
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "retreat_pose_unavailable"),
                    posture=calibration_posture)
            remaining_m = max(0.0, self.config.safe_zone_keypoint_reverse_max_distance_m - (base - distance))
            end = FieldPoint(position.x - remaining_m * 1000 * math.cos(heading),
                             position.y - remaining_m * 1000 * math.sin(heading))
            if not self._transport_path_clear(end):
                self._finish_noncontact()
                return self._decision(timestamp_ns, 0.0, 0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns,
                        "retreat_path_blocked:" + self._last_relocation_path_blocker),
                    posture=calibration_posture)
            command = self._noncontact_motion(timestamp_ns, "safe_zone_failed_calibration_retreat",
                target=-remaining_m,
                speed=self.config.safe_zone_keypoint_reverse_speed_m_s)
            if not command.complete:
                return self._noncontact_decision(timestamp_ns, command, posture=calibration_posture)
            self._finish_noncontact()
            self._safe_zone_phase = "calibration_evidence_required"
            self._safe_zone_key_samples = []
            self._safe_zone_calibration_snapshot = None
            self._safe_zone_calibration_zone = None
            self._safe_zone_key_last_frame = None
            self._safe_zone_observation_deadline_ns = None
            self._safe_zone_confirmation_deadline_ns = None
            return self._decision(timestamp_ns, 0.0, 0.0,
                self._safe_zone_calibration_wait_reason(timestamp_ns, "calibration_failed_retreat_complete"),
                posture=calibration_posture)

        if self._safe_zone_phase == "stopping_before_d2_opening":
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "safe_zone_d2_waiting_for_vehicle_stop_before_opening",
                    posture=GripperPosture.CLOSED,
                )
            settling = self._consume_action_settle(
                timestamp_ns,
                "safe_before_d2_opening",
                posture=GripperPosture.CLOSED,
                reason="safe_zone_d2_waiting_before_opening",
            )
            if settling is not None:
                return settling
            if self._d3_delivery is not None:
                self._gripper_phase_started_ns = None
                self._safe_zone_phase = "align_y_at_d2"
                self.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
                return self._decision(timestamp_ns, 0.0, 0.0,
                    f"d3_reached_start_closed_turn_to_{self._safe_zone_heading_label()}",
                    posture=GripperPosture.CLOSED)
            if self.config.finals_single_pickup and not self._safe_zone_d2_trial:
                check = self._check_finals_cargo_at_d2(timestamp_ns)
                if check is not None:
                    return check
            self._transport_opened = True
            self._gripper_phase_started_ns = timestamp_ns
            self._safe_zone_phase = "opening_at_d2"
            self._begin_action_settle(
                timestamp_ns,
                "safe_before_d2_align_y",
                duration_s=0.1,
            )
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "safe_zone_d2_reached_start_opening",
                posture=GripperPosture.OPEN,
            )

        if self._safe_zone_phase == "opening_at_d2":
            if not self._gripper_action_completed(timestamp_ns):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "opening_gripper_at_endpoint_y_"
                    f"{'minus' if self._safe_zone_forward_y_sign > 0.0 else 'plus'}_d2",
                    posture=GripperPosture.OPEN,
                )
            self._gripper_phase_started_ns = None
            self._safe_zone_phase = "align_y_at_d2"
            self.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "gripper_opened_at_d2_start_turn_to_"
                f"{self._safe_zone_heading_label()}",
                posture=GripperPosture.OPEN,
            )

        if self._safe_zone_phase in {
            "closing_before_final_forward", "opening_before_final_forward",
        }:
            closing = self._safe_zone_phase == "closing_before_final_forward"
            if self._gripper_phase_started_ns is None:
                self._gripper_phase_started_ns = timestamp_ns
            # D3 闭爪行程后半开，D2 保持闭爪开始前推。
            deadline_ns = self._gripper_phase_started_ns + (
                self._gripper_full_travel_time_ns if closing else 10_000_000
            )
            if timestamp_ns < deadline_ns:
                snapshot = self._latest_perception
                capture_age_ms = (None if snapshot is None else
                    (timestamp_ns - snapshot.capture_timestamp_ns) / 1e6)
                ready_age_ms = (None if snapshot is None else
                    (timestamp_ns - snapshot.result_timestamp_ns) / 1e6)
                return self._decision(
                    timestamp_ns, 0.0, 0.0,
                    "safe_zone_final_gripper_wait,"
                    f"phase={self._safe_zone_phase},progress={0 if closing else 1}/"
                    f"{2 if self._safe_zone_final_push_posture() is GripperPosture.TRANSPORT else 1},"
                    f"capture_age_ms={capture_age_ms},ready_age_ms={ready_age_ms},"
                    f"stationary_since_ns={self._stationary_motion.stationary_since(timestamp_ns)},"
                    f"deadline_ns={deadline_ns}",
                    posture=GripperPosture.CLOSED if closing else GripperPosture.TRANSPORT,
                )
            if closing and self._safe_zone_final_push_posture() is GripperPosture.TRANSPORT:
                self._gripper_phase_started_ns = timestamp_ns
                self._safe_zone_phase = "opening_before_final_forward"
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "safe_zone_final_gripper_transport_command",
                    posture=GripperPosture.TRANSPORT)
            self._gripper_phase_started_ns = None
            self._safe_zone_phase = "forward_final_closed"
            self.state = MatchState.TRANSPORT_FORWARD
            return self._step_transport_forward(
                timestamp_ns,
                self._latest_cumulative_distance_m,
            )

        if self._safe_zone_phase == "stopping_before_exit_opening":
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "safe_zone_waiting_for_vehicle_stop_before_opening",
                    posture=GripperPosture.CLOSED,
                )
            settling = self._consume_action_settle(
                timestamp_ns,
                "safe_before_exit_opening",
                posture=GripperPosture.CLOSED,
                reason="safe_zone_waiting_before_opening_after_forward",
            )
            if settling is not None:
                return settling
            self._transport_opened = True
            self._gripper_phase_started_ns = timestamp_ns
            self._safe_zone_phase = "opening_after_transport"
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "safe_zone_transport_stopped_start_opening",
                posture=GripperPosture.PARALLEL,
            )

        if self._safe_zone_phase == "stopping_before_calibration":
            self._safe_zone_observation_deadline_ns = None
            self._safe_zone_confirmation_deadline_ns = None
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "vehicle_still_moving_before_calibration"),
                    posture=GripperPosture.CLOSED,
                )
            self._safe_zone_phase = "searching_safe_zone_keypoints"
            self._safe_zone_key_samples = []
            self._safe_zone_key_last_frame = None
            self._safe_zone_key_reobserve_until_ns = None
            self._safe_zone_key_reobserve_frame_floor = None
            self._safe_zone_calibration_snapshot = None
            self._safe_zone_calibration_zone = None
            self._safe_zone_calibration_last_failure = None
            self._safe_zone_bbox_turn_direction = None
            return self._step_safe_zone_bbox_key_search(timestamp_ns)

        if self._safe_zone_phase == "reobserving_safe_zone_keypoints":
            return self._step_safe_zone_keypoint_reobserve(timestamp_ns)

        if self._safe_zone_phase == "scanning_safe_zone_keypoints":
            return self._step_safe_zone_keypoint_scan(timestamp_ns)

        if self._safe_zone_phase == "reversing_for_safe_zone_keypoints":
            return self._step_safe_zone_keypoint_reverse(timestamp_ns)

        if self._safe_zone_phase == "searching_safe_zone_keypoints":
            return self._step_safe_zone_bbox_key_search(timestamp_ns)

        if self._safe_zone_phase == "stopping_after_bbox_keypoints":
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    self._safe_zone_calibration_wait_reason(timestamp_ns, "vehicle_still_moving_after_keypoints"),
                    posture=calibration_posture,
                )
            self._safe_zone_phase = "collecting_safe_zone_keys_closed"
            self._begin_safe_zone_observation_window(timestamp_ns)
            self._safe_zone_key_samples = []
            self._safe_zone_key_last_frame = None
            self._safe_zone_key_reobserve_until_ns = None
            self._safe_zone_key_reobserve_frame_floor = None
            self._safe_zone_keypoint_reverse_base_distance_m = None
            self._safe_zone_calibration_snapshot = None
            self._safe_zone_calibration_zone = None
            self._safe_zone_calibration_last_failure = None
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                "safe_zone_keypoints_stopped_start_calibration",
                posture=calibration_posture,
            )

        if self._safe_zone_phase in {"calibration_unavailable", "turning_for_safe_zone_calibration",
                                     "calibration_evidence_required"}:
            return self._step_safe_zone_calibration_recovery(timestamp_ns)

        if self._safe_zone_phase == "collecting_safe_zone_keys_closed":
            if not self._safe_zone_vehicle_stopped(timestamp_ns):
                self._safe_zone_key_samples = []
                return self._decision(timestamp_ns, 0.0, 0.0,
                    "safe_zone_calibration_waiting_for_stationary:" + self._stationary_motion.diagnostic(timestamp_ns),
                    posture=calibration_posture)
            zone = self._own_safe_zone_observation()
            perception = self._latest_perception
            observation_deadline = self._safe_zone_observation_deadline_ns
            if (observation_deadline is not None and timestamp_ns >= observation_deadline
                    and self._safe_zone_confirmation_deadline_ns is None
                    and zone is not None and zone.physical_color is not SafeZoneColor.UNKNOWN
                    and not self._safe_zone_bbox_fully_visible(zone)
                    and not self._safe_zone_required_points_visible(zone)
                    and perception is not None
                    and self._safe_zone_capture_valid(perception.capture_timestamp_ns, timestamp_ns)):
                self._safe_zone_key_samples = []
                self._safe_zone_calibration_snapshot = None
                self._safe_zone_calibration_zone = None
                return self._step_safe_zone_bbox_key_search(timestamp_ns)
            collected = self._collect_safe_zone_key_sample(timestamp_ns)
            if collected and self._safe_zone_confirmation_deadline_ns is None:
                # 一次有效首帧触发独立确认窗口；重读、漏检、拟合重试均不能续期。
                self._safe_zone_confirmation_deadline_ns = timestamp_ns + round(
                    self.config.safe_zone_keypoint_reobserve_timeout_s * 1e9)
            if collected and len(self._safe_zone_key_samples) >= self.config.safe_zone_calibration_confirmation_frames:
                if not self._lock_safe_zone_calibration_plan(timestamp_ns):
                    return self._safe_zone_rejected_plan_recovery(timestamp_ns)
                self._gripper_phase_started_ns = None
                self.state = MatchState.TRANSPORT_ALIGN_RED_ZONE
                self._safe_zone_phase = "align_d2_line"
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "safe_zone_visual_calibrated_start_d2_line",
                    posture=calibration_posture,
                )
            deadline = (self._safe_zone_confirmation_deadline_ns
                        if self._safe_zone_confirmation_deadline_ns is not None
                        else self._safe_zone_observation_deadline_ns)
            if deadline is not None and timestamp_ns >= deadline:
                # 没有新有效帧才退出。直接走超时分支，不让同帧恢复入口递归重试。
                self._begin_safe_zone_keypoint_reobserve(timestamp_ns)
                return self._step_safe_zone_keypoint_reobserve(timestamp_ns)
            return self._decision(
                timestamp_ns,
                0.0,
                0.0,
                self._safe_zone_calibration_wait_reason(timestamp_ns,
                    self._safe_zone_calibration_last_failure or "collecting"),
                posture=calibration_posture,
            )

        if self._safe_zone_phase == "opening_after_transport":
            if not self._gripper_action_completed(timestamp_ns):
                return self._decision(
                    timestamp_ns,
                    0.0,
                    0.0,
                    "opening_gripper_after_safe_zone_push",
                    posture=GripperPosture.PARALLEL,
                )
            self._gripper_phase_started_ns = None
            self._safe_zone_phase = "idle"
            if self._d3_delivery is None:
                self._begin_d2_reposition(timestamp_ns, release=True)
            else:
                self._return_phase = "exit_reverse"
            self._safe_zone_exit_base_distance_m = (
                self._latest_cumulative_distance_m
            )
            self._safe_zone_exit_open_loop_until_ns = None
            self._safe_zone_stop_since_ns = None
            self.state = MatchState.RETURN_BACKUP
            return self._step_return_backup(
                timestamp_ns,
                self._latest_cumulative_distance_m,
            )

        return self._decision(
            timestamp_ns,
            0.0,
            0.0,
            "safe_zone_release_waiting",
            posture=(
                GripperPosture.OPEN
                if self._transport_opened
                else GripperPosture.CLOSED
            ),
        )

    def _safe_zone_calibration_wait_reason(self, timestamp_ns: int, cause: str) -> str:
        snapshot = self._latest_perception
        capture_age = None if snapshot is None else (timestamp_ns-snapshot.capture_timestamp_ns)/1e6
        ready_age = None if snapshot is None else (timestamp_ns-snapshot.result_timestamp_ns)/1e6
        return (f"safe_zone_wait:{cause},bbox_fully_visible={self._safe_zone_bbox_fully_visible(self._own_safe_zone_observation())},confirmed={len(self._safe_zone_key_samples)}/{self.config.safe_zone_calibration_confirmation_frames},"
                f"capture_age_ms={capture_age},ready_age_ms={ready_age},"
                f"detected_zone_colors={None if snapshot is None or snapshot.field_features is None else tuple(zone.physical_color.value for zone in snapshot.field_features.safe_zones)},"
                f"detected_zone_color_fractions={None if snapshot is None or snapshot.field_features is None else tuple(zone.color_fractions for zone in snapshot.field_features.safe_zones)},"
                f"destination_color={self._transport_safe_zone_color().value},"
                f"stationary_since_ns={self._safe_zone_stop_since_ns},"
                f"deadline_ns={self._safe_zone_confirmation_deadline_ns if self._safe_zone_confirmation_deadline_ns is not None else self._safe_zone_observation_deadline_ns},"
                f"first_frame_deadline_ns={self._safe_zone_observation_deadline_ns},"
                f"confirmation_deadline_ns={self._safe_zone_confirmation_deadline_ns},"
                f"attempt_deadline_ns={self._safe_zone_calibration_deadline_ns},"
                f"calibration_relocated={self._safe_zone_calibration_relocated},"
                f"reposition_target={self._safe_zone_calibration_reposition_target},"
                f"identity_turn_attempted={self._safe_zone_identity_turn_attempted},"
                f"heading_requires_visual_correction={self._heading_requires_visual_correction},"
                f"heading_gap_timestamp_ns={self._heading_gap_timestamp_ns},"
                f"{self._stationary_motion.diagnostic(timestamp_ns)}")

    def _safe_zone_capture_valid(self, capture_ns: int, timestamp_ns: int, *, retained_sample: bool = False) -> bool:
        localizer = self._safe_zone_corner_localizer
        max_age_ns = round((localizer.config.max_observation_age_ms
                            if localizer is not None else self.config.green_max_age_ms) * 1e6)
        if retained_sample:
            # 首帧入场时已过年龄门；仅在连续静止且有界确认期间保留，不能刷新采集时间。
            max_age_ns += round(self.config.safe_zone_keypoint_reobserve_timeout_s * 1e9)
        if self._stationary_motion.latest is not None:
            return self._stationary_motion.capture_valid(capture_ns, timestamp_ns, max_age_ns=max_age_ns)
        # Hardware-free step callers supply wheel feedback instead of device samples.
        since = self._safe_zone_stop_since_ns
        return (since is not None and since <= capture_ns <= timestamp_ns
                and timestamp_ns - capture_ns <= max_age_ns)

    def _safe_zone_vehicle_stopped(self, timestamp_ns: int) -> bool:
        """要求左右轮速反馈持续低于阈值，才允许进入下一步。"""

        if self._stationary_motion.latest is not None:
            since = self._stationary_motion.stationary_since(timestamp_ns)
            self._safe_zone_stop_since_ns = since
            confirm_s = self.config.safe_zone_calibration_stop_confirm_time_s
            return (since is not None and
                    self._stationary_motion.latest.received_timestamp_ns - since >= confirm_s * 1e9)
        left_speed, right_speed = self._latest_speed_feedback
        threshold = self.config.safe_zone_calibration_stop_speed_threshold_m_s
        if left_speed is None or right_speed is None:
            self._safe_zone_stop_since_ns = None
            return False
        if max(abs(left_speed), abs(right_speed)) > threshold:
            self._safe_zone_stop_since_ns = None
            return False
        if self._safe_zone_stop_since_ns is None:
            self._safe_zone_stop_since_ns = timestamp_ns
            return False
        confirm_time_ns = round(
            self.config.safe_zone_calibration_stop_confirm_time_s
            * 1_000_000_000
        )
        return timestamp_ns - self._safe_zone_stop_since_ns >= confirm_time_ns


def main() -> None:
    from rescue_vision.app.match_runtime import _add_pre_match_feature_arguments, _run_hardware

    parser = argparse.ArgumentParser(
        description="Run the formal rescue match flow."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"), help="运行配置，默认 %(default)s。")
    parser.add_argument(
        "--team-color",
        choices=("red", "blue"),
        default=None,
        help="选择红方或蓝方；覆盖 YAML world.team_color，省略时读取 YAML。",
    )
    parser.add_argument(
        "--start-area",
        choices=tuple(area.value for area in MatchStartArea),
        default=None,
        help=(
            "选择正式流程启动区域 1/2/3/4；省略时读取 YAML "
            "match.start_area。红蓝方由 --team-color 或 world.team_color 独立配置。"
        ),
    )
    parser.add_argument(
        "--local-preview",
        action="store_true",
        help="在本机窗口显示最新图像并叠加当前 state/reason；按 Q/Esc 退出。",
    )
    parser.add_argument(
        "--capture-dataset", action="store_true",
        help="启用后台训练集采集；频率、输出目录和速度阈值读取 YAML match_capture。",
    )
    parser.add_argument(
        "--capture-raw-dataset", action="store_true",
        help="旁路采集主相机去畸变前原图JPEG；频率和运动筛选复用match_capture。",
    )
    parser.add_argument(
        "--record-misgrasp", action="store_true",
        help="Save the near-camera frame and marked evidence for each misgrasp recovery.",
    )
    parser.add_argument(
        "--capture-near-dataset", action="store_true",
        help="每2秒后台保存近场原图JPEG，并保存全部误夹事件的原图、标记图和证据；定时采集不按车速筛选。",
    )
    parser.add_argument("--near-preview", action="store_true", help="显示近场 OpenCV 检测轮廓与夹爪尖端；可与 --local-preview 同用。")
    parser.add_argument("--near-preview-profile", type=Path, default=Path("configs/near_camera.white_board.yaml"), help="近场检测 profile，默认 %(default)s。")
    parser.add_argument("--near-empty-reference", type=Path, help="覆盖近场 profile 中固定的同安装空爪采集 JPEG")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    _add_pre_match_feature_arguments(parser)
    args = parser.parse_args()
    _run_hardware(
        args.config,
        right_tip_inner_edge=args.right_tip_inner_edge,
        d2_heading_hold=args.d2_heading_hold,
        d2_retry=args.d2_retry,
        finals_single_pickup=args.finals_single_pickup,
        team_color=args.team_color,
        local_preview=args.local_preview,
        capture_dataset=args.capture_dataset,
        capture_raw_dataset=args.capture_raw_dataset,
        capture_near_dataset=args.capture_near_dataset,
        record_misgrasp=args.record_misgrasp,
        near_preview=args.near_preview,
        near_preview_profile=args.near_preview_profile,
        near_empty_reference=args.near_empty_reference,
        log_dir=args.log_dir,
        start_area=(
            None
            if args.start_area is None
            else MatchStartArea.parse(args.start_area)
        ),
    )


if __name__ == "__main__":
    main()
