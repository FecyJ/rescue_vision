"""独立近场收拢试验的配置；机械标定仍由 motion 管理。"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math

__all__ = ["NearFieldGraspConfig"]


@dataclass(frozen=True, slots=True)
class NearFieldGraspConfig:
    # 关闭时按已检查行程预测制动、真实停稳即合爪；合爪后近场复核保留。
    entry_confirmation_enabled: bool = True
    # 单块按轮廓占据触发；多块/补夹须按类别凑齐已有与计划数量，每块达到此比例即关爪、制动。
    entry_min_inside_fraction: float = 0.60
    # 编码器收拢终点容差；进入此范围即制动，不再以毫米级爬行补足，单位 mm。
    stop_tolerance_mm: float = 2.0
    max_targets: int = 3
    collect_black_core: bool = True
    max_candidates: int = 12
    # 同一停车视野中新出现的目标，与已有目标的 bbox IoU 不超过此值时
    # 视为独立物体并在当前会话首帧冻结，不等待 tracker 二次确认。
    stopped_scene_new_target_max_bbox_iou: float = 0.20
    max_range_mm: float = 450.0
    # 已锁定目标允许超出进入半径的距离滞回，避免边界观测抖动立即换组。
    range_hysteresis_mm: float = 50.0
    max_forward_distance_mm: float = 450.0
    # 绿/黑组最远 K0 的期望终点上限；实体底面超过闭爪末端时按机械几何进一步揽入。
    target_final_x_mm: float = 110.0
    # 加到 K0 与配置终点之差，再与实体揽入行程比较，单位 mm。
    target_forward_extra_mm: float = 0.0
    # 取各项行程最大值后，再增加的整段计划行程，单位 mm。
    planned_forward_extra_mm: float = 0.0
    # 贪心补夹绿/黑组的独立终点，单位 mm；未显式配置时与普通近场终点保持一致。
    # 该值只由贪心会话的 NearFieldGraspPolicy 使用，降低它会增加前进行程。
    greedy_target_final_x_mm: float = 110.0
    # 单个黑块的 K0 终点按普通/补夹终点乘此系数；0.90 表示再向内收10%。
    single_black_target_final_x_scale: float = 0.90
    # 单个绿块使用同样的终点内收，独立配置便于现场分别调深度。
    single_green_target_final_x_scale: float = 0.90
    # 单绿/单黑在缩放后的普通/补夹终点基础上再前进的统一距离，单位 mm。
    single_supply_extra_forward_mm: float = 40.0
    # 单个橙色目标的 K0 底面中心终点上限；实体超出闭爪末端时按机械几何进一步揽入。
    # 当前机械几何原有效终点约108.8 mm，本次再内收20 mm；不按颜色上表面跨度算深度。
    orange_target_final_x_mm: float = 88.8
    # 近场夹取时，每侧相对几何开度额外向外张开的角度，单位 deg；0 关闭。
    extra_open_deg: float = 7.0
    # Optional turn when just one jaw needs nearly all of its outward travel.
    side_turn_opening_margin_deg: float = 0.0
    # null 按张爪扫掠/实体计算后退距离；正数指定固定距离，单位 m。
    opening_retreat_distance_m: float | None = None
    # 蓝块 K0 到实际张爪扫掠的直接距离阈值，单位 mm；<= 时先退让。
    # 蓝块半径和通用 clearance_mm 不参与此阈值及其自动退让距离。
    opening_blue_sweep_threshold_mm: float = 28.3
    # 接近及张爪前后退的制动预测减速度；装配时受底盘减速度限制，单位 m/s²。
    braking_deceleration_m_s2: float = 0.5
    # 夹爪前端参考线；危险目标 K0 只有落入从此处开始的扫掠矩形才阻挡动作。
    corridor_start_x_mm: float = 60.0
    corridor_lateral_margin_mm: float = 10.0
    # 侧邻异类门禁使用预测抓取方向下的 K0 中心差，单位 mm。只有纵向
    # 基本齐平且横向紧邻的蓝/橙目标才阻挡；明显前后错开的目标不触发。
    side_neighbor_longitudinal_margin_mm: float = 60.0
    side_neighbor_lateral_margin_mm: float = 90.0
    clearance_mm: float = 4.0
    # 单绿横向几何每侧最多距底面 K0 32 mm；机械开度余量另计。
    green_max_half_width_mm: float = 32.0
    # 兼容旧橙色侧后方例外的中心参考值；正式近场提交不使用中心门槛。
    center_tolerance_mm: float = 20.0
    # 橙色侧后方放行判定使用的对准滞回。
    alignment_hysteresis_mm: float = 10.0
    # 真实停稳确认后等待当前帧与异步方案提交的预算，单位 ms。
    # 选不出方案的空等由 no_plan_wait_ms 单独限制，不占用本预算。
    alignment_timeout_ms: float = 1_800.0
    # 没有新计划时的单次有界转角动作上限，单位 ms；到期必须复核当前几何。
    alignment_continue_max_age_ms: float = 400.0
    # 完全选不出方案（无合法候选且无几何阻挡证据）时的等待上限，单位 ms。
    # 车已停稳、场景静止，重复观测不会改变门禁结果，所以只给短窗口等一次
    # 观测抖动恢复；超过就换候选或解团，不占用上面的提交预算。
    no_plan_wait_ms: float = 800.0
    # 无静止证据的几何、准备发布和静止遥测的年龄上限，单位 ms。
    # 停车后采集且持续静止的当前计划使用 processing 的观测失联上限。
    grasp_commit_max_observation_age_ms: float = 150.0
    # 进入静止使用较窄阈值，退出静止使用较宽阈值，避免编码器/IMU量化抖动清空证据。
    stationary_max_gyro_rad_s: float = 0.03
    stationary_exit_gyro_rad_s: float = 0.06
    # 超过退出阈值的运动必须连续达到该时长才使静止证据失效，单位 ms。
    stationary_motion_confirm_ms: float = 80.0
    # 编码器相对静止基线允许的量化抖动，单位 count。
    stationary_encoder_tolerance_counts: int = 0
    # 静止遥测最大间断，独立于抓取图像/准备结果年龄，单位 ms。
    stationary_max_telemetry_gap_ms: float = 250.0
    # 转向结束后，连续物理静止达到此时长才打开 post-settle 采集窗口。
    stationary_confirm_ms: float = 120.0
    # 转向结束后等待物理停稳的独立上限，不消耗图像等待预算，单位 ms。
    stationary_wait_timeout_ms: float = 1_200.0
    # 停稳后当前帧复核数量；正式配置使用 1，不做额外多帧中心确认。
    confirmation_frames: int = 3
    # 进入最终精对准区的角度半径，单位 rad。
    fine_alignment_zone_rad: float = 0.08
    # 最终精对准区内的单轮最小速度，允许为 0，单位 m/s。
    fine_alignment_min_wheel_velocity_m_s: float = 0.0
    # 正式近场黑/绿/橙候选周围拒绝其它目标的统一 K0 半径，单位 mm。
    # 保留字段名以维持当前配置 schema。
    orange_isolation_radius_mm: float = 10.0
    min_mask_pixels: int = 1
    # 可抓目标轨迹出现一次未知/普通质量异常后，需要连续多少个干净观测才恢复可选。
    # 已出现明确危险模型证据的轨迹不使用此恢复路径。
    clearance_scale_mm: float = 100.0
    # 初赛规则分值；候选先按总分排序，几何权重只处理同分方案。
    green_score_points: float = 5.0
    black_score_points: float = 10.0
    orange_score_points: float = 15.0
    # 单橙同分优先。该权重必须大于其余次级权重之和，保证单橙严格
    # 优先于同为 15 分的三绿或一绿一黑方案。
    orange_priority_weight: float = 0.55
    count_weight: float = 0.10
    clearance_weight: float = 0.15
    distance_weight: float = 0.12
    alignment_weight: float = 0.08

    def __post_init__(self) -> None:
        integer_names = {
            "max_targets",
            "max_candidates",
            "min_mask_pixels",
            "confirmation_frames",
            "stationary_encoder_tolerance_counts",
        }
        nonnegative_integers = {"stationary_encoder_tolerance_counts"}
        nonnegative = {
            "single_supply_extra_forward_mm",
            "target_forward_extra_mm",
            "planned_forward_extra_mm",
            "extra_open_deg",
            "side_turn_opening_margin_deg",
            "opening_blue_sweep_threshold_mm",
            "corridor_lateral_margin_mm",
            "clearance_mm",
            "range_hysteresis_mm",
            "side_neighbor_longitudinal_margin_mm",
            "side_neighbor_lateral_margin_mm",
            "fine_alignment_min_wheel_velocity_m_s",
            "stopped_scene_new_target_max_bbox_iou",
        }
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in {"entry_confirmation_enabled", "collect_black_core"}:
                if not isinstance(value, bool):
                    raise ValueError(f"near_field_grasp.{field.name} must be a boolean, got {value!r}.")
                continue
            if field.name == "opening_retreat_distance_m" and value is None:
                continue
            if field.name in integer_names:
                minimum = 0 if field.name in nonnegative_integers else 1
                if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                    qualifier = "non-negative" if minimum == 0 else "positive"
                    raise ValueError(
                        f"near_field_grasp.{field.name} must be a {qualifier} integer, "
                        f"got {value!r}."
                    )
            else:
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                    raise ValueError(f"near_field_grasp.{field.name} must be finite, got {value!r}.")
                if value < 0 or (value == 0 and field.name not in nonnegative and not field.name.endswith('_weight')):
                    raise ValueError(f"near_field_grasp.{field.name} has invalid value {value!r}.")
        for name in ("single_black_target_final_x_scale", "single_green_target_final_x_scale",
                     "entry_min_inside_fraction"):
            value = getattr(self, name)
            if value > 1.0:
                raise ValueError(f"near_field_grasp.{name} must be in (0,1], got {value}.")
        if self.max_targets > 3:
            raise ValueError(f"near_field_grasp.max_targets must be <= 3, got {self.max_targets}.")
        if self.max_candidates < self.max_targets or self.max_candidates > 20:
            raise ValueError(f"near_field_grasp.max_candidates must be in [max_targets,20], got {self.max_candidates}.")
        if self.stationary_exit_gyro_rad_s < self.stationary_max_gyro_rad_s:
            raise ValueError(
                "near_field_grasp.stationary_exit_gyro_rad_s must be >= "
                "stationary_max_gyro_rad_s."
            )
        if self.stopped_scene_new_target_max_bbox_iou > 1.0:
            raise ValueError(
                "near_field_grasp.stopped_scene_new_target_max_bbox_iou must "
                "be in [0,1]."
            )
        if self.corridor_start_x_mm > self.target_final_x_mm:
            raise ValueError(
                "near_field_grasp.corridor_start_x_mm must be <= "
                f"target_final_x_mm, got {self.corridor_start_x_mm} > "
                f"{self.target_final_x_mm}."
            )
        if self.corridor_start_x_mm > self.greedy_target_final_x_mm:
            raise ValueError(
                "near_field_grasp.corridor_start_x_mm must be <= "
                f"greedy_target_final_x_mm, got {self.corridor_start_x_mm} > "
                f"{self.greedy_target_final_x_mm}."
            )
        try:
            total = math.fsum(self.weights)
        except OverflowError as exc:
            raise ValueError(f"near_field_grasp weight sum overflow, got {self.weights}.") from exc
        if total <= 0 or not math.isfinite(total):
            raise ValueError(f"near_field_grasp weights must have a finite positive sum, got {self.weights}.")
        other_weight = math.fsum(self.weights[1:])
        if self.orange_priority_weight <= other_weight:
            raise ValueError(
                "near_field_grasp.orange_priority_weight must exceed the sum "
                "of count/clearance/distance/alignment weights so a single "
                "orange target wins equal-score comparisons."
            )

    @property
    def weights(self) -> tuple[float, float, float, float, float]:
        return (
            self.orange_priority_weight,
            self.count_weight,
            self.clearance_weight,
            self.distance_weight,
            self.alignment_weight,
        )
