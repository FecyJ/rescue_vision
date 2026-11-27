# `localization`：v3 地标与编码器/IMU 连续定位

本包把 YOLO Pose v3 同帧中心十字/安全区观测转换为低频视觉纠偏，并由
`OdometryImuFusion` 与编码器、IMU 连续预测融合。它不创建相机、Hailo、串口
或世界模型；应用只读取已完成的最新感知快照。

正式 `match` 不构造 `OdometryImuFusion` 或 `VisualLocalizationPipeline`；它直接使用
编码器、校正Z轴积分与安全区定位器。正式运动标定已迁到 `motion.odometry`，
不再通过关闭的融合配置保存或读取。此处的融合API仍供手动采集、固定解团等实际入口使用，
并非正式match的必选依赖；[正式标定入口](../config/README.md#正式match的z轴标定)维护其配置语义。

## 正式 match 的轮里程降权

现有对抗检测报告轮差与 IMU 转角偏差后，场地定位标记轮里程不确定。以第一帧采集航向和两帧之间的独立
陀螺转角，将主相机两帧中心十字 K0 转到同一坐标系，作差并投影到该段轮里程积分的净方向。
只有净位移高估超过测量余量时才扣减，最低扣至该段轮里程贡献为零。沿用配置中的中心十字关键点最低置信度，
两帧测量余量为 `localization.position_uncertainty_floor_mm` 的两倍（默认 40 mm）。
结果年龄和两帧采集间隔采用 `processing.max_observation_age_ms`。两帧需有可查询的采集位姿，
且采集区间与转角偏差重叠。相对转角复用[对抗检测的陀螺历史](../app/README.md#两车对抗观测)，
容许其间可插值的孤立 IMU 缺样。真实断档两侧的地标不配对，已完整采集且处在同一段历史里的迟到帧仍可使用。

扣减更新当前场地位置及对应的采集位姿历史，保留之后的运动增量。没有足够证据时照常积分。
D2 定时推送期间的帧不参与比较。原始编码器、IMU、定距、制动和主动视觉校准继续走原执行链，
流程没有增加停顿或主动纠偏动作。轮里程降权无法补回轮子未测到的横向位移。

D2 重试从下发短退命令起，到完成补推制动、复核并下发退区命令前，场地位置与采集位姿的平移保持在首次停稳后的估计位置。
期间仍推进原始编码器里程基准，并按反馈更新航向。首次推进和退区按实际编码器增量积分，
从复核切到倒车时不会补算这段里程。正式 match 和单次 D2 联调共用此定位策略。

调试入口在 `match_wheel_travel` 记录不确定起点和每次扣减，后者含采集区间、结果时间与逐项位移（mm）。
`--local-preview` 位置面板显示 `wheel_odom=uncertain` 和最近一次扣减量；下一次已有的场地位姿锚定清除标记。
正式 `match-run` 同样消费轮里程证据。重启生效，无需配置迁移。

11 月 25 日 20:49 的实机遥测与约 3 Hz 的中心十字预标注离线复算中，产生不确定标记，
实际扣减为 0 mm。106.190–106.930 秒的可比较区间，轮里程净位移约 29 mm，低于测量余量。
回放以固定发布时间重建感知输入，实车位置误差和目标设备时延未验证。

### 对抗后航向与场地定位可靠性

正式 match 收到 IMU 与轮差的转角异常后，以当前航向锚定以来的证据窗起点为基准，
用纯陀螺增量替换窗口内已经累计的转角。之后沿用纯陀螺，末次转角证据满 400 ms 后
从已修正的累计航向接回正常积分。重复设备样本不计。孤立一帧可在两侧有效样本相距
不超过 20 ms 时插值。连续缺样、陀螺饱和、采样溢出或设备时间断档走现有航向断档恢复。
视觉重锚后，证据不能越过新锚点改写航向。按设备采样时间积分，图像更新和控制轮询不参与计数。

- **严重偏航，正式 match 已启用**。D1 或 D2 已提交的直行仍在请求向前，并处于有连续 IMU 的对抗窗口。
  修正后的航向相对冻结路线航向的绝对误差连续至少 120 ms 达到 35°，且确认末端误差较开头至多回落 5°，
  即退出原直线，保留测得航向用于相对转向，以新的本方视觉地标位姿恢复绝对路线。
  采样证据间隔超过 30 ms 则重新累计；遇到不可插值的 IMU 断档直接走断档恢复。
- **绝对位置失准，离线判据**。相隔不超过 800 ms 的两张有效新图都识别出本方固定入口，K0 与至少一个入口角点的对应关系明确，
  并在不同位姿先验下得到一致的场地解。将每张图与各自采集时刻的航位估计作差。两次平移差各至少 350 mm，
  平移差向量彼此相差至多 120 mm，航向差彼此相差至多 8°，即可确认位置失准。对方区、身份不确定、
  只有一张可用图或跨越定位重置的两帧，均需要进一步佐证。位置判定可在车头已恢复或偏航很小时独立成立。

从 46 局实车记录中恢复了 494 段 D1/D2 的计划航向。正式航向逻辑在原先识别的 6 段严重偏航中，
以连续陀螺证据确认 5 段，另一段于 11 月 26 日 02:49 的 239.365 s 因连续两帧 IMU 无效进入断档恢复。
其余 488 段均无这两类触发。另有 18 段缺少足够的路线航向记录。11 月 27 日 00:53 的卡住案例于
发车后 69.660 s 以 52.8° 命中，比原轮速目标首次归零早约 0.80 s。该段使用了单帧插值。
调试入口输出 `match_severe_yaw` 或 `match_heading_recovery`。真机切换及控制时延未验证。

| 实车回放 | 独立地标支持的位置偏差 | 首次确认用到的第二帧采集时刻 |
| --- | ---: | ---: |
| 11 月 25 日 20:49 | 476 mm | 117.317 s |
| 11 月 25 日 21:09 | 367–416 mm | 129.345 s |
| 11 月 27 日 00:53 | 1.17–1.20 m | 70.705 s |

12 轮视觉回放中有 83 对位姿差相互一致，9 对来自表中三个位置失准片段。11 月 27 日 00:14 两张红区图
被误识为蓝区，解出的较小位置偏差也有 536 mm。检查本方入口身份后，这对图不触发位置判据。11 月 25 日 20:49
另有 311 mm 的稳定差异，归入继续复核。11 月 26 日 02:49 的直行在 239.726 s 命中严重偏航，后续单次重锚
只修正约 180 mm，本次证据支持退出原直行并重新定位。位置数值来自地标投影和采集时刻航位重建，
精度受外参、关键点与时间对齐影响。

回放脚本及逐段、逐帧结果保存在本地 `output/match_pose_reliability_20261127/`。
从仓库根目录用 `.venv/bin/python` 运行该目录下的 `replay_contact_heading.py` 和 `replay_position.py` 可复算。
航向回放沿用 `heading_results.json` 的 46 局输入和日志重建的路线航向，回放实际遥测和前进目标，
输出 `contact_heading_replay.json`。实机动作推进需另做有载验收。
这是实车记录上的离线标准。正式控制接入、无可见地标的纯横移及真机端到端时延未验证。

## 公共入口

| 入口 | 用途 |
| --- | --- |
| `CenterCrossLocalizer` | 双轴十字产生四向候选；单 K0 在新鲜航向先验下只产生位置观测 |
| `SafeZoneCornerLocalizer` | 枚举红/蓝身份和 K1/K2 世界角点对应，用 K0/K1/K2 连线估计航向并做长度门控 |
| `SafeZoneCornerLocalization` | 一次安全区角点定位的结果；`observation` 与 `rejection` 恰有其一 |
| `SafeZoneCornerRejectionReason` | 被拒原因：观测年龄门、先验缺失或 K0/K1/K2 三点几何不通过 |
| `StaticFieldLandmarkTracker` | 有界确认、地图搜索提示和旧帧去重辅助 |
| `VisualLocalizationPipeline` | 同帧选择并保证每个帧序最多提交一次视觉更新 |
| `FieldPositionObservation` | 不含航向测量的中心十字位置证据 |
| `OdometryImuFusion` | 编码器/IMU 预测、延迟全位姿或位置视觉纠偏和历史重放；支持扰动协方差注入与锚健康观测量 |
| `FusedPoseEstimate` | 可空 `FieldPose2D`、不确定度、锚点来源和质量 |
| `VisualAnchorHealth` | 视觉锚最近接受时间、连续拒绝计数与拒绝原因 |

场地坐标原点是中心十字交点，`+x` 向场地图右侧，`+y` 指向红色安全区。
`heading_rad` 是场地 `+x` 到机器人前向的逆时针角。

## 配置和装配

```python
from rescue_vision.config import load_runtime_config

config = load_runtime_config("configs/runtime.match.yaml")
geometry = config.build_geometry()
fusion = config.build_odometry_imu_fusion()
if geometry is None or geometry.ground_projector is None or fusion is None:
    raise RuntimeError("连续视觉定位要求地面映射和 fusion")

visual = config.build_visual_localization_pipeline(
    ground_projector=geometry.ground_projector,
    fusion=fusion,
)
```

`visual is None` 表示 `localization.enabled`、地面映射或融合门禁未满足。安全区
坐标来自 `world.static_map.safe_zone_landmarks`；只有 `measured: true` 且
`usable: true` 的地标才进入绝对位姿假设。示例配置已换入红方现场记录及其
关于中心十字的蓝方对称坐标。

## 连续融合调用顺序

UART 的唯一消费者先提交里程计：

```python
from rescue_vision.motion import OdometryImu

for message in motion_controller.drain_messages():
    if isinstance(message, OdometryImu):
        fusion.submit_odometry(message)
```

感知后台完成同帧快照后提交场地结果：

```python
import time

snapshot = perception_renderer.latest_fresh_snapshot(
    time.monotonic_ns(), config.processing.max_observation_age_ms
)
if visual is not None and snapshot is not None and snapshot.field_features is not None:
    visual.submit(snapshot.field_features)
```

`VisualLocalizationPipeline` 会查询采集时刻的 `pose_at()`，完成中心十字确认、
安全区四种假设枚举和同帧选择。重复或倒退帧序直接忽略：

- 双轴十字可产生四向全位姿候选，由安全区身份或先验消歧。
- 只有十字 K0 时，以先验航向把 `(0,0)` 地标换算成机器人场地位置，并调用
  `submit_position_landmark()`；融合测量矩阵只更新 x/y，不测量航向。
- 安全区定位先按 K0/K1/K2 的可用组合计算点对连线方向，使用连线方向估计
  `heading_rad`。位置至少需要 K0 与 K1 或 K2 之一；对应的 K0-K1 或 K0-K2
  观测距离必须与 `world.static_map.safe_zone_landmarks` 中的实测距离相差不超过
  `localization.safe_zone_corners.max_k0_corner_distance_error_mm`，否则不提交
  安全区位置纠偏。两点通过时用两点刚体变换，三点通过时用三点残差复核。
- 安全区定位器的航位先验只用于对称候选消歧，不再以位置/航向差值否决
  几何有效的视觉解；D1 两帧有效地标可以直接纠正累积航位漂移。缺点、退化
  基线、实测长度不一致和无法消歧仍不生成虚假位姿。
  `safe_zone_corners.max_prior_position_innovation_mm` 与
  `safe_zone_corners.max_prior_heading_innovation_deg` 已删除，外部配置须移除；
  中心十字与 EKF 融合自身的创新配置不属于这两个字段。
- 安全区颜色为 `unknown` 时总是分别拟合红、蓝两套地标；对每种身份再枚举 K1/K2 两种世界对应。
  单侧或两侧的 HSV 像素占比作为原始观测诊断保留。
  候选位置与当前位姿的平面距离、最短航向角差分别除以配置中的位置和航向不确定度下限，
  两项相加，选总误差最小的解。各未知身份候选共用尺度，默认 30 mm 和 3°，
  让拟合残差仅影响观测质量。无先验或综合误差并列时不提交纠偏。
- D1调用 `localize(..., approach_from_field=True)`，在航位排序前排除入口背面镜像解。
  场内侧由同一静态地图入口两角点和中心十字决定，适用于红蓝及旋转入口，不使用位置创新阈值。
  通用定位调用默认保留两侧候选；全场边界和年龄/几何检查继续执行。
- 配置包含 `FIELD` 区域时，最终消歧后的机器人位置必须在该场地边界内；
  场地外结果返回 `pose_outside_field`，即使点对残差很小也不提交。
  不自动改用相反航向的另一假设；调用方重新观察或改变视野。
  这不限制场地内的真实航位漂移纠正，也不新增配置字段。
- 同帧同时得到十字和安全区全位姿时只提交一项，避免相关证据重复压缩方差。
- `SafeZoneCornerLocalizer.localize()` 在观测年龄超过
  `localization.safe_zone_corners.max_observation_age_ms` 时直接拒绝，且该判定
  在几何门之前；两个门限都只影响是否准入，不做运动补偿。该门限必须不小于
  该阶段实测的 `capture_to_result`，否则每次校准都会在年龄门被拒。诊断时应把
  `observation_stale` 与 `k0_corner_distance_mismatch` 等几何原因分开处理。

单帧诊断或流程自建绝对位姿（例如安全区停稳后的三点视觉纠偏）直接调用定位器时，
必须区分观测与拒绝原因。`config` 来自上文「配置和装配」代码段，`snapshot` 来自
「连续融合调用顺序」的取帧段：

```python
localizer = config.build_safe_zone_corner_localizer()
localization = localizer.localize(
    snapshot.field_features,
    prior_pose=fusion.pose_at(snapshot.capture_timestamp_ns).pose,
    # 年龄门比较该时刻与观测采集时刻；省略则退化为 result 时刻。
    current_timestamp_ns=time.monotonic_ns(),
)
if localization.observation is None:
    # observation_stale 表示观测太旧，三点几何根本没被评估；
    # 其余取值（如 k0_corner_distance_mismatch）才是几何不通过。
    print(f"safe_zone_calibration_rejected={localization.rejection.value}")
else:
    field_pose = localization.observation.pose
```

解团推撞等编码器把滑移误记为行进的事件结束后，先注入一次扰动协方差再继续
常驻纠偏；否则模型不确定度仍偏小，随后到达的真锚会被创新门限当作离群值
拒绝。注入只膨胀最新条目的协方差（对角平方相加），不动状态均值、锚点来源
与历史结构，会随预测传播到后续条目：

```python
fusion.inject_disturbance(
    position_uncertainty_mm=150.0,
    heading_uncertainty_rad=0.08,
)
```

量级由正式流程或调用方的融合配置注入（配置校验强制分别小于应用位姿门限），历史为空时
静默忽略。读取锚健康量判断定位是否明显偏离：

```python
health = fusion.visual_anchor_health()
if health is not None and health.last_accepted_ns is not None:
    anchor_age_s = (current_timestamp_ns - health.last_accepted_ns) / 1e9
```

`last_accepted_ns` 使用被匹配历史条目的 `timestamp_ns`，与
`FusedPoseEstimate.estimate_timestamp_ns` 同域可比；`None` 表示从未接受过
视觉锚或连续性已丢失。`consecutive_rejections` 只累计对齐超限与创新门限两类
拒绝；`last_rejection_reason` 为 `"alignment_error"` 或 `"innovation_gate"`。

读取连续结果：

```python
estimate = fusion.latest_estimate(current_timestamp_ns)
if estimate.pose is None:
    clear_global_robot_pose()
else:
    publish_global_robot_pose(estimate)
```

## 时效和安全降级

- 视觉按相机采集时间与有限融合历史对齐，超过门限或创新过大则拒绝；这两类
  拒绝累计到 `VisualAnchorHealth.consecutive_rejections` 并记录拒绝原因，
  `(False, None, None)` 的“无观测/无历史”不计入也不清零。接受任意视觉锚即清零
  计数并记录 `last_accepted_ns`；连续性丢失同时清零三者（之后只有绝对视觉可
  重新初始化并再次记录接受）。
- 旧视觉坐标只用于关联和搜索提示，绝不重复提交。
- 单点中心十字不能在连续性丢失后初始化完整位姿；可靠安全区三点或已消歧
  双轴十字可以按现有绝对视觉规则重新锚定。
- 模型/旁路异常由应用传播到统一停车路径；普通漏检、颜色未知或几何歧义只
  停止视觉纠偏，融合按里程计连续性和应用自身绝对位姿门禁保守降级。
- 当前安全区实测坐标、中心至约 1.5 m 的地面标定、真实定位误差和 Hailo
  P50/P95 观测年龄均未验证。
