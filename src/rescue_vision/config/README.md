## D3侧面投递

正式 `configs/runtime.match.yaml` 显式启用 `match.d3_delivery`，省略该节默认关闭。修改后重启生效：

```yaml
match:
  d3_delivery:
    enabled: true
    red_material_point_field_mm: [-630.0, 1260.0]
    red_material_dogleg_point_field_mm: [-630.0, 1260.0]
    front_depth_mm: 200.0
    trigger_half_width_mm: 50.0
    exit_distance_m: 0.5
    return_forward_distance_m: 0.8
```

`red_material_point_field_mm` 配置直达路线的红方物资侧D3；
`red_material_dogleg_point_field_mm` 单独配置折线路线的D3，省略时沿用直达坐标。
两者均加载为 `FieldPoint`（场地绝对坐标，mm）；单橙先沿场地y轴镜像为伤员侧D3，蓝方再中心对称转换一次。
正式配置中蓝方物资侧两个终点均为 `(630, -1260) mm`。
先检查 D1 至直达 D3 的场界及安全区净空。需要折线时，中间点为 `(折线D3.x, D1实际y)`，停稳转向后前往折线 D3 完整坐标。
正式 YAML 分别配置两种终点。日志的 `route` 和 `target` 记录所选路线和实际终点。
`trigger_half_width_mm` 默认 50 mm，表示沿入口线从目的半区中点左右各检查的宽度。优先使用同帧入口，缺可靠几何时使用静态地图。
边界两端均包含，范围限于本分区并排除两区共享边。入口外纵深由 `front_depth_mm` 配置。
自定义 YAML 删除旧字段 `red_material_trigger_x_range_mm` 和 `red_injured_trigger_x_range_mm`，改用 `trigger_half_width_mm`。
`exit_distance_m` 只覆盖本次D3投递的开环退区名义距离，速度沿用 `return_backup_speed_m_s`；
退出真实停稳后先闭爪，等待 `motion.gripper.full_travel_time_s` 配置的机械行程，再按当前 IMU 航向的最短转角对准红方 −90°、蓝方 +90°。
转向停稳后，闭爪按编码器朝场地中间前进 `return_forward_distance_m`。
转向角速度/前进速度分别沿用 `safe_zone_fallback_max_angular_velocity_rad_s` / `safe_zone_d1_to_d2_speed_m_s`。
推入速度、时长及加减速复用 `safe_zone_d2_to_final_speed_m_s`、`safe_zone_d2_to_final_duration_s` 及 `safe_zone_d2_to_final_max_*`。
D3 的 0°／180° 初转和按安全区框单次修正共用 `safe_zone_fallback_heading_tolerance_rad` 及现有主相机内参。对准后的闭爪、半开、定时前推和停稳复用 D2 状态机。
前推及其制动使用 `GripperPosture.TRANSPORT` 半夹，开度来自
`motion.gripper.transport_left_angle_deg` / `transport_right_angle_deg`；D3忽略 `safe_zone_d2_to_final_open_delay_s`，不下发全开。
前推停稳后，倒车和退区制动使用[平行夹爪角度](#平行夹爪角度)。
退出停稳后的闭爪、返回对准及前进均使用 `GripperPosture.CLOSED`，开度复用现有 closed 配置。闭爪行程只依赖计时和停稳反馈。
日志以 `open_at_ns=None,gripper=transport` 表示无全开计时；交回搜索后恢复搜索阶段的夹爪策略。额外D3路径检查仅负责接近和退区。

使用 `load_runtime_config("configs/runtime.match.yaml").build_match_sequence()` 装配；
纯逻辑不创建硬件或线程，相机/UART仍由 `match_runtime` 管理，采集、发布、控制时间继续采用各自单调ns。
自定义 D3 YAML 沿用 `exit_distance_m` 和 `return_forward_distance_m`，返回航向随队伍自动选择。旧 `return_turn_deg` 已移除。
完整触发、失败退出和时序以[正式流程](../../../docs/正式流程设计.md#d3侧面投递)为准。
真机蓝块召回、净空、位移及Pi端到端时延未验证。

## D2 闭爪推进开关

`match.safe_zone_d2_to_final_keep_closed` 只控制普通 D2 的末段爪姿。
正式 `configs/runtime.match.yaml` 设为 `false`，省略时也默认关闭。

```yaml
match:
  safe_zone_d2_to_final_keep_closed: true
```

开启后：到 D2 全开爪 → 转向红方 +90°／蓝方 −90° → 真实停稳 → 闭爪并完成机械行程 → 闭爪推进。
推进和制动期间保持闭爪，跳过 transport 半开及其10 ms间隔，也不执行 `safe_zone_d2_to_final_open_delay_s` 的途中平行开爪。
定时推进完成并真实停稳后，按普通 D2 的闭爪短退、校向和倒车流程退区。速度、推进时长及制动仍用现有配置。
关闭后恢复闭爪完成、transport半开、10 ms后推进及独立延迟平行开爪。
D3 的闭爪转向、半开推进和平行夹爪倒车均不受该开关影响。

通过 `load_runtime_config("configs/runtime.match.yaml").build_match_sequence()` 装配；修改YAML后重启生效，
无需旧配置迁移，不增加硬件、线程或新图等待。软件不同速率回归已验证，真机推入及释放效果未验证。

## 夹爪姿态标定

2026-11-28 用实时近场图复测正式车辆的空载闭爪位置，左右舵机目标为 86° / 82°。
`configs/runtime.match.yaml` 对四组姿态统一应用左 +6°、右 −18°，`angle_sum_deg` 为 168°。
机械相对行程与运输姿态相对闭爪的 17° 开度沿用原标定。其余姿态和带载夹持待真机验收。
[数字切换与角度预览](../../../manual_tests/README.md#夹爪姿态数字切换)

## 平行夹爪角度

在 `configs/runtime.match.yaml` 或所用的运行 YAML 中调整 `motion.gripper` 下的两个舵机绝对角度。
正式配置使用以下数值，单位为度。

```yaml
motion:
  gripper:
    parallel_left_angle_deg: 46
    parallel_right_angle_deg: 122
```

两个字段成对填写，各自在同侧的全开与闭合角度范围内，可分别微调。两个字段都省略或留空时，使用同一组固定默认值 40° / 140°。
普通 D2 末段推进、D3 退区和试爪脚本使用同一组角度。修改后重启对应进程生效，加载配置时只做标定校验。
[试爪命令](../../../manual_tests/README.md#小幅前进旋转与夹爪开合)

## D2推进后的平行开爪延迟

`match.safe_zone_d2_to_final_open_delay_s` 是首次前推指令到平行开爪指令的延迟，单位秒，必须为有限非负数。
在 `safe_zone_d2_to_final_keep_closed: false` 时生效。开启闭爪推进时，保持闭爪至推进停稳。
正式 `configs/runtime.match.yaml` 设为 0.6；省略或设 0 时在前推开始的同一周期平行开爪。例如：

```yaml
match:
  safe_zone_d2_to_final_keep_closed: false
  safe_zone_d2_to_final_duration_s: 0.8
  safe_zone_d2_to_final_open_delay_s: 0.20
```

闭爪行程完成后下发transport半开，仍只间隔10 ms开始前推；平行开爪从这次前推指令另行计时，
到点的首个控制周期只改变夹爪姿态，不停车、不等待机械展开，也不重启或延长前推计时。
平行开爪复用 `motion.gripper.parallel_left_angle_deg` / `parallel_right_angle_deg`，触发后保持该姿态。
若延迟到点时正在制动，则边制动边平行开爪。已触发平行开爪时保留配置的舵机行程，再闭爪准备退区。
张爪推送联调入口仍从前推开始保持全开。日志输出 `open_delay_s`、`open_at_ns` 和原前推 `deadline_ns`，
均使用主机单调时间，不依赖新图；串口提交和机械展开存在实际延迟，软件控制周期只是触发精度。
通过 `load_runtime_config("configs/runtime.match.yaml").build_match_sequence()` 装配，纯逻辑不打开硬件，
相机/UART/线程仍由match_runtime管理；无需旧字段迁移，修改YAML后重启生效。
软件不同速率时序和完整底盘指令序列对比已验证，真机展开、入区效果及端到端时延未验证。

## D2 闭爪退区

`match.safe_zone_d2_exit_first_retreat_distance_m` 配置闭爪后的第一段短退（m），可填有限正数。
省略或为 `null` 时继承 `pre_match_features.safe_zone_d2_retry.retreat_distance_m`，短退速度沿用该节的
`retreat_speed_m_s`。正式配置为目标 0.20 m、0.50 m/s。
停稳后按当前场地航向校正至红方 +90°／蓝方 −90°，沿用安全区航向容差和转速上限。
校向停稳后，仍按 `match.safe_zone_exit_distance_m / match.return_backup_speed_m_s` 定时直退。
修改 YAML 后重启生效。[现场手测](../../../manual_tests/README.md#d2-定时推进与延时开爪)

## D2 末段航向保持

在 `configs/runtime.match.yaml` 末尾设置 `pre_match_features.safe_zone_d2_final_heading_hold_enabled: true`，
重启后普通 D2 按红方 +90°、蓝方 −90° 边推边纠偏。省略或设为 `false` 时角速度请求为零。
增益和角速度上限沿用 `motion.action_profile.heading_kp_rad_s` 和 `heading_max_angular_velocity_rad_s`，
当前分别为 1.5 s⁻¹ 和 0.25 rad/s。死区使用 `match.safe_zone_fallback_heading_tolerance_rad`，当前为 0.02 rad。
用所选运行 YAML 装配，控制周期读取已有遥测航向，无需相机新帧。爪姿、推进时长、制动、退区及 D3 沿用既有流程。

## D2 推入后的近场复核

在所选运行 YAML 末尾的 `pre_match_features` 中设置以下配置，重启后供正式 match 普通 D2 和
`rescue_vision.app.safe_zone_d2` 共用。旧配置省略整段时关闭。

```yaml
pre_match_features:
  safe_zone_d2_retry:
    enabled: false              # 改为 true 开启
    retreat_distance_m: 0.05    # 补推前的短退目标
    retreat_speed_m_s: 0.50     # 短退速度
    duration_s: 0.25            # 每次补推的速度请求时长
    speed_m_s: 0.20             # 每次补推的前进速度
    open_delay_s: null          # 每次补推的平行开爪延时，null 继承首推
    max_attempts: 2             # 本趟补推次数上限，另计首次前推
    observation_timeout_s: 1.1  # 每次停稳后等待近场结果的上限
```

两个入口通过同一运行装配使用近场检测线程发布的原图坐标观测，并用编码器/IMU 确认真实停稳。
`observation_timeout_s` 从进入复核时以主机单调时钟计，给新帧采集和发布留出时间。
`duration_s` 从首次补推速度请求开始计，实际行程受制动、加速和坡面影响。
短退按实测轮速提前制动，停稳即接前推，接受实际退距。旧配置可省略两个短退字段，此时使用表中的默认值。
短退沿用原爪姿。补推前进独立计时，先用 D2 推进爪姿，`open_delay_s` 到点后平行开爪。
`open_delay_s` 单位为秒，取有限非负数，省略或为 `null` 继承首推延时。
开启闭爪推进时，首推和补推均保持闭爪。补推沿用 D2 末段加减速度与反馈保护，遵循[末段航向保持](#d2-末段航向保持)的开关。

[状态与判定](../../../docs/正式流程设计.md#d2-推入后的近场复核) · [单次 D2 联调入口](../app/README.md#安全区-d2-联调)

## 正式流程 D2 停车位置

`configs/runtime.match.yaml` 的 `match.safe_zone_open_offset_mm` 现为 `300.0` mm，
由原150 mm增加150 mm，使D2沿远离安全区方向后移150 mm。
D2公式为 `endpoint.y - forward_y_sign * safe_zone_open_offset_mm`；当前红方绿/黑与伤员D2的y均为815 mm，
x仍分别取各自终点的-170/+170 mm；切换蓝方时按原规则镜像为y=-815 mm。
D1校准目标和末段定时推进仍读取各自现有配置，后移后须实车复核最终送入效果。
重启正式match生效；无CLI/schema迁移，自定义YAML可将该值增加150 mm进行同样调整。
装配不打开硬件，坐标为FieldPoint、单位mm；相机/UART生命周期及采集/遥测时间语义不变。
软件目标点装配与相对动作回归已验证，实际停车净空及完整投递未验证。

## 2026-10-21 正式流程外参

`configs/runtime.match.yaml` 使用本次安全区关键点第1/2/4/5站求解的外参，并将红区入口距离改为1140 mm、宽660 mm。
用户已接受22.39/46.75 mm平均/最大拟合误差；无独立验收，近距离和运动精度未验证。
主相机内参、锁焦和模型前向210 mm修正保持原值，后者已在求解中抵消后由检测器加回一次。
重启正式match生效，无schema迁移；本地JSON须与匹配内参一起部署。
来源、产物路径、装配和资源/坐标/时间语义统一见[安全区外参接入](../calibration/README.md#2026-10-21-安全区关键点外参接入)。

主相机 `perception.color_classifier.ranges` 默认值已按2026-10-15固定1/500秒实拍重新标定；
正式配置使用加载器默认值。无需schema迁移，
自定义显式范围须手动同步并重启；当前数值与验证边界统一见[远场HSV标定](../../../docs/远场相机HSV标定.md)。

近场严格黑色 profile 迁移：新增 `black_roi_normalized`（原图归一化多边形，与公共ROI及支座排除区取交集），
删除 `black_chromatic_exclusions`；生产黑色 HSV 上限分为 `[179,255,25]` 深黑和 `[179,80,90]` 较亮黑面，
`black_strong_max_value=30`。自定义旧profile需同步上述字段与阈值；严格读取不接受旧字段。
运行相机配置、CLI和资源生命周期不变，观测仍为 `RawPixel`，采集/发布时间仍分列；
检测器由现有独立最新帧线程调用。实拍回归与漏检代价见
[严格黑色复核](../../../docs/近场相机识别验收.md#2026-10-07-严格黑色与侧缘阴影)。

# `config`：运行配置与对象装配

近场 OpenCV 检测使用独立的 `load_near_camera_detector_config()` 与
`configs/near_camera.white_board.yaml`，仅提供原图尺寸、HSV、ROI、接缝、夹臂和参考对比参数。
它拒绝未知/缺失键和无效阈值；相机设备及采集设置仍只由 `runtime.*.yaml` 的
`near_camera` 负责。主相机 HSV 与标定配置不变。API 与生产用法见
[`perception` 近场入口](../perception/README.md#近场原图观测)。

新夹爪near profile新增必填 `right_arm_range`（灰色右臂HSV）与
`right_arm_outline_normalized`（独立右臂机构轮廓）；`arm_range`继续表示灰色左臂。
`arm_reference_tips_normalized`同时决定左右尖端检测分区，归一化点为原图 `[u/width,v/height]`。
更新包络、亮度参考区和 `empty_reference_path` 后重启；自定义profile须显式补齐新键，
不自动镜像右臂。运行相机配置及资源生命周期不变，采集/发布仍分列单调ns；
生产用法及已知限制见[新夹爪复核](../../../docs/近场相机识别验收.md#2026-10-16-灰色夹爪配置复核)。

主相机固定爪内区域配置为 `perception.main_gripper_exclusion_polygon_normalized`，
是去畸变画布上的归一化 `[u/width, v/height]` 多边形，空列表关闭。
`runtime.match.yaml` 使用近期实拍范围，外部配置可选添加该字段。
它由 `AppConfig.build_target_pose_detector()` 传入检测器，不打开额外设备；
`range_hysteresis_mm` 仅保留近场进入/退出距离滞回，不再用于爪内排除。
判定和更换相机后的复核见[固定区域说明](../../../docs/主相机爪内固定区域排除.md)。

### 碰撞检测与恢复

`configs/runtime.match.yaml`使用`match.collision_recovery`；省略整节或字段时采用下列默认值，
默认即启用，现有配置无需迁移。按现场测量调整后重启生效。

```yaml
match:
  collision_recovery:
    enabled: true
    min_command_speed_m_s: 0.12
    max_feedback_ratio: 0.25
    confirmation_time_s: 0.12
    command_grace_time_s: 0.40
    command_change_speed_m_s: 0.12
    min_deficit_m: 0.015
    retreat_distance_m: 0.20
    retreat_speed_m_s: 0.50
    recovery_timeout_s: 1.8
```

轮速单位m/s、行程m、时间s。单轮实际下发命令绝对值至少0.12 m/s，起步/换向宽限400 ms后，
沿指令方向的反馈持续低于25%达120 ms，且累计缺失行程至少15 mm才触发。
目标轮速相对本轮响应窗口起点累计变化至少`command_change_speed_m_s`（默认0.12 m/s）时，
重新计400 ms响应窗口，同方向减速再加速也适用；窗口内的小幅修正不重置确认。
该窗口只暂停碰撞计证，不阻塞正常运动、感知或规划，也不延长任务/退离截止。
目标为零、低于门限或与当前下发轮速反向时不累计碰撞，避免主动制动/换向尾段误判。
设备时间和主机接收时间同时约束确认，
快速轮询或积压样本不能补足时间。200 mm为编码器相对动作目标，按正常制动/到位容差完成，
并非保证实车精确后退200 mm；恢复总截止1.8 s，失败退出当前动作重新规划。
本次按10月26日比赛日志修正默认响应窗口；仓库运行配置省略此节即采用新值，无需迁移。
外部配置若显式覆盖旧`command_grace_time_s: 0.15`，应按实车响应改到0.40。
这些值尚未真机标定；`enabled: false`仅关闭新增恢复，普通堵转保护仍按`motion.stall_guard`工作。
D2定时末段单独豁免两种检测，持续时间和退出动作不变；普通前往D2不豁免。
行为、日志依据及验证限制见[正式流程](../../../docs/正式流程设计.md#碰撞检测与短退续作)。

`load_runtime_config()` 是当前 YAML 格式的唯一入口。它拒绝未知键、错误类型、越界
数值、不可用标定和不匹配的相机元数据；相对路径以 YAML 文件所在目录为基准。

主相机 `perception.color_classifier` 只按模型类别分割几何；当前格式已删除
`min_color_dominance` / `min_dominance_margin`，自定义 YAML 需移除这两个键，
未知键仍会报错。四类 HSV 范围、`min_color_fraction`、形态学及连通域参数保留；
仓库正式配置使用加载器默认值。近场四色阈值和清理行为
保持原有用途。`load_runtime_config("configs/runtime.match.yaml")` 不打开硬件；
资源生命周期、模型类别、像素/地面坐标与采集单调ns契约见
[`perception` 说明](../perception/README.md#主相机补充约定)。

入口默认读取 `configs/runtime.match.yaml`，也可通过 `--config` 选择部署配置。
迁移自定义 YAML 时删除已退役的 `match.twist_enabled`、`match.gate_clearance`、
`match.nb_opening_*` 和策略专属 `match.cluster_relocate_distance_m`。

正式流程使用 `configs/runtime.match.yaml` 的 `match` 配置节：

该配置的车体线速度上限
`motion.max_linear_velocity_m_s` 与单轮速度上限
`motion.max_wheel_velocity_m_s` 均为 `1.5 m/s`；各阶段实际目标速度仍由对应动作参数决定。

```python
from rescue_vision.config import load_runtime_config

config = load_runtime_config("configs/runtime.match.yaml")
match = config.build_match_sequence()
grab_transport = config.build_grab_transport_sequence()
```

两个装配方法只创建纯逻辑状态机，不打开相机、TensorRT、串口或网络。车端入口在
`app/match_runtime.py` 创建并关闭这些资源。

## 相机物理接口

当前车端使用 Jetson 的 `sensor_id` 和 `sensor_mode`，远场 IMX708 接 CAM1，
近场 IMX219 接 CAM0。字段和焦点设置见[Jetson 推理和相机配置](#jetson-推理和相机配置)。
可选的 `near_camera` 使用与 `camera` 相同的 schema，由双相机预览、
match 近场检测和 `--capture-near-dataset` 原图采集使用。近场以 820×616、20 FPS
原生采集，像素检测参数见[近场原图约定](../perception/README.md#近场原图观测)。

`picamera2` 和 `rpicam_vid` 相机配置使用 `csi_port` 指定物理接口（0 为 CAM/DISP0，
1 为 CAM/DISP1，省略时为 0），由设备路径解析 libcamera 枚举编号。
两路相机须使用不同接口。相机配置读取和帧源构造不打开设备。
进入上下文时启动相机，退出时释放，采集时间使用主机单调 ns，原图坐标为 `raw_pixel`。

### 固定快门

`camera.exposure_time_us` / `near_camera.exposure_time_us` 独立指定快门，单位 µs，
取正整数。省略或设 `null` 使用自动曝光。正式 Jetson 配置主路请求 4000 µs，
近场请求 3500 µs。JetsonSource 将配置作为 Argus 曝光范围；`rpicam_vid` 使用
`--shutter`，`picamera2` 使用 `ExposureTimeMode=Manual` 和 `ExposureTime`。
驱动按传感器曝光行粒度量化。Jetson 帧内 `requested_exposure_time_us` 记录请求值，
Pi 后端使用 `configured_exposure_time_us`；
实际值取决于后端逐帧元数据。修改 YAML 后重启进程生效。

Jetson 可按路设置 `exposure_compensation_ev`，范围 −2 至 +2 EV，省略为 0。
该值调整曝光补偿，固定快门继续由 `exposure_time_us` 指定。正式远场使用
0 EV，增益和白平衡继续自动调整，近场使用默认值。
CAM1 专用 ISP 默认关闭暗角补偿，安装和回退见[正式远场 ISP](../../../deployment/jetson/README.md#正式远场-isp2026-11-18)。

#### 2026-11-17 远场噪点修正

`configs/runtime.match.yaml` 与 `configs/runtime.jetson.match.yaml` 的远场由
2000 µs / +1 EV 改为 4000 µs / 0 EV：增加采集光量并撤掉额外提亮，减少高增益下的噪点。
20 FPS、近场3500 µs、焦点、分辨率、ISP和自动增益保持原值；没有强行限制模拟增益造成暗场欠曝。
重启采集进程生效，不需要重启 Argus 或安装驱动。自定义正式配置只需同步上述两个字段；
回退时将这两个字段恢复为 2000 和 1.0。

11月17日本机 Orin Nano / R36.4.4 只枚举到 `rescue_imx708_cam1`，
`nvargus_nvraw --lps` 确认其临时 Source Index 为0、模式1为2304×1296。
正式双路 ID 1 因缺少近场而不能打开；本次单路诊断显式覆盖 ID 为0，正式接线配置不变。
使用已有同帧 Argus 反馈插件，各组采集8秒、前3秒收敛、约每300 ms保留一帧，
各收到161帧、保存16张无叠加PNG，退出均正常；50 ms帧周期由Argus反馈确认。
未运行推理、控制、GUI或感知时延测量。

| 当前场景条件 | 模拟增益 | 数字增益 | 灰度中位数 | 任一通道255占比 | 像素灰度时间标准差中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 改前：2 ms / +1 EV | 16× | 10.21× | 172 | 47.01% | 49.46 |
| 对照：2 ms / 0 EV | 16× | 2.63× | 102 | 2.03% | 30.63 |
| 改后：4 ms / 0 EV | 16× | 1.30× | 101 | 1.52% | 13.06 |

统计各组末8帧；增益与截断率取逐帧中位数，灰度取全部样本中位数，时间标准差用
`ddof=1`逐像素计算后取中位数，灰度为OpenCV BGR转8位灰度。时间波动包含照明/场景变化，
不是传感器标定噪声或SNR；相同0 EV下亮度接近，4 ms所需数字增益下降。
曝光2000/4000 µs为同帧Argus反馈，本轮未重新测寄存器或光学曝光。
当前暗场模拟增益仍达16×，边缘暗角补偿仍可能放大噪点。
运动拖影、各任务类别与蓝色危险召回、K0精度、双路及控制端到端时延均**未验证**。

本机证据在 `output/far_noise_20261117/`：三份YAML、`capture.py`、`capture.log`、
各组`*_far_only/frames.jsonl`与PNG、`summarize.py`和`summary.json`（含配置哈希）。
相同单路接线下可复制到新目录复跑；恢复双路时须重新核对Source Index：

```bash
run_dir=$(mktemp -d "$PWD/output/far-noise-repeat.XXXXXX")
cp output/far_noise_20261117/{capture.py,summarize.py,before.yaml,ev0.yaml,after.yaml} "$run_dir/"
.venv/bin/python "$run_dir/capture.py" > "$run_dir/capture.log" 2>&1
.venv/bin/python "$run_dir/summarize.py"
```

## 配置分区

| 分区 | 责任 |
| --- | --- |
| `camera` / `geometry` | 图像尺寸、去畸变内参和地面外参；标定必须匹配当前相机和分辨率 |
| `processing` | 观测年龄和实时处理限制 |
| `uart` / `remote` | 通信设备、队列、观察权限和超时 |
| `motion` | 轮距、速度/加速度限制、里程计机械量、夹爪标定和解团试验参数 |
| `match` | 正式流程启动、目标团、机会抓取、绿色接近、安全区 d1/d2、刹车补偿和退出参数 |
| `match_capture` | 训练集采集参数；开关使用 CLI `--capture-dataset`，YAML 不接受 `enabled`；输出路径、频率和实测线/角速度门限见[采集手册](../../../docs/数据采集工具使用.md#match-流程中的可选预标注采集) |
| `tracking` / `world` / `mission` | 轨迹生命周期、静态地图、颜色派生和规则状态机 |
| `perception` / `tensorrt` | Pose、HSV、中心十字和安全区观测；模型类别为权威，HSV 只提取几何掩码 |
| `localization` | 安全区/中心十字视觉锚点和编码器/IMU 融合 |
| `near_field_grasp` | 正式流程近场交接及独立绿黑多目标收拢的范围、几何余量、确认窗口和评分权重 |
| `green_grab` | 赛外像素居中抓取试验 |

## 比赛入口

正式CLI的默认运行配置为 `configs/runtime.match.yaml`，默认近场profile为
`configs/near_camera.white_board.yaml`；调用方可显式覆盖路径。

## 比赛观察图传

正式入口及运输联调的共享装配从运行 YAML 读取：

```yaml
remote:
  enabled: false
  role: server
  host: 0.0.0.0
  port: 8765
  access_mode: observe_only
  jpeg_quality: 80
  observer_image_interval_s: 1.0
```

`jpeg_quality` 是1～100的整数；`observer_image_interval_s` 是有限正数，单位秒，
表示两次观察图传发布的最小间隔。省略字段时分别取80和1.0，当前生产配置显式填写。
两项只影响观察JPEG编码/发布，相机采集、推理及控制频率仍由原配置和循环决定。
`enabled: false` 不打开远程监听端口，精简match即使启用remote也不建立观察线程。
共享装配启动时读取设置，在原有有界后台发送线程使用，退出时由 `finally` 停止并释放服务。
旧CLI的 `--jpeg-quality` 和 `--observer-image-interval-seconds` 已删除，值迁移到上述字段。
match系列和运输联调的 `--supervised-physical-stop-ready` 同时删除，未增加YAML确认字段。

## `match` 的关键语义

`match.misgrasp_backup_distance_m`（m）同时提供空载在中心、完整场景无抓取/解团方案后的
闭爪退离距离（当前正式配置0.15 m）；执行前检查完整路线，按编码器/IMU结束并停稳。
不影响正常回中心或已有合法方案的提交。

搜索无合法方案回中心时，`RELOCATE_FORWARD` 使用 `match.cluster_relocate_speed_m_s`（m/s）。
在中心扫满一圈后的往返使用正式流程的 1.0 m/s 定时直行。
[搜索换位](../../../docs/正式流程设计.md#回中心搜索)

正式流程使用相对视觉坐标、编码器定距和陀螺仪航向。`robot_footprint_radius_mm` 与
`safety_margin_mm` 是解团/绿色接近路径的联合安全膨胀量；它们属于正式流程，不再从
已删除的模拟流程读取。

`match.start_area` 是 YAML 默认启动区，CLI `--start-area` 可覆盖为 `1..4`。
`match.start_poses` 必须用字符串键 `"1"`、`"2"`、`"3"`、`"4"` 完整定义四区的
`x_mm`、`y_mm`、`heading_deg`、位置/航向不确定度和置信度。加载配置后，所选区域的实际摆车位姿和
不确定度写入 `localization.fusion`；启用 match 时须删除旧的 `localization.fusion.initial_pose`。
两份正式配置按规则图编号使用 1 左上、2 右上、3 左下、4 右下，`heading_deg` 均为车头朝场内的默认摆车航向。
红蓝方由 `world.team_color` 独立配置；match、match-run 和末端运输联调入口可用
`--team-color red/blue` 覆盖，省略时保持 YAML。物资区/伤员区航点分别来自
`match.safe_zone_fallback_target_field_mm` 和 `match.safe_zone_injured_target_field_mm`；
CLI 颜色与 YAML 红蓝方不同时，装配前将两个航点绕场地原点中心对称变换；
静态地图和初始位姿不变，不写回 YAML。切换 `start_area` 不会隐式翻转这些字段。

`match.grasp_task_timeout_ms`（默认20000 ms，有限正数）是选择物理目标后跨接近、
停稳、规划、恢复与再抓取的总预算；状态和 tracker ID 变化不重置。
补夹从开始扫描计时，整次补夹共享此预算，换候选也不续期；已提交抓取由执行阶段完成。
`near_field_grasp.no_plan_wait_ms` 是无计划观察窗口的配置下限，正式 Jetson 配置为 300 ms。
在真实停稳时以最近 8 个有效主路结果的交付延迟中位数加两个结果帧间隔中位数估算窗口，
样本不足三个结果时以 600 ms 起步，已有更慢的结果间隔与交付延迟时计入已有估算。取估算值与配置下限的较大值，再受提交窗口预留上限约束。
`alignment_timeout_ms` 管理稳定场景与异步准备的提交，两种窗口均受任务剩余预算约束。`confirmation_frames=1` 在第一张可靠
静止帧中完成确认，无消费者锁组握手；`breakup_confirmation_frames` 单独约束恢复核心。
正式恢复由同一准备器在抓取确实受阻时规划；带载补夹、单绿联调和CC保持各自限制。
完整规则、机械可达性及时间语义见[正式流程设计](../../../docs/正式流程设计.md)。

误夹开爪退出和释放区短解团在 `match` 节分别设置距离、速度上限：

| 动作 | 距离（m） | 速度上限（m/s） |
| --- | --- | --- |
| 开爪后退 | `misgrasp_backup_distance_m` | `misgrasp_backup_speed_m_s` |
| 闭爪前推 | `misgrasp_breakup_forward_distance_m` 加对应前推增量 | `misgrasp_breakup_forward_speed_m_s` |
| 闭爪退离 | `misgrasp_breakup_backward_distance_m` | `misgrasp_breakup_backward_speed_m_s` |

各段实际距离和速度以当前运行 YAML 为准。
`breakup_retreat_clearance_mm` 是有退离动作时的最小行程，默认和仓库运行配置均为10 mm，
不叠加 `breakup_braking_margin_mm`；制动余量仍参加普通解团与短解团的完整路径检查。
实际退离距离沿用 `misgrasp_breakup_backward_distance_m`，自定义配置可将原门槛改为10 mm，重启生效。
闭爪前推以基础距离加 `misgrasp_breakup_forward_extra_mm` 为上限，完整路径受阻时可选更短的有效接触行程。
释放航向修正上限由 `misgrasp_breakup_max_heading_change_rad` 设置，正式配置为 30°。
实际速度仍按剩余距离减速，并受车体速度、加减速度限制；三组速度不再读取
`return_backup_speed_m_s` 或普通 `breakup_*_speed_m_s`。包括首轮单绿在内的误夹均在
后退停稳后直接执行释放区短解团，路由与安全检查见[正式流程设计](../../../docs/正式流程设计.md#夹爪内颜色误夹检查)。

正式 `match` 的开场动作使用 `match.opening_actions`，每项为独立的 `turn` 或 `straight`：
`turn.angle_rad` 是 1/4 号出发的转角（左正右负），2/3 号执行其相反数；
所有 `turn` 均按 `实际转角 = angle_rad × 出发区符号` 执行，1/4 号乘 `+1`，2/3 号乘 `-1`，
保留每项原有正负。例如依次配置 `0.5`、`-0.8` rad，1/4 号执行 `0.5`、`-0.8` rad，
2/3 号执行 `-0.5`、`0.8` rad，CLI 覆盖出发区同样生效；各段速度幅值保持配置值。
`straight.distance_m` 前正后负，速度均为正的幅值；可选
`settle_time_s` 是该动作完成后额外的停稳切换时间，省略时使用 `match.action_settle_time_s`。
正式配置两段距离为 0.5 m 和 1.8 m。`match.opening_reverse_enabled` 默认 `false`，省略时同样关闭。
改为 `true` 并重启后，实际摆车航向在 `heading_deg` 基础上转 180°，各段直行距离取反，转角沿用原符号规则。
首次发车和归位再发车都使用实际摆车位姿及行驶方向。回正与偏转的位置按配置中的第二段前进确定，
全倒车配置按第二段直行确定。省略 `opening_actions` 时沿用 `startup_*` 两段启动。

`match.opening_turn_offset_deg` 设置开场回正后额外转向的大小，单位为度，四种组合共用一个正数。
正式配置与省略该字段的自定义配置均为 8°，修改后重启生效。
[转向方向](../../../docs/正式流程设计.md#抓取任务与动作顺序)

`cluster_search_empty_angular_velocity_rad_s` 是没有可搜索的绿/黑/橙目标时的同向快速扫描
速度；如果当前帧所有有效非蓝目标的 bbox 中心都落在任一安全区 bbox 内，也使用该速度。它必须
不慢于 `cluster_search_angular_velocity_rad_s`。同一速度也用于合爪后的补夹扫描
（`TRANSPORT_GREEDY_SCAN`）：补夹候选为全场绿/黑，不受 `near_field_grasp.max_range_mm` 截断，
按机器人地面距离优先。当前帧没有可补夹的绿/黑信息时快速转动，出现可补夹信息后回到
`close_gripper_spin_angular_velocity_rad_s`，两条速度共用 `spin_angle_rad` 作为本次扫描的
旋转预算；目标一旦确认不因新目标出现而换组，目标失观时才接管下一个候选。目标方向走廊的横向阻挡门限按目标 K0 加
`near_field_grasp.clearance_mm / 2 + corridor_lateral_margin_mm` 逐目标计算，
不再用目标实体半径扩大近场扫掠范围。安全区运输参数分为夹取→d1、
d1→d2、d2→末段三段；d1→d2 严格使用 `safe_zone_d1_to_d2_speed_m_s`，不叠加
`pickup_cruise_speed_scale`。D1 视觉校准距安全区终点的可用区间由
`safe_zone_calibration_min_offset_mm` 和 `safe_zone_calibration_start_offset_mm`
分别定义最小、最大偏移。原地校准同时检查 [D1 横向范围](#d1-与-d2-的独立-x-配置)。
正式配置 `configs/runtime.match.yaml` 的抓取对准增益 `green_alignment_kp_rad_s=2.0`
（远场和近场共用）、解团对准增益 `cluster_align_kp_rad_s=1.0` 均为原值两倍；
角速度继续随角度误差递减，并分别受原有 `0.6`、`0.4 rad/s` 上限约束。
近场前进的航向纠偏也复用抓取对准增益；此次调参的真机响应与过冲未验证。
横向对准容差分别由 `green_alignment_tolerance_mm` 和
`orange_alignment_tolerance_mm` 控制；橙色伤员现有正式配置与绿色容差相同，
可独立调整。未配置橙色字段时使用与绿色相同的默认值。
### 近场抓取速度与制动

近场编码器收拢使用剩余制动距离曲线，取消全行程比例增益和 `0.005 m/s` 爬行下限。
令剩余行程为 `r`（m），有效减速度为 `a`（m/s²），响应时间 `T` 为遥测接收年龄加
`motion.action_profile.command_wait_s` 与 `execution_response_s`，则请求速度为：

```text
v_max = green_approach_speed_m_s × pickup_cruise_speed_scale
v = min(v_max, a × (sqrt(T² + 2r/a) - T))
预计停车距离 = 实测前向轮速 × T + 实测前向轮速² / (2a)
```

剩余编码器行程不大于 `near_field_grasp.stop_tolerance_mm` 时进入 `STOPPING`。
该容差为有限正数，默认及正式值均为2 mm；预计停车距离不提前锁定零速，剩余距离持续约束前进速度。
未到终点提前停下时，继续原计划已经检查过的剩余行程，不重新规划或等待主相机新帧。
底盘沿既有加速度斜坡起步；正常减速阶段将同一有效减速度装配到底盘控制器。
正式上限为 `0.6 × 1.5 = 0.9 m/s`，起步加速度1.6 m/s²，有效减速度0.8 m/s²，
指令周期和执行响应各40 ms，遥测年龄另计。单块90%入爪仍优先立即关爪、固件软制动。
编码器／IMU真实静止且实测轮速已降至停稳范围才交接，不因主相机缺帧或外围闪烁重启。
`step(..., wheel_speeds_m_s=...)` 为实测轮速；仅给累计距离的纯逻辑调用方仍受速度包络及终点容差约束，
无法提前预测停车，且同样必须通过 `observe_motion()` 提供真实停稳证据。

`pickup_terminal_speed_gain_s_inv`（正式值8.0 s^-1）继续控制远场末段及张爪前退让，
不再控制近场前进；安全区运输保持原配置。新增容差字段可省略，旧配置无需迁移，重启生效。
60/200/400 mm合成底盘回归覆盖5/10 ms轮询、300/600 ms感知延迟、250/400 ms帧间隔与40 ms指令刷新／响应；
真机控制周期、端到端延迟、停车误差和抓获率未验证，按[近场抓取制动验收](../../../manual_tests/README.md#近场抓取制动曲线验收未验证)复测。

2026-10-24合成底盘对照：200 mm接近由1.52～1.54 s降至0.91～0.92 s，400 mm由2.73～2.76 s降至1.27～1.28 s；
新曲线停车落点分别短约2.6～4.4 mm和3.5～6.2 mm。该模型含40 ms指令刷新及40 ms执行响应，
不是实车性能证据，也不表示2 mm触发容差能保证2 mm停车精度。
相关及原失败用例复核为275通过、376失败；376项均在修改前源码（`ad3f188`，保留原有工作区配置修改）复现。
本次同步了终点容差、正常零目标制动及真实停稳证据的测试预期；Python编译检查通过。
安全区两点策略和时间语义以[正式流程设计](../../../docs/正式流程设计.md#安全区视觉纠偏)为准。
`safe_zone_bbox_turn_max_angular_velocity_rad_s` 是单侧裁切时 0.25 rad 局部转向的速度上限，完整框入镜即可制动。
大航向误差先朝目的安全区中心转。`safe_zone_keypoint_reobserve_timeout_s`
是多帧确认窗口及未测得帧间隔时的两帧估计窗口；无方案等待按处理延迟加两帧间隔单独计时，不能据超时切到航位投放。
`safe_zone_calibration_attempt_timeout_s` 是同区域包含停稳/观察/局部倒退/转向的整个校准预算（默认 6 s）；
到期先消费有效结果，仍失败则闭爪前往另一 D1 偏移线，实际到位后每趟最多重开一次预算，再失败退离等待新有效定位。新增可选字段，当前格式 YAML 省略时取 6 s。正式 match 的
`near_field_grasp.stationary_encoder_tolerance_counts=40` 对应约 0.138 mm 累计轮位移，
从连续静止参考点累计，不能按每个遥测包重新起算。删除旧追框比例增益和中心滞回三字段，外部配置必须同步移除。
`safe_zone_bbox_edge_margin_px` 约束安全区 bbox 和实际所选两点的左右及下沿；上沿固定允许 ≥0 px，
不再使用该配置的上沿余量，无需修改现有 YAML，重启 match 生效。
第三点允许缺失，框或所选点裁剪时不信任关键点、不提交校准。
转向遇到完整目的区框即制动，停稳后再用新图校准。
已有参数与资源生命周期保持，重启生效。
正式入口的 `localization.safe_zone_corners.max_observation_age_ms` 与 processing 对齐为 800 ms。
安全区角点定位的先验仅用于对称解排序，不以航位跳变幅度拒绝几何有效的视觉。
删除 `localization.safe_zone_corners.max_prior_position_innovation_mm` 和
`localization.safe_zone_corners.max_prior_heading_innovation_deg`，外部 YAML 需移除这两项；
严格配置不兼容旧字段。中心十字自己的同名航向配置保留。
`match.safe_zone_d2_to_final_speed_m_s` 是 D2→安全区的巡航速度，单位 m/s。
`match.safe_zone_d2_to_final_duration_s` 是从首次前进决策起算的推进截止时长，单位 s，
必须为有限正数，省略时默认 1.1。修改后重启进程生效，例如：

```yaml
match:
  safe_zone_d2_to_final_duration_s: 1.0
```

D2→安全区投递的巡航速度和截止时长由绿/黑/橙共用。临近截止时按实测轮速提前收速，
截止时目标为零。线减速度同时用于收速曲线和实际轮速斜坡。实际轮里程随载荷、斜坡和制动响应变化。
真实停稳后，普通 D2 先闭爪短退和校向，再倒车退区。编码器距离、路线终点和到位容差不提前截断此段。
两点和静态地标拟合 `FieldPose2D` 后覆盖当前航位，D1→D2 的闭环和速度不变。
自定义 YAML 删除旧的单橙速度 `safe_zone_orange_d2_to_final_speed_m_s`、两类制动距离补偿
`safe_zone_d2_to_final_braking_distance_reduction_mm` / `safe_zone_orange_d2_to_final_braking_distance_reduction_mm`、
两类诊断过冲量 `safe_zone_d2_to_final_braking_overrun_mm` / `safe_zone_orange_d2_to_final_braking_overrun_mm`，
以及 `transport_rotate_angular_velocity_rad_s`。末段统一使用通用速度和时长，D1 搜索转速见下文。
行为与验证边界见[正式流程设计](../../../docs/正式流程设计.md#安全区视觉纠偏)。解团阶段可用
`motion.max_linear_acceleration_m_s2`、`max_linear_deceleration_m_s2`、
`max_angular_acceleration_rad_s2`、`max_angular_deceleration_rad_s2` 分别限制车体
直线加速、直线减速、角加速和角减速。解团和 D2→末段可用同名
`breakup_max_*`、`safe_zone_d2_to_final_max_*` 字段逐项覆盖；某项为 `null` 时仅该项
继承全局值。非侧边投放后按 `safe_zone_exit_distance_m / return_backup_speed_m_s` 换算时长并全速开环倒车，
真实停稳后直接恢复搜索，最后一趟则结束。正式配置名义退距 2.0 m、速度 1.5 m/s。
自定义 YAML 删除旧键 `match.safe_zone_exit_forward_distance_m`，重启生效。
不再执行退区安全区纠偏或停车等图。视觉纠偏只消费停稳阶段的当前观测；正式 match 的目标对准会使用
有限采集时刻编码器/IMU 位姿历史，不接入跨帧目标记忆。

普通相对/点动作、正式开场及近场对准的制动曲线统一继承
`motion.max_linear_deceleration_m_s2`、`motion.max_angular_deceleration_rad_s2`。
`MotionRuntimeConfig.action_profile` 在构造时解析为这两个有效值；`motion.action_profile`
只配置时延、精细速度、反馈与停稳参数。解团/D2 专用覆盖同时用于制动预测和
实际下发，某项 `null` 继承全局值。
迁移：删除外部 YAML 中 `motion.action_profile.linear_deceleration_m_s2` 和
`angular_deceleration_rad_s2`，减速度改在 motion 全局或对应阶段字段配置。
严格配置拒绝这两个旧重复字段，仓库正式配置已迁移。
真实制动距离和带载响应需按[人工验收](../../../manual_tests/README.md#相对动作减速度继承验收未验证)复测。

正式 `configs/runtime.match.yaml` 的 `motion.action_profile.max_telemetry_age_s` 为 0.35 s。
运动反馈分别检查最新遥测、轮速和有效 IMU 的接收年龄，航向积分也使用此值判断设备采样断档。
重启生效，无需配置迁移，真机失联恢复未验证。

绿/黑物资路线终点由 `safe_zone_fallback_target_field_mm` 配置，单个橙色
伤员由 `safe_zone_injured_target_field_mm` 配置；两者都是 `FieldPoint`，单位 mm。

## 对方安全区重定位开关

正式配置 `configs/runtime.match.yaml` 已关闭 D2 途中的颜色冲突检查和纠偏。

```yaml
match:
  safe_zone_opponent_relocalization_enabled: false
```

字段必须为布尔值，省略时为 `false`。关闭时 D1 只做正常标定，跳过对方区备选位姿计算和 D2 途中颜色冲突检查。
设为 `true` 后，完成 D1 标定的 D2 直行段若看见颜色明确、几何合法的对方区，
闭爪停稳，用 D1 保存的对方区备选位姿和累计里程、航向变化纠偏，再返回目的区 D1。
缺少有效备选位姿时使用停稳新图。D1 标定和末段推进不触发这条恢复路径。
日志 `safe_zone_diagnostic` 包含
`opponent_relocalization_enabled`，便于核对当前开关。
修改后重启进程生效，无需迁移旧配置。
装配仍只创建纯逻辑对象，不增加设备、线程或资源生命周期。
安全区观测仍使用采集/发布时间的单调 ns，位姿为场地 `FieldPose2D`（mm、rad）。
动作与有效证据条件见[安全区视觉纠偏](../../../docs/正式流程设计.md#安全区视觉纠偏)，真机效果未验证。

## 过冲回退速度

`motion.action_profile.correction_linear_kp_s_inv` 是普通直行/坐标点运动
过冲修正的距离比例增益，单位 s⁻¹，默认 2.0；
`fine_linear_speed_m_s` 是请求速度下限，默认及仓库运行配置均为 0.03 m/s。
例如 `configs/runtime.match.yaml` 可按现场反馈设置：

```yaml
motion:
  action_profile:
    fine_linear_speed_m_s: 0.03
    correction_linear_kp_s_inv: 2.0
```

修正速度还受动作巡航上限、制动曲线和坐标点差速转向限制；算法语义以
[motion 说明](../motion/README.md)为准。旧 YAML 无需新增字段即可采用默认比例增益；
未显式设置下限的配置从 0.05 降为 0.03 m/s，普通直行的低速收尾也使用此下限。
D2 定时推入在截止前一次收速，停稳后按实际落点交接。真机响应未验证。

## 解团参数

正式 match 的 `breakup_confirmation_frames` 控制停稳后接触核心
确认所需的连续有效帧数；停稳后仍选不出任何合法接触计划时，`breakup_no_plan_reobserve_ms`
只给一个有界的重观测窗口就退出本次区域，不占满按确认帧数计的确认预算。

| `match` 配置键 | 正式配置 | 用途 |
| --- | --- | --- |
| `breakup_forward_distance_m` | 0.275 m | 普通解团基础前推行程，省略时为 0.50 m |
| `breakup_contact_push_distance_mm` | 100 mm | 预留在碰到第一块之后的前推行程，填有限非负数 |
| `breakup_forward_extra_mm` | 150 mm | 普通解团首选前推行程的固定增加量，填有限非负数，省略时为 0 |
| `breakup_backward_distance_m` | 0.05 m | 前推停稳后闭爪退离行程，省略时为 0.20 m |
| `misgrasp_breakup_forward_extra_mm` | 150 mm | 误夹释放后短解团的固定前推增加量，填有限非负数，省略时为 0 |
| `orange_breakup_forward_extra_mm` | 150 mm | 橙色短推的固定前推增加量，填有限非负数，省略时为 0 |

`runtime.jetson.match.yaml` 的三个固定前推增加量各为 50 mm。
接触后预留填 0 或省略时，按普通基础行程与抓取受阻的有效接触门槛计算，再加固定增加量。
固定增加量填 0 或省略时，使用原有前推计算。修改自定义 YAML 后重启生效。
普通解团的前后退速度上限均读取 `breakup_forward_speed_m_s`。
两类短推共用 `misgrasp_breakup_forward_distance_m` 作为基础前推距离。橙色短推先按接触几何补足有效行程，再加自己的增量。
规划和路径检查见
[解团恢复](../../../docs/正式流程设计.md#解团恢复与重新抓取)。
配置装配不打开硬件。真机距离、制动及端到端时延未验证。
旧 `breakup_penetration_mm` / `breakup_retry_penetration_mm` 已删除，外部 YAML 必须同步删除旧键。
`breakup_max_attempts` 是同一物理接触团允许的推进尝试次数，取值范围 `[1, 4]`；
同一接触射线重试需要几何改变并能产生更深接触，不能只靠重编号或重启会话。

## 生命周期与验证

资源由上下文或 `try/finally` 释放，旁路使用有界队列。配置装配不访问硬件，开发机可运行：

```bash
python -m compileall -q src tests manual_tests
python -m pytest tests/test_config.py
```

正式流程的整车停车、看门狗、标定、性能和现场规则验收必须在 `manual_tests/` 与目标
设备完成。

## 近场收拢试验配置

`AppConfig.near_field_grasp` 为 `NearFieldGraspConfig`。
`max_targets` 在 1～3 内；`max_candidates` 在 `max_targets`～20 内；
`stopped_scene_new_target_max_bbox_iou` 在 0～1 内，控制停车视野中新目标首帧冻结的
bbox IoU 上限；经过tracker去重且几何可用的黑绿之间不受该上限限制；
`confirmation_frames` 必须为正。`grasp_commit_max_observation_age_ms` 限制准备结果发布年龄和
没有静止证据时的短龄几何；实际静止期间采集的当前计划使用 `processing.max_observation_age_ms`
作为观测失联上限。`stationary_max_telemetry_gap_ms` 独立限制静止遥测断档，默认 250 ms；
`stationary_max_gyro_rad_s` 为进入/保持静止的阈值，`stationary_exit_gyro_rad_s` 为退出阈值，
`stationary_motion_confirm_ms` 为持续运动确认时长，`stationary_encoder_tolerance_counts` 为
编码器量化容差。准备器不改写 `capture_timestamp_ns`，完整证据条件见
[app README](../app/README.md)。
`stationary_confirm_ms`（默认 120 ms）要求转向后连续物理静止，
`stationary_wait_timeout_ms`（默认 1200 ms）独立限制等停稳。
正式配置的 `side_turn_opening_margin_deg: 10.0` 以几何所需开度衡量单侧距全开还剩多少度。
进入此范围时优先检查一次朝目标组的转向方案，另一侧也需要大开时沿用直接可达判断。
设为 0 或省略该字段时，仅当前方向机械不可达才需要转向。修改后重启进程生效。
确认停稳后再启动 `alignment_timeout_ms` 等待停稳后采集帧，重复轮询不续期。
正式 `runtime.match.yaml` 的陀螺进入/退出阈值为 0.06/0.12 rad/s，吸收实机零漂；
累计编码器运动、持续旋转与遥测失效仍使证据无效。
规则分值、权重与余量有限且非负，权重和必须有限且大于零；
`orange_priority_weight` 必须大于数量、净空、距离和对准权重之和，以保证单橙严格优先于同分的绿黑组合；
尺寸、范围和确认数量严格校验，未知字段拒绝加载。`max_range_mm` 是 K0 的机器人相对
径向距离，`max_forward_distance_mm` 是底盘行程，不能互换。`target_final_x_mm` 是最远
目标 K0 的期望结束位置；贪心补夹绿/黑组使用独立的 `greedy_target_final_x_mm`，只在贪心
近场策略生效，降低它会增加补夹前进行程。`corridor_start_x_mm` 和 `corridor_lateral_margin_mm` 定义危险
目标 K0 的前进扫掠走廊；`side_neighbor_longitudinal_margin_mm` 与
`side_neighbor_lateral_margin_mm` 定义预测抓取方向下非橙计划的蓝色侧邻、以及单橙计划的
蓝/橙侧邻 K0 中心差门限，明显前后错开的目标不触发该门禁。
角度安全端点继续使用
`motion.gripper`；不再从 `match` 读取
车体包络或夹臂扫掠余量。

配置迁移：已删除 `near_field_grasp.sample_frames`、`near_field_grasp.min_valid_frames`、
`near_field_grasp.alignment_stable_frames`、
`near_field_grasp.decision_timeout_ms`、`near_field_grasp.final_verify_settle_time_ms` 和
`near_field_grasp.final_verify_frames`；使用
`confirmation_frames`，独立 `gripper-width` 入口也不再接受 `--sample-frames`。

配置同时服务 `rescue-vision-match`、`rescue-vision-grab-transport` 和独立近场入口。完整选组语义、
归一化公式、CLI 迁移和生产装配见 [app README](../app/README.md#选组与试验几何)，
不在本页重复维护。

正式一般阶段接近种子采用“近场优先、类别配置分值优先、距离优先”，最终组合仍按
近场选择器评分。`orange_isolation_radius_mm` 保留为兼容字段，正式 match 将其统一解释为
伤员/危险邻物的 `10 mm` K0 检查，黑绿之间允许贴靠成组；路径安全仍由实际扫掠走廊、场界和安全区检查负责，
条件见 [app README](../app/README.md)。

`near_field_grasp.single_green_target_final_x_scale` 和 `single_black_target_final_x_scale` 均默认 `0.90`，取值 `(0,1]`。
本次计划恰好一个绿块或黑块时，按类别使用对应系数；多成员物资组不缩放。
将普通或补夹K0终点乘此系数后，再减去 `single_supply_extra_forward_mm`（默认40 mm，可设0）。
本次在原20 mm基础上再增加20 mm，现场终点162/128 mm先得到105.8/75.2 mm，
再按各成员配置实体尺寸和闭爪尖端位置检查前端是否收进。
基准行程取配置差值与实体揽入所需行程的较大值。`clearance_mm` 也作为闭爪尖端内侧余量。
实体尺寸读取 `perception.target_ground_geometry`，纵向深度按底面 K0 计算。
当前40 mm绿块及黑块普通单夹有效K0终点均105.8 mm，补夹均75.2 mm。
相对原行程，普通单绿增加约19.4 mm（原实体检查已补0.6 mm），单黑和补夹增加20 mm。
20:20日志已报告普通绿/黑终点125.8 mm、补夹95.2 mm，证明旧20 mm参数并非只在补夹消费；
20:55加入实体检查后，普通绿终点125.22 mm。两种行程取最大值，所以该阶段相对参数0，
旧20 mm对普通绿净增量为0、单黑约4.6 mm、补夹20 mm；不能把两种加深量直接相加。
橙色和多成员组不使用单物资缩放/额外40 mm，但同样按每个成员的实体范围增加必要行程。
关闭缩放及额外行程不会取消实体几何要求；扫掠、最大行程及剩余路径使用最终完整行程。
字段可省略，默认40 mm；自定义YAML若显式保留20 mm则仍用原值，需改为40 mm才增加本次行程。
格式无需迁移，重启进程生效；378项针对性回归及`compileall`通过，覆盖普通/补夹两种行程、
慢感知下走完终点再合爪，以及新增行程危险与最大行程检查。实际位移与抓获仍需真车验证。

`near_field_grasp.orange_target_final_x_mm` 是橙色 K0 合爪终点上限；减小该值会增加前进行程。
当前默认值与正式配置均为88.8 mm。闭爪尖端157.5 mm、`clearance_mm=4`、
初赛 80×40 mm 橙块外接半径约44.7 mm；原128/112 mm配置经实体检查后有效终点均约108.8 mm。
本次终点直接设为88.8 mm，使实际行程再增加约20 mm；仅把旧128 mm减至108 mm只会多前进约0.8 mm。
实体检查仍参与最终行程计算，新增行程同步参与完整扫掠和最大行程检查。
自定义YAML若显式保留原橙色终点，需将 `orange_target_final_x_mm` 改为88.8才获得本次加深；
字段和命令格式无需迁移，重新启动进程加载。软件回归覆盖终点、扫掠和慢感知下行程完成，真机未验证。
正式match单块在完整已检查行程内可由90%近场占据触发关爪、制动；多块及带载补夹在各类别入爪数量覆盖已有载荷与计划时也可提前关爪，否则定距停稳夹取。
行为权威见[正式流程设计](../../../docs/正式流程设计.md#近场相机抓取终点与复核)。

## 近场前进行程增量

在正式 `configs/runtime.match.yaml` 的 `near_field_grasp` 中配置，单位为 mm。
两个字段接受有限的非负值，省略时为 0，重启后生效。

| 字段 | 加到哪里 |
| --- | --- |
| `target_forward_extra_mm` | 加到对准后最前目标的 `K0.x − 配置终点`，再和实体所需行程比较 |
| `planned_forward_extra_mm` | 在得到几何行程最大值后，加到整段计划行程 |

最终行程参与扫掠、场界和最大行程检查，也用于编码器到点。近场确认入爪仍可提前合爪。
[抓取终点与公式](../../../docs/正式流程设计.md#近场相机抓取终点与复核)

## 近场夹取额外张开

`near_field_grasp.extra_open_deg` 是每侧额外向外张开的角度，默认 `7.0` 度，设为 0 即使用几何开度。
单块、多块和补夹共用此值。几何反解允许内收，额外外张从至少达到闭爪零位的角度起算，各自最多开到
`motion.gripper` 标定的全开端点。计划、张爪扫掠、避让后退和前进走廊共用实际开度。
合爪和运输姿态按 `motion.gripper` 标定执行。

```yaml
near_field_grasp:
  extra_open_deg: 7.0
```

自定义配置删除 `black_grasp_servo_offset_deg` 和 `single_black_extra_open_deg`，
用 `extra_open_deg` 配置各类目标共用的额外开度，省略时默认 7°。
重启生效。软件回归已验证，真机未验证。

## 近场夹爪配置

`motion.gripper.max_inward_angle_deg` 是每侧相对现有 `closed_*_angle_deg` 零位允许的
额外内收角，单位 deg，默认5.0，可按实物调整或设为0。左舵机允许最大
`closed_left_angle_deg + max_inward_angle_deg`，右舵机允许最小
`closed_right_angle_deg - max_inward_angle_deg`；闭爪姿态本身仍是原标定角。
正式 match 及独立宽度抓取共用此机械量，内收反解使用它。
偏侧目标的开口按覆盖整组包络计算，完整扫掠使用
实际爪尖位置；无需修改命令或旧配置，省略该新增字段时使用默认5°。机械行程与真实抓获未验证。

主相机 `perception.gripper_color` 已删除，外部 YAML 必须移除该节点；旧短杠字段同样不再接受。
近场绿/橙/蓝按固定1/500秒的实拍条件放宽HSV，绿色普通面与高饱和暗面分两段；
黑色深黑上限收至25、暗实体分支亮度上限收至30，较亮面继续要求严格三角形几何。
唯一参数位于 `configs/near_camera.white_board.yaml.colors`，OpenCV H=0～179、S/V=0～255。
自定义profile同步四类范围及 `black_strong_max_value`，字段无迁移，重启生效；
范围表、黑块检出和裁剪限制见[固定快门HSV复核](../../../docs/近场相机识别验收.md#2026-10-13-固定1500秒后的hsv复核)。

23:39单橙误分割修复：近场橙色H下限8→6，自定义profile须同步；新增必填
`orange_min_rect_fill: 0.50`（范围(0,1)），未裁剪轮廓至少占旋转框一半，ROI裁剪残片保留。
此字段排除扩展色相后出现的绿块间红地毯缺口；其他颜色及模型任务标签保持。
实拍与回放边界见[近场验收](../../../docs/近场相机识别验收.md#2026-10-07-2339-单橙误分割与重夹复核)，重启生效。

近场唯一机构/外观 profile 为 `configs/near_camera.white_board.yaml`，CLI
`--near-preview-profile PATH` 指定它，关闭预览时也用于控制。运行相机参数仍来自 `near_camera`。
profile 新增必填 `empty_reference_path`：路径相对 profile 所在目录解析，`null` 表示不使用参考。
正式 profile 的 HSV 空爪参考设为 `null`；需要现场参考时可通过 CLI 显式指定匹配安装的原图。
外部 profile 须补齐该字段；不同安装使用自己的已审阅原图或设为 `null`。
`load_near_camera_empty_reference()` 返回保留原采集帧号及单调时间 ns 的 `CameraFrame`，
文件读取在启动装配阶段完成，不打开设备或线程。选图依据与局限见
[固定空爪参考](../../../docs/近场相机识别验收.md#2026-10-14-固定空爪参考)。
机构 profile 要求 `left_inner_edge_normalized` / `right_inner_edge_normalized` 为各自前端到图像后缘的
等长归一化点列；相机偏角时分别描点，不再镜像右侧。外部旧 profile 必须新增
`right_inner_edge_normalized`，同安装对称时可先手工镜像左侧。
当前生产包络按 2026-11-19 23:39 空爪实时采集复核，左右内壁前端约为 RawPixel(351,144)/(358,144)。
[描点来源与验证](../../../docs/近场相机识别验收.md#2026-11-19-2339-实时闭爪校准)。
黑面亮支路为 `S<=80,V<=65`，三角形填充/实心度门限分别为0.70/0.80，深黑25及暗实体30保持。
自定义近场profile新增必填 `black_reflection_max_saturation: 140`，有效范围为0～255的整数。
暗面只有在同一连通区域中含足量原HSV黑色时才按此值接纳染色部分。`black_weak_min_area_fraction` 降到0.0025，
具备足够三角形支持的较小黑面可参与计数。检测器仍消费820×616原图和原采集时间，重启match或近场预览生效。
灰臂左侧使用全色相、S≤80、V40～110，右侧H90～179、S≤80、V40～150；端点边缘门限30。
绿/蓝与橙的接触凹口比例均为0.15，避免单块附边反光造成数量未解。
自定义同安装profile需同步这些值和机构点列，修改后重启生效。
`half_clamped_min_side_fraction: 0.05` 要求同一跨尖端轮廓前后两侧有效面积各严格超过5%；修改后重启生效，
自定义近场profile同步该值。
`half_clamp_template_min_rear_fraction` 为闭爪模板首次跨线的后侧面积下限，默认 0.20。
`half_clamped_inner_offset_px` 是非负原图像素（当前8，0取消偏移），沿尖端连线法向将
半夹外露面积区域的内侧边界向爪外移；外侧范围、后侧面积和有限尖端线段保留。
实测尖端及目标遮挡模板共用此值；自定义近场profile必须新增该字段，严格读取不自动迁移。
检测线程、相机资源生命周期及采集/发布时间语义不变，重启进程后生效。
`gripper_boundary_margin_px` 是原图像素；`gripper_min_inside_fraction=0.90` 表示内缩区域内
可见主体占据比例，不另要求中心或前缘。格式不自动迁移，也不借用主相机标定。
边界、规则和控制契约见[正式流程设计](../../../docs/正式流程设计.md#近场相机抓取终点与复核)。

### 右爪尖内缘补测

在 `configs/runtime.match.yaml` 最后的 `pre_match_features` 中设置 `right_tip_inner_edge_enabled: true`，重启后生效。
正式 match、近场预览和离线近场验收都读取所选 `--config` 的这个字段，省略时关闭。
自定义近场 profile 如有旧字段，需将它移到运行配置的这一节。补测用已配置的闭爪右内缘和转轴搜索近闭爪姿态。
检测到的物块遮挡区域不参加拟合。后段被物块挡住时，可用前段定位右臂。
拟合后沿内缘向前查找可见的窄端面，前方须有背景，后方须有连续夹臂，端面附近须可见。
该设置同时适用于 HSV 和模型模式，沿用各自的物块掩码。
[原图及回放统计](../../../docs/近场相机识别验收.md#2026-11-28-右爪尖端面复核)

### 半夹端点容差

在正式近场 profile `configs/near_camera.white_board.yaml` 设置 `half_clamp_endpoint_tolerance_px`。
值为有限非负的原图像素数，默认 `4.0`，设为 `0` 关闭端点延长。旧 profile 可省略，重启 match 生效。
只用于已确认的橙色前推及蓝色短退后的同一物块复核，具体流程见[半夹修正](../../../docs/正式流程设计.md#合爪后的半夹修正)。

### 近场蓝色误夹占据范围

近场profile必填 `blue_min_closed_overlap_fraction: 0.05` 和
`orange_min_closed_overlap_fraction: 0.05`，均取值为(0,1)，分别控制蓝色和橙色的爪内类别存在。
任务层以 `closed_overlap_fraction >= 对应类别门限` 判定；等于门限即保留，
已经满足 `inside_closed_gripper` 的目标也保留。只擦入少量投影的爪外蓝块、橙块不触发误夹，
也不因外围橙色擦边使本来合法的载荷计数变成未确认；原图轮廓和类别检测仍保留。
比例为同一轮廓填充像素中落在固定闭爪内缩包络里的部分，沿用现有闭爪几何，
不是整幅面积比例、像素距离或地面mm，不要求实例分离或数量可靠。
它不缩小原图检测ROI、不改变HSV；整图 `danger_present` 及主相机实体路径检查独立保留。
蓝、橙半夹按[跨尖端与实例质量](../../../docs/正式流程设计.md#合爪后的半夹修正)判定。
检测器将两值原样发布为 `NearCameraObservation` 的同名字段，
`observe_near_cargo()` 在载荷类别存在集合中统一应用，误夹、首趟、载荷确认与空爪复核共用此范围。
生产运行继续使用 `configs/runtime.match.yaml` 装配的 `configs/near_camera.white_board.yaml`；
自定义profile须补齐上述两个字段并重启；已有蓝色字段保持原值，只新增橙色字段。
不增加设备/线程，不改变RawPixel或采集/发布单调ns语义。
橙色第357帧及近期实拍见[爪口蓝橙擦边](../../../docs/近场相机识别验收.md#2026-10-19-爪口蓝橙擦边)；
蓝色历史依据与漏检验证局限见[爪口蓝色实拍](../../../docs/近场相机识别验收.md#2026-10-17-2221-爪口蓝色擦边)。

近场 profile 必须包含 `orange_contact_min_concavity_fraction`（0～1，当前 0.05），定义橙色轮廓触发接触分割的相对内凹深度；自定义近场 profile 需同步添加该字段。

`match.safe_zone_calibration_confirmation_frames` 为正整数，默认 1；设 2 可进行多帧现场对照，确认窗口仍不因重复轮询续期。`motion.action_profile.stationary_confirm_time_s` 默认 0.03 s，`match.safe_zone_calibration_stop_confirm_time_s` 默认 0.03 s；正式 `runtime.match.yaml` 的 `near_field_grasp.stationary_confirm_ms` 为 30 ms，独立抓取缺省值仍为 120 ms。现有配置可直接加载，无需迁移。

正式 `runtime.match.yaml` 的 `motion.action_profile.fine_angular_velocity_rad_s`
为 0.12 rad/s，按 0.235 m 轮距对应约 14 mm/s 的对向轮速，避免低于配置的
10 mm/s 最小有效轮速。大航向误差使用已有 `heading_max_angular_velocity_rad_s`
和角制动曲线，完成容差与真实停稳不变；无需配置格式迁移，真机死区/制动仍需复测。

## 正式 match 近场检测模式

在 `configs/runtime.match.yaml` 中选择近场检测方式，重启 `rescue-vision-match` 或
`rescue-vision-match-run` 生效。双路离线回放读取同一配置。

```yaml
near_detection:
  mode: model
  model_manifest_path: ../../rescue_model/near_dense_20261120/manifest.json
  startup_gripper_calibration: true
```

- `hsv` 是省略该节时的默认值，使用近场 profile 的四色阈值和可选的 HSV 空爪参考。
- `model` 使用白底近场接缝模型的四色类别图和接缝概率拆分实例。manifest 路径相对于运行 YAML
  所在目录，也可使用绝对路径。引擎和三份预编码空爪参考特征按 manifest 成套加载并校验。
  `--near-empty-reference` 仅用于 HSV 模式。

两种模式共用 820×616 原图的夹爪端点、闭合包络、轮速门限和载荷判定。
`startup_gripper_calibration` 省略时为 `true`。每次启动进程后，在首次 PA11／Enter 发车前尝试校准，
如需全程使用启动时的 profile 包络，可设为 `false` 后重启。两种设置都会在 UART 零速同步后下发闭爪。
[发车前采样与超时](../app/README.md#发车前近场夹爪校准)

切回首版模型时将清单路径改为 `../../rescue_model/near_v1/manifest.json` 并重启。
[Jetson 补帧模型装载与验证](../../../docs/Jetson近场接缝模型训练.md#2026-11-20-补帧模型装载)

## 正式 match 绿黑近场投票

在正式运行配置的 \`near_detection\` 中设置 \`supply_vote_required\`（默认 3）和
\`supply_vote_window\`（默认 5）。两者为正整数，所需票数不得超过窗口大小。
改动在重启正式 match 后生效。默认只看最近五张有效的新图，当前图所支持的同一绿黑载荷
结论累计至少三张后生效。合爪前、高速期间和过期的图不能给当前闭爪结果投票。
单件达到 \`near_field_grasp.entry_min_inside_fraction\`（当前 90%）时同帧关爪并制动。
[触发和库存规则](../../../docs/正式流程设计.md#闭爪载荷计数)

## 近场检测速度限制

`match.near_detection_max_wheel_speed_m_s` 是正有限数，单位 m/s，省略默认0.02。
`runtime.match.yaml` 当前为 1.2，`runtime.jetson.match.yaml` 为 0.5，实际以所选 YAML 为准。
只有左右轮**当前实测速度绝对值均严格低于**阈值才运行近场检测及消费结果；
等于阈值、倒车/旋转任一轮达到阈值或硬件反馈不可用时暂停。零速指令不替代实测速度。

限制覆盖近场推理、入爪确认/延伸、半夹、蓝色危险、混运/首趟/容量违规、空爪重选和载荷更新。
高速时不启动新的近场检测，不使用之前的结果；已开始的推理无法中途取消，完成后丢弃。
降速仅接收恢复后的新采集图，升速前缓存、高速期间采集及跨速度切换的迟到结果均不能触发动作。
相机原图采集继续；主相机规划、定位、路径危险检查和已提交动作继续，控制函数不等待近场新图。

迁移：删除旧 `match.near_cargo_capacity_interrupt_max_speed_m_s`，将原数值移到新字段，重启进程。
旧键按未知配置拒绝，旧容量专用中断接口已移除。日志 `check_phase=disabled_by_speed`、
`near_detection_wheel_speeds_m_s`、`near_detection_max_wheel_speed_m_s` 和
`near_detection_capture_floor_ns` 分别说明暂停、当前速度、阈值及恢复采集下界（暂停时为None）。
低速停稳间隙仍可触发新图支持的半夹修正；本限制不修复爪尖误识别。

## 投递途中近场恢复开关

`match.suspend_near_cargo_recovery_en_route` 是布尔开关，重启生效。`runtime.match.yaml` 和
`runtime.jetson.match.yaml` 设为 `false`，对准并驶向 D1、D2 或 D3 时允许有效近场帧触发误夹恢复及半夹修正。
两份正式配置均要求左右轮实测速度绝对值严格低于 `0.5 m/s`。
设为 `true` 时暂停途中开爪恢复，日志显示 `check_phase=recovery_disabled_en_route`，
离开暂停阶段后从之后采集的帧恢复检查。已有自定义 YAML 省略字段时沿用 `true`。
到达 D2/D3 后至退区结束的暂停独立于此开关。

## 近场库存载荷计数开关

`match.near_supply_inventory_enabled` 控制爪口进出累计和闭爪后的冻结载荷。
省略时默认 `true`；正式 `configs/runtime.match.yaml` 已设为 `false`。
关闭后不建立或消费 `SupplyEntryWindow`，抓取复核、补夹、运输和误夹检查改用现有近场观测计数，
保留绿黑投票、连续闭爪峰值及蓝橙检查。该值不控制[全场目标库存](#全场目标库存)：
四类场上余量继续按配置初始总数减已交付数量和当前任务载荷计算，交付仍只扣一次。

`near_cargo` 的 `near_supply_inventory_enabled` 标明开关，关闭时
`closed_supply_inventory_green_black=(0, 0)` 表示未使用冻结库存，不表示空爪。
使用 `load_runtime_config("configs/runtime.match.yaml").build_match_sequence()` 装配；
修改后重启 match 生效。观测保持原图 `RawPixel` 与采集/发布时间语义，不改变相机、推理线程或资源释放。
旧配置无需迁移；软件回归覆盖开关、慢感知下的载荷更新/超量恢复和四类交付计数，真机未验证。

## 绿黑入爪超量开关

正式 `configs/runtime.match.yaml` 使用 `match.supply_entry_overload_enabled: true`，
自定义配置省略时默认关闭。复用 `match.grasp_load_violation_checks_enabled` 启用四件及以上误夹恢复，
正式配置沿用 `near_supply_inventory_enabled: false`，任务载荷继续从原有近场观测更新。
重启生效。两路证据与复核时机见[绿黑入爪累计与超量检查](../../../docs/正式流程设计.md#绿黑入爪累计与超量检查)。

`near_cargo` 日志的 `supply_entry_overload_count` 是本趟绿黑件数下界，字段同时给出补夹前件数、
本次近场与远场入爪数、明确退出数及闭爪确认的绿黑件数。累计触发原因是 `near_cargo_capacity_exceeded:4>3:entry_count`。

## 夹取载荷违规检查开关

`match.grasp_load_violation_checks_enabled` 是布尔开关；`runtime.match.yaml` 和
省略字段默认 `true`。开启时，已入爪的
伤员混夹、多伤员、超容量及首趟组合违规使用原有误夹恢复处理；设 `false` 可关闭。
关闭时，实际合爪后伤员混夹、多伤员、超过物资容量及首趟组合违规不触发误夹释放；
机械完成交接、入爪失败后的载荷复核、运输更新和半夹重夹复核共用该值。蓝色危险仍检查。
半夹轮廓判定、微张爪修正、原本按全爪/前进收拢组合规则选择的30 mm前进或后退均保留；
修正后仍半夹、路径阻挡和尝试到期继续有界退出。

实际载荷仍按可靠观测更新，现有分区映射继续使用（单橙进入伤员区，其余进入物资区）；
候选选组和补夹剩余容量限制继续使用实际数量，不因开关关闭而主动规划超量抓取。
`near_cargo` 诊断输出 `load_violation_checks_enabled`。开关属于任务层，
不修改模型类别、检测ROI、采集/发布时间或相机/线程资源生命周期；重启运行进程后生效。
没有必需的格式迁移，旧配置省略字段继续开启。软件回归454项通过，另有2项既有半夹断言失败
（危险出现时后退/释放预期、单帧空爪退出预期）；新增37项开关回归通过，`compileall`通过。
真实混夹运输、交付和目标设备时延未验证。

## 决赛目标实体尺寸

`load_runtime_config("configs/runtime.match.yaml")` 按[决赛命题尺寸](../../../docs/赛题约束与视觉需求.md#决赛第二阶段目标尺寸)
装配 `perception.target_ground_geometry.objects`。抓取与解团直接读实体几何，拟合器开关只控制旧视觉模板拟合。
以下是正式配置省略该节时使用的尺寸，可在自定义 YAML 中按实测值覆盖。

```yaml
perception:
  target_ground_geometry:
    objects:
      green_supply: {shape: wedge, length_mm: 65, width_mm: 40, height_mm: 30}
      black_core: {shape: cylinder, diameter_mm: 80, height_mm: 15}
      orange_injured: {shape: l_prism, length_mm: 80, width_mm: 65, arm_width_mm: 30, height_mm: 30}
      blue_danger: {shape: box, length_mm: 40, width_mm: 40, height_mm: 40}
```

同形状可以只覆盖单个尺寸。更换形状时填写该形状的完整尺寸；显式配置初赛实体的旧 YAML 继续使用其配置值。
修改 YAML 后重启。在线规划按机器人地面系 mm、以底面 K0 为中心计算接触与净空。

## 决赛单件取物与黑色候选

正式配置设置 `near_field_grasp.max_targets: 1`。每次只评估单个候选，直接执行可行的单件方案。
已有一件时闭爪进入运输。其它物块仍参与扫掠和载荷检查，受阻时可以换目标或局部解团。

首趟只取一个绿色普通物资。首趟有效交付后，空爪搜索和近场选择优先使用以下分值，数值越大优先级越高。

```yaml
near_field_grasp:
  max_targets: 1
  collect_black_core: true
  orange_score_points: 15.0
  black_score_points: 10.0
  green_score_points: 5.0
```

默认分值顺序为伤员（橙／黄）、核心物资（黑）、普通物资（绿）。蓝色危险块在全程参与避让和误夹检查。
需要关闭黑块候选时把 `collect_black_core` 改为 `false`。已锁定的可执行目标继续当前动作。
同分时远场优先近目标，近场再按对准、净空及前进距离排序。
编辑 `configs/runtime.match.yaml` 中已有的字段后重启比赛程序生效。旧配置省略黑块开关时允许选黑。

## 单绿包络窗口

`near_field_grasp.green_max_half_width_mm` 显式配置时使用给定正数。决赛楔块省略该项时按底面半对角线计算，约 38.16 mm，
以容纳斜放的单件。窗口只裁剪 K0 两侧的绿色投影。实体尺寸补边和机械余量见[开爪计算](../app/README.md#近场夹取开度)。

## 全场目标库存

本地预览的四类场上余量按 `match` 中的初始全场数量计算。仓库运行配置均显式填写：

| 字段 | 默认值 | 语义 |
| --- | --- | --- |
| `green_supply_total` | 8 | 初始全场绿块数，非负整数 |
| `black_core_total` | 4 | 初始全场黑块数，非负整数 |
| `orange_injured_total` | 4 | 初始全场橙色伤员数，非负整数 |
| `blue_danger_total` | 4 | 初始全场蓝色危险块数，非负整数 |

自定义 YAML 可省略并使用以上缺省值；现场总数变化时只需调整对应字段。
估算会扣除当前载荷、本方已投放数量和双方安全区已知数量；安全区计数逐类别保留历史最大同时数量，
不跨帧累加。完整语义见[正式流程设计](../../../docs/正式流程设计.md#补夹和运输边界)。

## 张爪前避让

`near_field_grasp.opening_retreat_distance_m` 用于近场宽度抓取（正式 match 及独立收拢）。
省略或 `null` 时按物块 K0 与 `GripperKinematics` 的实际张爪扫掠计算后退距离。
蓝块直接使用 `near_field_grasp.opening_blue_sweep_threshold_mm`，不加入蓝块半径或
`clearance_mm`；其它类别仍使用配置实体外接半径加 `near_field_grasp.clearance_mm`。
后退距离向上取整到 mm 并加1 mm脱离量。正数则使用固定后退距离，单位 m；0、负数和非有限值拒绝。
现有运行配置默认自动计算，无需迁移其它字段。固定100 mm示例：

```yaml
near_field_grasp:
  opening_retreat_distance_m: 0.10
```

蓝块 K0 到将要张开的夹臂扫掠距离小于等于直接配置阈值时后退；其它类别仍按实体相交判断。
距离在提交前计算并冻结，编码器更新剩余行程；后退期间闭爪、反馈保持航向，复用近场速度和制动参数。
停稳后的新几何重新确认目标开度和完整抓取路径；同次尝试不反复后退，仍受原抓取总预算约束。
后退扫掠受场界、安全区和可见后方物块约束，真实效果见[人工验收](../../../manual_tests/README.md#张爪前避让验收未验证)。

## 安全区框重叠比例

正式 `configs/runtime.match.yaml` 的 `match.safe_zone_target_overlap_min_ratio` 默认为 `0.60`，
取值范围 `(0,1]`。比例是同一安全区框与物块框的**交集面积 / 物块框面积**，不是 IoU；
达到门限（含相等）后还须有物块框下方、靠近车子一侧的围栏紫色证据，才排除抓取候选。
仅目标框与安全区识别框相交时采样目标框下方居中区域；采样带宽为目标框的70%、深度为30%，
紫色覆盖率至少5%才算可见。正式配置初值为 HSV H 120–145、S≥80、V≥35；用户截图中的
夹爪垫紫色偏红，不在此范围。己方、对方和身份未确定的框共用该规则。
围栏采样独立于 `safe_zone_color.enabled`；该开关只控制红蓝区域身份分类。
完整入口可用时优先判断物块在入口哪一侧，见[抓取任务与动作顺序](../../../docs/正式流程设计.md#抓取任务与动作顺序)。
回退到框及地图判定时，已检查且未见近侧紫边的候选按围栏外处理。远离识别框时使用场地坐标。
搜索成团、解团瞄准、首趟、补夹和接近复核共用该判据。
实际路径检查、危险与障碍证据独立执行；已交付物资和危险仍参加障碍检查，框排除不令观测变旧。

```yaml
match:
  safe_zone_target_overlap_min_ratio: 0.60
perception:
  safe_zone_color:
    fence_purple_hsv_ranges:
      - lower: [120, 80, 35]
        upper: [145, 255, 255]
    fence_purple_min_fraction: 0.05
    fence_near_side_width_fraction: 0.70
    fence_near_side_height_fraction: 0.30
```

旧配置省略新增紫色参数时采用运行配置默认值，无CLI或资源生命周期迁移；修改后重启运行进程。
0.60 是针对15:06日志擦边误排除的工程初值；HSV 范围依据单张用户截图排除夹爪垫颜色，
目标相机实际色差、真实已交付物资排除效果和接近平顺性仍未验证。
短暂缺K0的接近复用及采集时间语义以[正式流程设计](../../../docs/正式流程设计.md)为权威。

## 安全区路径外扩量

`match.breakup_safe_zone_start_margin_mm` 默认为 200 mm。车心位于任一安全区四边外扩后的矩形内或边线上时跳过解团。
直接夹取使用实际安全区边线和夹臂扫掠检查。

`match.safe_zone_path_margin_mm` 指定使用外扩边界的解团和误夹退离路径中，红蓝区矩形每条边的外扩量。
抓取流程中的接近、抓取前进、补夹和张爪前退离使用下方独立的抓取边界参数。
省略或设为 `null` 时沿用 `robot_footprint_radius_mm + safety_margin_mm`。
设为 0 时按原始安全区边界检查车心路径。场界净空、目标入区判定与回中心换位各自使用原有几何。
解团用该外扩量检查 K0 是否落在红蓝区外扩范围内，
并用 `match.breakup_gripper_offset_mm` 判断 K0 是否靠近场界。
正式配置的安全区外扩量和 K0 场界检查偏移分别为 70 mm、100 mm。
修改后重启 match 生效，现有配置无需迁移。

### 抓取边界参数

直线夹、折线夹和合爪后区边退离各自配置场界净空和安全区余量，单位均为 mm。各字段省略时取自己的固定默认值。

| `match` 字段 | 作用 | 省略时默认值 |
| --- | --- | ---: |
| `grasp_field_clearance_mm` | 直线夹接近、前推和开爪前短退的外围栏车心净空。也用于判断原直抓是否触及场界。 | 280 |
| `grasp_safe_zone_margin_mm` | 直线夹路径对安全区的外扩量。 | 0 |
| `grasp_observed_safe_zone_forward_extension_mm` | 普通夹前推时，用视觉安全区几何复核，沿计划朝向从车心终点再延伸的长度。 | 181.5348790056394 |
| `grasp_observed_safe_zone_margin_mm` | 上述视觉复核单独使用的边线外扩量。 | 80 |

安全区外扩量设为 0 时按各自使用的原边线检查。`runtime.match.yaml` 的直线夹和折线夹外围栏车心净空均为 0 mm，
直线夹用原边线复核视觉前伸 120 mm，
`runtime.jetson.match.yaml` 的视觉外扩量为 10 mm。视觉前伸长度由各 YAML 的独立配置指定。
外围栏物理边线由 `world.static_map` 的场地区域提供。
夹爪运动学继续提供实际开度、可达性和扫掠几何。自定义 YAML 若原先用不同的车体、夹爪偏移或安全余量来调这两类门限，
请分别填入原先的有效场界净空与视觉安全区外扩量。修改后重启 match 生效。

### 侧边折线抓取净空

`match.side_grasp_clearance_mm` 配置折线接近、近场前推和本次开爪前退让对**场界**的车心净空，默认 190 mm。
`match.side_grasp_safe_zone_margin_mm` 配置折线路径及交接后实际夹臂扫掠使用的**安全区**外扩量，默认 0 mm。
固定 X→Y 路线起步前检查静态净空，执行时复核剩余路径和制动扫掠。
`match.side_grasp_max_field_trim_mm` 独立限制零转角近场方案为满足场界时最多缩短的前推行程，默认 20 mm。
设为 0 时取消缩短动作。缩短后仍按实际爪尖位置复核 K0 可达性。
近场照常校验夹爪开度、危险物和抓取规则。自定义 YAML 若曾调整共用的 `grasp_safe_zone_margin_mm`，
在折线夹继续使用该值时，将它单独填入 `side_grasp_safe_zone_margin_mm`。修改后重启 match 生效。

### 区边抓取

`match.edge_grasp_margin_x_mm` 和 `match.edge_grasp_margin_y_mm` 用于判定合爪后是否执行区边退离。
Y 外扩量也定义[折线抓取的区前矩形](../../../docs/正式流程设计.md#折线路径夹取)向场内的深度，矩形宽度取入口两端间距。
两项分别外扩矩形的 X、Y 两对边，单位 mm，允许设置为 0。视觉入口可用时 X 沿入口、Y 垂直于入口，
否则采用静态地图的场地 X、Y。正式 `configs/runtime.match.yaml` 的 X、Y 分别为 150 mm、70 mm，省略时各取 170 mm。
需要沿用原有区边范围时，将此前生效的外扩量分别填入两项。修改后重启 match 生效。

`match.edge_grasp_retreat_distance_m` 指定区边物块合爪后赴 D1 之前的闭爪后退距离，默认 `0.10` m，`0` 关闭。
`match.edge_grasp_retreat_field_clearance_mm` 指定该段后退的外围栏车心净空，正式配置为 167.5 mm，省略时取 280 mm。
`match.edge_grasp_retreat_safe_zone_margin_mm` 指定该段后退的安全区外扩量，默认 0 mm。
两项用于复核剩余退距及制动距离。自定义 YAML 若要沿用之前共用的边界门限，将原生效值分别填入两项。修改后重启 match 生效。
适用动作及路径复核见[区边抓取后退离](../../../docs/正式流程设计.md#区边抓取后退离)。

## 对方安全区候选排除开关

`match.safe_zone_opponent_target_exclusion_enabled` 为布尔值，默认 `true`（省略也开启）。
该开关只控制场地坐标中的对方区候选排除；正式 YAML 当前为 `true`。
设为 `false` 后，场地坐标落在对方区的物体不再仅因该判据被排除；
搜索成团、解团瞄准、首趟、补夹和已选目标接近复核共用此设置。
图像框候选规则独立于此开关：双方框仅在同帧目标近侧看见紫色围栏且达到重叠比例时排除；
颜色身份未确定时仍按同一紫色证据处理。远离识别框时不采样，避免背景检测框触发额外颜色判断。
红蓝身份依据当前 `world.team_color`（包括 CLI 覆盖）映射。

```yaml
match:
  # true 开启场地坐标中的对方区候选排除（默认）；false 关闭，重启生效。
  safe_zone_opponent_target_exclusion_enabled: true
```

该开关只改变候选资格，不移除观测或障碍/危险证据，也不允许机器人路径穿过安全区；
目标仍须满足原有类别、容量、几何和完整路径检查。
投递背景判断继续消费双方安全区事实，不受开关影响。
它与 `safe_zone_opponent_relocalization_enabled` 的颜色冲突重定位开关独立。
修改后重启运行进程，无 CLI 或资源生命周期迁移；不同速率软件回归已验证，真机未验证。

## match 推理输入

正式入口和双路感知回放统一使用全图去畸变输入，`match.full_frame_undistort_backend` 选择去畸变后端。
自定义运行 YAML 删除旧键 `match.raw_inference_enabled`。原图对照命令见[原图 Pose 对照](../../../docs/原图Pose对照测试.md)。

## 安全区底色身份

安全区底色身份使用 `perception.safe_zone_color.min_fraction: 0.05`，
红/蓝胜出颜色至少占模型框5%，且比另一颜色多 `min_margin: 0.03` 才确认身份。
正式 match 的两份 Jetson 运行配置使用红色 H=0～3、170～179 和蓝色 H=94～121，
取值和三批实拍回放见[安全区底色实拍](../../../docs/远场相机HSV标定.md#2026-11-19-安全区底色实拍)。
自定义正式 match YAML 可同步 `red_hsv_ranges` 和 `blue_hsv_ranges`，重启生效。

## 近场物资面积计数

近场 profile 的 `black_recovery_min_closed_area_px` 在正式赛场设为 `null`，关闭闭爪图中新增黑色的误夹恢复。
自定义 profile 可填 820×616 原图 px² 的正数，省略时默认 1500。填正数时，新检出的黑色独立实例还须达到该爪内占据面积才可参与恢复。
画面诊断仍显示原始候选与观测计数，计划抓取或已确认携带的黑核仍可按观测确认。修改 profile 后重启生效。

2026-10-17尺寸迁移：所有运行YAML的 `near_camera.image_size` 和近场profile的 `image_size`
统一为 `[820, 616]`，删除profile的 `processing_width`。旧1640×1232原图坐标除以2、
参考面积除以4；当前 `gripper_boundary_margin_px: 4.0`、`half_clamped_inner_offset_px: 8.0`。
形态学核、尖端搜索及阴影余量原已按820处理图定义，保持数值。空爪参考改用
`near_camera_reference/820x616/00001342_187065806516.png`，直接读取，不在线缩放或兼容旧字段。
自定义profile和原图必须一起迁移，重启生效；原有历史数据不自动修改。


唯一生产profile为 `configs/near_camera.white_board.yaml`。相机角度调整后，2026-10-21的19:18/19:28两次match
实拍单块爪内面积按最近秩P90、向上取到500 px²重标为：

```yaml
green_single_area_px: 49000.0
black_single_area_px: 9500.0
```

样本选择、原图帧号和覆盖率见[面积分母复核](../../../docs/近场相机识别验收.md#2026-10-21-相机角度调整后的面积分母)。
面积单位为820×616原图px²，仅用于当前安装的未解剩余部分；旧角度/分辨率样本须冻结当时分母。
重启match/近场预览后生效，命令和schema不变，自定义同安装profile同步两个面积值。

计数由任务层 `observe_near_cargo()` 一次计算，`NearCargo.supply_counts` 返回绿/黑数量。
已分离黑绿实例达到 `supply_min_count_overlap_fraction: 0.50` 即直接各计1件，面积大小和 `component_id` 不改变其数量。
该字段属于近场profile，占可见轮廓落入固定闭爪包络的比例，和关爪完整入爪的 `gripper_min_inside_fraction: 0.90` 独立。
`NearTargetEvidence.inside_supply_count_region` 发布计数占据证据，`inside_closed_gripper` 继续只表示完整入爪。
自定义profile须增加 `supply_min_count_overlap_fraction: 0.50`，严格加载不接受缺键，重启生效；
所有调用方继续消费同一原图坐标与采集/发布时间，硬件和线程生命周期不变。
未分离、局部跨入或形状残缺的剩余轮廓才累计包络内面积：
`sum(visible_area_px * closed_overlap_fraction) / single_area_px`。
同色剩余碎片先合计再取整，不能把已直接计数的实例再放进面积估计。
半夹预测对拟收进的候选使用完整可见面积，其它成员仍只使用包络内部分。

令 `r = supply_count_round_up_fraction`，未解面积比为 `a`，则数量为
`floor(a) + int(a >= floor(a) + r)`；等于下一件门限也进位。
最终数量为“直接确认的实例数＋未解剩余部分的面积估计”，两部分互不重复。
当前现场profile的 `r=0.75`：黑色首件门限为7125 px²，第二/三/四件门限为16625/26125/35625 px²；
绿色对应为36750/85750/134750/183750 px²。零面积不计数。
未解面积不足首件时仍保留类别、数量未确认；`NearCargo.count_resolved` 表示规则计数是否可用。
删除原有“全量面积估计与绿色独立组件下限取最大值”机制。组件编号仅供观测追溯，不参与计数。
橙色数量确认仍要求实例质量；蓝色危险及单橙混夹先检查类别存在，不要求数量已确定。
未解部分仍是固定尺度的面积估计，遮挡、裁剪及露侧面可能少计或多计，不能当作实例分离证据。

检测器原样发布参考面积与余量进位比例；任务层 `observe_near_cargo()` 是唯一计数实现，
载荷复核、容量、首趟、补夹、半夹预测及入爪确认共用。关爪前入爪仍要求目标轮廓
达到独立配置的占据比例；半夹预测按拟收进轮廓的完整可见面积计算，已在爪内的其它轮廓
仍只计包络内部分。日志报告 `supply_count_method=resolved_instances_then_unresolved_area`、面积来源、
实际面积比、单块参考面积及 `supply_count_round_up_fraction`，采集／发布时间语义保持。

自定义profile删除 `supply_count_area_step_ratio`，新增 `supply_count_round_up_fraction: 0.80` 后重启。
直接构造 `NearCameraObservation`、`NearCargo` 的调用方同步改用新字段；检测器及日志发布同一名称。
参考面积须有限正数，余量进位比例须在(0,1)；严格读取当前格式，不自动兼容旧键。
runtime YAML和CLI不变，资源仍由原入口管理；`cube_contact_min_concavity_fraction` 等
轮廓分割参数继续保留；当前profile删除位置门限 `cube_split_min_v_fraction`，
不因目标位于图像上沿而跳过实际接缝检查。自定义profile删除该键后重启，旧键会显式拒绝。

2163帧实测轮廓回放和不同速率软件回归见[21:02复核](../../../docs/近场相机识别验收.md#2026-10-16-2102面积确认规则)。
2026-10-16 22:22的一绿两黑遮挡帧及近期291张回放将黑色参考由52500改为40000 px²，
当时使用0.60步长；当前改用上述完整参考面积＋80%余量进位，历史回放不能当作新规则的验收。
实拍面积及软件回归见[22:22诊断](../../../docs/match2222载荷与抓取行程诊断.md)。
更换分辨率、裁剪、焦点或安装位置须重新校准参考面积。真机抓取、误释放率、危险类漏检、
控制周期与端到端时延未验证；离线回放不能替代这些验收。

## 近场制动预测减速度

`near_field_grasp.braking_deceleration_m_s2` 配置抓取接近、近场收拢及张爪前后退的制动预测减速度，
单位 m/s²，必须为有限正数，省略时默认0.5。正式 match 的共享近场序列
与独立 `gripper_width` 入口均读取该字段。实际预测使用该值与
`motion.max_linear_deceleration_m_s2` 的较小值，取代原先固定0.5的上限。

```yaml
near_field_grasp:
  braking_deceleration_m_s2: 0.5
```

调大可减少因预测制动能力偏低而提前收速；近场前进及正常停稳阶段同时将有效值装配为底盘减速度，
其余动作仍按各自的运动配置。视觉关爪的固件软制动独立于该主机斜坡。
若要使用2.0的预测值，`motion.max_linear_deceleration_m_s2` 也须至少为2.0。
微后退最后50 mm仍受 `match.pickup_terminal_speed_gain_s_inv` 的比例速度限制。
正式配置当前为0.8，省略仍默认0.5，修改后重启生效；真实带载制动、后退过冲和轮子净空未验证。


## 半夹混夹预测配置移除

2026-10-09移除主相机相交预测对半夹修正方向的门禁，删除
`match.half_clamp_mixed_check_distance_mm`。自定义运行YAML须删除此字段；严格读取不兼容旧参数，
重启进程生效。合法半夹前进仍为30 mm，非法后退仍读取下面的距离配置。
近场实际载荷及可用半夹组合继续执行规则，主相机蓝色危险与完整路径检查保留。
生产调用和资源/时间语义见[近场半夹修正](../app/README.md#近场半夹修正)。

## 非法半夹后退距离

`match.half_clamp_retry_min_overlap_gain` 默认 0.10，用于撤销前推后识别同一实例的深入，按闭爪包络占比或同来源爪尖边界后侧占比的增量判断。
`match.half_clamp_illegal_retreat_distance_m` 是非法半夹微张爪退离的名义距离，
单位 m，必须为有限正数。默认及当前五种运行配置为 `0.06`（60 mm），原行为为30 mm。

```yaml
match:
  # 非法半夹微张爪后退距离，单位 m；修改后重启生效。
  half_clamp_illegal_retreat_distance_m: 0.06
```

保持100 mm/s的单向开环脉冲，结束时间为距离除以速度，默认600 ms；
编码器超调及新帧不会续期或触发反向精调。合法半夹仍前进30 mm/300 ms。
停稳后、微张爪脉冲开始前的新组合变为非法时，也采用同一配置距离；
已经前进时新出现违规仍制动进入释放恢复，不改成反向脉冲。
尝试截止在首次触发时按前进/配置后退的较长行程计算并冻结，不因阶段切换续期。
完整路径和剩余行程检查共用该距离；已全部入爪的违规释放退离仍使用独立的
`misgrasp_backup_distance_m`。日志记录 `half_illegal_retreat_distance_m`。
已有配置省略字段时沿用60 mm，无命令或资源生命周期迁移；软件回归已验证，真机未验证。


### 关爪前近场入爪确认开关

`near_field_grasp.entry_confirmation_enabled` 默认 `true`，仓库运行配置均开启。
`entry_min_inside_fraction` 默认0.60、范围(0,1]；正式match显式设为0.90，其他入口读取各自YAML。
2026-10-21按现场要求，近场profile的 `gripper_min_inside_fraction` 从0.60改为0.90，
正式match视觉关爪入口从原显式0.80同步改为0.90，完整入爪判定与正式单块关爪均使用90%。
计划成员加已有载荷合计一块时，计划同类别的任一可见轮廓达到该占据比例，即同周期关爪、制动。
不检查近场数量、实例分离、质量标记、参考面积估数或旧爪内布尔标记。
多块及已有载荷的补夹按类别统计已分离且达到该占据比例的轮廓；数量覆盖已有载荷与本次计划即同周期关爪、制动，
不追加多帧确认或形状质量要求。原有的一块不能替代新增的一块，参考面积估数不用于凑足提前关爪数量。
数量不清或占据不足时继续已检查的编码器行程，预测制动、真实停稳后关爪；前进使用上述制动距离曲线。
应入爪类别与数量依据计划及已有载荷；行为见[正式流程](../../../docs/正式流程设计.md#近场相机抓取终点与复核)。
合爪后的载荷、危险、违规、半夹与空爪复核仍在运输中运行，不等第一张复核图才运输。

```yaml
near_field_grasp:
  entry_confirmation_enabled: true
  entry_min_inside_fraction: 0.90  # 当前正式运行值
```

修改实际运行 YAML 后重启进程生效。已有自定义配置须将显式 `false` 改为 `true`；
省略字段默认开启并使用60%；正式match显式设为0.90。开关控制单块、多块及补夹行程中视觉提前关爪与制动；无论开关值，按已检查终点预测制动、停稳即闭爪，不等入爪图。
独立 `gripper-width` 未接第二路近场控制，仍采用定距合爪。
`closure_ready(observation, expected_classes, min_inside_fraction=...)` 使用各轮廓的
`closed_overlap_fraction`；`expected_classes` 包含已有载荷和本次计划。单块不要求实例分离，多块只对
`instances_resolved=True` 的轮廓按类别逐件计数；不调用参考面积载荷估数，不阻挡定距终点停稳闭爪。
图像为 `RawPixel`，采集/发布单调ns与机械合爪后采集下界保持；相机和线程仍由原装配释放。
`stationary_wait_timeout_ms` 限制停稳等待，零速命令不替代真实静止证据。
视觉关爪后等待的是底盘停稳，制动期间保持闭爪；`completed_timestamp_ns` 保留首次关爪时刻，
合爪复核采集下界仍为该时刻加舵机全行程时间，不因停稳较迟而重复延后。
完整行为以[正式流程设计](../../../docs/正式流程设计.md#近场相机抓取终点与复核)为准，真机制动和抓获率未验证。

## D1 与 D2 的独立 x 配置

`match.safe_zone_d1_fallback_x_mm` 控制绿/黑 D1 的场地 x，
`match.safe_zone_d1_injured_x_mm` 控制单橙 D1 的场地 x，单位 mm，允许正、负和零。
D2 的 x 继续读取对应投递终点数组的第一项，最终投递位置沿用该终点；D1 的 y 偏移仍由
`safe_zone_calibration_start_offset_mm` / `safe_zone_calibration_min_offset_mm` 控制。
正式红方运行配置为：

```yaml
match:
  safe_zone_d1_fallback_x_mm: 100.0
  safe_zone_d1_injured_x_mm: -100.0
  safe_zone_d1_calibration_x_half_width_mm: 400.0
  safe_zone_fallback_target_field_mm: [-170.0, 1115.0] # 绿/黑 D2 与投递终点基准
  safe_zone_injured_target_field_mm: [170.0, 1115.0]   # 单橙 D2 与投递终点基准
```

自定义 YAML 可显式添加两个 D1 字段；省略时使用对应终点 x 的相反数。
红蓝切换时两个 D1 x 与原终点一起中心对称转换；最小偏移返回及失败换位复用这些 D1 x。
`safe_zone_d1_calibration_x_half_width_mm` 是允许原地标定时车心 X 距本趟 D1 航点 X 的最大偏差，
单位 mm，省略时取 200。蓝方绿黑航点 X 为 −100 mm，正式配置的原地标定横向范围为 −500 至 300 mm。
Y 已合格且 X 超出时，闭爪驶向 D1，停稳后校准。
修改后重启生效。`load_runtime_config(...).build_match_sequence()` 仅装配纯逻辑对象，
不打开硬件；坐标为 `FieldPoint`（场地 mm），采集、发布和遥测仍分别保留单调 ns。
完整路线约定见[安全区视觉纠偏](../../../docs/正式流程设计.md#安全区视觉纠偏)。

## 蓝块夹臂扫掠距离阈值

两个参数均为机器人地面坐标的中心到夹臂扫掠区域的最短距离阈值，单位 mm；
距离小于等于阈值即拦截。允许有限非负数，0仍拒绝中心落在扫掠内的蓝块，不表示关闭检查。

```yaml
near_field_grasp:
  # 抓取前张爪：蓝块K0到实际张爪扫掠的直接阈值，不叠加蓝块半径或clearance_mm。
  opening_blue_sweep_threshold_mm: 28.3
match:
  # 半夹修正：蓝块K0到微张爪/剩余前进扫掠的直接阈值，不叠加蓝块半径或safety_margin_mm。
  half_clamp_blue_sweep_threshold_mm: 38.3
```

以上为当前正式运行配置及省略字段时的默认值，接近修改前40 mm蓝块的数值阈值；
数值固定后独立调节，不随蓝块物理尺寸变化。修改后重启进程生效。
抓取前张爪的阈值也决定自动后退距离；其它类别仍按实体半径检查。
半夹阈值同时用于共用的张爪入爪延伸路径检查；该延伸另外保留预计载荷组合检查。
两者均不改变近场爪内蓝色判定、解团或安全区换位的危险检查。

`load_runtime_config("configs/runtime.match.yaml").build_match_sequence()` 把两值装配到
现有动作状态机。独立 gripper-width 入口也传入张爪阈值。
没有新增资源、CLI参数或坐标转换，采集/发布单调ns和硬件生命周期保持原约定。
自定义YAML可添加以上字段或省略使用默认值；真机净空、误释放率及控制时延未验证。

## 安全区范围以实测地标为准

`world.static_map.safe_zone_landmarks` 是生产安全区入口、宽度和 K0 分区位置的
唯一配置来源。`regions` 中删除红蓝物资区/伤员区四份重复多边形，仅保留场界和出发区；
区域由入口向外延伸至配置场界，定位、候选排除与路径检查共用该范围。
外部配置保留重复多边形时会报出区域 ID，需要删除并重启。
五份运行配置已同步；各自地标记录保留原值，不自动镜像另一个颜色或修改 D1/D2 航点。
装配和坐标语义见 [world 的实测入口说明](../world/README.md#实测入口派生安全区)。

### 误夹微退复核

`match.misgrasp_recheck_distance_m` 和 `match.misgrasp_recheck_speed_m_s`
分别配置误夹后首次微退的名义距离和速度上限，均必须为有限正数，单位为 m 和 m/s。
缺省值分别为0.06和0.10，正式、示例及策略配置已显式列出；旧自定义 YAML 无需迁移，重启生效。

```yaml
match:
  misgrasp_recheck_distance_m: 0.06
  misgrasp_recheck_speed_m_s: 0.10
```

微张开度复用 `motion.gripper.transport_left_angle_deg` / `transport_right_angle_deg`，
与半夹修正距离独立；全开释放后的 `misgrasp_backup_distance_m` / `misgrasp_backup_speed_m_s`
仍只控制后续原恢复，不抵扣首次微退行程。实际反馈动作随剩余距离减速，超出终点先停稳复核，不向前补偿。

退离停稳即关爪，等待 `motion.gripper.full_travel_time_s` 后只接受新采集的有效近场图；复核窗口为
`max(breakup_no_plan_reobserve_ms, 近场处理延迟 + 两个近场帧间隔)`，控制轮询不续期。
闭爪行程单独计时，不占用上述观察窗口。合法有载则保持闭爪恢复正常运输，明确仍违规或窗口内无有效结论才全开释放；三帧空爪按原流程重选。
完整动作语义见[爪内误夹检查](../../../docs/正式流程设计.md#近场爪内误夹检查)。

## 电脑端对方车辆检测

可选根段 `opponent_remote` 由正式 `match_runtime` 装配，独立于 TCP 观察段 `remote`。
省略默认关闭。`rejet` 的正式 `configs/runtime.match.yaml` 使用 Windows 的 Tailscale 地址。修改后重启生效。

```yaml
opponent_remote:
  enabled: true
  switch_empty_target: true
  detour_to_d1: true
  opponent_radius_mm: 160.0
  url: ws://100.95.201.113:8766/opponent
  token_env: RESCUE_OPPONENT_TOKEN
  max_fps: 5.0
  jpeg_quality: 90
  upload_width: 1280
  max_age_ms: 800.0
  timeout_s: 3.0
```

`switch_empty_target` 控制空爪换团，`detour_to_d1` 控制带货去 D1 的绕行。正式配置两项均开启，旧配置省略时各自默认关闭。
`opponent_radius_mm` 是估算对车中心和路径净空用的车身半径，160 mm 为首版估值。

必须启用 `geometry.intrinsics_enabled`，复用其 `intrinsics_path` 与已校验主相机模型，
不另设远程标定路径；电脑必须使用这份 JSON 的原始字节。主相机仍以原标定分辨率采集，
后台先去畸变，再将完整画布等比缩到 `upload_width`（只缩小）。返回框属于缩小后的画布，
其实际尺寸由 `observation.image_size` 给出。`max_fps` 是发送上限，`jpeg_quality` 为1～100整数。
`max_age_ms` 从相机采集起算，包含等待、编码、网络及推理；`timeout_s` 仅为后台连接/单次接收期限，
不会延长结果有效期或阻塞控制。令牌启动时读取环境变量，不写入 YAML/日志。
正式比赛首次连接失败或中途断线时，自动关闭本场远程功能，本地控制继续。人工联调工具保留退避重连。

安装依赖、车端使用与协议见[远程连接](../../../docs/对方车辆远程连接.md#本仓库的正式接入)。
退出先发停止信号，随后在控制循环外有界等待；网络等待不由控制线程回收。

## Jetson 推理和相机配置

`tensorrt` 是车端 YOLO Pose 的唯一推理配置。启用时同时填写
`engine_path` 和 `manifest_path`，路径相对 YAML 所在目录解析。TensorRT 版本及
引擎 SHA256 必须与 manifest 一致，类别和三关键点按模型契约校验。
配置加载不打开硬件。调用方通过 `config.inference_enabled` 判断是否启用，
由 `config.build_inference_backend()` 创建后端并负责在退出时关闭，检测器创建后可接管关闭。
仅采集相机或只用串口的配置可以省略 `tensorrt`。

迁移自定义 `--config` 时，删除整段 `hailo`，包括原来禁用的段落。
需要推理时使用与设备匹配的 `tensorrt` 段。当前车端配置为
[`runtime.match.yaml`](../../../configs/runtime.match.yaml)；10.7 设备使用
[`runtime.jetson.match.yaml`](../../../configs/runtime.jetson.match.yaml)。

Jetson 相机使用 `backend: jetson`、`sensor_id` 和可选的 `sensor_mode`。
远场 CAM1 用 ID 1、模式 1，近场 CAM0 用 ID 0、模式 3。
`lens_position` 必须为 null，配置使用 `focus_device` 和 `focus_position` 控制远场镜头。
`csi_port` 属于 Pi 相机配置。相机统一由 `build_camera_source(config.camera)` 创建。
当前接线、标定和现场验证边界见[Jetson 部署](../../../docs/Jetson部署.md)。

Jetson 的 `camera.rotation_deg` 和 `near_camera.rotation_deg` 分别接受整数 0 或 180，
省略时为 0。当前远场和近场均设为 180，在采集端恢复树莓派的像素方向，分辨率保持原值。
自定义 Jetson YAML 可按相机安装方向填写，重启采集后生效。去畸变、推理、预览和录制
共同使用补偿后的帧。已有录制按采集时的方向解释，标定和像素模板需与所选方向匹配。

`build_camera_model()` 读取带 Jetson 绑定的内参时，在打开硬件前用所选运行配置核对
主相机 ID、固定模式、输出分辨率、方向和 DAC。采集与产物格式见[标定流程](../calibration/README.md)。

Jetson 可选 `argus_metadata_plugin`，路径相对运行 YAML 解析。启用后使用本地构建的
元数据插件，配置省略时沿用系统 GStreamer 取流入口。`analogue_gain_range` 与
`isp_digital_gain_range` 接受倍率 `[最小, 最大]`，可相等以做固定增益试验，省略时
沿用 Argus 自动增益。固定快门配置使用 `exposure_time_us`，可同时保留自动增益。
设备实际增益范围取决于模式和 Argus。构建与采集见
[Argus 同帧反馈](../../../deployment/jetson/README.md#argus-同帧反馈)。

Jetson 可选 `nv12_colorimetry: bt601` 或 `bt709`，用于在 NV12 转 BGR 前显式设置
有限范围矩阵。省略时使用插件原有协商。该项需要用实际成像对照验证，再写入正式配置。

### 主路 Pose 模型标签映射

正式 `configs/runtime.match.yaml` 使用 `../../rescue_models/finals_stage2_round1/` 下的 TensorRT 10.3 决赛模型。
`engine_path` 和 `manifest_path` 指向同一部署包。重启 match 生效。

```yaml
tensorrt:
  class_map:
    green_object: green_supply
    black_object: black_core
    orange_object: orange_injured
    blue_object: blue_danger
    yellow_object: orange_injured
```

键是 manifest `classes` 中实际使用的标签，值是程序的 Pose 类别。多个键可以指向同一值。
其余与程序类别同名的模型标签可省略。映射省略或为空时，后端按默认六类及原有顺序校验。
抓取、危险判断和主路采集的预标注使用映射后的类别名。近场模型使用独立的 `near_detection` 配置。
类别覆盖、ID 顺序和关键点约束见[Pose 视觉模型约定](../../../docs/Pose视觉模型约定.md#固定模型接口)。

## Jetson焦点字段
仅backend=jetson接受成对的focus_device（绝对设备路径）和focus_position（整数0..1023）。
省略或均为null不控制镜头；lens_position仍必须为null。
候选runtime.jetson.match.yaml主路sensor_mode=1对应本项目IMX708 2304×1296寄存器模式，
不是已验证的Argus枚举。配置创建不打开设备，启动时才由JetsonSource持有控制fd。
不能把Pi的0.968754屈光度抄为DAC码；详见[软件驱动说明](../../../deployment/jetson/README.md)。

## 正式match的Z轴标定

正式运动的零偏与噪声由 `configs/runtime.match.yaml` 的 `motion.odometry` 维护：

```yaml
motion:
  odometry:
    gyro_z_sign: -1
    gyro_z_bias_rad_s: 0.0
    gyro_z_noise_std_rad_s: 0.001
```

零偏与噪声均为原始传感器Z轴的rad/s，角速度按
`(raw_gyro_z_rad_s - gyro_z_bias_rad_s) * gyro_z_sign` 计算。
航向积分、动作反馈、近场转向制动与共享停稳证据使用同一标定；原始遥测和采样/接收时间不改写，
零偏只扣一次。航向积分不设噪声死区或额外低通，小于噪声幅值的真实持续旋转仍累计。
噪声只在停稳进入阈值加入3σ余量：当前0.060变为0.063 rad/s，退出阈值仍为0.120 rad/s；
编码器运动、持续/显著旋转、无效遥测、旧帧和原截止条件继续检查。

这两个可选字段默认均为0，噪声允许0，零偏可正可负，均须有限数。
正式YAML已删除原 `localization.fusion` 标定段；外部正式配置应把传感器Z轴零偏及噪声
迁到上述字段，不再把关闭的融合标定当作运动参数。安装矩阵与温漂没有接入这条平面Z轴链路，
不能将三轴矩阵后Z轴或其极性误填为原始Z轴标定。
正式 match 以 `match.start_poses` 和开场方向确定初始位姿。EKF 融合仍供其他联调入口使用。
未设置新字段的其他入口保持零校正。

校准脚本 `recommended_config` 现在只输出 `motion.odometry.gyro_z_bias_rad_s`、
`gyro_z_noise_std_rad_s`，旋转极性一致时另输出传感器Z轴的 `gyro_z_sign`；
顶层三轴统计和安装矩阵继续作为诊断。`--verify-runtime` 应用当前配置的零偏和方向，
不在同次复核中套用新测参数；逐帧JSONL头部保存实际 `gyro_calibration`。
启动日志打印实际标定值，重启正式match后生效，无新增设备或资源生命周期。
非零零偏、慢感知/异步规划及真实运动拒绝的软件回归已验证；接入后真机动作精度未验证。

## 2026-11-17 静止IMU标定

23:42的新安装位置实测原始传感器坐标系零偏为 `[0.0, 0.0, 0.0] rad/s`，
替换23:16的旧Z轴零偏−0.0001847044 rad/s。起初保存于关闭的融合项，
现已将Z轴值迁到 `motion.odometry.gyro_z_bias_rad_s: 0.0`，噪声迁到
`gyro_z_noise_std_rad_s: 0.001`；0.001沿用上次报告的非零配置下限，不是实测物理噪声。
本次静止设备时间跨度30.01 s，2958帧有效、44帧因IMU无效剔除，最长连续两帧无效；
左右轮编码器变化范围均为0。有效静止遥测的三轴陀螺读数均精确为0，均值与标准差均为0，
因此这些是下位机输出的统计值，不能证明真实传感器零偏或物理噪声为0。

随后以0.20 rad/s请求左右各90°，包含制动尾段的实测如下（角度单位°）：

| 方向 | 编码器角度 | 正式match航向（含轮差回退） | 安装矩阵校正后的有效样本梯形积分 | 无效IMU帧 |
| --- | ---: | ---: | ---: | ---: |
| 左转 | +91.015 | +89.636 | +89.340 | 18 |
| 右转 | −90.941 | −96.023 | −96.274 | 16 |

两方向的原始Z轴有效样本梯形积分分别为−89.351°、+96.254°，因此当前正式match所需的
`motion.odometry.gyro_z_sign` 确认为−1。报告 `active_rotation.gyro_z_sign=+1`
指应用报告安装矩阵之后的极性；不能把该推荐值直接抄入当前原始Z轴链路。
两方向的校正陀螺/编码器比例为0.981593、1.058645，不一致，未写比例修正。
`gyro_data_complete=false`，报告的运行时纯陀螺误差与方向比较仍为空；
不能以含编码器回退的航向或跨短缺样插值的积分视作完整动态精度验证。

温度始终上报0，参考温度保留25°C，温漂系数保持0。
重力模长9851.963 mm/s²，原始Z轴朝下，距反向竖直约0.590°；单次静止采样不能确定安装偏航，
未复制报告的最小旋转矩阵，未声称完成三轴安装姿态标定。

测量当时的正式match只积分原始Z轴乘方向符号；当前已接入运动零偏与噪声，
具体生效范围与配置迁移见[正式Z轴标定](#正式match的z轴标定)。当次测量没有应用安装矩阵到正式流程。
44/18/16帧的IMU有效位闪烁仍需排查，完整航向精度、独立物理角度、带载及高速效果未验证。
测试结束软刹车并释放串口，随后两秒被动监测确认车轮计数稳定。

本次命令：

```bash
PYTHONPATH=src .venv/bin/python manual_tests/imu_static_calibration.py \
  --config configs/runtime.match.yaml \
  --output output/imu_mount_calibration_20261117/calibration.json \
  --rotation-angle-deg 90 --rotation-direction both \
  --rotation-angular-velocity-rad-s 0.20 --verify-runtime \
  --stationary-vehicle-confirmed
```

证据保存在本机忽略目录 `output/imu_mount_calibration_20261117/`：
成功报告为 `calibration_20261117_234205_099420.json` 和同名原始 `.jsonl`，
`analysis.json` 保存分阶段统计及原始Z轴积分，`runtime.match.before.yaml` 保存写入前配置。
首轮 `calibration.json` / `.jsonl` 记录启动软刹车同步失应答，未发非零命令；
被动检查遥测正常后重新打开并完成本轮。23:16历史证据仍保留在
`output/imu_static_calibration_20261117_231644/`。

### 正式 match 主路全图去畸变

`match.full_frame_undistort_backend` 接受 `opencv`（省略时的默认值）和 `vpi_cuda`。
`configs/runtime.match.yaml` 和 `configs/runtime.jetson.match.yaml` 选择 `vpi_cuda`。
在正式 match、match-run 和双路感知回放使用全图去畸变推理时生效。设置 `opencv` 后重启可回退。
原图推理时跳过主路全图准备，独立标定与手动预览沿用其现有装配。

运行 `vpi_cuda` 需要 Jetson 上的 NVIDIA VPI Python 绑定可由 match 所用解释器导入。
本机已验证 VPI 3.2.4（`.venv/bin/python -c 'import vpi; print(vpi.__version__)'`）。
VNC 会话继承的 `DISPLAY` 曾在初始化 VPI 图像时触发 `EGL_BAD_DISPLAY`，关闭预览也会触发。
现在 CUDA 映射输出使用 VPI 包装的 CPU 缓冲，保留桌面环境和现有配置，重启生效。
初始化或执行错误通过主相机工作线程的健康检查报告。每次启动会记录 `match_full_frame_undistort_backend`，
处理线程退出时释放设备资源。全尺寸 `new_K` 画布、114 填充、帧号及采集单调时间保留。

正式入口参数 `--finals-single-pickup` 在装配时组合单件、排除黑块、几何关爪与普通 D2 补推。使用方式及决赛近场判据见[决赛单块抓取](../app/README.md#决赛单块抓取)。
