`RelativeActionController.begin(..., stop_on_arrival=True)` 用于 D1 直线段：保留到点前速度与航向
闭环，首次进入距离容差或越过终点后锁存零 twist，真实停稳即接受实际落点，不再回退或修正航向。
默认关闭，D2 继续修正终点距离与航向。反馈时刻为单调ns，距离m、航向rad；控制器不创建设备或线程。
夹取后倒退同时传入 `constant_speed_until_brake=True`，以配置速度上限起步，按实测速度和响应时间进入距离闭环收速。
到达编码器终点容差后保持零目标，等待停稳。

`RelativeActionController.update(..., straight_steering_offset_rad=...)` 可为直行朝终点推进时的航向参考
叠加有符号角度，正式开场用它纠正横向偏移。到点、回退校正和停稳继续依据 `begin()` 的目标航向。

`heading.py`提供纯逻辑`HeadingTracker`，以设备采样时间积分有效陀螺仪，不依赖轮速测量的新鲜度。
装配注入左右轮m/count、轮距m、陀螺仪方向及现有`max_telemetry_age_s`采样间隔上限。
正式match另注入同一 `GyroZCalibration`，积分前扣除传感器Z轴零偏，再乘方向符号；
不对积分设置噪声死区或平滑，保留真实小转角。
长间隔不外推末帧角速度；两端编码器有效时以累计轮差恢复临时转角，否则明确记录不可恢复断档。
`HeadingIncrement`返回转角rad、来源、设备间隔s及是否需要视觉纠正；重复设备样本不重复积分。
`SAMPLE_OVERRUN` 返回 `sample_overrun`，保留上一条采样基线。恢复后的第一条递增样本以
两端有效编码器的累计轮差补过该区间，长间隔仍要求视觉纠正。
正式match在断档后先按临时航向朝己方±90°，用安全区地标消除接触/打滑带来的不确定性。
无需配置迁移；不同速率软件回归已验证，真机断档恢复精度未验证。

# `motion`：小车运动控制与远程调试执行

`gyro_verification.verify_runtime_gyro(samples, calibration, wheel_track_m=..., max_sample_gap_s=..., gyro_calibration=...)`
是移位复核的无硬件分析入口，直接复用 `HeadingTracker`，输出当前原始Z轴/方向配置的
积分角度（包含已配置的Z轴零偏校正）、原始静止均值/噪声、编码器对照及数据完整性。输入为含设备us/主机单调ns的
`OdometryImu`，轮距为m、标定轮半径为mm，报告角度为°、角速度均值为rad/s（另有°/s字段）。
编码器回退不作为陀螺合格证据；本函数不应用当次新测的零偏或安装矩阵，不创建资源、不修改配置。
生产装配仍使用 `configs/runtime.match.yaml`；自动低速正反转及 UART 的软刹车/释放由
[人工测试入口](../../../manual_tests/README.md#陀螺仪移位后的自动复核)负责。

`GyroZCalibration(bias_rad_s=..., noise_std_rad_s=...)` 是传感器Z轴的纯逻辑标定值，
由 `config.motion.odometry.gyro_calibration` 装配。`corrected_z_rad_s(sample)` 返回
原始角速度减零偏，单位rad/s，不改 `OdometryImu` 的数值、有效位或双时钟。
`StationaryMotionEvidence(..., gyro_calibration=...)` 和
`GripperWidthPickupSequence(..., gyro_calibration=...)` 注入相同值，后者与match共用前者的实例。
停稳进入阈值为原阈值加3σ，真实运动退出、编码器运动和遥测连续性仍按原判据执行。
`HeadingTracker(..., gyro_calibration=...)` 与 `WheelFeedbackWindow(..., gyro_calibration=...)`
使用同样的校正；缺IMU时的轮差回退不扣陀螺零偏，也不提供静止证明。
调用方从 `load_runtime_config("configs/runtime.match.yaml")` 读取配置，继续负责UART的
上下文及软刹车/释放；这些纯逻辑对象不创建硬件、线程或窗口。

`gyro_verification.RotationTelemetryWindow(max_age_s)` 为编码器控制的标定旋转分别保留最新遥测
与最后有效IMU样本。逐帧 `observe(OdometryImu)` 后，以主机单调ns调用
`require_available(timestamp_ns)` 获取当前编码器样本；短暂IMU无效仅在原配置年龄内允许，
无效、超期或重复设备样本不续期IMU。编码器无效、陀螺饱和或任一年龄越界仍报错，
`diagnostic(timestamp_ns)` 保留两种年龄和最后原始遥测；它不提供标定样本或静止证据，
不创建资源，也不改变正式match的航向积分。

本包把车体速度意图转换为 STM32 固定长度二进制双轮速度命令，控制双舵机夹爪，
并执行电脑端传来的 `control/debug/motion` 和
`control/debug/gripper`。它依赖调用方注入 UART COBS 帧通道和远程连接，不创建
串口、TCP 服务、定位器或规划器。

`wheel_feedback.WheelFeedbackWindow` 为正式 match 保存最近有效编码器速度，
`observe(OdometryImu)` 按递增设备采样时间计算 m/s，`usable(timestamp_ns)` 按主机
单调 ns 查询。编码器有效位闪烁仅在配置遥测年龄内复用真实测量；无效计数不参与
差分。短暂 IMU 有效位闪烁保留最近有效 IMU 的独立时间戳，不因后续无效样本续期；
轮速和 IMU 均在原有配置遥测年龄内才可继续行驶。重复/倒退样本、陀螺仪饱和或任一测量
过期仍拒绝。`angular_velocity_rad_s(timestamp_ns, wheel_track_m=..., gyro_z_sign=...)`
返回有效陀螺仪角速度，短暂缺样时返回双轮速度差/轮距，均为 rad/s；不可用返回 `None`。
实际原始样本仍交给 `StationaryMotionEvidence`，回退不构成停稳或抓取确认。
该对象无设备和线程，调用方仍负责轮滑误差与资源生命周期。
`MotionController.synchronization_diagnostic` 输出同步原因、待应答数量及最后应答时间；
正式运行时先消费 UART 再调用 `update()`，避免已排队回复被误判为100 ms应答超时。
轮速按40 ms持续刷新，不等待上一条 ACK；新目标 accepted 会清除已被替代的旧待回复项。
迟到的旧回复不续期链路健康；连续100 ms无有效新回复或待确认达4条仍执行重同步。
车体/轮级斜坡共用这条发送链，无协议或配置迁移。

`approach_speed.angular_speed_limit_rad_s()` 是相对动作航向修正和近场抓取转向共用的
延迟/制动速度上限：输入剩余转角 rad、实测角速度幅值 rad/s、正减速度 rad/s² 和
非负响应延迟 s，返回角速度幅值 rad/s。调用方保留方向、有效电机速度下限、到位
容差和静止证据；函数不访问硬件、不启动线程，也不把预测停点当作实际完成。
正式 match 的对准用 `alignment_angular_velocity_rad_s()` 按带方向的角差和实测角速度收速，
减速曲线可留出航向容差给实测转速的延迟滑行。

`stationary.StationaryMotionEvidence` 是近场抓取和正式解团共用的连续静止证据。
调用方逐条传入真实 `OdometryImu`；主机接收时刻与图像采集时刻同属单调时钟 ns，
设备采样时刻只用于验证样本递增和连续性。`stationary_since(now_ns)` 查询仍新鲜的
静止区间起点，`capture_valid(capture_ns, now_ns, max_age_ns=...)` 验证图像在该区间采集。
同一静止区间跨应用会话保留；数据无效、重复/倒退设备样本或遥测间断会立即使它失效。
角速度退出阈值和编码器变化采用迟滞与持续时间确认：单次量化抖动只暂时关闭采集门，
持续运动才清除原始静止起点，避免一次微动把已经停稳的场景强制变成“再次停车”。
状态机不能用当前轮询时刻冒充停车时刻；对象不打开设备或线程。

`relative_action.RelativeActionController` 为 `match_nb` 提供相对定角度/定距离闭环。
它使用编码器行程、IMU 航向/角速度和连续静止证据，按实际遥测年龄、轮速命令刷新周期
和可标定的执行响应提前计算制动区，再输出高速、减速或低速修正目标；最终完成必须同时
满足几何误差、轮速/角速度门限和新遥测停稳确认。它不直接访问 UART，最终轮速仍由
`MotionController` 的线/角加减速度限制下发。越过目标后的低速反向修正，以及位置达标后的
航向微调，都不中途插入停稳门禁，也不因局部修正幅度或时间单独终止比赛；轮速换向仍经过
底层减速到零和反向加速。

正式 match 的投递对准在 `update(..., alignment_heading_rad=...)` 传入当前场地目标航向（rad）。
轮速、角速度、当前和预计收转后的航向误差进入容差后交接。该调用复用相同遥测年龄和动作时限。

普通直行及 `PointActionController` 越过终点后，线速度幅值按
`correction_linear_kp_s_inv × 剩余距离(m)` 计算，再应用
`fine_linear_speed_m_s` 下限、动作巡航上限及现有延迟/制动曲线。
仓库运行配置下限为 0.03 m/s，默认比例增益为 2.0 s⁻¹；方向由实际剩余误差决定。
坐标点动作在转向/轮速限制前计算此速度，差速后的线速度可能低于下限，
不会单独抬升线速度而破坏路径曲率。误差进入容差后继续要求真实停稳才完成。
生产入口仍使用 `load_runtime_config("configs/runtime.match.yaml")` 装配，
控制器不创建硬件资源，距离为 m、遥测时刻为单调 ns。
软件回归覆盖 5/10 ms 轮询、40 ms 命令刷新和 80 ms 执行延迟；真机制动及回退耗时未验证。

生产 `MotionRuntimeConfig.action_profile` 的减速度从 motion 全局解析；相对动作不再
把默认 1 m/s²、2 rad/s² 或旧 match 的 1.5 rad/s² 强制覆盖到车辆。
阶段专用减速度同时进入动作制动预测与 `MotionController.set_acceleration_limits()`，
结束后恢复全局值。纯逻辑直接创建 `RelativeActionProfile` 的默认值仍用于无硬件调用，
真实车辆入口使用运行配置；[配置迁移](../config/README.md)说明了已删除的 YAML 字段。

`wheel_action.WheelTurnAndAdvanceController` 是 `match_nb` 可选的轮级动作：在首段直行
达到里程目标时不把右轮归零，右轮保持配置速度，左轮按固定加减速度切换到保持速度；
左右轮累计编码器里程差除以轮距达到目标角后左轮恢复到右轮速度，双轮再按里程推进固定
距离并提前刹车；轮级角度进度不使用 IMU 航向。动作完成仍要求距离误差、轮速/角速度和
`StationaryMotionEvidence` 的连续停稳证据同时合格。停稳后若角度或距离有残差，控制器
按左右轮里程误差低速修正，再次停稳确认；不会因该局部误差直接报告动作失败。
它通过 `MotionController.set_wheel_speeds()` 下发，`WheelAccelerationOverrides` 只覆盖
开头轮级切换的斜坡，刹车阶段恢复车体默认减速度。当前
`configs/runtime.match_nb.yaml` 使用普通 `turn` / `straight` 相对动作；轮级动作保留为
实验性可配置路径，不是当前默认开场路线。

树莓派与 STM32 接口以
[`docs/树莓派与单片机通信协议v3.md`](../../../docs/树莓派与单片机通信协议v3.md)
为唯一权威。树莓派端已经使用 COBS、CRC16 和固定长度二进制消息统一运动、
夹爪、固件状态及编码器/IMU 遥测，并删除旧文本协议兼容层；当前控制器还会
在打开 UART、重连或链路异常后等待 `SOFT_BRAKE accepted` 完成序号安全同步。
同步单次应答等待由 `motion.synchronization_timeout_s` 配置，默认 1 秒；
`run_remote_motion()` 在超时后保持零速并重发新的 `SOFT_BRAKE`，不会把暂时缺失的
回复直接转换成会话退出。
真车联调和标定仍待验收。

## 常用类和函数

`CarSystemStatus.watchdog_timeout_ms` 接受 0，表示固件已删除/禁用通信看门狗，
状态仍按原 26 字节布局解码。`watchdog_armed` 只有正超时且运动命令年龄非空才为 true；
它仅供诊断，match 启动依据为有效状态和零速 ACK。`motion.jsonl` 原样记录 0 与空命令年龄。
实机状态接收及 `SOFT_BRAKE accepted` 同步已验证，比赛运动未验证；完整契约见通信协议 §5.3/§6。

`StartRequest(uart_sequence, received_timestamp_ns, request_sequence)` 是 PA11 的
`0x83` 回传，接收时刻为主机单调 ns，请求序号为独立 u16。`parse_controller_frame()`
校验 5 字节固定长度和 CRC；`MotionController.receive_message()` / `drain_messages()`
跨遥测去除同序号重传，65535→0 正常接受。控制器时间倒退时自动重建去重历史，
其它已确认 STM32 重启可调用 `reset_start_request_deduplication()`；仅串口重连、
软刹车或运动重同步不清除历史。该事件不改变运动/夹爪/急停，不发送 ACK；
只有 match 应用决定一次启动，赛外接收方只记录或忽略。完整线路契约见通信协议 §5.4。

| 入口 | 输入 | 输出或语义 |
| --- | --- | --- |
| `MotionLimits` | 轮距、车体/车轮速度上限、独立线/角加减速度上限、左右轮速度权重、远程有效期上限 | 创建时严格校验 |
| `MotionController` | UART 帧通道、`MotionLimits` | STM32 运动控制器 |
| `RelativeActionController` | 相对距离/角度目标、编码器/IMU反馈、遥测年龄和停稳证据 | 生成高速—制动—低速收尾的车体 twist；不直接访问硬件 |
| `WheelTurnAndAdvanceController` | 左右轮速度、左右轮累计编码器里程、中心累计距离和停稳证据 | 右轮恒速、左轮斜坡、按编码器差定角度后双轮定距刹停；不直接访问硬件 |
| `MotionController.drive()` | 前进速度 m/s、逆时针角速度 rad/s | 差速换算后设置左右轮目标 |
| `drive_wheel_limited()` | 有限的车体线速度和角速度，可选单次 `min_wheel_velocity_m_s` | 车体分量超限时钳到同方向最高允许值，再按需同比缩放并返回实际 twist，使单轮不超限；单次下限缺省使用 `MotionLimits` 全局值 |
| `set_wheel_speeds()` | 左右轮速度 m/s，可选单次 `min_wheel_velocity_m_s` | 绕过车体 twist 换算；非零目标会提升到单次下限或全局 `min_wheel_velocity_m_s`，仍执行轮速限幅校验 |
| `set_acceleration_limits()` | 四项可选车体线/角加减速度上限 | 每个 `None` 恢复 `motion` 中对应全局值；只影响后续速度斜坡 |
| `set_wheel_acceleration_limits()` | 四项可选左右轮加减速度上限 | 独立推进左右轮目标；`None` 恢复车体斜坡 |
| `update()` | 可选本机单调时间 ns | 按车体线/角加减速度推进，再换算轮速并至少 20 Hz 刷新；返回是否发送 |
| `MotionControlTimingError` | 活动控制更新间隔超过 200 ms | 先发送柔和停车并清除旧轮速；正式比赛循环捕获后继续当前任务 |
| `MotionStallError` | 有效编码器在持续轮速命令下不变化 | 先发送柔和停车；正式比赛循环停车 1 秒后按当前任务重试 |
| `forward()` / `backward()` | 非负速度 m/s | 直行前进/后退 |
| `turn_left()` / `turn_right()` | 非负角速度 rad/s | 原地左转/右转 |
| `set_gripper_angles()` | 左右舵机角度 degree | 同时下发严格 `[0, 180]` 角度 |
| `gripper_target_angles_deg` | 无 | 启动遥测或本进程最近下发的左右舵机目标；尚无时为 `None` |
| `soft_brake()` / `emergency_stop()` | 无 | 固件斜坡制动/紧急停止 |
| `synchronize()` | 等待秒数、可选回调 | 发送 `SOFT_BRAKE` 并等待同序号 `accepted`；等待期间转发遥测；一次超时后可安全重试 |
| `needs_synchronization` / `motion_synchronized` / `link_degraded` | 无 | 查询序号同步和仍会阻止运动的 STM32 链路告警；`rx_degraded` 仅记录诊断，不单独阻止后续有效控制 |
| `query_state()` | 无 | 请求固件立即返回状态 |
| `receive_message()` | 可选等待秒数 | 丢弃损坏帧，返回编码器/IMU、系统状态或命令回复 |
| `OdometryImu` | `ODOMETRY_IMU` | 同周期累计编码器、三轴 IMU、采样时间和质量位 |
| `CarSystemStatus` | `SYSTEM_STATUS` | 固件单调时间、看门狗、锁存急停、命令年龄和舵机目标 |
| `CarCommandReply` | `COMMAND_REPLY` | 原命令序号、类型和接受/拒绝原因 |
| `drain_messages()` | 无 | 非阻塞排空当前 UART 回传 |
| `RemoteMotionExecutor.execute()` | `ReceivedRemoteMessage` | 校验远程运动消息后执行 |
| `RemoteMotionExecutor.check_timeout()` | 可选本机单调时间 ns | 到期时停车，返回是否触发 |
| `GripperCalibration` | 左右开/闭端点、单物块运输半开姿态、角度和与固定速度全行程时间 | 严格验证安全范围、三组姿态角度和及运输姿态位于开闭端点之间 |
| `GripperKinematics` | 夹爪转轴/末端几何和左右边界开口 | 在安全舵机行程内分别反解左右末端位置为绝对舵机角度，也保留对称开口反解 |
| `transport_angles_deg` | 无 | 返回 `(left, right)` 单物块运输半开姿态；未配置时为 `None` |
| `parallel_angles_deg` | 无 | 返回运行配置中的平行姿态角度，省略时使用固定默认值 |
| `RemoteGripperExecutor.execute()` | `ReceivedRemoteMessage` | 接受一帧持续夹爪扳机状态 |
| `RemoteGripperExecutor.update()` | 可选本机单调时间 ns | 按按压方向以配置速度渐进下发舵机目标 |
| `RemoteGripperExecutor.check_timeout()` / `stop()` | 可选本机单调时间 ns | 超时或退出时停止推进，保留当前角度 |
| `run_remote_motion()` | 远程接收器、执行器、退出回调 | 持续收命令、排空回传、分派其他 control，并在退出时停车 |
| `ManualMotionLogWriter` | recording 内的 `motion.jsonl` | 顺序写入运动/夹爪命令、编码器/IMU、系统状态、回复和停车事件 |
| `D2TelemetryLogger` | D2→安全区末端 JSONL 路径、`OdometryCalibration` | 每个 `ODOMETRY_IMU` 样本计算左右轮编码器速度并异步写入；只在正式流程打开 D2 阶段时输出 |

`GripperKinematics` 使用机器人地面坐标系中的固定结构尺寸：左转轴为
`(52.5, 75)`、右转轴为 `(52.5, -75)`，两侧末端向量分别为 `(105, -75)` 和
`(105, 75)`。相对关闭角为 0°，左右向外打开均为正角，向内收拢为负角。
`GripperPosture.PARALLEL` 用于让左右夹臂大致平行朝前。
正式流程在普通 D2、门前绕行和 D3 投递的退区段下发此姿态，角度可在所用 YAML 中微调。[平行夹爪配置](../config/README.md#平行夹爪角度)
`GripperKinematics(max_inward_angle_deg=gripper.max_inward_angle_deg)` 使用
`motion.gripper` 机械标定的可调内收行程，运行配置默认5°；未传入内收行程的纯几何对象只允许非负角。
`servo_angles_for_edge_positions()` 在负内收角至正开角的单调区间内精确反解，
超出实际行程仍报错。覆盖包络的爪尖位置由近场选择器决定，使用机器人系mm和度；不打开硬件资源。独立
`rescue-vision-gripper-width` 程序将整组地面包络的左右边界分别反解为左右舵机绝对角度，
并通过 `MotionController.set_gripper_angles()` 下发；对称开口场景仍可使用统一相对角度
反解。正式比赛流程不自动调用该测试程序。
| `ManualMotionLogWriter.record_gripper()` | `ExecutedRemoteGripper` | 记录扳机状态及 applied/stopped/expired 结果 |
| `record_gripper_timeout()` | 命令 ID、单调时间 ns | 记录持续夹爪命令到期停止 |
| `inspect_manual_motion_log()` | `motion.jsonl` 路径 | 严格校验 schema、事件序号和时间范围摘要 |

正式 D2 末段调用 `RelativeActionController.begin(..., constant_speed_until_brake=True)`
（仅直行）：保持巡航速度和起步航向，按轮速及延迟估计制动距离后锁存零速，
等待连续编码器/IMU静止证据后完成，不低速收拢或倒回修正。该选项由 match 末段装配，
`begin(..., braking_distance_reduction_m=...)` 仅在该末段模式中从预计制动距离扣除标定量，
扣除后钳至0，直接作为制动门限，不再以普通到位容差为下限，避免带载低速停短；
到达配置终点仍锁存零速，上位机按有效减速度下发轮速，锁存后不能重新推进。
match 将 `safe_zone_d2_to_final_braking_distance_reduction_mm` 换算为 m 注入，
普通直行/转向保持原曲线。反馈时间为单调 ns、直行进度为 m；控制器不打开硬件资源。
真实带载制动、轮子与单面斜坡净空未验证。

### D2 高频遥测

`D2TelemetryLogger` 由正式流程车端入口装配。它在 D2 到达后、物块
到达配置安全区终点时停止，逐个接收 `ODOMETRY_IMU`（协议目标为 100 Hz/10 ms），
并写入独立的 `d2_safe_zone_telemetry_*.jsonl`。左右轮编码器速度使用相邻累计计数
和 STM32 `sample_timestamp_us` 计算；UART 批量接收造成的主机时间间隔不会被当作
采样周期。每条记录还保留三轴原始传感器值、温度、状态位、当前动作子阶段和目标/
实际下发轮速，并带有从 `sequence.start()` 起算的 `process_timestamp_ms`。文件写入在有界后台队列中进行，队列满时保留最新数据并累计
`dropped_records`；控制循环不等待文件 I/O。`sample_overrun`、无效编码器或无有效
前一帧时，派生编码器速度为 `null`，但原始遥测仍会记录。

机器人坐标系原点为两驱动轮接地点连线的中点，沿用项目约定：`x` 向前、`y`
向左、`z` 向上。左右轮速度正值均表示前进；车体角速度逆时针为正：

```text
left  = (linear - angular × wheel_track / 2) × left_wheel_speed_weight
right = (linear + angular × wheel_track / 2) × right_wheel_speed_weight
```

`left_wheel_speed_weight` / `right_wheel_speed_weight` 默认均为 `1.0`，即标准
差速。车辆重心偏离两轮连线中点时，同一指令下左右轮接地载荷不同，直线行驶会
朝一侧偏转；把两侧权重设成不同值（偏左时左轮略快）可在开环指令上抵消该偏差。
这两个权重在 `drive()` 与 `drive_wheel_limited()` 中统一生效，`drive_wheel_limited()`
的单轮超限缩放也基于加权后的轮速计算。

底层 `drive()` 的超限命令会被拒绝，不会静默截断。正式流程和手动遥控执行器使用
`drive_wheel_limited()`：有限的线速度或角速度请求超限时，先按原方向钳到对应车体
最高允许值而不中止控制链；若两个分量合成后仍使外侧轮超限，再同比缩放以保持
曲率，并在执行结果和运动日志中记录实际 twist。`NaN` 和无穷值仍作为损坏输入拒绝。
每个非零轮速目标都会先按单次指定的 `min_wheel_velocity_m_s` 抬升；未指定时使用
`MotionLimits.min_wheel_velocity_m_s`，精确的零目标仍保持为零。单次参数允许显式传入
`0` 以取消该次非零轮速抬升；上层精细闭环可以通过单次参数使用独立下限，但普通运动仍使用全局值。这个最低值是减速
电机可持续工作的目标速度，不应用于柔和停车的零目标；起停过渡由下述四项车体
加减速度限制。`drive_wheel_limited()`
返回的 twist 仍表示车体侧请求（以及必要的最高轮速缩放），单轮最低值可能使
实际左右轮相对该 twist 产生最小速度量化偏差。

速度斜坡由 `max_linear_acceleration_m_s2`、`max_linear_deceleration_m_s2`、
`max_angular_acceleration_rad_s2` 和 `max_angular_deceleration_rad_s2` 分别限制。
同向增大使用加速度，同向减小或回零使用减速度；换向时先按减速度到零，剩余周期
才按加速度进入反向。线速度和角速度同时变化时按两者允许的较小进度同步推进，保持
过渡曲率，并在随后统一换算左右轮。`target_heading` 在定位或 IMU 尚未提供其显式
参考系前也会被拒绝并停车。

## 1. 从运行配置装配

先在 `configs/runtime.match.yaml` 填入实测轮距和调试限速，并启用 `uart` 与
`motion`。`motion.synchronization_timeout_s` 控制每次 `SOFT_BRAKE` 应答等待，
默认值为 `1.0` 秒；超时由远程运动循环自动重试。需要远程夹爪时，还要实测左右开/闭安全端点、单物块运输半开姿态、
`angle_sum_deg` 和固定速度全行程时间，写入 `motion.gripper` 后单独启用。所有路径、设备名、机械参数和上限只从
这份配置取得：

```python
from rescue_vision.config import load_runtime_config

config = load_runtime_config("configs/runtime.match.yaml")

# build_channel() 和 build_controller() 只创建对象，尚未打开串口。
channel = config.uart.build_channel()
controller = config.motion.build_controller(channel)

if channel is None or controller is None:
    raise RuntimeError("必须在 runtime.yaml 中启用 uart 和 motion")
```

下文的本地运动片段都建立在以上 `channel` 和 `controller` 上。实际应用必须
用上下文管理器打开 UART；离开上下文前应进入停车路径：

```python
with channel:
    try:
        controller.synchronize(
            timeout_s=config.motion.synchronization_timeout_s,
        )
        # 在这里执行下文的 drive、转向、回传处理等片段。
        ...
    finally:
        controller.soft_brake()
```

`with channel` 负责打开和关闭串口，但关闭串口本身不是停车命令，所以
`soft_brake()` 必须在 UART 仍然可写时调用。

## 2. 使用 `drive()` 控制车体速度

`drive()` 适合上层规划器、手柄或调试逻辑输出车体 twist。它只更新目标，
实时循环必须持续调用 `update()` 才会按配置斜率渐进下发。以下片段应放进
前文 `with channel` 的 `try` 内：

```python
# 以 0.20 m/s 前进，同时以 0.60 rad/s 向左转弯。
controller.drive(
    linear_velocity_m_s=0.20,
    angular_velocity_rad_s=0.60,
)
controller.update()

# 右转使用负角速度。
controller.drive(
    linear_velocity_m_s=0.15,
    angular_velocity_rad_s=-0.40,
)
controller.update()
```

轮距只参与 twist 到左右轮速的换算。线速度、角速度或换算后的任一轮速度
超过 `MotionLimits` 时，调用会抛出 `ValueError`，不会把请求悄悄截断。
每次 `update()` 使用树莓派本机单调时间计算允许的最大轮速增量；时钟倒退会
被拒绝。`run_remote_motion()` 已在每轮循环自动调用它，手动采集应用不需要
另建定时器。其他直接调用方应以不超过 50 ms 的有界周期调用 `update()`；
即使轮速没有变化，控制器也会至少 20 Hz 重发当前目标以刷新固件看门狗。
若活动目标或实际下发值非零时两次更新相隔超过 200 ms，控制器不会把整段
停顿时间累计成一次大幅加速，也不会恢复停顿前目标；它先发送
`SOFT_BRAKE`，清零本地目标并抛出 `MotionControlTimingError`。正式比赛
`match_runtime` 捕获该异常、保留任务并继续消费停车 ACK，以当前决策恢复动作；
其它调用方自行选择恢复或退出。正式比赛捕获 `MotionStallError` 后停车等待
1 秒，再按当前反馈和路径尝试运动；仍堵转则重复停车及等待，不结束会话。
硬件急停解除仅由新的 `SYSTEM_STATUS` 证实，解除后必须重新软刹车同步；
停车 ACK 不会自行解除急停。健康状态与同步 ACK 恢复后解除链路暂停。
静止时的长间隔只会刷新零轮速，不误报活动控制故障。
远程手柄在死手仍开启时回中，执行器会调用 `drive(0, 0)` 设置零目标，再由
同一 `update()` 循环按线/角减速度上限逐级降低车体 twist 和左右轮命令；
不会直接发送柔和停车命令。死手关闭、命令过期、非法输入及退出
仍使用独立的柔和停车安全路径。

### 堵转保护

正式match还使用`collision.CollisionDetector`检测实际轮速指令与编码器速度的持续不一致，
包括微动和反转；输出`CollisionEvidence`，任务层负责短退/续作。
`observe()`同时接收`target_speeds_m_s`运动意图与`commanded_speeds_m_s`已下发斜坡值，
前者识别主动制动/显著变速并重开执行响应窗口，后者用于与编码器比较；不能用当前指令直接否决尚在响应旧目标的反馈。
轮速复用`WheelFeedbackWindow`，设备采样时间为微秒，接收及证据时间为主机单调ns。
不创建设备、线程或写盘；生产参数见[碰撞恢复配置](../config/README.md#碰撞检测与恢复)。
`MotionController.encoder_stall_guard_suspended`默认false；正式运行层在D2定时末段、碰撞短退，
或全部活动轮速由新检测覆盖时设true，暂停完全静止堵转保护并清空确认，避免旧保护抢先中断起步宽限。
低速仍由原保护负责。D2避免斜坡误触发，短退由独立固定截止退出；
恢复普通阶段后重新累计。详见[正式流程](../../../docs/正式流程设计.md#碰撞检测与短退续作)。
`RelativeActionController.resume_after_external_motion()`清除外部恢复前的到位/制动锁存，
保留原目标、起点及截止，使倒退后必须重新到达实际目标；不清除全局静止证据。

`MotionLimits` 的 `stall_guard_*` 参数启用后，控制器分别检查左右轮：当对应
编码器标记为有效、实际已下发轮速达到
`stall_guard_min_command_speed_m_s`，且连续
`stall_guard_timeout_ms` 内的编码器增量不超过
`stall_guard_stationary_encoder_delta_count` 时，控制器先发送 `SOFT_BRAKE`，
清零本地轮速目标，再抛出 `MotionStallError`。正式比赛 `match_runtime`
捕获后保留会话并等待 1 秒，随后根据最新有效反馈、当前任务和完整路径检查重试；
持续堵转时再次停车、等 1 秒重试。其它入口按自身运行契约处理。
编码器无效或命令低于监测阈值时不会据此判定堵转，因此该保护不能
替代 STM32/驱动板的硬件限流、保险丝和过温保护，也不能证明堵转电流安全。

运行配置使用 `motion.stall_guard`：

```yaml
stall_guard:
  enabled: true
  timeout_ms: 300
  min_command_speed_m_s: 0.02
  stationary_encoder_delta_count: 0
```

检测逻辑只在 `drain_messages()` 或等价的 UART 遥测消费路径收到
`ODOMETRY_IMU` 时运行；实时运动入口必须持续排空遥测。`timeout_ms` 是树莓派
收到遥测的单调时间窗口，不是 STM32 采样时间。实际电流和热保护仍需在硬件侧
测量与验收。

## 3. 直接设置左右轮速度

已经拥有左右轮目标的底层算法可以直接调用 `set_wheel_speeds()`：

```python
# 左轮 0.10 m/s、右轮 0.25 m/s，小车向左走弧线。
controller.set_wheel_speeds(
    left_m_s=0.10,
    right_m_s=0.25,
)
controller.update()
```

该方法不使用 `wheel_track_m` 做换算，但仍检查
`max_wheel_velocity_m_s`；控制器先按轮距和权重反解车体 twist，再与 `drive()` 共用
四项车体加减速度上限和 `update()`。上层一般应优先使用
`drive()`，避免多个模块各自实现差速公式。

轮级闭环需要独立斜坡时，可在同一个控制周期装配覆盖：

```python
controller.set_wheel_acceleration_limits(
    WheelAccelerationOverrides(
        left_acceleration_m_s2=0.5,
        left_deceleration_m_s2=0.5,
    )
)
```
该覆盖只改变主机侧目标轮速斜坡，不替代真车制动标定，也不能仅凭配置保证最终零误差。

## 4. 前进、后退和原地转向

便捷方法的参数都要求非负；方向由方法名决定：

```python
controller.forward(speed_m_s=0.15)
controller.backward(speed_m_s=0.10)

controller.turn_left(angular_velocity_rad_s=0.80)
controller.turn_right(angular_velocity_rad_s=0.80)
```

这些调用只设置新的目标，不等待动作完成，也不自行休眠。动作时长和
`update()` 控制周期由应用主循环决定。

## 5. 控制夹爪双舵机

夹爪使用二进制 `SET_GRIPPER`，线路单位为百分之一度，左右字段不能交换。
以下片段应放在前文已打开的 `with channel` 内：

```python
calibration = config.motion.gripper.build_calibration()
if calibration is None:
    raise RuntimeError("当前运行配置未启用夹爪机械标定")

# 直接角度 API 也只消费同一份车端标定，不另写开/闭常量。
controller.set_gripper_angles(
    left_angle_deg=calibration.open_left_angle_deg,
    right_angle_deg=calibration.open_right_angle_deg,
)
```

两个角度都必须是 `[0, 180]` 内有限 degree；越界、NaN 和 Infinity 会在
写 UART 前被拒绝。该 API 只设置显式双舵机角度，不提供硬编码的
`open_gripper()` / `close_gripper()`：机械连杆、舵机方向和装配零点会改变
开合标定，协议说明书示例不能当作所有车辆的通用闭合值。

夹爪位置由 STM32 锁存，和底盘运动目标具有不同安全语义。
`soft_brake()`、运动命令超时或断线停车不会自动改变夹爪角度，以免运输时
意外丢落；调用方退出前若确实需要释放，必须根据现场安全条件显式发送另一组
已标定角度。10 Hz `CarSystemStatus` 中的舵机字段是固件目标角度，不是舵机
物理位置反馈。
低层 `set_gripper_angles()` 仍忠实编码调用方给出的两个角度；角度和约束属于
远程夹爪执行器及其 `GripperCalibration`，不会暗中改变其他直接调用方。

## 6. 柔和停车和紧急停止

正常结束动作、远程死手关闭或命令超时时使用柔和停车：

```python
controller.soft_brake()
```

检测到必须立即制动的整车安全事件时发送固件急停：

```python
controller.emergency_stop()
```

`soft_brake()` 发送 `SOFT_BRAKE`，由固件按配置减速度降到零；
`emergency_stop()` 发送 `EMERGENCY_STOP`。协议不定义远程解除急停命令，
应用不得假设发送下一条速度命令就能解除急停。

## 7. 查询并处理电控回传

发送状态查询后，命令回复、100 Hz 定位遥测和 10 Hz 系统状态可能交错，不能假定下一帧
一定是查询回复：

```python
from rescue_vision.motion import (
    CarCommandReply,
    CarSystemStatus,
    OdometryImu,
    StartRequest,
)

controller.query_state()
message = controller.receive_message(timeout=0.5)

if isinstance(message, OdometryImu):
    print(
        message.received_timestamp_ns,
        message.sample_timestamp_us,
        message.left_encoder_count,
        message.right_encoder_count,
        message.gyro_z_rad_s,
    )
elif isinstance(message, CarSystemStatus):
    # 超时为 0 表示通信看门狗已删除；命令年龄不是启动门禁。
    # 队列/TX 状态仍需检查，rx_degraded 仅作诊断记录。
    print(
        message.watchdog_timeout_ms,
        message.protocol_ready,
        message.reply_queue_full,
        message.tx_degraded,
        message.rx_degraded,
        message.watchdog_armed,
        message.emergency_stop_latched,
        message.stop_reason.name.lower(),
    )
elif isinstance(message, CarCommandReply):
    print(
        message.command_sequence,
        message.command_type.name,
        message.result.name,
    )
elif isinstance(message, StartRequest):
    print("START_REQUEST", message.request_sequence, message.received_timestamp_ns)
```

实时循环应持续消费回传。只发送而不接收会使 UART 有界队列最终溢出：

```python
for message in controller.drain_messages():
    # 调用方可在这里分发定位遥测、系统状态和回复。
    print(message)
```

## 8. 装配远程调试执行器

远程执行复用同一个 `controller` 和同一命令有效期上限，不创建第二套规则：

```python
executor = config.motion.build_remote_executor(controller)
gripper_executor = config.motion.build_remote_gripper_executor(controller)
if executor is None:
    raise RuntimeError("必须在 runtime.yaml 中启用 motion")
if config.motion.gripper.enabled and gripper_executor is None:
    raise RuntimeError("夹爪配置已启用但执行器未完成装配")
```

`gripper_executor is None` 是正常的禁用语义；应用此时必须发布
`gripper_control=false`。不能在调用处补一组默认开闭角度。

应用已经取得一个通过 `RemoteMessageConnection.receive_control()` 接收的消息
时，可以执行单条远程运动指令。UART 必须保持打开；示例结束前显式停车：

```python
with channel:
    try:
        received = remote_connection.receive_control(timeout=0.1)
        outcome = executor.execute(received)
        print(
            outcome.command_id,
            outcome.result.value,
            outcome.deadline_timestamp_ns,
        )
    finally:
        executor.stop()
```

`execute()` 只接受 `control/debug/motion`、`application/json`、空 attributes
和 `TWIST`。线速度或角速度自身超限、非法或不支持的命令会先尝试柔和停车，
再抛出 `RemoteMotionError`。只有二者分别合法但差速合成超出单轮上限时，
执行器才会保持曲率同比缩放；`outcome.linear_velocity_m_s` 和
`outcome.angular_velocity_rad_s` 是实际采用值。

夹爪 topic 由独立执行器处理；以下片段继续假设 UART 已打开，且
`received_gripper` 来自同一远程连接：

```python
gripper_outcome = gripper_executor.execute(received_gripper)
print(
    gripper_outcome.command_id,
    gripper_outcome.result.value,
    gripper_outcome.open_pressed,
    gripper_outcome.close_pressed,
)
```

它只接受 `control/debug/gripper`、空 attributes 和 JSON v2。两个字段都
必须是 boolean：仅闭合为 `true` 时闭合，仅张开为 `true` 时张开；两者相同
（都松开或同时按下）时停止。单方向按下命令返回 `applied` 表示车端已接受
持续控制状态；停止命令返回
`stopped`，过期命令返回 `expired`。这些结果都不代表舵机有物理位置反馈。

接受命令后，应用循环必须以有界周期推进。以下片段承接前文
`gripper_executor`；手动采集入口使用 20 ms 轮询：

```python
timed_out_command_id = gripper_executor.check_timeout()
if timed_out_command_id is None:
    gripper_executor.update()
else:
    record_gripper_timeout(timed_out_command_id)
```

`update()` 从 `MotionController.gripper_target_angles_deg` 取得最近下发值或
STM32 遥测目标；若旧目标不满足新约束，会先投影到
`left + right = calibration.angle_sum_deg` 的有效线段，随后只推进左角并以
`right = calibration.angle_sum_deg - left` 重建每条远程 UART 指令。尚未收到
任何目标时安全等待，不猜测启动角度。非法 envelope、
按压状态或有效期会清除当前持续状态并抛出 `RemoteGripperError`。该执行器不会
自行改变底盘速度；应用把异常传播到 `run_remote_motion()` 时，外层仍会先走
统一停车路径。

跨模块应用可通过 `on_other_control` 把同一连接中的夹爪和采集命令分别交给
上述执行器与采集状态机，
通过 `on_cycle` 执行相机旁路工作，并在每个同步重操作之间再次服务运动期限
与轮速刷新；`on_motion_executed` 和
`on_motion_timeout` 用于发布车辆状态。这些钩子任一抛出异常都会进入同一
停车路径，不得在回调中执行无界等待。

## 9. 持续执行一个远程调试会话

应用层应使用 `run_remote_motion()` 持续收命令、检查有效期并排空 UART
回传。以下函数建立在前文的 `channel`、`controller` 和 `executor` 上：

```python
from collections.abc import Callable

from rescue_vision.communication import RemoteMessageConnection
from rescue_vision.motion import ParsedCarMessage, run_remote_motion


def run_debug_motion_session(
    remote_connection: RemoteMessageConnection,
    stop_requested: Callable[[], bool],
) -> None:
    def publish_or_record(message: ParsedCarMessage) -> None:
        # 这里接入车辆状态发布器或运动日志；不要阻塞 UART 排空。
        print(message)

    with channel:
        run_remote_motion(
            remote_connection,
            executor,
            stop_requested=stop_requested,
            on_car_message=publish_or_record,
            synchronization_timeout_s=config.motion.synchronization_timeout_s,
        )
```

这里的 `remote_connection` 必须已经启动，而且应用已经按电脑端协议发送首条
`observation/session/status`，并真实提供该状态声明的 video/vehicle
observation。`motion` 不重复实现这些发布器。完整 TCP 生命周期和消息发送
方式见 [`communication` README](../communication/README.md)。

该循环只应在 `remote.access_mode: debug_control` 的赛外受监督配置中运行。
比赛配置必须保持 `observe_only`；传输层会拒绝入站控制。

## 时间、故障与降级

手动采集应用会在 recording 有效期间创建 `ManualMotionLogWriter`，并把
运动/夹爪执行结果、运动/夹爪超时回调和 UART 回传写入同一单调时间轴。
调用方不应另建第二份运动日志；完整目录由
`rescue-vision-check-recording` 一并检查。直接使用 writer 时必须严格分开
启动、写入和关闭：

```python
from time import monotonic_ns

from rescue_vision.motion import ManualMotionLogWriter

motion_log = ManualMotionLogWriter(recording_directory / "motion.jsonl")
motion_log.start(timestamp_ns=monotonic_ns())
try:
    # outcome 来自前文 RemoteMotionExecutor.execute()。
    motion_log.record_motion(outcome)
    # gripper_outcome 来自前文 RemoteGripperExecutor.execute()。
    motion_log.record_gripper(gripper_outcome)
finally:
    motion_log.stop(timestamp_ns=monotonic_ns())
```

这里的 `recording_directory` 由上游 recording 会话产生；正式手动采集优先
直接运行 `rescue-vision-manual-capture`，由应用保证它和 session v4
`auxiliary_streams` 声明一致。脚本动作段和计划身份不由本 writer 猜测。

- `valid_for_ms` 从树莓派完成接收该消息的单调时间开始计算，不比较两台机器
  互不共享零点的 `issued_timestamp_ns`。
- 远程夹爪不受运动死手控制，但任一按下状态必须持续刷新；客户端松开时发送
  两个状态均为 `false` 的命令。到期、断线或调用 `stop()` 会停止后续角度推进并
  保留最近目标，不自动开爪或闭爪。
- 远程 twist 的 payload 和电脑端协议不变；四项车体加减速度以及夹爪机械端点/
  全行程时间来自车端运行配置
  运行配置，不由客户端逐条指定，避免绕过统一安全上限。
- 死手保持开启且 twist 回到零时，零目标和其他有效目标一样经过车体减速度
  限制；普通回中不发送 `SOFT_BRAKE`，只由周期轮速命令逐步降到零。
- 死手关闭、命令过期、非法 payload、未知控制模式和循环正常退出均进入柔和
  停车；`run_remote_motion()` 的 `SOFT_BRAKE` 应答超时会保持零速并重试，底层
  UART 异常、其他协议异常或回调异常仍会尝试停车并继续抛出原始异常。
- `drain_messages()` / `run_remote_motion()` 会持续排空 100 Hz 回传。COBS
  损坏、空帧、超长帧、CRC 错误、未知类型、错误方向、固定长度或枚举非法的
  帧均被丢弃，下一帧继续解析；它们不会被记录成伪业务消息或误判为命令成功。
- 当前 STM32 固件已删除通信看门狗。进程被强杀、树莓派掉电或 UART 物理断开时，
  Python 无法保证停车；只能在架空轮或有物理急停、人员全程监督的环境验证，
  不能把本模块的超时当作固件级失控保护。

真机还需核对实际左右轮正方向、实测轮距、轮速上限、急停锁存/恢复、断 UART
和杀进程行为。上述项目目前均为“未验证”。

### 抓取任务的连续静止证据

`StationaryMotionEvidence` 跨搜索、近场及恢复阶段保存编码器/IMU连续证据。
`diagnostic(now_ns)` 的 `stationary_reason` 区分 `encoder_motion`、`rotation`、
`sensor_invalid`、`sample_overrun_or_gyro_saturated`、`duplicate_or_reversed_device_sample`、
`host_sample_gap`、`device_sample_gap` 和 `telemetry_age_invalid`。
`continuous_stationary` 才表示当前连续静止；`first_sample` 仍不足以证明静止。
采集/遥测时刻统一为主机单调ns，设备us只用于采样连续性。零速命令不更新证据。

已建立静止后，连续最多两帧缺少 IMU 或任一编码器有效位的遥测暂存原起点。
各类缺失共用同一个两帧预算，交替失效不续期；仍检查有效轮的累计增量和有效 IMU
角速度，无效字段不作为运动或静止证据。期间 `stationary_reason=sensor_invalid_pending`，
`stationary_since()` / `capture_valid()` 关闭提交门。所有传感器恢复、累计值与原参考
一致且无运动后，沿用原起点和此前有效采集；第三帧仍缺失则清空。
设备时间戳相等的重复样本标记 `duplicate_sample_pending` 并保留起点，但不刷新
`latest` 的接收时间、不累计确认或无效帧数，正常新样本恢复后再提交。
持续重复超过既有 `max_gap_ns`（正式配置250ms）按遥测断档清空；设备时间倒退、
overrun、陀螺饱和及真实运动仍失效。暂缺期间或恢复样本中，有效传感器显示编码器
超容差或角速度达到退出门限时立即清空，不能恢复缺证区间的旧几何。
未建立静止时不能凭无效或重复样本建立起点。正常100Hz下两帧约20ms，按新设备样本计数。
诊断 `imu_invalid_samples` / `imu_invalid_limit` 已改为
`sensor_invalid_samples` / `sensor_invalid_limit=2`，日志消费方同步字段名；
`duplicate_pending` 区分重复样本等待，`stationary_retained_since_ms` 表示暂存原起点。
无需配置迁移；快控制/慢感知回归覆盖短暂缺证恢复后沿用原图开爪并前进，真机效果未验证。

`diagnostic(now_ns)` 同时输出 `stationary_reset_count` 和 `stationary_last_reset=(...)`。
计数只在已建立的静止起点实际被清空时增加；最近一次记录保留触发原因、原静止起点、
触发样本的接收ns/设备us、UART/遥测序号、前一设备时刻/遥测序号、主机和设备采样间隔、
当前/前一有效位、缺失有效位名称、编码器累计值及相对原静止参考的增量、角速度、
运动持续时间/样本数及对应门限。后续坏样本、`previous_sample_invalid`、
`continuity_recovered` 和恢复静止不会覆盖原始原因；下一次实际清空才替换最近记录。
当前 `stationary_reason` 与历史清空原因分别阅读：短暂 pending 或仅查询时遥测过期
可能暂时关闭采集门，但不一定实际清空起点，不会据此增加计数。

正式 `rescue-vision-match --config configs/runtime.match.yaml --log-dir logs` 的现有
进度/等待/超时诊断会携带这些字段，独立夹取入口复用同一诊断；无需新增配置。
领域模块只保留一份不可变样本记录，在既有日志输出时格式化，不逐遥测样本打印、
不增加线程或文件资源，不改变停稳门限和控制动作。日志只保留最近一次清空详情，
若两次输出之间多次清空，可由计数差识别，不等同于完整原始遥测录像。
软件回归覆盖恢复后原因保留及5/10 ms轮询、300/600 ms感知延迟、250/400 ms帧间隔；
实际运行日志和目标设备控制周期影响未验证，新增字段在下次进程启动后生效。

2010 小角转向修正：`RelativeActionController` 的转速同时考虑待发命令在遥测/执行延迟内
的转角和制动转角；过冲后的反向修正复用同一剩余角度曲线，不再全程固定为
`fine_angular_velocity_rad_s`。该字段仍是低速下限，目标航向容差、连续停稳条件和硬件
轮速加减速执行不变；真机耗时与反向超调需复测。

`RelativeActionProfile.stationary_confirm_time_s` 默认 0.03 s，按实际遥测采样时刻累积，重复控制轮询不能增加确认时长。完成仍要求几何误差与实测轮速、角速度合格；当前无效遥测、重复设备样本和真实运动仍拒绝完成。

2148 开场直线到位后的大航向误差修正，按 `heading_max_angular_velocity_rad_s` 上限和
角制动/指令延迟收速，不再把大转角也限制为 `fine_angular_velocity_rad_s`。
小误差保留该字段作为运动下限，完成仍要求真实停稳及目标航向容差。
正式 `runtime.match.yaml` 的下限改为 0.12 rad/s（轮距 0.235 m 对应约 14 mm/s），
实车转动死区、制动和航向误差未验证；[2148诊断](../../../docs/match2148流畅性诊断.md)。

## 2228 转向制动收尾

普通相对转向按标定后的逆时针正角速度预测停车航向，制动尾段保持零目标，
低速脉冲先覆盖一次命令刷新周期，在途修正至少等待配置的遥测/命令/执行延迟后才允许再次修正。
停稳反馈证实残差仍超界则立即补偿，完成继续要求原有持续静止证据和误差门限。
不改变 `begin()/update()` 入口、动作截止时间或硬件资源生命周期；
`RelativeActionFeedback.angular_velocity_rad_s` 与航向须使用相同的车体正方向，
正式 `MatchSequence.from_app_config()` 从现有 `motion.odometry.gyro_z_sign` 装配。
依据及真机验收边界见[2228 诊断](../../../docs/match2228运输与夹取诊断.md)。

## 张爪扫掠几何

`GripperKinematics.opening_sweep_distance_mm(point, left_relative_angle_deg=..., right_relative_angle_deg=...)`
给出机器人地面点 `GroundPoint` 到闭爪零位至目标开度的夹臂扫掠距离（mm），包含夹臂内部及尖端圆弧。
该纯几何接口不发送舵机指令；任务层结合配置物块实体半径判断张爪前是否需要后退，
生产装配见[近场抓取用法](../app/README.md)。真实夹臂形状与扫掠模型仍需现场验证。
