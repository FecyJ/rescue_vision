15:06 日志中的接近顿挫已修正安全区框擦边误排除，并在短暂缺 K0 时沿最近可靠场地点继续接近。
框重叠比例由运行配置控制，场地安全区与完整路径检查保留；软件回归已覆盖，真机平顺性未验证。
见[接近与安全区候选排除](src/rescue_vision/config/README.md#安全区框重叠比例)。重启运行进程生效。

近场黑色已按严格亮度分层识别：V≤35深黑保留染光，较亮黑面限制S≤80、V≤90；
黑色专用识别范围内收，并补齐尖端不可见时的支座阴影过滤。选取的22张近期阴影误报已消除，
旧批次黑块检出28/29，真机效果未验证。自定义近场profile有迁移，
见[严格黑色复核](docs/近场相机识别验收.md#2026-10-07-严格黑色与侧缘阴影)。

14:01 日志中的末块补夹绕圈已修复：一次 270° 扫描用完即运输，连续空载重选后同一黑块重现
也不重开盲扫；运输途中仍能接管新的合法补夹目标。不同速率软件回归通过，真机未验证；
见[补夹边界](docs/正式流程设计.md#补夹和运输边界)。配置与命令无迁移。

# 工创赛智能救援上位机视觉

23:30 日志末段的重复补夹旋转已补软件修复：空爪重选要求连续三张有效合爪后新帧，
单帧漏检保留载荷，重复轮询不计数；正在进行的补夹扫描、对准和收拢优先于空爪重选。
不同速率软件回归已覆盖，真机抓获与扫描耗时未验证；行为见[正式流程设计](docs/正式流程设计.md#补夹和运输边界)。

22:47 日志对应的运动顿挫已补短暂 IMU 缺样处理：在原有遥测年龄内保留行驶，
无效陀螺仪不参与积分，缺样期间用有效双轮速度补航向；停稳和抓取仍消费原始有效样本。
轮速现按40 ms持续刷新，单条ACK丢失不再阻塞后续目标；连续失联仍停车同步。
慢感知回归已通过，真实平顺性与轮里程航向误差未验证；见[运动衔接检查](docs/车辆运动衔接日志检查.md)。

正式抓取/补夹已取消张爪、合爪的固定行程等待：张爪与夹取前进同时下发，合爪即交接运输或补夹扫描，
近场载荷在运动中复核。安全区末段停稳对准后同周期闭爪并推进，取消合爪后的固定间隔。
舵机行程估计仅过滤合爪过程中的旧图，真实开合、带载推进与抓获效果未验证。

19:52日志对应的接近扭动已补软件修复：保留有效目标、按IMU惯性收转后再前进，
接近曲率保持双轮同向；短暂编码器有效位闪烁复用有界实际轮速，UART先消费回复再判超时。
不同速率软件回归已覆盖，真实流畅性、固件有效位来源和抓获效果未验证；
生产行为及反馈时间语义见[app说明](src/rescue_vision/app/README.md)。

相对动作减速度覆盖已修正：普通动作统一继承 motion 全局值，解团/D2 专用覆盖同步用于
规划和实际下发；旧 profile 减速度 YAML 字段需移除，见[配置迁移](src/rescue_vision/config/README.md)。
实物制动和带载响应未验证。

近距离左右物块与张爪扫掠相交时，抓取流程先闭爪后退、停稳复核再张爪；默认按实际几何计算距离，
也可配置固定距离。软件回归通过，真实避碰、制动及抓获效果未验证；见[配置说明](src/rescue_vision/config/README.md#张爪前避让)。

10月6日16:36日志中的入爪失败误释放已补软件修复：后续绿黑爪内载荷仅有遮挡、
轮廓不规则或接触计数不确定时，闭爪运输、暂停补夹并在运动中复核。
不同速率回归已覆盖实际运输推进和后续违规恢复；真机效果未验证。

10 月 3 日日志对应的近场转向已按剩余转角提前收速，复用现有相对动作制动曲线，
减少过冲后重复停稳等图；不同速率软件回归通过，真机收益未验证。
整体停顿来源与后续优化顺序见[运动衔接检查](docs/车辆运动衔接日志检查.md)。

2027 工创赛“智能救援”赛项的上位机视觉工程，目标平台为 Raspberry Pi 5、Hailo-8L 和 Camera Module 3 NoIR Wide。

正式比赛运行中控制超时和其它运行异常已改为保留当前任务并恢复轮询，编码器堵转停车后每隔 1 秒重试；
急停或关键控制状态缺失时暂停，硬件解除且反馈恢复后自动继续，规则终止停车后保持遥测会话。
恢复日志、边界和各入口用法见 [app 说明](src/rescue_vision/app/README.md#rescue-vision-match-使用方法)。
软件回归与真实 Pi/STM32 控制时延分开验收，修复后的真机恢复效果未验证。

当前已完成相机、标定与地面几何、严格配置、录制回放、数据集工具、离线评测、COBS/CRC16 UART 帧通道及 STM32 二进制协议树莓派端、直接 TCP 远程消息通道、差速与双舵机夹爪控制、受监督手动驾驶采集入口、YOLO Pose v3 六类三关键点解析与同帧分流、中心十字/安全区视觉定位消费、编码器/IMU 二维连续融合、连续场地图远程发布、目标跟踪、最小世界模型、规则状态机和正式流程。尚未完成正式 v3 模型资产、实测安全区地标、远场地面标定、完整区域/对手感知、现场接触/交付证据、固件失联看门狗闭环和整车比赛验收。这不是可直接参赛的完整程序。

## 快速上手

闭环直行与坐标点过冲回退已改为按剩余距离成比例给速度，默认增益 2.0 s⁻¹、
速度下限 0.03 m/s，仍受动作巡航/制动限制；软件回归通过，真机效果未验证。
参数见[过冲回退速度](src/rescue_vision/config/README.md#过冲回退速度)。

### 1. 安装

目标环境为 Raspberry Pi OS Trixie、Python 3.13；代码支持 Python 3.10 及以上。

```bash
sudo apt update
sudo apt install -y python3-venv python3-numpy python3-opencv \
  python3-picamera2

python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
```

HailoRT 与 ONNX Runtime 仅在创建真实 Hailo 后端时需要；PySerial 仅在创建真实 UART 通道时访问设备。开发机测试、标定和数据工具不依赖相应硬件。

### 2. 验证开发环境

```bash
python -m compileall -q src tests manual_tests
python -m pytest
```

`tests/` 不访问相机或 Hailo。需要相机、显示器、Hailo 或本地标定资产的检查在 [`manual_tests/`](manual_tests/README.md)。

双 CSI 相机由 YAML 的 `camera.csi_port` / `near_camera.csi_port` 选择物理接口；当前主相机接 CAM0、近场接 CAM1，详见[相机接口配置](src/rescue_vision/config/README.md#相机物理接口)。
近场相机已支持预览、原图采集，以及白挡板 OpenCV 四类外观/轮廓/夹爪端点观测和整批回放验收；正式 match 宽度抓取已接入近场包络终点和合爪复核，真机抓获及制动效果未验证。
观测模块使用原图 ROI、HSV、接缝分水岭及显式空爪参考，不需要近场内外参；主相机继续负责模型类别、搜索和路径几何。实拍结果及限制见[近场识别验收](docs/近场相机识别验收.md)。
已修正橙色侧/后缘投影导致的包络拒绝及抓取途中误夹判定，违规仅机械合爪后检查；[1740日志诊断](docs/match1740近场夹取诊断.md)。
近场入爪按至少60%可见主体占据判定，不再要求前缘或中心越界；闭合包络已按10月6日相机前移后的空爪图重绘内壁和挡板前缘，指定实拍不再误计前方黑块；[复核及参考图迁移](docs/近场相机识别验收.md#2026-10-06-相机前移后的包络复核)，真机效果未验证。
合爪后可靠近场载荷现按实际合法组合接管容量和目的分区，不因多夹合规绿黑或少夹而解团；接触未分离的后续绿黑组合保留数量未确认标志、暂停补夹并运输中复核，真机效果未验证。
近场半夹按同物块跨尖端边界、前后两侧轮廓面积各超过10%判断；尖端被物块遮挡时复用现有闭爪包络前端边界：合规则半开爪开环前进30 mm，不合规则半开爪开环后退30 mm；按固定时长单向运动，不做距离精调，停稳后闭爪复核；[2201遮挡诊断](docs/match2201半夹漏检诊断.md)，修复后真机动作与真实位移未验证。
2255半夹延后处理已补修复：闭爪后的对准/规划等待也检查，正常抓取合爪即交接运输，在运动中检查机械合爪后采集的近场图；补夹前按主相机K0和实体范围复核整个半开爪前进区域，避免顺带收进第二个橙色；[诊断](docs/match2255半夹时序诊断.md)，真机效果未验证。
职责、动作顺序与验收边界见[双相机抓取设计](docs/正式流程设计.md#近场相机抓取终点与复核)。
启动 `rescue-vision-match` 加 `--near-preview` 可显示近场检测轮廓和夹爪尖端，
可与主相机 `--local-preview`、近场原图采集同时使用；[参数与参考图用法](docs/近场相机识别验收.md#match-运行中显示近场检测)。

### 3. 选择当前工作

| 目的 | 从这里开始 |
| --- | --- |
| 双 CSI 原图与处理画面预览 | [双相机人工检查](manual_tests/README.md#双-csi-相机预览) |
| 单路近场目标与夹爪尖端预览 | [近场检测预览](docs/近场相机识别验收.md#近场单路检测预览) |
| 相机已经接好，准备采集数据 | [数据采集手册](docs/数据采集工具使用.md) |
| 采集棋盘、求内参或地面映射 | [标定说明](src/rescue_vision/calibration/README.md) |
| 标注或部署四类目标模型 | [Pose 模型约定](docs/Pose视觉模型约定.md) |
| 对接独立 PyQt/手柄采集客户端 | [电脑端通信协议交接](docs/电脑端通信协议.md) |
| 对接 STM32、编码器或 IMU | [树莓派与单片机通信协议 v3](docs/树莓派与单片机通信协议v3.md) |
| 开发新模块 | [项目结构](docs/项目结构.md) → [后续优先级](docs/后续优先级.md) |
| 理解比赛类别和安全规则 | [赛题约束与视觉需求](docs/赛题约束与视觉需求.md) |
| 实现和联调正式流程 | [正式流程设计](docs/正式流程设计.md) |
| 查看可复用但尚未接入的目标记忆模块 | [项目结构](docs/项目结构.md) |
| 查数据或评测 JSONL 格式 | [数据集与评测 schema](docs/数据集与评测.md) |
| 修改仓库 | [AGENTS.md](AGENTS.md) |

官方资料位于 `docs/命题文件/`。项目文档用于工程实现；冲突时以最新正式文件和现场通知为准。

## 当前模块

| 模块 | 状态 | 责任 |
| --- | --- | --- |
| [`camera`](src/rescue_vision/camera/README.md) | 已实现 | 真机最新帧、离线回放和有界异步记录 |
| [`calibration`](src/rescue_vision/calibration/README.md) | 已实现 | 棋盘/ChArUco 采集、三模型内参比较和固定机器人多位置地面映射 |
| [`geometry`](src/rescue_vision/geometry/README.md) | 已实现 | 去畸变、显式坐标类型、地面/三维点投影与 BEV 转换 |
| [`config`](src/rescue_vision/config/README.md) | 已实现 | 安全默认配置、静态场地、UART/远程/motion/夹爪机械标定/几何/模型和感知算法装配 |
| [`communication`](src/rescue_vision/communication/README.md) | 已实现基础设施 | COBS UART 帧、直接 TCP 远程消息、raw/perception/BEV 图传、轻量动态地图 JSON、运动/夹爪/采集严格 schema 和有界队列；正式流程观察发布器待真车验收 |
| [`motion`](src/rescue_vision/motion/README.md) | 已实现基础设施 | STM32 v3 固定二进制协议、序号安全同步、差速运动、持续扳机双舵机夹爪、独立线/角加减速度限制、NB 反馈式定距/定角动作和远程超时保护；真车制动/IMU标定待验收 |
| [`app`](src/rescue_vision/app/README.md) | 已实现受限初版 | 正式流程（含可配置开场和近场宽度抓取）、match_nb 相对开场变体、末端张爪推送—运输联调、受监督驾驶/采集、固定解团试验、像素居中抓取试验、独立绿黑多目标/单橙色近场收拢试验、编码器+IMU航位推算和不阻塞 observe_only 图传/`map/state` 位姿发布；真车门禁与正式比赛能力待验收 |
| [`data`](src/rescue_vision/data/README.md) | 已实现 | 记录检查、清单生成和按会话防泄漏划分 |
| [`evaluation`](src/rescue_vision/evaluation/README.md) | 已实现 | 分类、地面误差、时延和失败样例报告 |
| [`perception`](src/rescue_vision/perception/README.md) | 已实现基础设施 | v3 六类/[3,3] Hailo 解析、任务目标与场地特征同帧分流、ROI HSV、中心十字局部轴线精修、独立夹爪宽度估计和统一可视化；正式模型资产与现场性能待验证 |
| [`localization`](src/rescue_vision/localization/README.md) | 已实现融合基础 | 中心十字四向/位置观测、安全区身份与角点排列枚举、单帧去重、编码器/IMU EKF 与延迟纠偏；实测安全区地标和远场精度待验证 |
| [`tracking`](src/rescue_vision/tracking/README.md) | 已实现纯逻辑 | 时间关联、轨迹确认、短时遮挡、衰减和删除 |
| [`world`](src/rescue_vision/world/README.md) | 已实现纯逻辑 | 固定物理地图、红蓝任务区域派生、动态目标、危险状态、对手占据和不确定性 |
| [`mission`](src/rescue_vision/mission/README.md) | 已实现纯逻辑 | 首次/容量/伤员/危险规则、安全降级和抽象动作 |
| 定位至比赛应用主链路 | 受限初版 | 正式流程已接入跟踪、规则状态机、相对运动意图和 d1 安全区视觉纠偏；真实区域/接触证据、真车参数与整车验收待完成 |

各包常用 API、命令和实际对接示例见 [`src/rescue_vision/README.md`](src/rescue_vision/README.md)。

正式抓取链由 `MatchSequence.grasp_task` 保持跨搜索、接近、停稳、解团和再抓取的物理目标及总预算。
近场入爪超时后的闭爪退出已增加载荷检查，避免清空任务后带着橙色或绿黑继续抓其它类别；
软件回归已通过，真机未验证，见[1917/1924日志诊断](docs/match1917与1924跨类别抓取诊断.md)。
必要转向后已拆分物理停稳、停稳确认及首帧等待的有界预算；有效确认方案优先提交，
不再因之前的转向次数或旧观察时限退出。真机制动、零漂适应和抓获效果未验证。
正常抓取已取消对准、接近和近场交接的固定等待，首个有效确认方案返回即开爪；
正式配置的末段剩余距离速度增益从 2.0 提至 4.0，真实耗时和制动效果待真机复测。
偏侧目标已按实际开口覆盖判定可达，不再为爪尖精确贴边而额外旋转；每侧相对闭爪零位的
额外内收角由 `motion.gripper.max_inward_angle_deg` 配置，默认 5°，实际抓获与机械行程未验证。
稳定场景在后台一次完成抓取选组与必要恢复规划，首次合法帧直接计入确认，不再等待消费者锁组后追要第二张图。
启动结束后进入正常抓取搜索，首趟有合适单绿即可直接夹取；首趟现已按邻块 K0 与配置实体尺寸检查扫掠净空，避免仅中心在走廊外就放行，
证据及验证边界见[开局单绿净空诊断](docs/match开局单绿净空诊断.md)。必要解团先标记团内得分物块，
对准后按正式配置全程闭爪前进 0.4 m、后退 0.10 m，持续按采集位姿更新标记位置；退离后用新观测
接回标记目标的对准和夹取检查。补夹保留本趟容量、原扫描预算和物理失败记录，带载不开放解团。
1650 日志暴露的解团终点回退重启与动态诊断触发重复软刹车已修复；终点锁存、停稳等待有界，
制动期间持续零轮速心跳，实际制动距离和下位机响应仍待真机复测。
任务、稳定证据、延迟结果与失败退出的完整契约见[正式流程设计](docs/正式流程设计.md)。
1818 实机暴露的转向完成时间漂移、启动无航向纠偏和远场误交接已补软件修复；证据见[诊断记录](docs/match1818诊断与修复.md)，修复后真机效果待验证。
绿/黑近场抓取（含贪心补夹）按配置 K0 终点前进，近场可见主体达到60%闭合包络占据后制动，
真实停稳后合爪；底面外接半径仍参与需要实体范围的障碍净空检查，不延长必达行程。贪心补夹可用
`near_field_grasp.greedy_target_final_x_mm` 单独调节终点；真实抓获效果待真机复测。
1932 录屏审阅中发现的迟到规划中断活动抓取、爪内候选检查提前返航、证据失败封锁目标、
误夹解团重新要求双目标以及 D1 航位跳变拒绝视觉已补软件修复；扫描计时与目标尝试预算分离，
有效安全区视觉可纠正累积漂移。修复后真实分区投放、补夹获数与解团成功率仍待真机复测。
复核确认误夹后（含首轮单绿），释放并后退停稳后直接进入正前方释放区闭爪短解团，
不再插入搜索其他目标或近场抓取决策。安全规划可缩短前推行程，实际效果待真机验证。
2111 补夹反复换会话的问题已修复：明确不可抓立即重选，换目标不续期；
具体时间语义和诊断字段见[正式流程设计](docs/正式流程设计.md)。真机效果未验证。
2315软件回归覆盖快控制/慢感知及恢复后实际抓取推进；Pi/Hailo控制周期、真实抓获、危险类指标和整车验收仍未验证。
复核 `logs/match_20260925_1250.log` 的 240–270 s 后，普通流程已移除看见蓝色后的接近分支；
静态路径受阻不再写入物理抓取失败记忆，确认绿目标的短时空帧保留精细搜索速度，整圈无合法计划时
按完整路径返回场地中心 `(0,0)`，途中出现可执行目标即接管对应流程；无目标则到中心停稳后继续搜索。日志显示绿块当时被蓝色危险
路径阻挡且没有提交动作；软件回归通过，实车路径和抓取效果仍待验证。
正式 match、NB、CC 和策略运行配置已启用实验性门前路线：D1 单帧两角点视觉校准后，己方安全区门前出现
异类物块或蓝色目标时，车辆停稳并按载荷类别从 D1 前往门前定点，执行 900 mm 前进、600 mm
倒退，再以 D2 速度闭爪推入 200 mm；之后张爪并复用正常安全区倒车退出，计为一次运送。
红方按配置坐标运行，蓝方绕场地原点中心对称。路线及真实推入/倒车效果仍待真机验收；配置模板保持关闭。
夹爪短杠功能已删除：感知和预览不再生成短杠，运输途中不再因跨线触发张爪前进或后退。原主相机爪内固定区域和双橙框检查已删除，改由近场实际占据触发任务层误夹恢复。
2010 实拍的门前误释放、前端绿橙混夹和转向后黑块补夹关联已补软件修复，见[诊断记录](docs/match2010诊断与修复.md)；真机效果未验证。
2203 日志中的安全区颜色未确定却被运输过滤、校准失败无期限零速等待已修复；未确定颜色的模型框交给既有地标定位器消歧，失败等待有界并按反馈改变视野。证据见[诊断记录](docs/match2203安全区校准诊断.md)，真机效果未验证。
2246 最后一趟接受场地外视觉位置后反向走 D2 的缺陷已修复：最终安全区定位必须位于配置场地内，场内大漂移仍可纠正。证据见[运输诊断](docs/match2246安全区运输诊断.md)，真实投放与误夹蓝色来源未验证。
D1 无框、大角度单侧裁剪与失败恢复转向已统一使用 IMU 定角控制并提前制动，精细扫描保留 0.25 rad/s；避免大角度低速拖延和迟到图引起连续高速过冲。实际转向时延与制动未验证。

正式流程已补本趟夹取累计、夹爪内颜色误夹恢复（含黑线/彩色暗面区分及夹爪前端混夹识别）、完整bbox门禁、按画面位置选对侧两点、停稳单帧两角点校准及航位先验消歧（首帧等待与确认分开计时），
退区停稳后直接转向搜索；D1/D2 直线前的航向对准按实测角速度提前制动并等待真实停稳，
禁止高速旋转瞬时穿过容差带后直接前进；参数、日志诊断与真机未验证项见[正式流程设计](docs/正式流程设计.md)。
正式流程已补启动异常链落盘、失败阶段及 UART 底层原因诊断；启动阶段识别到底层
`SerialTimeoutException` 时会有界重开串口并重新同步，现场根因和恢复成功率仍待验证，
排查入口见 [app 说明](src/rescue_vision/app/README.md)。

另有独立的末端张爪推送—运输联调入口：车辆从 `FieldPoint(0,0)`、`+90°` 出发，直接搜索固定 `TRANSPORT` 走廊内的单个绿色 K0；它不会进入解团状态，按正式流程夹取并运输，只有末端推进时保持夹爪张开推入安全区再退出：

```bash
rescue-vision-grab-transport \
  --config configs/runtime.match.yaml \
  --supervised-physical-stop-ready \
  --local-preview \
  --log-dir logs
```

2201 实拍中红色安全区地毯误报橙色导致投放中断，已修正为到达 D2 后停止消费近场混夹、半夹及载荷检查，
直到倒车退区结束恢复搜索；软件回归覆盖慢感知下投放与退出推进，真机复测未验证。

D2 到安全区末段已改为按类别配置速度推进，按预计制动距离一次刹停；取消低速收拢和过冲反向修正，停稳后立即张爪倒车。软件回归已覆盖快控制/慢感知，真实制动距离与交付误差未验证。

## 核心数据流

主相机 ROI HSV 已裁减为每个模型物块只分割对应颜色，保留原掩码清理和夹爪几何；
四色占优配置及诊断已删除，迁移说明见[感知约定](src/rescue_vision/perception/README.md#主相机补充约定)。
完整双相机运行的端到端时延改善仍待真机复测。

抓取和解团的静止证据已支持连续最多两帧IMU/编码器无效容错，短暂重复采样保留起点
且不刷新遥测时间；正常新样本恢复且无运动后继续使用原区间；[契约与诊断](src/rescue_vision/motion/README.md#抓取任务的连续静止证据)。
软件已覆盖慢感知恢复后实际动作推进，真机效果未验证。

```text
FrameSource → CameraFrame → CameraModel → 去畸变帧
                                      ├─> TargetPoseDetector
                                      │          └─> TargetObservation
                                      │                     ↓
                                      │          MultiTargetTracker
                                      │                     ↓
                                      │          WorldModel / MissionStateMachine
                                      └─> 同一 YOLO Pose v3 的中心十字/安全区结果
                                                 └─> FieldFeatureDetectionResult
                                                              ↓
                                                    CenterCrossLocalizer
                                                              ↓
                                               CenterCrossPoseObservation
                                                              ↓
                                               OdometryImuFusion
                                                       ↓
                                             连续 FieldPose2D / 地图

RemoteMessageConnection → DebugMotionCommand → RemoteMotionExecutor
                                                ↓
                                      MotionController → UART

RemoteMessageConnection → DebugGripperCommand → RemoteGripperExecutor
                                                 ↓
                                      MotionController → UART

PerceptionFrameRenderer → RemotePerceptionPublisher → RemoteMessageConnection
                         （observe_only perception JPEG；独立低频旁路）

OdometryImu → OdometryImuFusion → FieldPose2D
             （树莓派先做温度零偏、交叉轴/比例和安装旋转校正；v3 地标新鲜且门禁满足时提交视觉纠偏）

FieldPose2D → RemoteLocalizationPublisher → observation/map/state
              （独立低频 JSON 旁路）

PerceptionSnapshot + capture-time pose history ──────→ MatchSequence
                                                       → 当前目标几何/动作意图 → MotionController

PerceptionSnapshot + near-field session request ──────→ bounded GraspPreparationWorker
                                                       → dynamic grasp plan/angles → MatchSequence
```

- 像素必须区分 `RawPixel` 与 `UndistortedPixel`；地面点使用 `GroundPoint`，单位 mm。
- `CameraModel` 是去畸变唯一权威；`GroundProjector` 是去畸变像素与机器人地面/三维投影的唯一权威。
- 实时路径只处理最新帧；录像、显示和日志使用有界旁路。
- 危险目标允许“证据不足/疑似危险”区分，不得用总体指标掩盖危险类漏检。
- 规则状态机只消费显式世界、接触、交付和安全证据；正式流程的几何门禁和 d1 视觉纠偏仍需真实接触、地标和现场验收。
- `scan_target_memory.py` 与 `field_target_cluster.py` 是可复用纯逻辑模块，当前不接入正式流程；正式 match 自己保留有界的采集时刻编码器/IMU 位姿历史用于延迟几何对齐，不做记忆目标接管。
- 场地特征观测契约只输出去畸变像素和可选机器人地面观测；检测实现不得在定位
  完成前伪造 `FieldPoint` 或直接修改世界模型。传统全图 OpenCV 场地检测与局部
  场界已删除；仅允许在模型 bbox 内进行中心十字轴线精修。
- v3 任务目标优先使用模型 K0 作为底面几何中心投影；K0 缺失或低置信时使用检测框底边中点作为地面锚点，保证四类目标仍可进入路径与抓取判断。旧 `TargetGroundGeometryEstimator` 不在 v3 主链路中。
- 原始录像、批量图片、标定临时输出、正式数据集和模型权重不提交 Git。

## 坐标系约定

以下定义是当前仓库的统一约定。图像尺寸一律写作 `(width, height)`；NumPy
数组形状一律为 `(height, width, channels)`。任何跨模块传递的点都应使用带
坐标语义的类型，不能把没有说明坐标系的 `(u, v)` 或 `(x, y)` 当作通用点。

### 公共坐标类型

| 类型/坐标系 | 原点与轴方向 | 单位 | 主要用途 |
| --- | --- | --- | --- |
| `RawPixel(u, v)` 原始像素系 | 原始畸变图左上角为原点；`u` 向右增大，`v` 向下增大 | 像素 | 相机原始帧、地面标定采点输入；不能直接用于地面投影 |
| `UndistortedPixel(u, v)` 去畸变像素系 | 全尺寸 `new_K` 去畸变图左上角为原点；`u` 向右增大，`v` 向下增大 | 像素 | 检测框、K0、场地特征和 `GroundProjector` 的图像侧输入；不裁剪、不改变尺寸 |
| `RobotPoint3D(x, y, z)` 机器人三维系 | 原点为两驱动轮接地点连线的中点；`x` 向前，`y` 向左，`z` 向上 | mm | 完整外参下的离地目标、相机射线与已知高度平面求交 |
| `GroundPoint(x, y)` 机器人地面系 | `RobotPoint3D` 的 `z = 0` 平面，原点仍为两驱动轮接地点中点；`x` 向前，`y` 向左 | mm | K0 接触点、目标地面几何、地面特征和局部跟踪；这是机器人相对坐标，不是场地全局坐标 |
| `BevPixel(u, v)` 鸟瞰图像素系 | BEV 图左上角为原点；`u` 向右，`v` 向下；图像上方是机器人前方，左侧是机器人左方 | 像素 | 按 `BevConfig` 从机器人地面系生成的局部鸟瞰图 |
| `FieldPoint(x, y)` 场地全局系 | 原点为场地中心十字点划线交点；`x` 沿水平点划线向右，`y` 沿竖直点划线指向红色安全区 | mm | 定位后的机器人/目标位置、静态区域和对手占据多边形 |
| `MapPixel(u, v)` 电脑端场地图像素系 | 电脑端固化底图左上角为原点；`u` 向右，`v` 向下 | 像素 | 电脑端绘制 `MapStateObservation` 的 FieldPoint 动态覆盖 |

标定内部还使用 OpenCV 相机三维系：原点在相机光心，`x` 向图像右方、`y`
向图像下方、`z` 沿光轴向前，单位 mm。它没有单独的公共点类型，只出现在
地面标定的物理外参与诊断中，变换约定为
`p_camera = R_robot_to_camera @ p_robot + t_robot_to_camera`。
`CameraModel` 的 `K`/`new_K` 是内参矩阵，不代表又增加了一套像素坐标轴。

### 映射关系

```text
RawPixel
    │ CameraModel.undistort
    ▼
UndistortedPixel ── GroundProjector（z=0）──↔ GroundPoint ──↔ BevPixel
    │
    ├─ 已知 z + 完整物理外参 ──↔ RobotPoint3D
    │
    └─ Hailo letterbox（内部临时）↔ 模型输入像素

GroundPoint ── 中心十字绝对观测 + 编码器/IMU 连续融合 ──> FieldPoint ──↔ MapPixel
```

- `CameraModel` 是 `RawPixel → UndistortedPixel` 的唯一实现；`GroundProjector`
  是去畸变像素与机器人地面/三维投影以及地面与 BEV 转换的唯一实现。
- `pixel_to_ground()` 只表示与机器人地面 `z=0` 的交点。目标顶部、围栏顶部等
  离地点必须在已知高度时使用完整外参求 `RobotPoint3D`，不能强行使用地面单应性。
- BEV 的范围和分辨率来自 `BevConfig`。对 `GroundPoint(x, y)`，当前实现的
  像素映射为 `u_bev = (y_max - y) / mm_per_pixel`、
  `v_bev = (x_max - x) / mm_per_pixel`；因此 BEV 左上角对应
  `(x_max, y_max)`，不是机器人坐标原点。
- `FieldPoint` 的零点和方向固定对应官方《规则讲解》场地图（第 37 页）：中心
  十字点划线交点为原点，`+x` 沿水平点划线向右，`+y` 沿竖直点划线指向红色
  安全区；红蓝方抽签不改变这个物理坐标方向。
- `FieldPoint` 与 `GroundPoint` 不能直接互换。中心十字没有唯一位姿且连续
  融合没有有效绝对锚点时，世界模型保留缺失的 `FieldPoint`，不能把机器人局部地面点
  伪装成场地全局点。

### 内部和显示侧的局部像素

- Hailo Pose 先把去畸变全尺寸图等比例缩放并居中填充为模型输入尺寸。模型
  输出的框和 K0 会由 `LetterboxTransform` 反变换回
  `UndistortedPixel`；模型输入像素只在推理后端内部存在，不能作为观测输出。
- `UndistortedBoundingBox.x_min/y_min/x_max/y_max` 仍是全尺寸
  `UndistortedPixel` 的水平矩形边界，其中 `x` 对应 `u`、`y` 对应 `v`。
  `RoiColorSegmentation.mask` 则是该框左上角为原点的局部数组，访问顺序为
  `mask[v_roi, u_roi]`，前景为 `255`、背景为 `0`；映射回整图时使用
  `u = x_min + u_roi`、`v = y_min + v_roi`。
- 通信中的 raw/perception JPEG 使用 `raw_pixel` 或 `undistorted_pixel` 标记，
  后者必须携带匹配的 `calibration_id`；两种图像都遵循左上原点、`u` 右、`v`
  下。BEV JPEG 使用 `bev_pixel` 并携带机器人地面范围和 `mm_per_pixel`；
  它不是定位后的场地图。电脑端静态底图使用 `MapPixel` 并在本地映射
  `FieldPoint`；车端不再发送场地图 PNG：

  ```text
  u_map = (x - field_min_x_mm) / (field_max_x_mm - field_min_x_mm) * (width - 1)
  v_map = (field_max_y_mm - y) / (field_max_y_mm - field_min_y_mm) * (height - 1)
  ```

完整类定义和投影 API 见 [`geometry` README](src/rescue_vision/geometry/README.md)；
标定、Pose 标注和场地图通信的专项约束分别见
[`calibration` README](src/rescue_vision/calibration/README.md)、
[`Pose视觉模型约定`](docs/Pose视觉模型约定.md) 和
[`电脑端通信协议`](docs/电脑端通信协议.md)。

## 命令行工具

| 命令 | 用途 |
| --- | --- |
| `rescue-vision-record` | 录制可回放相机会话 |
| `rescue-vision-check-recording` | 检查单次采集的完整性、帧率、丢帧和元数据 |
| `rescue-vision-manifest` | 记录目录转严格数据清单 |
| `rescue-vision-manual-capture` | 受监督手动驾驶与车载运动采集 |
| `rescue-vision-cluster-breakup` | 固定出发姿态的受监督解团与绿色扫描试验 |
| `rescue-vision-green-grab` | 识别绿色物资、开夹爪像素居中接近并合爪的简化试验入口 |
| `rescue-vision-gripper-width` | 自动选择 1～3 个绿黑物资或单个橙色目标，对准、按几何收拢并合爪保持；不掉头 |
| `rescue-vision-motion-sequence` | TUI 输入 `a1 a2`，通过 `--distance-m` 配置距离并自动计算速度；默认前进 1.5 m |
| `rescue-vision-teach-replay` | 记录手推过程的编码器/IMU JSONL，并立即或以后受监督回放轮轨迹 |
| `rescue-vision-match` | 正式流程入口；硬件和首帧预检完成后等待 Enter 瞬时放行，支持 `--start-area 1/2/3/4`（位姿读取 YAML）、`--team-color red/blue`、本地图像预览、observe-only perception JPEG、D2 遥测和按时间命名的流程日志 |
| `rescue-vision-match-cc` | CC 独立流程入口；使用 `configs/runtime.cc.yaml`，执行稳健解团、单块分级搜索和正式安全区运输 |
| `rescue-vision-match-nb` | 当前正式流程的开场变体；从起点按 `match.nb_opening_actions` 配置的转角/轮级转向/直行序列执行，随后复用正式流程 |
| `python -m rescue_vision.app.match_strategy` | 蓝色优先策略变体入口（尚无 console script）；使用 `configs/runtime.strategy.yaml`，启动两段冲刺后只搜蓝色危险物块，能直接夹取则单块转运、否则对全蓝团解团，两趟分别放到对面安全区左右 D2 点，随后翻转进正式流程复用绿块搜索 |
| `rescue-vision-grab-transport` | 末端张爪推送—运输联调入口；从场地 `(0,0,+90°)` 直接搜索绿色物资，按正式流程夹取运输，末端保持张开推入并退出，不执行解团 |
| `rescue-vision-split` | 按 `recording_id` 整组划分 |
| `rescue-vision-evaluate` | 生成离线评测报告 |

正式流程可通过命令行 `--capture-dataset` 启用非阻塞模型预标注采集，按采集时刻实测线/角速度筛选，输出同目录同名 JPEG 与 X-AnyLabeling JSON；`--capture-near-dataset` 单独启用近场原图 JPEG 采集，两路可同时开启。默认均关闭，真机效果待验证。

采集命令与现场步骤统一见[数据采集手册](docs/数据采集工具使用.md)，格式定义见[数据集与评测 schema](docs/数据集与评测.md)。`examples/` 仅是合成格式夹具，不能作为实拍或性能证据。

1924日志中安全区校准反复恢复的点对选择已优化：首帧可改用同框内几何成立的另一组角点，现按配置首个有效帧即可完成校准；真机时延改善未验证。

安全区校准整次尝试已限制为 6 s，连续失败后保持载荷并反馈倒车换位，实际完成后重新校准；完整框已可见时减少回正往返。不同速率软件回归已覆盖，IMU 有效位间歇丢失的固件来源和真机换位/校准耗时未验证。

2056 实拍的相接双橙误计单个已补接触分割和单橙入爪检查；运输中仅数量未解不触发释放；[诊断](docs/match2056双橙与安全区等待诊断.md)，真机效果未验证。

2056 安全区标定改为首个有效帧的两角点即可推进，正式停稳确认缩短到 30 ms；失败后一次倒退仍无解则改变视角，避免连续重复倒退。实车时延未验证。

2135 日志中正确夹取橙色后反复释放已修正：仅数量/轮廓质量不确定保留闭爪运输，明确额外物块或危险仍触发恢复；[诊断](docs/match2135橙色误释放诊断.md)，真机效果未验证。
1003 2255 日志中的入爪超时复核分支已补齐同一单橙处理：不因数量/质量未确认而开爪短解团，
慢感知软件回归通过，真机未验证；[流程约定](docs/正式流程设计.md#近场相机抓取终点与复核)。

2148 实拍的长期换位等待已补软件修复：无路时继续观察扫描，已有边缘重叠可向净空方向退离，
新目标仍能接管；[流畅性诊断](docs/match2148流畅性诊断.md)。三分钟实物清场未验证。

2148 连贯动作优化还包括刹车尾段与观察分别计时、大航向误差按制动曲线修正，
以及 UART 队列满时丢旧保新继续接收。新代码需在下次进程启动时生效，真机收益未验证。

## 2228 现场回归修复

已修复取块后 D1 转向收尾的延迟正反修正循环，以及黑色夹取偏置超过舵机
极限导致的同组重选循环。软件回归已推进到非零动作；真机复测未验证，
依据与验收边界见[2228 诊断](docs/match2228运输与夹取诊断.md)。

2201 实拍对应的单绿 HSV 包络过宽已修正：每个绿块以底面 K0 将左右各限制在32 mm内，
保留较窄实测边界，组合按逐成员位置合并；背景颜色不参与边界选择。
保存照片离线回放和不同速率软件回归已通过，实车抓获与K0误差未验证；
接口及生产用法见[单绿横向包络修正](src/rescue_vision/perception/README.md#单绿横向包络修正)。

抓取失败区域匹配半径已固定为 40 mm，避免连带排除约 52 mm 外的邻块；语义见[正式流程设计](docs/正式流程设计.md#抓取任务与动作顺序)。不同速率软件重选回归已通过，真机效果未验证。

17:02 / 17:09 实拍对应的夹臂根部阴影已按机构切口及轮廓几何过滤；保存照片离线回放与
左右阴影/真实黑块软件回归通过。触发误释放的第344帧未保存，真机效果未验证；
见[近场阴影复核](docs/近场相机识别验收.md#2026-10-06-1702--1709-夹臂根部阴影)。

17:09 误夹释放后倒车路线越界已增加按几何超出量前移再倒车的恢复动作；
不同速率软件回归覆盖实际前移、停稳及剩余倒车推进，真机避碰、位移和制动未验证。
见[误夹倒车边界恢复](docs/正式流程设计.md#误夹倒车边界恢复)。

误夹诊断可用 `--record-misgrasp` 开启：每次触发恢复保存近场原图、红色轮廓标记图及证据 JSON，
日志关联判定帧、原因和文件路径；默认关闭。用法和旁路限制见[app 说明](src/rescue_vision/app/README.md)。
软件回归覆盖同帧留证、慢感知和写盘失败，真机写盘性能及标记效果未验证。
