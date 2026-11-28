主路 HSV 清理在形态学之后只标记前景包围框内的连通域，面积过滤按原检测 ROI 计算。
近场夹臂阈值与轮廓裁切检查使用有效局部区域，接缝分割复用种子腐蚀结果。
本机同帧等价验证与双路延迟见[正式 VPI 和有载后处理](../../../docs/match感知耗时诊断.md#2026-11-18-正式接入-vpi-与有载后处理优化)。

远场分项检测预览由 `far_camera_preview.FarCameraProcessor` 复用 `CameraModel`、
正式 `TargetPoseDetector` 与 `render_target_observations()`，不另建坐标或类别解释。
`on_result(FarDetectionSample)` 在绘图前交付同一原图/去畸变图、检测与分类别诊断；
帧号/采集时间保持不变，结果时间分列，`settings_id` 绑定当前相机/ISP/模型设置。
`detection_quality()` 只统计数量、置信度和有效关键点，危险类单列，不生成无真值准确率或自动优化分数。
回调只供外层接收诊断并调度后续工作，不在此层改变相机设置、重启Argus或修改任务状态。
入口、资源生命周期与JSONL契约见[远场检测预览](../../../manual_tests/README.md#远场去畸变与检测预览)。

绿/蓝接触团的分割种子面积及厚度按既有单绿参考尺度封顶，避免团越大越无法分割；
紧凑凹口轮廓分割失败时发布 `instances_resolved=False`，由任务层估计未解部分面积，不能冒充单块。
820×616 raw_pixel、参考面积和采集/发布时间契约不变；真机时延未验证。

近场检测现缓存固定ROI、边界及闭合包络，只在实际颜色/黑色像素范围加完整算子余量后处理。
黑色椭圆开运算用同一离散椭圆的矩形并集精确计算，每个物块局部掩码复用于入爪及半夹判定。
当前直接消费820×616原图，删除独立处理宽度及缩放；近场RawPixel和面积均使用原生像素单位。
迁移、固定PNG参考及单位变化见[820×616原图](../../../docs/近场相机识别验收.md#2026-10-17-统一820616原图)。
Pi 5实拍逐项一致性与双路静态时延见[近场耗时复核](../../../docs/近场相机识别验收.md#2026-10-16-近场检测计算与双路延迟优化)；运动中完整流程时延未验证。

主相机HSV范围已按2026-10-15固定快门实拍调整；仅影响模型指定颜色的ROI几何，
模型类别、K0、时间与资源生命周期契约不变。参数、回放和局限见[远场HSV标定](../../../docs/远场相机HSV标定.md)。

近场固定1/500秒曝光后的HSV已按20:40实拍调整：绿/橙/蓝放宽暗面，黑色收紧深黑与
暗实体分层，较亮三角黑块仍可检出。参数只由 `configs/near_camera.white_board.yaml` 提供，
主相机模型类别与几何标定保持当前值；当前远场HSV见[远场标定](../../../docs/远场相机HSV标定.md)。重启感知进程生效，资源、RawPixel与采集/发布ns契约不变。
实拍回放及剩余误报/漏检见[固定快门HSV复核](../../../docs/近场相机识别验收.md#2026-10-13-固定1500秒后的hsv复核)。

# `perception`：YOLO Pose v3 统一感知

默认消费全尺寸去畸变帧；正式match另可选择原图推理，观测仍转换到同一去畸变画布。
一次 TensorRT 推理同时输出四类任务目标、中心十字和
安全区。模型接口固定为 6 类、`kpt_shape: [3,3]`；旧四类 `[1,3]` 资产会被
拒绝。详细标注和部署约定见 [`docs/Pose视觉模型约定.md`](../../../docs/Pose视觉模型约定.md)。

上述输入约定适用于当前主相机链路。正式 match 宽度抓取终点/复核使用 `raw_pixel`
原图和 OpenCV，不加载近场内外参或 TensorRT，不产生地面点。`near_camera.py` 已实现
白挡板四类外观/可见轮廓/夹爪端点观测；包络终点与复核已由正式 match 消费，真机未验证。
算法、颜色证据与模型类别的边界统一见
[正式流程设计](../../../docs/正式流程设计.md#近场相机抓取终点与复核)。

## 公共入口

近场入口的完整资源与坐标契约见下节；本节其余入口仍属于主相机链路。

| 入口 | 作用 |
| --- | --- |
| `NearCameraDetector` / `NearCameraObservation` | 独立近场原图 CPU 外观与端点证据，不覆盖主相机模型标签 |
| `opponent_remote.RemoteOpponent` / `OpponentObservation` | 注入现有 `CameraModel`，后台上传同一主相机帧；返回有期限、带原帧号/采集与发布时间的去畸变像素候选 |
| `TensorRTYolo26PoseBackend` | TensorRT 引擎、CUDA 缓冲、三关键点反 letterbox |
| `PoseKeypoint` / `ModelDetection` | 后端固定三槽位输出 |
| `TargetPoseDetector` | 六类分流、按模型类别提取 HSV 几何、地面投影和场地特征构造 |
| `PoseDetectionResult` | 同帧 `observations` 与 `field_features` |
| `TargetObservation` | 四类目标框、底面中心 K0、可选 `GroundPoint`、质量及近侧围栏紫色证据 |
| `FieldFeatureDetectionResult` | 同帧中心十字和安全区集合 |
| `CenterCrossObservation` | bbox、K0、可选局部双轴精修 |
| `SafeZoneObservation` | bbox、K0、图像左 K1、图像右 K2及身份状态 |
| `PerceptionFrameRenderer` / `PerceptionSnapshot` | 丢旧保新的后台推理、先发布结构化快照，再由可选旁路生成叠加图；提供统一新鲜度判断和阶段时延 |
| `GripperWidthEstimatorConfig` / `estimate_gripper_width` | 对满足中心 `y` 门限的目标，将颜色掩码投影到地面并估计横向宽度 |
| `average_gripper_width_measurements` | 忽略目标丢失帧，对连续采样窗口内的有效宽度做平均 |

## 电脑端对方车辆检测

电脑端对方车辆接入使用 `from rescue_vision.perception.opponent_remote import RemoteOpponent`。
启动前传入 `config.opponent_remote`、`calibration_path=config.geometry.intrinsics_path` 与已校验的
`camera_model`；`start()` 后调用 `submit(camera_frame)` 只借用不可变BGR引用，
原图设置 `rectified=False`。已有去畸变JPEG可用 `submit_jpeg()` 跳过编码。
`poll()` 无网络等待，可用结果在 `state.observation`，失效返回未知且无观测；结果和互证信息只读。
候选 bbox 使用 `UndistortedBoundingBox`，画布为 `observation.image_size`，不是模型640方图或地面点。
`captured_timestamp_ns` / `published_timestamp_ns` 均为车端单调ns，采集时间不会因回传被改写。
正式装配在构造时传 `reconnect=False`，连接失败后工作线程退出，`poll().disabled` 表示本场停用；人工联调默认重连。
退出先 `request_stop()`，控制循环结束后 `join(timeout=...)`，返回是否已回收。
正式装配、完整契约与验收以[远程连接](../../../docs/对方车辆远程连接.md#本仓库的正式接入)为准。

`opponent_visualization.OpponentPreviewFrames(upload_width=..., max_age_ms=...)` 供人工预览使用，
`submit(rectified_frame)` 保留最多16张按上传宽度缩小的图像；`render(state, now_ns)` 返回独立BGR显示副本。
仅原相机帧号、采集时间及上传尺寸匹配时叠加候选框，不匹配/过期/断线则隐藏框并说明原因。
采集/发布时间保持车端单调ns，像素画布与 `OpponentObservation.image_size` 一致。
此对象不访问硬件或GUI，调用方在预览线程使用；窗口由人工脚本显式关闭。
持续预览命令见[远程检测验收](../../../manual_tests/README.md#电脑端对方车辆检测接入未验证)。

## 近场原图观测

2026-10-21起，已分离黑绿计数占据使用profile的 `supply_min_count_overlap_fraction`（当前0.50），
`NearTargetEvidence.inside_supply_count_region` 发布该几何证据；`inside_closed_gripper` 和 `inside_closure`
仍按完整入爪比例0.90产生。原图轮廓、RawPixel、采集/发布时间和设备资源归属不变。
任务层只对已分离实例使用计数占据，其余仍估包络内面积；迁移与用法见[面积计数](../config/README.md#近场物资面积计数)。

```python
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config, load_near_camera_empty_reference
from rescue_vision.perception.near_camera import NearCameraDetector

profile = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
empty_frame = load_near_camera_empty_reference(profile.empty_reference_path)
detector = NearCameraDetector(profile, camera_id="near", empty_reference=empty_frame)
observation = detector.detect(near_frame)
```

`empty_frame` 是同安装、同尺寸的已审阅空爪 `CameraFrame`，由调用方在启动装配时加载。
当前安装没有已审阅的空爪照片，profile 显式设为 `empty_reference_path: null`，不使用旧安装3148参考。
提供同安装参考时，相对路径以 profile 目录为基准；检测器本身不读文件。
不能把未知第一帧或载物帧自动当作空爪；参考过滤后仍存在少量机构阴影误报。
参考固定保存，不在线更新；加载后每帧在机构根部及固定机身切口的阴影邻域排除相似暗面/投影，
不依赖尖端实测、开度或遮挡。白挡板可见时归一化亮度，被载荷遮住时按参考原亮度比较；
新出现的更暗黑色实体仍保留。`body_reference_used` 记录应用参考的帧。
自定义profile的面积参数迁移见[面积计数](../config/README.md#近场物资面积计数)。
检测器发布单块参考面积及 `supply_count_round_up_fraction`；计数权威为任务层 `NearCargo`。
绿／黑已分离且入爪的实例直接计数，剩余未解部分才估计面积；单位和采集时间不变。

输入必须是 profile 所定的 820×616 uint8 BGR 原图。HSV 模式在原尺寸直接转换，
模型模式缩放至 384×288 推理，再将类别图和接缝概率映回原图并拆分实例。
两者均检查原图尺寸与坐标系，共用 HSV 夹臂端点测量和爪口占据计算。
两者发布同帧的 `NearCameraObservation.safe_zone_border_visible`。
近场 profile 的 `safe_zone_border_hsv_range` 和 `safe_zone_border_min_fraction` 指定
原图 HSV 区间和整图占比，旧 profile 省略时使用默认值。
任务层按此字段暂停近场触发动作，四类目标与原采集/发布时间继续发布。
[正式流程](../../../docs/正式流程设计.md#近场爪内误夹检查)
两种模式也在同一原图发布 `NearCameraObservation.start_zone_purple_fraction`。
达到设定门限时返回闭爪内包络有效像素中的洋红地面比例，低于门限时返回 `None`。
正式 match 用于归位后重新出发，阈值和使用条件见[放回出发区后继续比赛](../../../docs/正式流程设计.md#放回出发区后继续比赛)。
正式 match 和双路回放使用同一[运行配置](../config/README.md#正式-match-近场检测模式)。
所有轮廓、可见轮廓中心、旋转框及端点直接使用该原图的 `RawPixel`，不是目标底面 K0，也不能
直接换算行驶深度或 mm。`appearance_class` 只表达这一路的颜色/形状证据，不修改
主相机模型任务标签。`instances_resolved=False` 表示未可靠解开接触实体或上沿残片形状不完整；部分遮挡和
ROI 截断另有质量标记，`confidence` 是未标定的几何支持分数，不能解释为正确率。
`NearCameraObservation.present_classes` 返回本帧所有已接受外观类别，`danger_present` 表示其中有蓝色，
不要求蓝色数量已解或已进入爪内。任务层另按闭合包络判定载荷，不把爪外危险冒充已夹入。
观测另发布profile中的 `blue_min_closed_overlap_fraction` / `orange_min_closed_overlap_fraction`，
任务层据此过滤爪外蓝/橙的微小投影擦边，默认均为0.05；
原始轮廓及整图类别继续保留，检测器不删除这类目标。自定义profile新增橙色字段后重启。参数与生产装配见[蓝色误夹占据范围](../config/README.md#近场蓝色误夹占据范围)。
`NearTargetEvidence.component_id` 是本帧分割前的颜色连通组件编号，不是跨帧目标ID；
同一组件的分割结果共用编号，仅供追溯，不参与数量计算；手工构造观测可留 `None`。
夹爪端点定义为深色内侧端面的远端内角；不可见、弱边缘或颜色遮挡时返回 `None` 并列明原因。

观测保留输入 `frame_sequence`、`captured_timestamp_ns`，另记录处理完成的
`published_timestamp_ns` 和整帧检测耗时 `processing_ms`，HSV 参考帧号/采集时间单列，不改写当前帧年龄。
历史图回放的采集时刻不属于本次启动的单调时钟，不能据此报告实时端到端年龄。
模块不打开设备、窗口或串口，不产生动作，不拥有工作线程。调用方复用近场 `FrameSource`，
在独立最新帧工作循环里调用并先发布结果；`render_near_camera_observation()` 是返回图像副本的
显示旁路。相机生命周期由调用方 `try/finally` 负责，人工预览复用现有双 CSI 入口的单槽缓冲和清理。

近场三色当前范围按七批采集放宽S/V和色相余量，黑色HSV及专用几何保持当前严格值；
同帧颜色范围来自已有profile，raw_pixel、采集/发布单调ns、形状与计数质量语义保持。
自定义profile同步三色值，重启生效；当前权威范围和照片回放见[多批HSV校准](../../../docs/近场相机识别验收.md#2026-10-08-多批近场hsv范围)。

近场橙色色相下限按23:39实拍由8改为6，避免H=6～7可见面被挖空后形成伪接触/双橙。
S/V、其他类别、真实接缝分割和模型标签保持；新增 `orange_min_rect_fill=0.50`，
未裁剪轮廓至少占旋转框一半，排除绿块间红背景缺口，ROI裁剪残片保留。
自定义profile同步颜色下限并新增该填充字段，范围(0,1)，严格读取不自动迁移。
证据与回放边界见[单橙误分割](../../../docs/近场相机识别验收.md#2026-10-07-2339-单橙误分割与重夹复核)，重启生效。

当前生产 profile 只验收过[白挡板同批原图](../../../docs/近场相机识别验收.md)，
不自动适配分辨率、相机换位或机械改装；match 已消费该观测，物理抓获与制动仍须现场验收。

## 主相机补充约定

`TargetPoseDetector(..., main_gripper_exclusion_polygon_normalized=...)` 在 HSV/地面投影前
过滤四类任务框中心落入固定爪内多边形的检测，空元组关闭；不按 K0 距离或框相交面积过滤。
顶点是全尺寸 `undistorted_pixel` 画布的 `[u/width, v/height]`，不使用原图/模型 letterbox 坐标。
区域内四类均不生成 `TargetObservation`，安全区/中心十字仍按原链路处理；
`model_detections` 保留原模型输出供采集审查。爪内数量、危险和半夹仍由独立近场链路消费。
装配来自 `AppConfig.build_target_pose_detector()`，算法不创建设备；detector 仍由原上下文关闭。
生产范围、实拍依据和配置用法见[固定区域说明](../../../docs/主相机爪内固定区域排除.md)。

主相机每个任务目标框只计算模型指定类别的一套 HSV 掩码，不计算其余三色的
阈值、形态学和连通域，也不生成四色分类概率。目标色阈值、3×3开/闭运算和
连通域面积过滤继续来自 `configs/runtime.match.yaml` 的有效运行配置；模型概率、
K0、坐标、采集/结果单调ns和检测器关闭生命周期不变。近场原图检测仍需四色外观识别。
`segment_roi_colors()` / `segment_bgr_roi_colors()` 必须传入 `target_class`，直接返回
`RoiColorSegmentation`。诊断只保留目标色 `color_fraction`，覆盖足够为 `accepted`，
不足或无目标色为 `insufficient`；低覆盖时仍保留实际掩码，无目标色不伪造几何。
四色占优 `dominance`、`ambiguous` 状态与相关门限已删除；配置迁移见
[`config` 说明](../config/README.md)，评测字段迁移见[数据格式](../../../docs/数据集与评测.md)。

2026-10-03 在 Raspberry Pi 5（OpenCV 4线程）用本次实拍数据离线对比：
62个目标掩码逐像素一致（绿30、黑4、橙11、危险蓝17）；同一帧6个 ROI 的
HSV 分割20次计时中位数由30.2ms降至15.6ms，减少约48%。这只测 ROI 分割，
完整双相机运行的端到端时延与控制周期仍未验证。

`TargetGroundGeometryEstimator` 是旧接触锚点实验链路，不属于 v3 主链路；本次
迁移未修改它。跟踪和任务流程直接消费 `TargetObservation.ground_point`，其
语义现为目标接触底面的几何中心。

`PoseDetectionResult` 和 `RealtimeDetectionResult.model_detections` 保留通过模型框阈值的
六类 `ModelDetection`，像素来自全尺寸去畸变图，不含 HSV/地面几何回退；过期丢弃结果为空。
正式入口使用 `configs/runtime.match.yaml` 并传入 `--capture-dataset` 后，运行装配会设置
`PerceptionFrameRenderer(retain_detection_sample=True)`，由 `latest_detection_sample()`
原子读取 `(CameraFrame, RealtimeDetectionResult)`。此接口不依赖预览开关；图像只读，
时间为采集单调 ns，且与结果帧号匹配。默认不保留额外图像；仍由相机泵管理
renderer 的 `start()` / `stop()`。采集生产用法见[采集手册](../../../docs/数据采集工具使用.md#match-流程中的可选预标注采集)。

## 独立夹爪宽度估计

`estimate_gripper_width()` 只消费已有的 `TargetObservation` 和同一
`GroundProjector`。目标地面中心满足严格开区间
`-center_y_half_range_mm < ground_point.y < center_y_half_range_mm` 时返回结果。
有效颜色掩码前景像素会按像素中心投影到机器人地面系；掩码像素数不足时
使用模型 bbox 底边作为横向几何。
机器人左侧边界取 `y` 最大值，右侧边界取 `y` 最小值，结果同时提供
`width_mm`、`front_x_mm`、`center_to_front_mm` 和
`opening_width_mm = width_mm + clearance_mm`。纯估计函数不负责舵机或
UART。该单目标函数仍供独立测量使用；近场多目标入口改用
`measure_target_envelope(observation, projector, min_mask_pixels=...)`，不应用居中门限，
返回带采集时间 ns、类别、地面锚点和四角的 `TargetGroundEnvelope`。它优先包含颜色掩码
与模型 K0；缺失时使用 bbox 底边及其中点，因此四类目标不会因 HSV 状态或 K0 缺失而失去几何。
组宽、最大开口、目标 ID 采样和净空规则属于 `app/near_field_grasp.py`。
物块顶部与地面不共面造成的误差仍需现场标定验证。

## 配置与装配

先加载配置并创建唯一几何对象：

```python
from rescue_vision.config import load_runtime_config

config = load_runtime_config("configs/runtime.match.yaml")
geometry = config.build_geometry()
if geometry is None:
    raise RuntimeError("v3 感知要求启用固定内参")
```

再创建检测器。检测器接管 TensorRT 后端生命周期：

```python
detector = config.build_target_pose_detector(
    ground_projector=geometry.ground_projector,
)
if detector is None:
    raise RuntimeError("TensorRT 未启用")
```

`frame` 必须已由上游使用同一 `CameraModel` 生成全尺寸去畸变图：

```python
try:
    result = detector.detect_realtime(frame, frame.image_bgr)
    for target in result.observations:
        consume_target(target)  # ground_point 是机器人系底面中心，mm
    if result.field_features is not None:
        consume_field_features(result.field_features)
finally:
    detector.close()
```

生产应用使用 `PerceptionFrameRenderer`，不要在运动循环同步推理：

```python
import time

renderer = PerceptionFrameRenderer(
    lambda: config.build_target_pose_detector(
        ground_projector=geometry.ground_projector,
    )
)
renderer.start()
try:
    renderer.submit(frame)       # 单槽，自动丢弃旧待处理帧
    snapshot = renderer.latest_fresh_snapshot(
        time.monotonic_ns(), config.processing.max_observation_age_ms
    )
finally:
    renderer.stop()              # 同时关闭检测器和 TensorRT 资源
```

`render_target_observations()`默认只叠加框、类别、关键点和质量信息，不扫描/混色目标掩码。
离线几何调试需要查看掩码时显式传入`show_masks=True`；掩码本身仍保留给抓取几何使用。

只有需要本地预览或远程 perception JPEG 时才传入 `render_enabled=True`；控制链路
可传入 `False`，结构化快照和可选采集样本仍会发布，但不会启动叠加渲染线程。
正式 match 装配按`--local-preview`初始化，赛前等待及正式轮询调用
`set_render_enabled(local_preview or remote_transport.connected)`。仅启用远程监听、近场预览
或数据集采集不启动主路绘图；远程perception客户端健康连接后，在新结果到达时才启动
渲染线程。关闭需求时清除待画/已画帧，正在绘制的旧结果不再发布；已创建线程空闲，
退出由`stop()`统一回收。采集帧号、单调ns时间戳、去畸变坐标及模型资源生命周期不变。
此前调用默认显示掩码的工具现在改为框/关键点显示，CLI/YAML无迁移；需重启进程生效。
无硬件回归已覆盖，Pi渲染耗时、端到端收益与GUI/TCP实测未验证。

需要与 curses/TUI
共用标准输出时可传入 `report_timing=False`，关闭指标收集、集合面积统计及每2秒打印，
不启动指标线程。与 `render_enabled=False` 同用时只运行推理并发布结构化结果；
正式精简入口见[只执行比赛流程](../app/README.md#只执行比赛流程)。`PerceptionSnapshot.timing`
记录采集→提交、队列等待、推理、后处理和结果发布时间。旁路每 2 秒在独立指标线程
输出各阶段 P50/P95、提交/处理/覆盖/过期计数，便于在目标 Jetson 上
验证端到端年龄。

## 三关键点与降级

- 四类目标：优先消费 K0；K1/K2 必须无效。K0 缺失或低于阈值时使用 bbox
  底边中点作为地面锚点，并保留原始 K0 置信度用于诊断。
- 模型类别是任务类别的唯一权威：`target_class` 始终等于 `model_target_class`，
  类别分布是该类的四类 one-hot，检测置信度独立保存。ROI HSV 只按模型类别提取几何掩码，
  不覆盖类别，也不产生 `unknown` 任务类别。颜色覆盖不足只保留在分割诊断中，
  不产生质量门禁；HSV 掩码不可用时，夹爪横向包络使用 bbox 底边兜底。
- 中心十字：K0 投影到机器人地面系；模型 bbox 内可用 Canny/Hough/直线拟合
  精修两条轴。精修失败保留单点和显式质量，不伪造航向。当前目标与场地
  关键点的机器人地面前向坐标统一应用实测 `+210 mm` 修正，像素坐标不变。
- 安全区：标注语义仍定义为图像左 K1/右 K2；推理时若模型把两个同时有效的
  角点交换，后处理会按去畸变图 `u` 自动交换整组点和置信度。只有一点有效时
  不强行重排；身份颜色证据关闭、不足或遮挡时为 `unknown`，由定位层枚举红蓝
  与角点排列。
- `GroundProjector` 缺失时仍可输出像素观测，但所有地面点为 `None`，不能定位。
- 结果超过 `processing.max_observation_age_ms` 时实时接口只返回携带阶段时间的过期
  丢弃结果；调用方使用 `latest_fresh_snapshot()` 统一拒绝过期或未来快照。

目标颜色分类只转换检测框 ROI，不再为少量目标转换整张高分辨率图像。夹爪宽度和
目标包络估计只投影颜色 mask 的完整边界轮廓（保留所有连通分量），避免为每个内部
前景像素创建坐标对象；输出极值语义不变。

局部十字线精修不是旧全图 OpenCV 场地检测：它只在模型已找到的 bbox 内运行，
失败不会产生新的场地候选。出发区和场界不在 v3 模型或本包公共结果中。

## 部署门禁

TensorRT manifest 的 `classes` 和 `keypoint_shape` 与训练模型约定一致。
后端会校验版本、引擎哈希和输入输出绑定；模型契约见
[Pose 视觉模型约定](../../../docs/Pose视觉模型约定.md)。示例 HSV、十字精修阈值和
安全区颜色范围需要实车验证，危险类指标单列。

## 近场爪内占据

绿/蓝紧凑接触轮廓除了长宽比，还按 `cube_contact_min_concavity_fraction` 检查凹口深度／旋转框短边，
生产值为0.15；11月18日单块反光附边产生约6%～13%凹口，不据此制造接触团。
实际接缝须产生多个有效种子才能拆分。种子内缩以断开形态学闭运算
留下的细桥；种子面积比例为0.22、最小厚度比例为0.35。凸轮廓的表面接缝不确认多个物体，
切分产生细长侧面时保留原轮廓并标记数量未解；不再按图像纵坐标禁止分割。绿/蓝接触分割把分水岭分给背景的可见颜色像素
归到最近成员，避免丢失其累计面积；凹口无接缝的紧凑单块保留原实例质量。
分割所得成员不足最小面积时退回原组件并标记数量未解；绿/蓝长团超出单块长宽比时
保留类别并标记 `partial_shape`，不能因此删除整团颜色证据。
自定义near profile必须补齐此字段。仍用 `NearCameraDetector(load_near_camera_detector_config(profile))`
消费 `CameraFrame` 原图，无新增设备或线程，采集／发布时间及 `RawPixel` 语义不变。
18:25及之后三批的依据、回放和局限见[实拍标定](../../../docs/近场相机识别验收.md#2026-10-09-1825及之后面积与接触分割)。

生产近场黑色以 `V<=25` 深黑或 `S<=80、V<=65` 较亮黑面作为基础证据。
同一连通暗面已有足量基础证据时，恢复其中受相邻色块反光影响的像素，
饱和度上限由 `black_reflection_max_saturation` 指定，亮度上限取黑色 HSV。绿、橙、蓝掩码里的像素仍去除。
`V<=30` 为暗实体，较亮分支还需三角形几何支持。黑色专用 `black_roi_normalized` 与公共 ROI、支座切口取交集，
其截断反映到 `roi_clipped`；固定支座阴影带在尖端不可见时仍有效。
较亮黑面按配置要求三角形填充至少0.70、实心度至少0.80，机构重叠小于0.60；
实际接触黑块先复用同一接缝分割，再逐件检查并保留分割边界用于计数。
通过这些质量条件的部分遮挡黑块可作为已分离实例。混载小黑面使用与深黑支路相同的最小面积，仍须通过较亮分支的形状检查。
截图取样、混载重建及历史原图回放见[混载黑块复核](../../../docs/近场相机识别验收.md#2026-11-18-seq1875混载黑块复核)。

近场黑色轮廓在同时满足“ROI/机构切口截断、不规则、完整落在夹臂根部阴影带”时
排除，避免白挡板侧缘阴影计入载荷；紧致黑块仍保留。复用现有 profile 的根部高度、
夹臂轮廓及阴影扩展距离，无新增 schema 或资源。实拍依据与未验证边界见
[17:02 / 17:09 阴影复核](../../../docs/近场相机识别验收.md#2026-10-06-1702--1709-夹臂根部阴影)。

主相机 `gripper_color.py`、配置节点和所属快照字段已删除；不再从主相机固定区域检测爪内物块。
`NearTargetEvidence` 带 `inside_gripper`、`inside_closed_gripper`、`inside_closure`、
`gripper_overlap_fraction`（当前开度占据）、`closed_overlap_fraction`（闭合包络占据）和 `half_clamped`，`NearCameraObservation` 带当前内边界及闭合包络 `RawPixel` 多边形。
缺少实测尖端不生成当前开度多边形，闭合 profile 是安装模板而不是预测的可见尖端。
当前 profile 的固定闭爪包络取自 2026-11-19 23:39 空爪实时采集，前端位于重叠爪尖下方的内壁交界处。
包络沿内壁延伸至图像后缘，保留白挡板上方的载荷表面投影，像素观测仍以 RawPixel 发布。
机构排除使用独立左右轮廓，左/右尖端分别用 `arm_range` / `right_arm_range` 检测，
分区由参考尖端横坐标中点确定，不强制画面居中。来源、回放和自定义profile迁移见
[当前包络重绘](../../../docs/近场相机识别验收.md#2026-11-19-2339-实时闭爪校准)。
端帽内角候选始终相对同一个端帽上沿检查高度/横向距离，不能先选一个点后再沿侧壁继续向后跳。
灰色右臂使用独立色相/亮度范围，部分开度或遮挡仍有端点偏差；模板不冒充实测，原转轴及开爪拟合待真机复核。
开启右爪尖内缘补测后，右尖报告弱边缘或不可见时，先拟合可见内缘，再沿内缘追到图像上的实际端面。
物块遮住后段时，可用露出的前段和端面定位。端面本身遮住时，沿用遮挡观测。
[右爪尖内缘补测](../config/README.md#右爪尖内缘补测)
成功时 `NearCameraObservation.quality` 包含 `right_inner_edge_tip_used`，右尖坐标进入原有连线与半夹计算。
`inside_closed_gripper` 按内缩4 px后的闭合区域占据至少90%可见主体判定，不要求中心在内或前缘越过尖端。
`inside_closure` 在此基础上要求实例分离和形状质量可用，允许仅有 `roi_clipped` 的侧面/后缘投影；
局部残片及未分离实例不能确认预期入爪数量。左右内弧分别来自 profile 的
`left_inner_edge_normalized` / `right_inner_edge_normalized`（等长点列），不再镜像推算右侧。
当前开度区域只保留诊断观测，预览画两条开放内弧；载荷规则仅在机械合爪后消费
`inside_closed_gripper`，不使用开爪尖端连线。
`half_clamped` 优先检查本帧两个实测尖端形成的有限连线是否穿过同一个轮廓，
且该轮廓前、后两侧的有效面积比例分别严格超过 `half_clamped_min_side_fraction`（当前5%）。
外侧检测范围保留，仅将外露区域靠爪内的边界沿连线法向向爪外移
`half_clamped_inner_offset_px`（当前8原图像素），忽略完整入爪后的轻微上表面越线；
后侧面积及有限尖端线段保留原位置。该偏移同时用于实测和遮挡模板边界，0可取消偏移。
使用 `RawPixel`，按实际尖端连线的倾斜分侧，不换算厘米；`tip_front_fraction` 记录偏移后外露区域
占可见轮廓总面积的比例，`tip_rear_fraction` 记录原连线后侧占比，两者不一定相加为1。
尖端被目标遮挡（`target_occluded`）且可见臂端接触位置仍存在时，使用这些位置和另一侧实测端点组成近似边界，
`half_clamp_boundary_source="occluded_arm_ends"`。这些接触位置不填入 `left_tip` / `right_tip`，
也不生成当前开度多边形；`NearCameraObservation.half_clamp_boundary` 单独发布实际使用的两点 `RawPixel`，供叠加及留证。
实测或遮挡接触边界两侧面积通过时，橙、绿、蓝轮廓只接触配置允许的延长段会发布 `near_half_clamp_endpoint=True`。
闭爪模板跨线且后侧面积不足 profile 的 20% 时仅发布 `template_half_clamp_recheck`，供已确认的同一实例复核。
端点延长证据供 match 复核已确认动作使用，严格跨线仍由 `half_clamped` 表示。
两侧近似端点无法组成边界时，复用既有 `closure_polygon` 的首、末前端点，`half_clamp_boundary_source="closed_profile_occluded"`；
实测边界来源为 `"measured_tips"`。不添加第二套坐标，不把模板端点填入 `left_tip` / `right_tip`。
遮挡完全消除夹臂端部候选时，检查profile闭爪参考尖端周围13×13原图像素的彩色占据，
达到 `tip_occlusion_fraction` 才报告遮挡并使用同一近似边界。
一般缺尖端/弱边缘且无目标遮挡证据时，两比例、边界及来源为 `None`，半夹为 False。
不同物块不合并面积，连线延长线之外的物块不触发；原40%～60%闭合包络占据和夹臂弧线判据已移除。
预览 `HALF ON TIPS` 显示候选及边界来源，遮挡近似候选额外绘制实际使用的紫色连线；
检测器没有舵机状态，模板候选在开爪画面中也可能显示，任务层只在机械闭爪后消费。真实机械夹持未验证。
`NearCameraWorker(latest_frame, detector, gate=None)` 注入原图读取回调、CPU 检测器及可选共享
`NearDetectionGate`；`start()` / `stop()`
拥有独立线程；`latest()` 非阻塞返回同帧 `(CameraFrame, NearCameraObservation)`，单槽覆盖，
重复原图不重复检测，错误由 `worker_error` 上报。调用方必须在 finally 中先停止检测再关闭帧源。
单帧检测异常记录失败帧号、采集ns及异常，跳过该帧并继续处理后续最新帧；
`worker_error` 保留最近异常供运行时去重上报，恢复发布不清除该记录。
轮廓凹口计算先将凸包索引按轮廓顺序排列，避免自交色块边界触发OpenCV索引异常。
match将实测轮速维护的共享门禁传入：高速不启动检测，`latest()`不返回禁用前缓存，
在途推理跨升速/降速切换则丢弃，恢复后仅检测新采集帧；省略gate用于无运动反馈的离线调用。
采集时刻保持原值，门禁短锁不覆盖推理，不阻塞控制循环。
GUI 只读已发布结果；模型类别不在这个线程更改，规则与恢复由 app/near_gripper.py 和 MatchSequence 消费。

正式 match 在发车前用 `NearCameraDetector.with_gripper_envelope(left, right)` 准备检测器，
两侧点列按原图 `(width, height)` 归一化。新实例重算闭爪派生掩码，共享已经装载的 HSV 空爪参考或模型后端。
`NearCameraWorker.replace_detector()` 切换实例并清除旧观测槽，在途旧结果也不发布。后续原图保持原采集单调时间。
[比赛装配与资源生命周期](../app/README.md#发车前近场夹爪校准)

橙色轮廓均检查真实接缝；内凹深度超过 profile 的 `orange_contact_min_concavity_fraction` ×旋转框短边且接缝可分时拆分。
接触未解报告 `instances_resolved=False`。凸轮廓有多个厚实可见面时仍保留一个颜色组件，
数量标为未确定，避免将接触双橙确认为单橙，或将单块的顶/侧面冒充双橙；窄侧面不增加成员。

## 单绿横向包络修正

`measure_target_envelope(..., green_max_half_width_mm=32.0)` 和
`GripperWidthEstimatorConfig.green_max_half_width_mm` 将每个绿色模型物块的横向
边界裁到 `GroundPoint` K0 的 `y ± 32 mm`，保留窗口内实测窄边界，不固定扩成64 mm。
修正不依赖白/橙/黑背景；邻块混入同色掩码不能再把单绿包络扩大到物理窗口之外。
无地面锚点时仍返回缺失，不补造几何；现有模型底边锚点回退仍属于观测侧契约。
独立测量的边界像素按修正后的地面边界反投影，前向偏差由原有投影契约处理。

正式抓取由 `NearFieldGraspConfig.green_max_half_width_mm`（决赛楔块默认取底面半对角线，约 38.16 mm）传入同一测量，
候选转向后围绕变换后的各成员 K0 再约束绿色投影。随后由[开爪计算](../app/README.md#近场夹取开度)
结合实体尺寸和机械余量求左右开度。数据为采集单调ns和机器人地面mm，
使用注入的唯一 `GroundProjector`，没有新增设备或线程。K0偏差和实际夹取效果待真机验证。

## 原图模型输入

`TargetPoseDetector(..., raw_camera_model=...)` 显式接收原图；`detect()` / `detect_realtime()`
第二参数命名为 `input_image_bgr`，未传CameraModel时仍要求去畸变图。后端反letterbox的
数值只在此边界解释为RawPixel，再转换框及三槽关键点，输出维持UndistortedPixel。
HSV/中心轴线/安全区颜色使用同一CameraModel的ROI采样；不向地面投影泄漏原图数值。
`model_detections` 在此模式中为转换后的框/关键点，缺K0回退仍不写入模型标签。


近场profile新增必填 `green_single_area_px` / `black_single_area_px`，为原图尺寸下的正有限单块参考面积。
检测器输出分离状态，只在 `NearCameraObservation.single_supply_area_px` 发布绿/黑两个参考值，
以及 `supply_count_round_up_fraction`。任务层对已分离且入爪实例直接计数，未解剩余部分才按完整参考面积和80%余量进位估计；
不解释比赛容量或违规。[参数与迁移](../config/README.md#近场物资面积计数)是配置权威。
相机/安装/分辨率变化须复核参考、包络和未解部分的面积估计。
直接构造观测的调用方必须显式提供同尺寸参考值，不能把旧录制结果当作已含面积标定的新观测。

安全区底色 `SafeZoneColorConfig.min_fraction` 及仓库运行配置改为0.05，保留0.03的红蓝胜出差值；
第4846保存帧蓝色7.52%现直接发布blue，无色或红蓝差不足仍发布unknown。实际生产判据及迁移见
[安全区底色身份](../config/README.md#安全区底色身份)，真机未验证。

安全区候选另使用 `TargetObservation.near_side_purple_fence_checked` /
`near_side_purple_fence_visible`。仅目标框与同帧安全区识别框相交时，检测器才采样目标框下方
居中近车侧区域；紫色 HSV 和覆盖率阈值来自 `perception.safe_zone_color`。未检查表示目标远离
安全区识别框，任务层继续使用原场地坐标判定。正式 match 的初值依据用户提供的一张图，
其中围栏紫色与夹爪垫偏红紫色分开；实际相机色差和照明下的分类仍待验证。

`SafeZonePoseObservation.color_fractions` 发布模型框中的 `(red_fraction, blue_fraction)`，均为[0,1]占比；
即使身份是unknown仍保留实测值，颜色检查未启用时为None。框、K0/K1/K2、采集/发布时间和坐标不变。
match诊断分别记录原始身份/占比、拟合身份、角点对应和校准前后位姿，旁路不控制停车。

## Jetson TensorRT后端
`TensorRTYolo26PoseBackend` 实现同一 InferenceBackend 协议，输出六种程序类别、
三个关键点槽位及 ModelDetection 坐标。配置标签映射时，输出的 `ModelDetection.model_class_id`
索引程序的 `POSE_MODEL_CLASSES`。通过 `config.build_inference_backend()` 创建，
创建时验证manifest/engine SHA256、TensorRT版本与FP32绑定；普通执行/CUDA Graph复用资源。
`pose_postprocess.py` 是letterbox 与 Pose 解析的实现。
一个后端context串行使用；退出调用close，初始化失败也回收CUDA资源。
GPU同步留在既有后台感知线程，控制线程不等待。
187帧验证和真实相机/标定支持边界见[Jetson部署](../../../docs/Jetson部署.md)。
