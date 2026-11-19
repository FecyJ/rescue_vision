# Jetson 车端迁移与验收

2026-11-05：工程已从树莓派现场工作区迁入 `/home/jetson/rescue_vision`，
分支 `codex/jetson-migration`。本机训练仓库不是迁移源。
正式 match 的 TensorRT、相机装配和离线测试已实现；相机身份、驱动、焦点、
标定和 STM32 接线尚未验收，当前配置是候选，不能作为整车发车凭据。
NB 文件、NB 配置和 NB 专属测试保持源现场内容，未完成 Python 3.10 迁移。

2026-11-06进展：双相机基础采集及STM32 UART双向通信、零速同步、PA11接收已通过。
IMU有效位闪烁、实际运动及整车验收仍未完成；接线、系统规则和实测结论统一见
[UART验收记录](../deployment/jetson/README.md#uart验收2026-11-06)。

## 版本与环境

源 HEAD 为 `e5c75f1d0134d7f389d75350af8d00026c5a7682`，另有19项工作区状态。
完整冻结依据为树莓派、电脑和 Jetson 上的 `rescue_migration_20261105_6njjmlyg` 快照，
包括 Git 状态、二进制差异、未跟踪文件清单、依赖、5,909 个文件哈希及运行包。
运行包 SHA256 为 `e9dd16bd80f6b06068808196197300f9ff0238c49ebcdec697f6083e75fdb31f`。
打包前后源文件哈希一致，解包后全部文件逐一核验。
两个 `.git/codex-match-recovery/baseline/` 历史恢复软链接原样保留，仍指向 Pi；
它们不参与运行资源解析。历史 data/logs/output/recordings 没有整包迁入。

目标使用 `/usr/bin/python3` 3.10 的 `.venv --system-site-packages`，
仅在 venv 安装 pytest 8.4.2、pluggy 1.7.0、setuptools 75.8.0、wheel 0.45.1，
以 `pip install --no-deps --no-build-isolation -e .` 安装车端项目。
没有升级 JetPack/CUDA/TensorRT、没有安装 pip OpenCV，也没有复制 Pi venv。
系统已有 NumPy/Numba、TensorFlow/Keras/TensorBoard 依赖冲突单独记录在快照的
`jetson-before-pip-check.txt`；不要为解决这些无关冲突覆盖已验证的视觉栈。

源 `app/__init__.py` 原先提前导入 NB，导致 Python 3.10 连正式 match 都不能导入。
现在 NB 使用延迟导出，正式 match 可独立导入；运行 NB 本身仍需要另行适配。

## 推理与配置

当前 R36.4.4 车端默认加载 `configs/runtime.match.yaml`，使用系统 TensorRT 10.3.0，
匹配仓库旁 `rescue_model/` 下的 `simreal_v2.trt103.fp16.engine` 和
`simreal_v2.trt103.fp16.json`。原部署环境的 10.7.0 引擎和 manifest 由
`configs/runtime.jetson.match.yaml` 指定，按实际 TensorRT 版本选择配置。
模型资产在设备上单独部署。远场 CAM1 使用 `sensor_id: 1`、`sensor_mode: 1`，
近场 CAM0 使用 `sensor_id: 0`、`sensor_mode: 3`。UART 使用 `/dev/rescue-stm32`。

`AppConfig.inference_enabled` 和 `build_inference_backend()` 统一装配 TensorRT。
旧自定义 YAML 应删除整段 `hailo`，再根据设备配置 `tensorrt.engine_path` 和
`tensorrt.manifest_path`。仅用相机或串口的配置可省略推理段。历史 NB 的 YAML
尚未迁移，共用加载器会明确拒绝旧字段。

`TensorRTYolo26PoseBackend` 延迟导入 TensorRT，验证引擎 SHA256、TensorRT 版本、
manifest 的六类、三关键点、预处理和输出列，再核验 FP32 `[1,3,640,640]` 输入与
FP32 `[1,300,15]` 输出。普通执行与 CUDA Graph 均复用 host/device 缓冲和 stream，
异常初始化和退出都会释放资源。`perception/pose_postprocess.py` 将检测恢复到输入图像
的像素系，对安全区的左右关键点连同置信度一起排序。正式检测器用 `CameraModel`
维护去畸变坐标。

从仓库根目录用默认配置验证双路图像和推理：

```bash
.venv/bin/python manual_tests/dual_camera_perception.py --headless --duration-seconds 6
```

### 近场接缝模型

白底近场接缝 v1 存放在工程同级 `../rescue_model/near_v1/`。引擎与同版空爪参考特征成套部署。
正式 match 重启时读取 [YAML 模式](../src/rescue_vision/config/README.md#正式-match-近场检测模式)。
文件清单、张量约定和无相机冒烟命令见 [v1 模型资产](Jetson近场接缝模型训练.md#v1-模型资产)。

## 相机与标定边界

所有配置驱动入口通过 `camera.build.build_camera_source()` 创建主/近场相机。
`JetsonSource` 使用 Argus、nvvidconv、BGR 和单帧 leaky queue，在独立 GStreamer
进程中采集，后台持续读流，仅保留最新帧。二进制像素走独立 fd，避免 Argus 的 stdout
诊断混入图像。BGR 行按 GStreamer 四字节对齐解包；帧只读、序号独立。
退出时先停放镜头，再向 GStreamer 发送 SIGINT，让 Argus 通过 EOS 释放会话；
2 秒后仍未退出则 kill，随后回收读取线程。帧读取有超时。

`timestamp_source=host_frame_received_monotonic` 是主机完整接收代理时间，
不等于曝光时间；`frame_received_timestamp_ns` 保留该时间。
请求曝光与实际曝光分开记录，未知的实际裁剪和增益为 null。
内参棋盘、外参棋盘、ChArUco 和安全区采集共用正式主相机配置。标定用明确的
Argus sensor ID、固定模式、尺寸、旋转及 DW9817 DAC 读回核对采集条件。
安全区采集及标定板外参求解要求同模式且质量合格的内参。
[标定命令和绑定字段](../src/rescue_vision/calibration/README.md)

主相机内参、正式地面映射和 near profile/空爪参考均已保留原件并核验哈希。
这只证明资产完整，不证明旧标定适用于 Jetson 的 ISP/裁剪/焦点。
不得绕过 `quality.usable` 或标定元数据检查。

## 已执行验证

目标 Python 3.10 / pytest 8.4.2 的首次相关回归为280通过、8失败；
8项失败全部在未修改的 Pi 现场基线上复现，涉及现场近场曝光3500与旧3333预期、
正式退区前进1.0 m与旧0.5 m预期，以及旧解团字段预期。
新增迁移测试覆盖后端选择、错误模型契约、CUDA清理、普通/Graph执行、
关键点处理、BGR行填充、诊断隔离、断流和重复启停。
两端广泛回归共同执行的2,089项中，202项业务失败一致；另5项旧接口测试替身
已随装配API改造并通过相关回归。两端整组测试均出现控制循环不退出，
单独运行对应案例通过，尚不能宣称全量通过；剩余模块结果见执行记录及快照XML。
GStreamer videotestsrc真实管线完成10次启停，BGR宽6/行跨度20验证通过，关闭约3.4 ms；
这不证明CSI驱动或真实相机有效。TensorRT完成10次创建/推理/关闭，无退出错误，
但未形成独占资源条件下的长时间内存稳定证据。

187张冻结实拍图逐张核验 SHA256，新后端普通执行、CUDA Graph 与既有部署脚本
的300×15原始输出逐元素完全一致，最大绝对差异0。
复用现有评分器重新评分，框 mAP50–95 为60.172%、Pose为65.592%；
蓝色危险TP197/FP51/FN19，召回91.204%；中心十字TP16/36，召回44.444%。
K0/K1/K2在10模型像素误差、关键点置信度0.5口径的可用率分别79.412%、79.048%、79.688%。
这些是冻结图像指标，不是实车危险类验收。

在未改功耗/频率的目标机，预解码原尺寸BGR至ModelDetection的CUDA Graph路径
平均35.60 ms、P95 45.02 ms、P99 49.22 ms；普通路径平均36.37 ms。
不包含JPEG解码、真实相机、去畸变、近场、网络和控制，也没有形成60分钟热稳定证据。

最终代码的相关回归为243通过、1失败；失败是旧渲染颜色断言，已在Pi原工作区单独复现。
另一次后续模块广泛回归完成1206通过、77失败后超时，基线差异未全部定位。
完整日志/XML保存在快照目录，发布前仍需整理这些业务失败和整组测试的退出问题。

## SAM3电脑端联调

复用既有Windows启动器与电脑B3服务，Jetson使用现有客户端及CameraModel去畸变的
冻结实拍完成3次真实结果回传，采集年龄457～573 ms。
另做两次新会话连接与停止提交后结果过期验证，均通过；未做整车无线漫游/掉线恢复。
没有更换检测链路、放宽800 ms期限或迁移token，验证后停止了本次启动的电脑服务。
现场需要重新运行电脑现有SAM3启动器。

## 后续现场顺序与启动

1. 核对载板、供电、排线、IMX708/IMX219驱动与对焦，枚举并冻结两路身份和模式。
2. 单路及双路抓帧，完成 Jetson 内外参、独立地面测量和近场参考/颜色验收。
3. 确认3.3 V UART线路与实际设备，建立并核验专用别名，完成无动力遥测/CRC/软刹车/PA11。
4. 验证Jetson到电脑SAM3 B3的真实结果、重连与过期，再测完整控制周期和60分钟压测。
5. 完成低速、整局、启停及独立急停验收后，冻结代码/模型/配置/标定/设备/环境清单并切换。

以下命令仅供上述现场条件验收完成后使用，迁移执行没有启动运动程序：

```bash
cd /home/jetson/rescue_vision
.venv/bin/rescue-vision-match --config configs/runtime.match.yaml --start-area 1 --team-color red
# 性能稳定后可使用已有关闭旁路的入口：
.venv/bin/rescue-vision-match-run --config configs/runtime.match.yaml --start-area 1 --team-color red
```

仍等待PA11/Enter发车。首轮人工启动，不安装自动发车或自动重启服务。
退出须先确认SOFT_BRAKE已送达及车辆实际制动；现有STM32没有通信超时自动刹停，
断线、强杀或主机掉电必须依赖已经验证的独立急停/断动力措施。

回退时先停车、停止Jetson应用，再恢复树莓派相机/UART及冻结配置；
两台主机不能同时控制同一STM32。树莓派原工程、venv和Hailo资产原样保留。

## 2026-11-05 续验：测试遥测与基线失败

整组测试不退出已定位到生命周期测试夹具：仅在同步时发送两帧遥测，之后从不更新。
执行变慢超过0.16秒遥测有效期时，生产控制循环正确等待反馈，测试却永久停住。
测试夹具现按drain持续发送有效、设备时间递增的编码器/IMU遥测；不修改生产门限或运动逻辑。
增加0.8秒相机启动等待回归；去掉持续遥测时该回归明确失败，修正后通过。
Jetson启动/故障恢复/PA11/flow-only组合295项通过，完整非NB回归随后重跑。
此前279个非接口测试失败均逐项在未修改的Pi工作区复现；日志为pi-failed-case-audit.xml。

续验还修正了一个负载相关的测试夹具问题：长接收间隔之后需要两个新设备样本
才能重新计算轮速，因此假UART每次提供成对的缓冲遥测。
0.8秒慢相机启动回归同时覆盖原图采集和预览失败，295项组合复测全部通过。
生产遥测期限、运动门禁和采集逻辑保持原状。

共享twist测试按所测variant延迟导入：strategy验证不再提前导入NB。
strategy复测通过；NB源码、配置和专属测试没有修改，NB仍不在Python 3.10验收范围。

## 续验最终结果

选定的非NB自动测试共覆盖5896个用例；分批补完10分钟批次截止时尚未执行的用例，
并对受影响夹具/strategy用例复测后，最终为5543通过、353失败。
353个失败与未修改Pi原工作区的失败集合逐项完全相同，见final-regression-audit.json。
没有忽略新平台独有失败；没有为迁移改动比赛策略。
范围明确排除NB专属文件、两个提前导入NB的混合测试模块
test_motion_deceleration_config.py与test_near_braking_config.py，以及名称含nb的用例。
这不是NB支持或所有测试绿色的声明。

还完成了187张完全相同的冻结去畸变PNG通过两端正式TargetPoseDetector的回放。
Pi/Hailo发布1032条任务观测，Jetson/TensorRT发布1086条，均无过期丢弃。
按类别及框IoU>=0.5作一对一配对，共1001条；预测含重叠候选，数量不是独立物体数或召回率。

| 类别 | Pi / Jetson观测数 | 配对数 | 配对地面差异P95 / 最大（mm） |
| --- | --- | --- | --- |
| 绿 | 361 / 388 | 350 | 6.44 / 29.40 |
| 黑 | 123 / 126 | 118 | 3.29 / 7.65 |
| 橙 | 309 / 318 | 300 | 8.76 / 60.84 |
| 蓝色危险 | 239 / 254 | 233 | 6.48 / 33.21 |

83帧有未配对候选；具体图像、分数、框、K0与地面坐标保存在business-comparison.json。
55条差异涉及一对一配对中的重叠候选竞争；61条在另一端已发布模型候选中找不到
IoU>=0.5的同类项。当前记录已按0.25分数过滤，后者不能进一步区分低分与模型定位差异。
地面差异最大的15条中，14条伴随K0置信度跨越原0.5门限，触发K0与框底兜底的切换。
没有更改该门限、添加NMS或调整210 mm补偿来消除差异。

两端全部2931个已发布地面点均精确满足同一GroundProjector投影加一次210 mm补偿，
227组同时有效的安全区左右角点顺序正确。模型数值/候选差异仍须实车验证，
不能用此回放替代真实Jetson标定或危险类验收。
回放不启动相机、UART或任务控制，冻结图像使用同一标定生成，与正式raw_inference模式等价性无关。

只读硬件复核：两相机仍在Pi枚举；Jetson没有/dev/video*，
有IMX219模块、驱动及设备树节点，未发现IMX708模块或注册驱动。
未确定实际载板、IMX708驱动/对焦与UART线路前，不安装猜测的BSP或映射串口。
相机接线、真实Argus元数据/标定、无动力UART与P6/P7整车验收仍未完成。

## 亚博套件软件驱动阶段（用户限定，无真实硬件回归）
已取得本机R36.4.3的UEFI/DTB/EEPROM事实，编译IMX708与DW9817手动焦点模块，
完成保留IMX219的混合设备树离线合并及GPIO UART候选规则。
相关软件回归154通过；配置回归141通过、2项旧失败与既有基线相同。
未加载驱动、修改/刷写启动固件、重启、打开视频设备或UART。
详细来源、构建命令、产物与ISP/焦点/标定边界统一见[独立驱动说明](../deployment/jetson/README.md)。

## 2026-11-06 相机硬件验收结果
近场IMX219/CAM0与远场IMX708/CAM1已在`RescueCameras`启动项同时出图，
双路60秒采集约20 FPS，Argus正常退出修复后重复启停复测通过。
远场基础偏灰偏色和镜头通信问题已修复，固定焦点480已实拍验证；
颜色精校、安装距离下焦点复核、Jetson标定及曝光端到端延迟仍未完成。
完整视觉与整车验收尚未通过。唯一实测记录、系统文件清单和回退方法见
[驱动与验收](../deployment/jetson/README.md#重启后最终采集结果2026-11-06)。
