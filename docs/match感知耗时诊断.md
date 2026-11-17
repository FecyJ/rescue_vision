# 正式 match 感知耗时与实测

## 全图去畸变方案对照（2026-11-18）

本轮只做本机诊断原型与方案选择，未修改生产实现或运行配置。优选方向是
**保留全尺寸、现有标定和模型输入的 VPI CUDA dense remap**；CPU 融合边界填充可作低成本备选。
不采用原图推理后只转换关键点。参考分享链接只返回页面标题，未取得正文，不作为技术依据。

### 条件与像素契约

- Orin Nano / R36.4.4，MAXN_SUPER，CPU governor 为 schedutil；未锁频、未改电源配置或关闭桌面进程。
  测量期间桌面 WebKit 进程占用约一个 CPU 核，故这是当前桌面负载下的对照。
- Python 3.10.12、OpenCV 4.5.4（TBB、NEON，无 CUDA 模块）、VPI 3.2.4、TensorRT 10.3 FP16。
- 主路2304×1296、近场820×616；当前 `configs/runtime.match.yaml`、近场生产 profile，
  `raw_inference_enabled=false`。配置、内外参副本及引擎/实现哈希保存在本机证据目录。
- 主路输入为11月18日关闭LSC复测批次的4张原图，帧号1、66、132、196；近场为
  `output/rejet-camera-acceptance-20261110.bDrxhI/dual-near.png`。图片预读，无磁盘解码计入计时。
  主路有绿、黑、橙、蓝目标；近场为空场，不代表真实夹持检测负载。
- 单项测试每方案预热4帧、测32帧，随机顺序重复3轮。双路回放每轮预热2秒、测20秒，
  两路20 FPS、5 ms模拟轮询、无注入延迟、无渲染、无相机/UART/运动/网络。
  顺序为基线→CPU融合→CUDA→CUDA→CPU融合→基线；每方案合并两轮逐帧样本计算分位数。

CPU融合方案复制现有定点map，在 `valid_mask==0` 的目标位置把映射改为完全越界，
由remap的常量边界一次写入114，去掉每帧NumPy布尔索引填充。没有删除边界语义。
VPI方案把现有 `CV_16SC2` map通过 `convertMaps` 转成等价的稠密浮点坐标，保留其1/32像素量化，
不另算一套内参映射。输入周围补1像素114，无效目标坐标指向该常量边缘，使用线性插值。
输出仍是同尺寸BGR、新分配且可独立持有的CPU图像。

CUDA计时包括padding、输入包装、设备处理/同步、CPU可读锁及输出复制，不是只计GPU提交时间；
map与输出VPI缓冲在计时前创建并复用。后续生产接入应保持CameraModel为唯一映射权威，
保持ROI契约、原帧号/时间及异步持帧所有权，并明确释放设备资源。

### 测量结果

单项完整去畸变耗时（ms，P50 / P95；每个配置96帧）：

| 方案 | 2线程 | 4线程 | 6线程 |
| --- | ---: | ---: | ---: |
| 现有CPU路径 | 77.07 / 77.91 | 47.01 / 49.50 | 42.02 / 45.99 |
| CPU融合边界填充 | 66.86 / 67.38 | 33.78 / 41.78 | 28.07 / 33.54 |
| VPI CUDA全图，CPU往返计入 | 9.06 / 10.08 | 未测 | 未测 |

双路回放均沿用正式流程的OpenCV最多2线程。基准指标（ms）：

| 指标 | 现有CPU | CPU融合填充 | VPI CUDA |
| --- | ---: | ---: | ---: |
| 主路采集时刻 → 提交 P50 | 112.09 | 97.55 | 10.22 |
| 主路推理排队 P50 | 0.23 | 0.27 | 21.00 |
| 主路推理后端，含预处理/解码 P50 | 36.77 | 36.73 | 37.97 |
| 主路ROI与几何后处理 P50 | 26.27 | 25.71 | 30.36 |
| **主路采集时刻 → 结果 P50 / P95** | **176.86 / 244.87** | **167.29 / 232.58** | **105.03 / 132.96** |
| 近场采集 → 首次被5 ms轮询读到 P50 / P95 | 41.05 / 61.23 | 46.08 / 62.56 | 51.60 / 85.45 |
| 主路准备 P50 / P95 | 79.61 / 142.34 | 65.57 / 129.18 | 9.68 / 17.47 |
| 主路首次被轮询读到的年龄 P50 / P95 | 177.77 / 246.32 | 168.60 / 233.61 | 106.79 / 136.24 |
| 含旧帧复用的主路年龄 P95 | 322.14 | 301.99 | 190.64 |
| 实际模拟轮询间隔 P50 / P95 | 5.00 / 7.86 | 5.00 / 8.35 | 5.00 / 8.56 |

CUDA的主路端到端P50/P95分别下降约41%/46%，主路首次消费的不同结果由约10.55 Hz提高到13.98 Hz。
CPU融合方案端到端只下降约5%，虽便宜但不能根治remap长尾。
基线两轮结果P50为186.98/171.19 ms，CUDA为105.37/104.84 ms；存在运行负载波动，
不能把合并值当作稳定硬件极限。各阶段分位数不能相加。

CUDA后排队增加，是准备不再限制供帧、推理和后处理成为下一阶段瓶颈的表现；当前仍未达20 Hz。
近场首次年龄P95从61.23增至85.45 ms，必须随主路收益一起报告。更高主路处理频率可能增加
CPU/内存竞争，但本轮没有分离调度、GIL及带宽，不能断言唯一原因。真实控制周期与近场带载
长尾仍须复测，不能仅凭主路变快直接判定整车验收通过。

### 准确性、优先级与边界

11张同批实拍全量比较：CPU融合和CUDA均与现有全图输出逐字节一致；另1张固定种子随机图也一致。
返回图像在下一次调用后保持不变。主路四类都有检出，其中蓝色危险目标参与回放；
像素一致只验证本次输入等价，不替代带真值的四类指标、危险召回或运动抓取验收。
六轮双路均读到两路结果、无近场错误，诊断记录丢弃0且结束状态完整。

建议顺序：

1. **VPI CUDA全图稠密映射**：本机收益最大，已验证CPU往返与TensorRT共同负载。
   先保留CPU输出契约接入，避免一开始同时重写相机和模型预处理；重点补近场竞争、
   ROI/边界、多调用方线程、生命周期、连续运行及真实控制侧验证。尚未生产接入。
2. **CPU融合边界填充**：改动小、无新增设备依赖，可独立落地或作为显式CPU后端。
   不应因CUDA异常静默切换后端。4/6线程只有单项成绩，尚未双路验证，不建议据此改全局线程数。
3. **减少GPU往返并连接后续预处理**：全图仍去畸变，在GPU端衔接letterbox/RGB/归一化；
   CPU HSV/地标仍取所需图像。当前9 ms已包含往返，应先分解剩余成本，避免为少量收益引入大规模接口改动。
   本轮未实现、未测收益。
4. **VPI VIC路径**：当前VPI 3.2不支持RGB/BGR/RGBA直接Remap，RGBA实测被拒绝；
   官方接口列出U8和NV12等支持格式。可考虑三通道分别U8或相机NV12阶段接入，
   但需额外转换/同步，并复核颜色及插值，当前无可用性能成绩，优先级低于CUDA。
   依据：[VPI 3.2 Remap API](https://docs.nvidia.com/vpi/3.2/group__VPI__Remap.html)。

不推荐以降低整图分辨率、稀疏warp网格或更改插值作为第一步；这些会改变输入采样。
当前map缓存和定点映射已经实现，无需重复建设。OpenCV CUDA需额外构建，而本机VPI已可用，
暂不为此替换整套OpenCV。更换后端的API能力依据[VPI Python接口](https://docs.nvidia.com/vpi/3.2/python/build/vpi.Image.remap.html)，
收益以本轮实测为准。

### 本机证据与复跑

证据目录：`output/undistort_review_20261118/`（本地忽略资产，不提交原图和批量JSONL）。
`bench.py` 是仅本次进程生效的去畸变替换原型，复用
`evaluation.match_perception_replay.run_replay` 和现有计时器，不启动另一套控制流程。
`inputs.json`列完整输入路径/哈希，`identity.json`列配置、引擎、标定与实现哈希；
`runtime.snapshot.yaml`、`near.snapshot.yaml`留存配置，`micro.jsonl`和六份`replay_*.jsonl`留存逐帧数据，
`quality*.json`/`verify.log`记录像素比较；`tegrastats.txt`为部分回放期间的资源采样。
当前桌面负载未清理，不能与11/13空场硬件SOF计时直接相减。

复跑前核对哈希及路径；脚本读取当前正式配置，并非自动使用历史快照。复制脚本到新目录避免覆盖证据：

```bash
run_dir=$(mktemp -d output/undistort-recheck.XXXXXX)
cp output/undistort_review_20261118/{bench.py,run_replays.py,summarize.py,verify.py} "$run_dir/"
.venv/bin/python "$run_dir/bench.py"
.venv/bin/python "$run_dir/run_replays.py"
.venv/bin/python "$run_dir/summarize.py"
.venv/bin/python "$run_dir/verify.py"
```

单组可用 `.venv/bin/python "$run_dir/bench.py" --replay vpi_cuda --tag cuda_check`，
其他模式为`baseline`、`fused_cpu`。VPI VIC探索探针会打印不支持提示，未纳入成功方案统计。
模型/采集参数、schema与生产配置无迁移；真实相机交付、渲染/网络/采集负载、近场带载、
控制与动作端到端延迟均**未验证**。本轮仅诊断和文档，不运行全量pytest。

## Jetson 双路离线回放（2026-11-12）

在 Jetson Orin Nano 的当前 `configs/runtime.match.yaml` 上回放保存的双路原图。
主路使用 2304×1296、正式标定、TensorRT 10.3 FP16 引擎和生产后处理，近场使用 820×616
原图及正式 OpenCV 检测器。每组热身 1 秒、测量 20 秒，图像预读到内存，近场按低速可检测
场景运行。对照只在指定组启用主路叠加渲染，三组均未启动比赛、相机、串口、窗口和网络。

| 环节（ms，P50 / P95） | 双路 20 FPS，5 ms 轮询 | 同输入开启渲染 | 双路 4 FPS，注入 300 ms 交付延迟，10 ms 轮询 |
| --- | ---: | ---: | ---: |
| 主路采集时刻至读到帧 | 26.6 / 48.0 | 25.0 / 48.0 | 300.1 / 300.3 |
| 主路准备（全尺寸去畸变） | 77.3 / 140.3 | 75.9 / 140.2 | 101.6 / 105.3 |
| 主路最新槽排队 | 0.17 / 0.26 | 0.20 / 0.30 | 0.15 / 0.41 |
| 主路推理总耗时 | 26.8 / 27.1 | 31.4 / 34.9 | 28.4 / 29.1 |
| 其中 TensorRT 往返 | 19.5 / 19.8 | 19.5 / 19.7 | 19.5 / 19.7 |
| 主路 ROI/几何后处理 | 2.4 / 3.0 | 4.0 / 5.3 | 3.6 / 4.4 |
| 主路采集至结果时间戳 | 140.4 / 182.3 | 140.4 / 209.8 | 434.1 / 438.8 |
| 主路结果时间戳至首次轮询读到 | 2.3 / 4.5 | 2.4 / 4.3 | 6.7 / 8.2 |
| **主路首次读到的采集年龄** | **141.9 / 186.9** | **141.6 / 211.5** | **441.0 / 441.1** |
| 主路每次轮询读到的采集年龄 | 186.9 / 261.9 | 186.5 / 266.5 | 561.0 / 671.0 |
| 近场采集时刻至开始检测 | 4.9 / 10.0 | 4.4 / 9.8 | 304.4 / 309.9 |
| 近场 OpenCV 检测 | 20.0 / 36.5 | 22.7 / 40.5 | 26.4 / 31.9 |
| **近场首次读到的采集年龄** | **30.8 / 45.9** | **30.9 / 50.9** | **340.4 / 340.4** |
| 近场每次轮询读到的采集年龄 | 50.9 / 80.8 | 55.9 / 85.9 | 460.4 / 570.4 |
| 模拟控制轮询间隔 | 5.0 / 5.1 | 5.0 / 5.2 | 10.0 / 10.1 |

主路全尺寸去畸变耗时超过 50 ms 帧间隔，20 FPS 基准中处理了 228 帧，轮询读到
227 个不同结果（约 11.4 Hz），近场读到 399 个。回放源按原定采集时刻提供最新帧，
所以读帧前年龄可接近 50 ms，仍未被读到的旧帧由新帧替换。当前样本中，主路推理阶段
还包括 letterbox 和 RGB 转换（P50 4.0 ms）、Pose 解析（1.6 ms）及输入归一化等。
单次渲染自身 P95 为 2.9 ms。打开渲染后主路首次观测年龄 P95 上升约 25 ms，
TensorRT 往返基本稳定。这组对照只反映当次并行负载。

基准主路每帧检出 1 个绿块，黑块、橙块和蓝色危险观测均为 0，近场所用图无目标。
多目标及危险类场景的后处理长尾与识别表现未验证。三组主路过期丢弃和诊断写盘丢样均为 0。
另一张已有近场图 `00001342_187065806516.png` 可单帧复现本机 OpenCV 4.5.4
的 `minEnclosingTriangle` 断言，近场工作线程跳过该帧，三组表格使用可正常处理的近场样图。
该断言已在 11/13 的近场历史回放中修复。同次 Jetson 硬件 SOF 计时见
[相机实测](Jetson摄像头复现实测_20261113.md#感知与近场历史回放)。

曝光、传感器读出、Argus/ISP、GStreamer 传输及主机帧拷贝的实机耗时未验证。
Jetson 当前帧时间戳是主机读齐 GStreamer 帧字节的单调时刻。离线采集时刻由回放节拍产生，
300 ms 为注入值。真实控制周期、定位/规划、确认帧、停车等待、UART 和物理动作的延迟也未验证。
对手检测的 JPEG 编码、网络往返和远端推理属于独立旁路，本次未测。
各段分位数分别计算，合计取逐帧端到端指标。

### 复用命令

仓库根目录执行以下命令。使用对应标定尺寸和方向的原始 BGR 图像文件，主路按当前 YAML
执行去畸变或原图推理。需要已配置的 TensorRT 引擎、运行库和标定。输入图片可通过重复
`--main-image`、`--near-image` 循环播放，默认帧率取两路相机配置。

```bash
.venv/bin/python manual_tests/match_perception_profile.py \
  --replay configs/runtime.match.yaml \
  --main-image output/jetson-camera-acceptance-20261106/far-raw-diagnostic.png \
  --near-image output/rejet-camera-acceptance-20261110.bDrxhI/dual-near.png \
  --seconds 20 --control-ms 5 --output output/match_replay.jsonl
```

上述图片为本机既有验收留存。可替换为自己的原图。追加 `--render` 测叠加渲染负载，
或追加 `--fps 4 --delivery-delay-ms 300` 并将 `--control-ms` 改为 10 做慢帧对照。
可用 `--near-profile` 和 `--near-empty-reference` 指定正式运行对应的近场参数。
输出为逐帧 JSONL 及标准输出的 JSON 汇总，`--report` 可从已有 JSONL 重算汇总。
`replay_status` 报告两路是否读到结果及近场最近错误，保留成功的另一侧计时供排查。

## 2026-10-07 Pi/Hailo 历史日志

证据为 `logs/match_20261007_1938.log`，配置为 `configs/runtime.match.yaml`、
`mode=match`。只取 `start_gate=released` 后的记录；部分线程输出同处一行，
按 `perception_timing=(...)` 内容提取，不能仅用行首筛选。
共 155 个感知窗口、2028 次处理；相机泵共 3525 帧。

感知日志每两秒仅保存 P50/P95，不保存逐帧值、总耗时或算术平均值。
下表的感知数值为 `Σ(processed × 窗口P50) / Σprocessed`，是典型耗时参考，
不是逐帧平均，也不是全场合并后的 P50。各环节的 P50 不能相加。

| 环节 | 参考耗时 | 实际含义 |
| --- | ---: | --- |
| 采集到提交 | 133.4 ms | 相机时间戳到主感知最新槽提交，包括交付前年龄、读帧/转换、准备和调度 |
| 提交到处理开始 | 35.3 ms | 最新待处理槽等待；已被替换的帧不计入处理样本 |
| 推理后端 | 73.6 ms | letterbox/RGB、Hailo准备/提交/等待、输出转换、ONNX后处理和Pose解析 |
| 后处理 | 67.6 ms | 四类目标ROI HSV/形态学/连通域、地面几何和场地特征精修/颜色 |
| 采集到结果时间戳 | 323.4 ms | 上述四个互不重叠的生产阶段；窗口P95加权参考403.3 ms |
| 主感知叠加渲染 | 86.7 ms | 独立线程，结果先发布；不能直接加到323.4 ms里 |
| 相机泵读帧调用 | **算术平均11.9 ms** | 按 `frames` 加权 `read_ms_avg`，含等最新帧及交付转换 |
| 相机泵准备调用 | **算术平均76.0 ms** | 按 `frames` 加权 `prepare_ms_avg`，当前代码计时包含去畸变和submit调用 |

相机泵与感知处理样本不同，不能用133.4−76.0断言相机内部恰好耗时57.4 ms。
Rpicam的采集时间为主机收到首批字节时刻，并非曝光起点；其后台还要收完整帧，
`read()` 将最新YUV转BGR后交付。曝光到结果的完整硬件时延仍未验证。

同场按窗口目标框总面积 `obs_area_kpx_p50` 分组：

| 场景 | 窗口数 | 后处理参考值 | 渲染参考值 | 推理后端参考值 | 采集到结果参考值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 总面积 <50 kpx | 35 | 33.0 ms | 35.1 ms | 72.6 ms | 287.0 ms |
| 总面积 ≥300 kpx | 41 | 109.5 ms | 144.3 ms | 74.0 ms | 365.0 ms |

窗口目标框总面积与后处理P50的Pearson相关系数约0.82、与渲染P50约0.86；
这是同场窗口的相关证据，不能据此断言某个函数或CPU/GIL争用是唯一原因。

### 优化优先级

1. **目标ROI HSV、形态学与连通域，以及掩码渲染**：大ROI明显变慢，后端几乎不变。
   先实测 `target_hsv`、其中的 `target_mask_cleanup`。值得对照ROI内部降采样后还原
   几何及降低叠加渲染频率；模型类别保持权威，几何精度和危险类表现需单列验证。
2. **全尺寸去畸变准备**：相机泵平均约76 ms，是稳定大项。现有CameraModel已经缓存
   remap映射，不能再把“缓存标定映射”当成待实现优化。先看实测prepare与交付年龄，
   再对照OpenCV线程数/CPU负载。改相机或模型输入分辨率涉及标定绑定，收益与迁移须另验。
3. **渲染和近场CPU争用**：渲染虽在发布后，仍可争用资源；近场实际处理时间旧日志不足。
   相同场景、相同配置分别测试有/无本地预览、采集，保持近场检测启用；记录完整命令。
   `remote.enabled=true` 仍会开启主感知渲染，单独删 `--local-preview` 不等于关闭渲染。
4. **推理后端内部**：先分出Hailo主机等待与ONNX、letterbox。74 ms不是纯芯片推理；
   不能仅凭这个字段判断应换模型、换加速器或调ONNX线程。

暂不直接修改性能配置。更低的典型耗时不代表长尾或控制周期改善；目标设备前后对照
须同时报告采集年龄、P95/最大值、控制周期与危险类表现。

## 在原正式流程中实测

`manual_tests/match_perception_profile.py` 是诊断启动器，直接调用现有
`rescue_vision.app.match:main`。`--` 后原样传正式match参数；相机、TensorRT、近场、
UART、规划、采集和预览均由原运行入口装配和释放。会执行真实比赛动作，仍按原流程
预检、保持制动并等PA11开关或Enter。沿用平时同一启动命令的参数（包括空爪参考、采集/显示）。

例如在使用正式配置对应引擎的 Jetson 设备上，从仓库根目录运行：

```bash
.venv/bin/python manual_tests/match_perception_profile.py \
  --output output/match_profile_preview.jsonl -- \
  --config configs/runtime.match.yaml \
  --start-area 2 --team-color red \
  --local-preview --near-preview
```

有指定空爪参考或采集选项时，在末尾追加原命令的
`--near-empty-reference PATH`、`--capture-dataset`、`--capture-near-dataset`等。
不要与另一match/相机程序同时运行。每次使用新输出路径；省略`--output`则自动用时间命名。
原流程退出后打印JSON汇总；发生异常仍关闭写盘线程并保留已写样本。
离线汇总不打开硬件，可在开发机执行：

```bash
.venv/bin/python manual_tests/match_perception_profile.py \
  --report output/match_profile_preview.jsonl > output/match_profile_preview.report.json
```

汇总按 `startup/main`、`match/main`、`match/near`、`match/render`及
`match/control_first_seen` 分组。各字段给出`mean_ms`（真正算术平均）、`p50_ms`、
`p95_ms`、`max_ms`和样本数。报告分位数采用与生产日志相同的排序取整规则。
startup包括启动/赛前等待，以及PA11/Enter放行前采集但之后才处理完的帧。

### 字段与加法关系

- `capture_to_result = capture_to_submit + queue_wait + inference + postprocess`。
- 去畸变推理时，`capture_to_submit = capture_to_read_end + read_to_prepare + prepare + prepare_to_submit`。
  原图推理直接统计 `capture_to_read_end + read_to_submit`。
  主相机读帧和准备记录按同一 `(frame_sequence,capture_timestamp_ns)` 关联。
- `read_call`是读帧调用墙钟时间，和`capture_to_read_end`有重叠，不能重复相加。
- 当前 TensorRT 的 `inference` 细分为 `letterbox`、`tensorrt_roundtrip`、
  `pose_decode` 和 `inference_other`。`tensorrt_roundtrip` 是输入传输、推理、
  输出传输与同步的主机墙钟耗时。既有 Hailo JSONL 仍可离线汇总。
- `postprocess`细分为`target_hsv`、`center_axes`、`safe_zone_color`和`postprocess_other`。
  `target_mask_cleanup`包含在`target_hsv`里，不再相加。多目标调用在同帧累加。
  未调用的细分阶段记0，均值覆盖所有已处理帧。
- `result_to_detector_return`单列生产结果时间戳后、返回观测对象前的尾段；
  `control_first_seen.result_to_control`记录结果时间戳到正式step首次收到该帧，
  包含返回尾段、发布和控制调度。重复轮询不增加该样本，可能跳过的结果不会冒充被消费。
- `main`保留目标数、类别计数、目标框总面积kpx、危险类数量和过期丢弃标志；过期处理也保留耗时。
  `near`记录开始检测前的采集年龄、CPU 检测及采集到结果时间戳，
  `near_control_first_seen` 记录近场结果被正式 step 或模拟轮询首次读到的年龄。
  回放的 `control_poll` 记录每次轮询间隔及当时可读结果年龄，包含重复使用的帧，主路按配置过滤过期结果。
  `render`记录主路叠加墙钟时间，按开始时刻分组，
  不与主帧逐一相加。GUI缩放/显示、JPEG、训练数据写盘等未单独分解。

### 测量限制与验证

脚本仅在本次进程中安装计时包装，退出后恢复函数；不改生产配置、坐标或时间戳。
每帧结束时向容量1024的旁路队列提交小记录，JSON序列化和写盘在独立线程。
帧关联最多保留256项；测量没有复制图像/掩码。队列满丢诊断记录并计数，写盘失败显式
报告且不停车。采样位于返回结果前，会增加少量调用/锁/队列开销；必须对照原运行控制日志，
不能把带诊断的测量当作零开销基准。队列丢样或写盘失败时，报告仅代表留存样本。
若进程被强制结束、缺少末尾写盘状态，报告`writer_status_present=false`、
`dropped_records=null`，不能当作零丢样完整记录。

无硬件回归覆盖平均值口径、真实异步结果、重复控制轮询、精确提交时间戳、过期结果保留、
HSV/危险观测不变、后端资源转发、有界关联和写盘失败。Pi整车实际耗时、脚本扰动量、
危险类识别指标及性能优化收益均**未验证**。CLI/YAML无迁移。

软件检查：新增诊断回归10项通过；关联感知/Hailo检查54项通过，已有
`test_perception_frame_renderer_keeps_latest_result_off_realtime_thread`的精确洋红像素
断言失败，单独未安装诊断包装运行仍可复现。未修改该渲染测试或生产实现。
