# 正式 match 感知耗时与实测

## 现有日志支持的结论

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
`rescue_vision.app.match:main`。`--` 后原样传正式match参数；相机、Hailo、近场、
UART、规划、采集和预览均由原运行入口装配和释放。会执行真实比赛动作，仍按原流程
预检、保持制动并等PA11开关或Enter。沿用平时同一启动命令的参数（包括空爪参考、采集/显示）。

例如在仓库根目录、实际Pi设备上：

```bash
.venv/bin/python manual_tests/match_perception_profile.py \
  --output output/match_profile_preview.jsonl -- \
  --config configs/runtime.match.yaml \
  --supervised-physical-stop-ready --start-area 2 --team-color red \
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
- `capture_to_submit = capture_to_read_end + read_to_prepare + prepare + prepare_to_submit`。
  主相机读帧和准备记录按同一 `(frame_sequence,capture_timestamp_ns)` 关联。
- `read_call`是读帧调用墙钟时间，和`capture_to_read_end`有重叠，不能重复相加。
- `inference`细分为`letterbox`、`hailo_bindings`、`hailo_ready_wait`、`hailo_submit`、
  `hailo_completion_wait`、`tensor_mapping`、`onnx_postprocess`、`pose_decode`和`inference_other`。
  Hailo等待包含主机调度、传输和实际执行，仍不是芯片硬件计时。
- `postprocess`细分为`target_hsv`、`center_axes`、`safe_zone_color`和`postprocess_other`。
  `target_mask_cleanup`包含在`target_hsv`里，不再相加。多目标调用在同帧累加。
  未调用的细分阶段记0，均值覆盖所有已处理帧。
- `result_to_detector_return`单列生产结果时间戳后、返回观测对象前的尾段；
  `control_first_seen.result_to_control`记录结果时间戳到正式step首次收到该帧，
  包含返回尾段、发布和控制调度。重复轮询不增加该样本，可能跳过的结果不会冒充被消费。
- `main`保留目标数、目标框总面积kpx、危险类数量和过期丢弃标志；过期处理也保留耗时。
  `near`记录真实CPU检测及采集到发布；`render`记录主路叠加墙钟时间，按开始时刻分组，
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
