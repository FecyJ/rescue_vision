# `evaluation`：任务目标离线评测

`pose_input_comparison.py`为独立原图Pose实验：`compare_pose_inputs()`注入现有后端与
唯一CameraModel，输出显式RawPixel/UndistortedPixel诊断关键点；
`summarize_comparisons()`比较同帧两路的数量、置信度、关键点与真实平均耗时，不声明真值指标。
现场与离线命令、资源生命周期及Pi首测见[原图Pose对照](../../../docs/原图Pose对照测试.md)。

`match_perception_profile.py` 为可选正式match计时诊断：`MatchPerceptionProfiler.installed()`
仅在诊断启动进程中安装阶段包装，`ProfileWriter`用有界后台队列写逐帧JSONL，
`read_report()`/`summarize_records()`按赛前/正式阶段计算均值和分位数。
`match_perception_replay.run_replay()` 接收运行配置、双路 `FrameSource` 和记录回调，
启动并回收正式感知线程，调用方可通过 `PacedImageSource` 生成同一单调时钟的回放帧。
命令、字段、Jetson 回放结果和实机验证范围见[感知耗时诊断](../../../docs/match感知耗时诊断.md)。

近场原图采用独立的 `near_camera.py`：`evaluate_near_camera_images()` 读取采集 JPEG，
保留文件名中的帧号/采集时刻，输出观测 JSONL、叠加图及报告；`score_near_camera_observations()`
按审阅标签评估逐图类别存在性、连通实体计数和可见端点误差。它不执行 IoU 实例匹配，
不与下述主相机逐对象指标混用。未能解码的文件及未匹配标签显式列出。
文件名最后两段为设备帧号和采集单调时间 ns，同时支持手动拍照的 `保存序号_帧号_采集时间.jpg`；保存序号不作为设备帧号。
计数同时报告正样本计数一致帧数和已分离的计数一致帧数；阴性空图不会掩盖分离失败。
调用命令、数据集条件和结果范围见[近场识别验收](../../../docs/近场相机识别验收.md)。

本包评测已经完成目标匹配的逐对象记录，输出分类别 precision/recall/F1、混淆矩阵、地面点误差、端到端时延和失败样例。它不读取模型输出张量，也不自行猜测真值与预测的对应关系。

## 常用函数和命令

| 入口 | 用途 |
| --- | --- |
| `TargetAnnotation` | 当前 sample 的人工类别、框和可选地面真值 |
| `observations_to_evaluation_records()` | 按框 IoU 将 `TargetObservation` 与 `TargetAnnotation` 一对一匹配 |
| `evaluate_records()` | 校验逐对象记录并计算完整报告 |
| `rescue-vision-evaluate` | 从 JSONL 读取记录并写 JSON 报告 |

`observations_to_evaluation_records()` 位于 `perception/evaluation_adapter.py`，因为它理解观测与框；指标计算位于本包。

## 1. 使用命令生成报告

评测流水线应先生成逐对象 `evaluation.jsonl`，然后执行：

```bash
rescue-vision-evaluate \
  reports/evaluation.jsonl \
  --output reports/evaluation-report.json
```

## 2. 加载配置和正式评测记录

```python
import json
from pathlib import Path

records_path = Path("reports/evaluation.jsonl")
records = [
    json.loads(line)
    for line in records_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
```

## 3. 计算评测报告

以下片段承接前文的 `records`：

```python
from rescue_vision.evaluation import evaluate_records

report = evaluate_records(records)
```

## 4. 写出报告

领域函数只返回 Python 对象；流水线负责把前文 `report` 写成 JSON：

```python
Path("reports/evaluation-report.json").write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    + "\n",
    encoding="utf-8",
)
```

这里读取的是实际评测 JSONL，而不是为调用函数临时构造几条理想记录。

## 5. 从观测生成逐对象记录

以下片段位于已经加载当前 `frame`、`sample_id/sample_tags`、人工 `annotations` 和模型 `observations` 的评测循环中：

```python
from time import monotonic_ns

from rescue_vision.perception.evaluation_adapter import (
    TargetAnnotation,
    observations_to_evaluation_records,
)

# annotations 来自当前 sample 的正式人工标注；
# observations 来自 TargetPoseDetector 对同一帧的输出。
result_timestamp_ns = (
    observations[0].result_timestamp_ns
    if observations
    else monotonic_ns()
)
evaluation_records = observations_to_evaluation_records(
    sample_id=sample_id,
    annotations=annotations,
    observations=observations,
    capture_timestamp_ns=frame.timestamp_ns,
    result_timestamp_ns=result_timestamp_ns,
    iou_threshold=0.5,
    tags=sample_tags,
)
```

调用方必须保证全部观测属于同一帧。无预测时，适配器为每个真值生成漏检；
无真值但有预测时生成误检。若正式评测需要比“类别无关 IoU 贪心匹配”更复杂
的关联规则，应显式修改适配器和测试，而不是在报告阶段暗中改匹配。

## 输入与输出语义

- `ground_truth_class: null` 表示误检。
- `predicted_class: null` 表示漏检。
- 二者不能同时为 `null`。
- 真值和预测地面点同时存在时才统计毫米误差；当前字段是 v3 K0 底面几何中心。
- 捕获时间和结果时间必须同时存在或同时缺失；只有一个时间戳属于
  schema 错误。两者存在时按 sample 统计端到端时延。
- 同一 `(sample_id, object_id)` 不能重复。

默认词表固定为五个 `TargetClass` 值，词表外类别会被拒绝，空输入也会被
拒绝。报告始终保留危险类 `blue_danger`；若没有危险真值样本，
`warnings` 会包含 `danger_class_has_no_ground_truth`。

报告中的 `per_class` 必须逐类审阅，危险类 `blue_danger` 单列。总体平均值不能掩盖危险目标漏检；`failures` 中的样例应回到原图、标注和模型输出联合复盘。

完整 JSONL schema 见 [`docs/数据集与评测.md`](../../../docs/数据集与评测.md)。

近场 `evaluate_near_camera_images(..., selected_only=True)` 仅回放标注中未排除的图片，
支持跨批次相对路径并核对逐图SHA256，叠加输出保持批次目录。`present_classes`独立于可为
`null`的数量；`cargo_per_class`调用正式`observe_near_cargo()`同时检查载荷存在性与计数。
排除图不作为负样本，缺失图会列入报告。入口`--selected-only`、1017首版资产及字段定义见
[近场调试数据](../../../docs/数据集与评测.md#近场原图调试数据)。全部在CPU离线执行，不打开硬件。
