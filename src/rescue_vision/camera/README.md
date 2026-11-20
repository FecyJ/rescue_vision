# `camera`：帧源、回放、显示与记录

本包统一真机和离线输入。所有帧源遵循 `FrameSource` 的 `start/read/stop` 生命周期并输出 `CameraFrame`；算法层只依赖这个协议，不直接创建 Picamera2 或外部进程。

## 常用类、函数和命令

| 入口 | 用途 | 关键行为 |
| --- | --- | --- |
| `CameraFrame` | 一帧 BGR 图、序号、采集时间和元数据 | `image_bgr` 只读；时间单位为 ns；`timestamp_source` 声明时钟来源 |
| `FrameSource` | 相机与离线源共同协议 | `read(timeout)` 交付一帧 |
| `Picamera2Source` | 正式采集首选真机源 | 保存曝光、增益、焦点等逐帧元数据 |
| `RpicamSource` | `rpicam-vid` 低开销真机源 | 不承诺完整传感器元数据 |
| `RecordingSource` | 严格回放记录目录 | 验证图片可解码且尺寸一致，保留原序号和时间 |
| `ImageDirectorySource` | 稳定顺序读取图片目录 | 按文件名排序并按 FPS 生成时间 |
| `VideoFileSource` | 读取普通视频 | 使用视频或覆盖 FPS 生成时间 |
| `FrameRecorder` | 有界异步写盘 | 队列满时返回 `False`，不阻塞主链路 |
| `OpenCvFrameViewer` | 可选缩放预览 | `Q/Esc` 返回 `False` |
| `record_session()` | 组合一个 `FrameSource` 和 `FrameRecorder` | 保证异常路径按相机、记录器顺序收尾 |
| `undistort_camera_frame()` | 保留帧身份并附加去畸变元数据 | 供自定义录制主循环复用 |
| `rescue-vision-record` | 配置驱动的正式录制入口 | 自动去畸变并写完整 session |

## 1. 从运行配置装配真机源

```python
from rescue_vision.camera.picamera2_source import Picamera2Source
from rescue_vision.camera.rpicam_source import RpicamSource
from rescue_vision.config import load_runtime_config

config = load_runtime_config("configs/runtime.match.yaml")

# 具体后端只在装配层选择，下游算法仍只接收 FrameSource。
source_class = (
    Picamera2Source
    if config.camera.backend == "picamera2"
    else RpicamSource
)
source = source_class(
    image_size=config.camera.image_size,
    fps=config.camera.fps,
    exposure_time_us=config.camera.exposure_time_us,
    lens_position=config.camera.lens_position,
    csi_port=config.camera.csi_port,
)
```

创建 `source` 时尚未打开相机。后续算法只依赖 `FrameSource`，不需要知道
当前选择的是 Picamera2 还是 `rpicam-vid`。

两种真机源的关键字参数 `exposure_time_us` 来自运行配置，正整数固定曝光时间，
`None` 保留自动曝光；当前各路生产值以[固定快门配置](../config/README.md#固定快门)为准，
增益与白平衡仍自动调整。
Picamera2 固定曝光使用 libcamera 的 `ExposureTimeMode=Manual` 控制。
修改后重新打开相机生效；单位、后端要求、配置迁移和真机验收见
[固定快门](../config/README.md#固定快门)。

配置驱动入口传入 `csi_port`：`0` 为 Pi 5 CAM/DISP0，`1` 为 CAM/DISP1。
Pi 5 的设备路径 `i2c@88000` 对应 CAM/DISP0，`i2c@80000` 对应 CAM/DISP1。
单相机的枚举编号 `Num: 0` 也可能位于 CAM/DISP1；接口配置须匹配实际设备路径。
两种后端在 start() 时由 `csi.py` 按物理总线路径解析相机编号，不依赖枚举顺序；
找不到指定接口时报告实际枚举列表，不改选另一台。枚举延迟导入 Picamera2，
因此 RpicamSource 的物理接口选择也需要系统 python3-picamera2。
底层直接调用仍可用 `camera_index`（默认 `0`；指定 csi_port 时以物理接口为准）；相机编号以
`rpicam-hello --list-cameras` 为准，增加第二路 CSI 后可能改变，不能把编号当作物理身份。
固定焦点相机（如 IMX219）使用 `lens_position=None`，不发送 AF/焦点控制。
帧元数据保存解析后的 `camera_index`、可选 `csi_port` 和 `image_coordinate_system="raw_pixel"`，
各路的序号分别从零开始，采集时间仍是统一单调 ns。

`RpicamSource` 的原始 YUV420 解码按目标 Raspberry Pi 5 PiSP 内存布局：
Y 行步长向上对齐到 128 字节，U/V 行步长为其一半，先读取完整带填充帧，
转换后只移除行尾填充，不缩放有效图像。当前近场请求820×616，实际Y步长896字节，
每帧827,904字节；JPEG采集与检测都直接消费去填充后的820×616原图。帧元数据的 `yuv_stride_bytes` 可用于诊断。
这项布局适用于本项目目标 Pi 5，不作为其它 ISP 的通用原始流解码约定。

## 2. 打开相机并读取最新帧

以下片段承接前文的 `source`。上下文管理器负责异常路径关闭相机：

```python
with source:
    frame = source.read(timeout=1.0)
    print(frame.sequence, frame.timestamp_ns, frame.image_bgr.shape)
    print(frame.metadata.get("sensor_timestamp_ns"))
```

两个真机源都会在后台持续排空输入，只向调用方交付最新完整帧。处理速度不足
时可能跳过旧序号，但不会积累越来越陈旧的帧。

安全区外参采集在 `Picamera2Source.start()` 后、`stop()` 前调用
`source.calibration_binding()` 获取实际 `camera_model`、`sensor_pixel_array_size`
和 `scaler_crop`，与内参逐项核对；逐帧实际焦点继续读取 `frame.metadata['lens_position']`。
未启动时调用会报错。底层读取由 `camera/calibration_binding.py` 的
`camera_binding_metadata()` 统一负责，棋盘/ChArUco采集也复用它。

`CameraFrame.timestamp_ns` 已统一映射到应用的 `CLOCK_MONOTONIC` 时间域。
`Picamera2Source` 优先使用 `SensorTimestamp`（传感器首行开始输出的时刻），并
在 `metadata["timestamp_source"]` 写入 `sensor_start_of_frame_monotonic`；缺失或
时钟域不可信时回退到 `host_frame_received_monotonic`。`RpicamSource` 使用 stdout
首批帧字节到达时刻，标记为 `host_frame_first_byte_monotonic`，它是延迟测量代理，
不是曝光真值。两种源都会保留 `frame_received_timestamp_ns`，用于拆分传输/解码
和推理等待时间。

## 3. 判断帧是否过期

以下片段使用前文读取的 `frame` 和同一份 `config`：

```python
import time

age_ms = frame.age_ns(time.monotonic_ns()) / 1_000_000
if frame.is_stale(
    time.monotonic_ns(),
    config.processing.max_observation_age_ms,
):
    # 下游应保守丢弃过期观测，而不是继续用于定位或决策。
    print(f"stale frame: {age_ms:.1f} ms")
```

## 4. 回放正式记录

```python
from rescue_vision.camera.replay import RecordingSource

with RecordingSource("recordings/session_001") as source:
    while True:
        try:
            frame = source.read()
        except EOFError:
            break

        # 回放帧已经保持 session 声明的 raw_pixel 或
        # undistorted_pixel 身份，不要再次盲目去畸变。
        print(frame.sequence, frame.metadata["image_coordinate_system"])
```

`RecordingSource` 会拒绝记录结构、图片解码、尺寸或坐标元数据错误。
`ImageDirectorySource`、`VideoFileSource` 更适合外部素材导入，不包含
session 配置和统计信息。

## 5. 正式录制命令

日常采集应使用命令，而不是自行拼装 `FrameRecorder`：

```bash
rescue-vision-record \
  --config configs/runtime.match.yaml \
  --output recordings/session_001 \
  --duration-seconds 10 \
  --display \
  --tag lighting=indoor_bright \
  --tag distance=near \
  --tag occlusion=none \
  --tag motion_blur=low \
  --tag background=official_mat \
  --tag target_pose=upright \
  --tag contact_state=isolated
```

命令会：

1. 按 `camera.backend` 创建真机源；
2. 在 `intrinsics_enabled: true` 时用 `CameraModel` 去畸变；
3. 写入统一 session 格式、`calibration_id`、有效像素比例、填充值和辅助流声明；
4. 使用 `FrameRecorder` 异步编码，正常关闭相机、线程和窗口。

`--display` 展示实际交给记录器的画面，预览缩放不改变保存分辨率；按 `Q/Esc` 正常结束并收尾 session。显示可能降低吞吐，性能门禁应另做一次不带 `--display` 的短录。

## 6. 在程序中使用旁路记录器

只有应用主循环需要同步保留其他状态时才直接使用 `FrameRecorder`。

### 6.1 加载记录所需配置和内参

```python
from pathlib import Path

import cv2
import yaml

from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.camera_model import IMAGE_BORDER_FILL_VALUE
config_path = Path("configs/runtime.match.yaml").resolve()
config = load_runtime_config(config_path)
camera_model = config.build_camera_model()
if camera_model is None:
    raise RuntimeError("任务目标记录需要启用内参")
```

### 6.2 创建帧源

以下片段承接前文 `config`，只创建对象，尚未打开相机：

```python
from rescue_vision.camera.picamera2_source import Picamera2Source
from rescue_vision.camera.rpicam_source import RpicamSource

source_class = (
    Picamera2Source
    if config.camera.backend == "picamera2"
    else RpicamSource
)
source = source_class(
    image_size=config.camera.image_size,
    fps=config.camera.fps,
    exposure_time_us=config.camera.exposure_time_us,
    lens_position=config.camera.lens_position,
    csi_port=config.camera.csi_port,
)
```

### 6.3 创建记录器

构造参数必须与实际提交图像一致。以下片段继续使用前文的 `config_path`、
`config` 和 `camera_model`：

```python
from rescue_vision.camera.recording import FrameRecorder

recorder = FrameRecorder(
    "recordings/session_001",
    image_size=config.camera.image_size,
    # 保存完整配置快照，后续才能复现这次采集。
    config_snapshot=yaml.safe_load(
        config_path.read_text(encoding="utf-8")
    ),
    session_tags={
        "lighting": "indoor_bright",
        "distance": "near",
        "occlusion": "none",
        "motion_blur": "low",
        "background": "official_mat",
        "target_pose": "upright",
        "contact_state": "isolated",
    },
    queue_capacity=config.recording.queue_capacity,
    image_format=config.recording.image_format,
    image_coordinate_system="undistorted_pixel",
    calibration_id=camera_model.calibration.calibration_id,
    valid_pixel_ratio=(
        cv2.countNonZero(camera_model.valid_mask)
        / camera_model.valid_mask.size
    ),
    undistort_fill_value=IMAGE_BORDER_FILL_VALUE,
)
```

### 6.4 去畸变并提交一帧

上下文管理器按异常安全顺序打开和关闭相机、写盘线程。提交帧继续保留原始
采集序号和时间：

```python
from rescue_vision.camera.record_cli import undistort_camera_frame

with source, recorder:
    raw_frame = source.read(timeout=1.0)
    frame_to_store = undistort_camera_frame(
        raw_frame,
        camera_model=camera_model,
    )
    accepted = recorder.record(frame_to_store)
```

`accepted=False` 表示有界队列已满；应用可记录告警，但不能改为无界堆积或阻塞实时感知。完整现场流程和标签要求见 [`docs/数据采集工具使用.md`](../../../docs/数据采集工具使用.md)。

## 文件定位

| 文件 | 用途 |
| --- | --- |
| `csi.py` | Pi 5 物理 CSI 接口选择，相机编号解析 |
| `calibration_binding.py` | 读取 Picamera2 实测型号、传感器尺寸、裁剪，或从 Jetson 帧记录固定 Argus 模式和 DAC |
| `frame.py` | `CameraFrame`、`FrameSource` |
| `picamera2_source.py` | 带逐帧元数据的最新帧源 |
| `rpicam_source.py` | 基于 `rpicam-vid` 的最新帧源 |
| `replay.py` | 图片、视频和记录目录回放 |
| `recording.py` | 有界异步记录器 |
| `record_cli.py` | 配置驱动录制工作流 |
| `viewer.py` | 录制与检查命令共用的 OpenCV 查看器 |

Pi 对照采集复用 `RpicamSource.command()` 的实际像素参数和
`decode_yuv420()` 的 PiSP 步长/I420 转换。短录结束后按输出帧序号处理
rpicam 元数据，操作见[采集手册](../../../docs/数据采集工具使用.md#pi-与-jetson-对照采集)。

## Jetson与统一相机创建
去畸变/检测扩展复用同一 `run_tuning_preview(..., process=...)`，处理器只接收当前原图并返回
保留同一帧号、采集时间的去畸变画布；推理和叠加也只使用该帧。
`--record-interval-seconds` 同时记录 `recording/` 原图和 `processed/` 去畸变/叠加图，后者声明
undistorted_pixel、标定ID、有效像素比例与填充值。原图亮度统计仍使用未叠字原图。
处理器与检测器的装配、结果回调由CLI负责，模型和相机均在退出临时ISP前关闭。
专用入口 `manual_tests/far_camera_perception.py` 默认去畸变并检测；原入口通过 `--undistort` / `--detect` 按需启用。
完整参数和结果记录见[远场检测预览](../../../manual_tests/README.md#远场去畸变与检测预览)。

远场分项对照入口为 `manual_tests/far_camera_preview.py`，默认读取
`configs/runtime.match.yaml`。`build_camera_source(settings, argus_controls=ArgusControls(...))`
可为Jetson显式指定白平衡模式、时域降噪及锐化模式/强度；省略时保留系统默认。
这些诊断覆盖不写回运行YAML。`jetson_tuning.render_isp()` 复用仓库权威ISP系数选择
黑电平、AWB参考、CCM、LSC；`temporary_isp()` 在采集前安装并重启Argus，帧源关闭后恢复。
`run_tuning_preview()` 拥有注入帧源、窗口及可选有界记录器，启动失败和异常均释放资源。
图像仍为经ISP处理的全尺寸BGR `raw_pixel`，帧时间为主机完整收帧的单调ns代理；
同帧实际曝光/增益需显式启用元数据插件，未知值保留null。
操作、权限和完整参数以[分项预览](../../../manual_tests/README.md#远场-argusisp-分项预览)为准。
正式 CAM1 ISP 默认关闭暗角补偿，选择 `--isp-modules black-level awb ccm lsc` 时临时开启两处开关并应用参考表。

所有配置驱动入口现在使用 `from rescue_vision.camera.build import build_camera_source`，
调用 `source = build_camera_source(config.camera)`；近场同理传config.near_camera。
创建时不打开设备。沿用start/read/stop，退出或异常必须stop。
旧示例中直接二选一source_class仅适用于Pi，不能用于Jetson。
`JetsonSource` 使用独立GStreamer进程和单帧leaky queue，线程持续排空并发布只读BGR最新帧。
采集子进程从空设备读标准输入，`gst-launch-1.0` 使用 `--no-position` 关闭终端进度计时，
避免覆盖标定等交互提示。相机诊断与错误仍输出到终端，像素继续走独立管道。
正式配置两路都通过 `rotation_deg: 180` 在 `nvvidconv` 中旋转后再发布。
帧元数据记录 `rotation_deg`，`raw_pixel` 以旋转后的全尺寸画布为准。
远场的 `exposure_compensation_ev` 由 Argus 在采集阶段应用，帧元数据记录
`requested_exposure_compensation_ev`。固定快门的曝光时间仍由 `exposure_time_us` 指定。
配置用法见[Jetson 相机配置](../config/README.md#jetson-推理和相机配置)。
采集子进程移除 `DISPLAY` 和 `WAYLAND_DISPLAY`，避免远程桌面的 EGL 环境导致
Argus 创建 FrameConsumer 失败。调用进程保留原显示环境，可继续打开 OpenCV 窗口。
主机完整接收时间为monotonic ns代理时间，不是曝光时间；采集元数据未知项保留null，
实际曝光与请求值分开。stop向带`-e`的GStreamer发送SIGINT，读线程继续排空至EOS，
使Argus正常释放会话；2秒仍不退出则kill，随后回收线程、管道；焦点fd在EOS前关闭，保证有电停放镜头。
2026-11-06两路各三次启停及双路30秒复测均成功，退出约0.82～0.87秒，
该轮Argus日志无残留会话清理警告。详细流程与标定条件见
[Jetson部署](../../../docs/Jetson部署.md)。

可选 `argus_metadata_plugin` 通过同一个 `JetsonSource` 启动独立的 GStreamer appsink
进程。每个 BGR 缓冲携带对应 EGL 帧的 Argus 反馈，IPC 将元数据与像素写在同一条记录。
`requested_exposure_time_us` 是请求，`sensor_exposure_ns` 和 `exposure_time_us` 是
Argus 反馈，寄存器量化及实际读出另行核验。反馈还包括增益、四通道 AWB、锁定状态、
实际模式、帧号、传感器 SOF、可用的硬件 TSC SOF/EOF、GStreamer PTS 和协商 caps。
这些时间分列记录。应用帧时间仍取主机收齐 BGR 时的 MONOTONIC ns。
`argus_source_clip_left/top/right/bottom` 记录归一化流裁剪边界。插件仅在完成事件与
EGL 帧的 capture ID 一致时读取并写入四项；缺少对应事件时字段省略。
`scaler_crop` 表示传感器像素阵列坐标，仍保留 null。实测绑定见
[相机实测](../../../docs/Jetson摄像头复现实测_20261113.md#argus-裁剪补测)。
构建和配置见[Argus 同帧反馈](../../../deployment/jetson/README.md#argus-同帧反馈)。
颜色对照可用 `nv12_colorimetry` 指定进入 `nvvidconv` 的矩阵和量化范围，
元数据保存请求和协商 caps。

## Jetson可选DW9817手动固定焦点
Jetson配置新增成对的focus_device和focus_position，后者为0..1023的DAC码；
Pi的lens_position（屈光度）不作数值映射，两个Pi后端拒绝这些字段。
JetsonSource先等首帧证明相机模块已供电，再设置并读回V4L2控制、丢弃调焦前的最新帧。
采集期间持有fd，stop先关闭镜头再停止视频，保证停放镜头时供电仍在；启动失败也按此顺序回收。
本机`configs/runtime.jetson.match.yaml`使用`/dev/rescue-far-focus`和DAC 480。
需先安装`deployment/jetson/99-rescue-focus.rules`，不能写死枚举顺序产生的subdev编号。
480已通过当前桌面扫焦，实际安装后的工作距离仍须复核。
帧元数据 `focus_position` 来自启动时的驱动控制读回。标定采集用
`capture_binding(source, frame)` 从帧记录 Argus 指定的 sensor ID、固定模式、方向及焦点值。
会话同时保存帧源的 BGR 分辨率。标定命令与产物字段见[标定流程](../calibration/README.md)。
驱动源码、原生编译证据与纯软件支持边界见[驱动说明](../../../deployment/jetson/README.md)。
