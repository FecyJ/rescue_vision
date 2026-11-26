# `calibration`：相机与地面标定

本页是相机内参、地面映射与近场爪内包络的操作说明。内外参脚本默认使用本目录下的路径；近场包络工具从仓库根目录运行。现场生成的 `calibration_captures/` 和 `output/` 已被 Git 忽略。运行时结构和坐标边界见[项目结构](../../../docs/项目结构.md)。

## 紫色出发区自动更新近场爪内包络

每次启动正式比赛后，默认在首次发车前复用本节的紫底描线算法，成功后立即在当前进程采用新包络。
需要将包络保存为 profile 时，使用下方手动命令。[match 发车流程](../app/README.md#发车前近场夹爪校准)

将小车放在紫色出发区，保持静止、**空爪闭合**，让紫色地面覆盖整个爪内视野，再运行：

```bash
.venv/bin/python manual_tests/update_near_gripper_envelope.py
```

先退出占用近场相机的程序。脚本只打开 `configs/runtime.match.yaml` 的 `near_camera`，
沿用后端、接口、分辨率、旋转、曝光和焦点，不打开主相机、UART 或模型，不发运动和舵机指令。
默认收集 9 张不同原图取中位数，不开窗口，纯 SSH 可用；短时断帧继续等待，Ctrl+C 退出并释放相机。
可用 `--frames` 修改采样数，`--config` / `--profile` 指定实际运行配置和近场 profile。

脚本按紫色色调和饱和度分离地面，阴影下的紫色一起保留，过滤灰爪、白挡板、黑胶带与孤立噪点。
再选爪内的地面连通域，平滑左右内缘，各输出 24 个点。挡板两侧的紫色窄条继续约束后端，
不会把挡板上沿当成包络末端。旧包络只帮助选择爪内区域，不限制新线必须贴着旧线。
紫色不足、夹爪未闭合或内壁可见范围不足时报告实际原因，原 profile 保持不变。
务必空爪且不要让爪内跨出紫色地面：静态物块遮挡或紫地边缘都可能被描成边界。

默认直接替换 profile 的 `left_inner_edge_normalized`、`right_inner_edge_normalized`，
保留其他参数和注释；重启 match 或近场预览生效，HSV 与模型共用，无配置格式迁移。
坐标为原生 `RawPixel`，不缩放、不去畸变；归一化分母与检测器一致，为 `(width, height)`。
原图帧号与采集单调时间 ns 保留在报告中，中位图是合成参考，不冒充某一张实采帧。
本工具不更新模型的空爪参考特征、夹臂转轴或尖端参考。

只生成对照，或使用已采集的同姿态紫底空爪原图：

```bash
.venv/bin/python manual_tests/update_near_gripper_envelope.py --preview-only
.venv/bin/python manual_tests/update_near_gripper_envelope.py \
  --image data/20261122_191231_432415_near/00000681_1418257826263.jpg --preview-only
# 目录应只放同一安装、同一闭爪姿态的空爪紫底原图，不能直接使用整场比赛采图目录
.venv/bin/python manual_tests/update_near_gripper_envelope.py --images data/near_empty_purple
```

默认输出 `output/near_gripper_envelope_时间戳/`，也可用 `--output-dir` 指定新目录。
其中 `median.png` 是取中位数后的原图，`purple_mask.png` 是选中的爪内地面，
`before_after.png` 用橙色画旧线、绿色画新线；`profile.before.yaml` / `profile.after.yaml`
保存修改前后文本，`report.json` 保存输入、像素点列和分割参数。实时采集还保存运行配置快照、每张原图及同帧元数据。
需要回退时，将 `profile.before.yaml` 原样覆盖回原 profile。备份中的相对路径仍以原 profile 所在目录解释。

无硬件回归覆盖阴影、纹理/胶带、白挡板、噪点、中位数去干扰、断帧等待、去重、资源释放及只改两条内缘。
11 月 20 日及 22 日紫底空爪实拍已离线对照；11 月 22 日 Jetson CAM0、820×616 实时采集
9 张原图并正常释放相机，当前非紫底画面被拒绝且原配置未改。紫底实时描线精度与带载效果未验证。

## 使用顺序

1. 固定相机、分辨率、裁剪和焦点后采集棋盘图；
2. 用这批图片比较三种模型并选择内参；
3. 固定机器人在场地全局原点，按定位模板把 ChArUco 板放到多个站位并拍照；
4. 在 JSON 中记录每张照片的实体参考点全局坐标，运行脚本自动检测标定板角点并求解地面映射；
5. 验收产物后再写入 `configs/runtime.match.yaml`。

前两步是内参标定，只依赖相机和棋盘；后三步是外参与地面映射标定，必须承接已经
验收的 `selected_calibration.json`，并等相机和机器人安装姿态最终固定后再执行。
不要把不同相机、焦点、分辨率、裁剪或安装条件的产物混用。

## 第一部分：内参标定

内参描述相机自身的投影和镜头畸变，负责 `RawPixel → UndistortedPixel`。这一部分
不使用机器人地面坐标，也不求相机安装姿态。

### 内参命令与产物

| 命令或入口 | 用途 | 主要产物或结果 |
| --- | --- | --- |
| `python -m rescue_vision.calibration.capture_chessboard_images` | 相机条件固定后采集内参样本 | 棋盘原图、检测图、逐帧元数据 |
| `python -m rescue_vision.calibration.calibrate_intrinsics` | 比较三种模型并选择内参 | `selected_calibration.json`、模型比较和诊断图 |
| `CameraModel.from_json()` | 独立加载并检查内参产物 | 默认拒绝 `quality.usable=false` |

### 内参固定条件

同一套内参只适用于相同的相机与镜头个体、`2304 × 1296` 取流分辨率、裁剪模式和
固定 `LensPosition`。改变其中任一条件，或重新选择 `new_K`，都必须重新求解并验证
内参；不能只凭肉眼观察去畸变图判断质量。

### 1.1 采集内参棋盘图

标定板为 12×9 个实体方格、11×8 个内角点。测量实际方格边长，并让棋盘覆盖画面中央、四角、边缘、近处、远处和多种倾角。避免同一姿态重复采样。

```bash
.venv/bin/python -m rescue_vision.calibration.capture_chessboard_images \
  --config configs/runtime.match.yaml \
  --target 30
```

从仓库根目录运行。入口只打开配置里的主相机，正式 Jetson 配置使用
CAM1、模式 1、2304×1296、180° 和固定焦点 DAC 410。点击预览窗口后按空格或 Enter
拍照，数字键盘 Enter 也可用。预览开启时也可以在启动程序的终端按 Enter 拍下一张新帧。
终端先显示正在检查的帧号，检测到完整 88 个角点才保存并计数。换一个姿态停稳后再拍，
达到目标张数自动退出。也可在窗口按 Q 或 Esc，或在终端输入 `q` 后按 Enter 退出。

单帧角点检查默认最多等待 6 秒。到期会显示该帧号并返回预览，调整棋盘后可以重拍。
检查期间可从窗口或启动终端退出。需要给难检角点更多时间时，可用
`--detection-timeout-s` 指定等待秒数。

默认打开预览窗口。通过 SSH 启动时，指定正在查看的桌面会话及其授权文件。
本机 Jetson 的 VNC 桌面 `:2` 可用以下命令打开预览：

```bash
DISPLAY=:2 XAUTHORITY=/run/user/1000/gdm/Xauthority \
  .venv/bin/python -m rescue_vision.calibration.capture_chessboard_images \
  --config configs/runtime.match.yaml --target 30
```

无法打开预览时，入口会报告显示环境并退出。需要纯终端操作时显式加 `--terminal`，
按 Enter 拍下一张新帧，输入 `q` 后按 Enter 退出。

树莓派用 `--config` 指定实际 Pi 运行配置，焦点来自该配置的 `camera.lens_position`，
可用 `--lens-position` 覆盖为固定屈光度。比赛运行应复用采集时的相机条件。

输出：

```text
calibration_captures/chessboard_2304x1296_时间戳/
├── images/
├── detected/
├── session.json
└── images.jsonl
```

`images/` 保存 2304×1296 的未叠字畸变原图，`detected/` 保存同帧角点图。
`session.json` 保存运行配置路径、拍摄条件和可取得的标定绑定。逐图记录原帧号、
单调时钟 `timestamp_ns`、时间来源及同帧相机元数据。终端输出的会话路径可直接用于
下节的 `--session`。

### 1.2 求解并选择内参模型

脚本比较标准针孔、Rational 针孔和 OpenCV Fisheye 模型。选择依据是 K 折验证集重投影 RMSE，而不是只看全量拟合误差。
默认验收上限为 3.0 px，可用 `--maximum-usable-cv-rmse` 覆盖。验收线用于本次求解，
已生成的 JSON 保留当时写入的质量结论。

```bash
python -m rescue_vision.calibration.calibrate_intrinsics \
  --square-size-mm 15.0 \
  --folds 5
```

指定采集批次：

```bash
python -m rescue_vision.calibration.calibrate_intrinsics \
  --session src/rescue_vision/calibration/calibration_captures/chessboard_2304x1296_YYYYMMDD_HHMMSS \
  --square-size-mm 15.0
```

输出目录带时间戳：

```text
output/intrinsics_YYYYMMDD_HHMMSS/
├── comparison.json
├── selected_calibration.json
├── selected_calibration.npz
├── models/
└── diagnostics/
```

树莓派采集的 `selected_calibration.json` 示例：

```json
{
  "calibration_id": "intrinsics_YYYYMMDD_HHMMSS",
  "model_type": "pinhole_rational",
  "image_size": [2304, 1296],
  "camera_model": "imx708_wide",
  "sensor_pixel_array_size": [4608, 2592],
  "scaler_crop": [0, 0, 4608, 2592],
  "camera_matrix": [[...], [...], [...]],
  "distortion": [...],
  "new_camera_matrix": [[...], [...], [...]],
  "lens_position": 1.0,
  "quality": {"usable": true}
}
```

树莓派通过 `camera_model`、`sensor_pixel_array_size`、`scaler_crop` 和
`lens_position` 绑定相机条件。Jetson 求解时从采集会话写入
`camera_backend: "jetson"`、`sensor_id`、`sensor_mode`、`rotation_deg` 和
`focus_position`；这些字段与 `image_size` 一起绑定 Argus 相机、固定传感器模式
及其输出几何、像素方向和镜头 DAC。Argus 管线未测得的 sensor array / crop 和
Pi 屈光度字段保留为 null。更换相机模组、驱动改变模式裁剪或调整焦点后重新采集。
已有同条件的 Jetson 棋盘会话可直接重跑内参求解，以保留已有会话记录的绑定字段。
`calibration_id` 是内参参数集的非空、可读身份。内参标定脚本默认使用输出
目录名生成它，也可通过 `--calibration-id` 指定。地面映射必须原样复制这个
值；它用于阻止不同 `K/D/new_K`、模型、分辨率或焦点条件的标定产物混用。
它不是 schema 版本、Git 提交、文件校验和、相机序列号或场地位置。
JSON 重排不需要改变 ID；只要实际标定条件或参数改变，就必须生成新 ID 并
重新制作地面映射。

`comparison.json`、`models/` 和 `diagnostics/` 保存评测与求解细节，不是运行时
内参 JSON。当前格式不再写入 `schema_version`；旧的缺少 `calibration_id` 或
包含旧顶层字段的 JSON 必须重新生成，不做兼容猜测。

部署前检查：

- `selected_calibration.json` 中 `quality.usable` 必须为 `true`；
- 比较交叉验证 RMSE、最大单图误差和位姿求解成功率；
- 查看各模型诊断图，尤其是图像边缘直线和有效区域；
- 用独立于标定集的图片/测量点做验证。

`CameraModel.from_json(...)` 默认拒绝 `quality.usable=false` 的结果。

### 1.3 控制去畸变黑边

去畸变的视野保留越多，边缘越可能出现无法从原图采样的区域。运行时会把这些像素统一填为与 YOLO Letterbox 一致的灰度 `114`；应在生成 `new_K` 时处理有效视野取舍，不要在录制后直接裁图：

```bash
# 针孔 / Rational 模型：减小 alpha 会减少黑边，但也会缩小有效视野
python -m rescue_vision.calibration.calibrate_intrinsics \
  --square-size-mm 15.0 --alpha 0.0

# Fisheye 模型：减小 balance 会减少黑边，但也会缩小有效视野
python -m rescue_vision.calibration.calibrate_intrinsics \
  --square-size-mm 15.0 --balance 0.0
```

默认值均为 `0.35`，应结合诊断图、`CameraModel.valid_mask` 的有效比例和比赛
所需视野选择。参数变化会生成不同的 `new_K`；确定新参数后必须使用新的
`calibration_id`，并重新制作所有依赖旧标定的地面映射和任务数据。不能只
修改 `selected_calibration.json` 中的数值。

## 第二部分：外参与地面映射标定

外参描述相机相对机器人地面系的安装姿态，并生成
`UndistortedPixel ↔ GroundPoint` 所需的地面映射。外参统一使用 ChArUco 板，原图可先行采集。
安全区采样与标定板外参求解都需要通过质量检查、尺寸及相机绑定匹配的
`selected_calibration.json`。地面映射用 `calibration_id` 关联对应的 `K/D/new_K`。

### 外参命令与产物

| 命令或入口 | 用途 | 主要产物或结果 |
| --- | --- | --- |
| `python -m rescue_vision.calibration.capture_extrinsics_charuco` | 用可局部检测的 ChArUco 板采集多站位图片 | `board_calibration.json`、原图和检测图 |
| `python -m rescue_vision.calibration.capture_extrinsics_safe_zone` | 每站输入机器人实测位姿，采集安全区多帧像素关键点；不计算外参 | `session.json`、各站 `station.json` / `frames.jsonl`、可选原图 |
| `python -m rescue_vision.calibration.calibrate_extrinsics_ground` | 站位均衡筛点并求物理外参与地面映射 | `ground_mapping.json`、BEV 和误差诊断 |
| `load_runtime_config(...).build_geometry()` | 实际运行时联合装配内参与地面映射 | 校验分辨率、标定 ID、质量和物理一致性 |

多图外参流程的可测试入口包括 `load_board_calibration()`、
`validate_capture_session()`、`fit_station_robust_homography()` 和
`field_points_to_robot_ground()`，负责读取站位和采集条件、均衡筛点和留一验证，
以及转换到机器人地面系。
ChArUco 相关入口为 `create_charuco_board()`、`detect_charuco_board()`、
`charuco_points_field_mm()` 和 `charuco_detection_jitter_px()`。

### 外参固定条件与坐标

外参只适用于相机相对机器人未改变的安装位置和姿态。机器人地面系原点为两驱动轮
接地点连线中点，`x` 向前、`y` 向左、`z` 向上，单位 mm。安装位姿、内参或
`new_K` 变化时必须重新制作地面映射。

### 安全区关键点采集（仅采集）

采集现场安全区的像素关键点及机器人实测位姿。下面的命令使用当前 Jetson CAM1、
模式 1、DAC 410 对应的内参。采样数据可用于检查地标或投影误差。

```bash
.venv/bin/python -m rescue_vision.calibration.capture_extrinsics_safe_zone \
  --config configs/runtime.match.yaml \
  --intrinsics src/rescue_vision/calibration/output/intrinsics_jetson_dac410_screened15_20261119_174834/selected_calibration.json \
  --safe-zone-color red \
  --save-images --display
```

默认本会话所有检测框均按红色安全区记录和显示；蓝区采集加
`--safe-zone-color blue`，也可显式指定 `--safe-zone-color red`。
该参数是人工指定的已知场地身份，覆盖HSV推断的红/蓝/未知结果；
`session.json` 和各站 `station.json` 的 `safe_zone_color` 保存该选择。
同一会话应只面向所指定颜色的安全区，换颜色时另开会话。

安装/重新安装项目后也可使用 `rescue-vision-capture-extrinsics-safe-zone`。
默认新建本模块下 `calibration_captures/safe_zone_时间戳/`，可用 `--session` 指定
**尚不存在**的目录。入口为终端交互，省略 `--display` 无需显示器，不打开近场、UART 或电机。
`--intrinsics` 只覆盖本次内参，省略时读取配置的 `geometry.intrinsics_path`。工具只装配
内参和检测器，核对相机模式、像素方向和焦点读回。采集目录的 `runtime.yaml` 是基础配置
副本，`intrinsics.json` 保存实际使用的内参，`session.json` 记录来源路径。
若要使用现有地面映射复核安全区单帧位置和航向，见[人工测试](../../../manual_tests/README.md#安全区单帧位置与航向测试)。

每个站位先停车，再在提示处输入，例如 `100 -200 90`，表示轮轴中心的场地
`x=100 mm, y=-200 mm`、航向 `90°`。中心十字为原点，`+x` 向右、`+y` 朝红区；
0° 朝 `+x`，正角逆时针。采集期间保持机器人、相机与安全区不动；本入口没有
运动控制或遥测停稳判定。采完可移动到下一站重新输入，`q`、EOF 或 Ctrl+C 退出。
不同站位应覆盖近远、左右及不同航向；安装改变后另开采集会话。

`--display` 打开安全区检测窗口：等待终端输入位姿时持续检测并显示，采集期间显示
`Collecting 已采帧数/目标帧数`，画面叠加安全区框、人工指定的红/蓝身份、检测置信度、
有效K0/K1/K2标签、帧号及采集到检测结果的耗时。预览始终使用去畸变画布，
原图推理模式也先用同一 `CameraModel` 转换显示图像；采集中的显示复用该样本
检测结果，不重复推理、不修改保存的原图。输入位姿前的预览帧不计入本站样本。
位姿仍在**终端**输入；点击窗口按Q/Esc、关闭窗口或Ctrl+C退出，当前已写入的样本
会保留并标记中断。窗口事件由主线程处理，同步推理期间需等待本次推理返回。
此选项需要可用本地图形显示环境；SSH无显示器时省略它。

每站只消费输入完成后采集的新帧，旧帧、重复帧不计数。默认采10帧，空检测帧也计数，
避免无限等待；8秒采集预算在读取/推理调用之间检查，不能抢占正在执行的同步推理。
检测阈值复用 `perception.detection_threshold` / `k0_threshold`。默认使用去畸变推理，
加 `--raw-inference` 可做原图对照，输出始终是固定 `CameraModel/new_K` 的
`undistorted_pixel`。静态批次的检测年龄上限使用本次采集预算，允许正常推理延迟，
不改写采集时间，也不使用旧外参投影或现有210 mm地面偏差修正。

产物结构：

```text
safe_zone_时间戳/
├── session.json          # 相机实测条件、坐标语义、TensorRT 引擎和 manifest 路径、采集参数
├── runtime.yaml          # 原运行配置快照，仅作追溯，原相对路径未重写
├── intrinsics.json       # 本次使用的完整内参，保留 K/D/new_K 与 calibration_id
└── station_001/
    ├── station.json      # 输入位姿、逐点均值/标准差/置信度/样本数、批次状态
    ├── frames.jsonl      # 每个新帧的全部安全区观测、缺失点及相机元数据
    └── *_raw.png         # 仅 --save-images：原生 raw_pixel、无叠加、无缩放
```

`frames.jsonl` 每帧立即写入并 flush；中断、超时或异常仍写入本站已有数据的
`station.json`，`status` 分别为 `interrupted`、`timeout` 或 `error`。
`complete` 仅表示凑齐采集帧数，不表示关键点齐全或外参合格；
`has_averaged_keypoints` 表示是否至少有一个点达到样本数要求。
每个关键点的 `sample_count` 是其有效样本数，`mean_uv` 是等权算术平均，
`std_uv_px` 是总体标准差，`mean_confidence` 为样本置信度平均；样本不足时
`mean_uv=null`，不以零、框角或其他点补齐。均值仅供后续选点，不能凭均值隐藏抖动。

逐帧观测、平均结果与预览都使用 `--safe-zone-color` 指定的身份，不因HSV无法判色
丢弃关键点；HSV颜色比例继续保留作诊断。同帧多个框均赋予指定颜色，保留各框
逐帧证据，但该帧不混入平均，避免把不同实例任意合并。
K0 为入口中心地面基准点，K1/K2 仅表示**当前图像**左/右角点，并非固定场地角点身份；
后续换算仍须结合实测安全区地标与本站位姿确定对应关系，不可跨站直接按槽位拼接。
采集器不转换场地/机器人坐标、不估计位姿、不生成 `ground_mapping.json`，
本产物也不是现有 `calibrate_extrinsics_ground` 所需的标定板 JSON。
正常与异常退出都会停止相机并关闭推理后端。Jetson CAM1、TensorRT 和 VNC 预览已实测，
单站 10 帧均检出 K0/K1/K2 并保存平均值。验证使用启动测试坐标，实测位姿与投影精度未验证。

可测试逻辑在 `safe_zone_samples.py`：`parse_robot_pose()`、`average_keypoints()` 与
`collect_station()`。后者接收已启动 `FrameSource`、检测器和 `CameraModel`，
借用资源且不关闭；资源所有者负责 `try/finally` 收尾，时间均为主机单调 ns。
`collect_station(on_sample=...)` 在每帧写入并flush后通知显示回调，传入模型输入帧
（随推理模式为 `raw_pixel` 或 `undistorted_pixel`）、同帧去畸变坐标观测及已采帧数。
`collect_station(safe_zone_color=SafeZoneColor.RED)` 和 `SafeZoneCapturePreview` 的
同名参数使用一致的人工身份；`assign_safe_zone_color()` 仅在采集边界生成观测副本，
保留关键点与其他质量信息，不修改正式感知结果。
`safe_zone_preview.py` 的 `SafeZoneCapturePreview` 借用同一帧源与检测器，负责非阻塞
轮询终端和同帧叠加；调用者须在退出时调用 `close()` 释放其窗口。

### 2.1 固定机器人并采集多站位 ChArUco 图

固定相机后，把两驱动轮接地点连线中点放在场地原点 `(0, 0)`，车头朝场地 `+y`。
机器人 `+y`（车左）对应场地 `-x`。整个采集过程中固定机器人，只移动标定板。
板须贴地，按设定角度摆放。推荐 6 个站位，覆盖近远和左右，前 5 站拟合，最后 1 站
独立验收，并放在拟合站位坐标范围内。

下面是仓库 A4 版的采集命令。其他板须按印刷规格修改格数、尺寸和字典。

```bash
# A4 ChArUco
.venv/bin/python -m rescue_vision.calibration.capture_extrinsics_charuco \
  --config configs/runtime.match.yaml \
  --squares-x 7 --squares-y 5 \
  --square-size-mm 35.0 --marker-size-mm 25.0 \
  --dictionary DICT_5X5_100 \
  --minimum-charuco-corners 8 \
  --board-rotation-degrees 0 \
  --max-detection-scale 2.0 \
  --session src/rescue_vision/calibration/calibration_captures/charuco_YYYYMMDD_HHMMSS
```

ChArUco 板的打印面朝向相机。标记 OpenCV 板原点侧外框角，按脚本提示输入板框到图案
边缘的左右及上下边距、采集张数，再逐站输入标记外框角的场地坐标，单位 mm。
板图的 `y` 轴朝打印图案下方，求解先翻转 `y` 轴，再按 `--board-rotation-degrees`
应用平面旋转角。

在预览窗口按 Enter、数字键盘 Enter 或空格拍摄，也可在启动终端按 Enter。
SSH 下加 `--terminal` 直接使用终端操作。窗口打不开时自动切到终端模式。
通过角点数量、分布、连续帧稳定性和清晰度检查后，立即保存原图、检测图并更新
`board_calibration.json`。最后一张自动标为 `holdout`。终端输入 `q` 或在窗口按 Q/Esc
退出，已写入样本会保留。

采集使用运行配置中的主相机。Jetson 保存原生 BGR 图，同时把模式、方向和实际焦点
写进 `session.json`。Pi 如需指定固定焦点可用 `--lens-position`。省略 `--session`
时自动创建时间戳目录，退出时释放相机和窗口。

### 2.2 检查或编写 ChArUco 标定 JSON

采集脚本自动生成 `board_calibration.json`。手工整理时参考
[`board_calibration_charuco.example.json`](board_calibration_charuco.example.json)，
填写图片相对 JSON 的路径和 `board_origin_outer_corner_global_mm`。至少需要 3 张
`fit` 图片和 1 张 `holdout` 图片。板类型固定为 `charuco`，普通棋盘格照片需要换用
ChArUco 板重新采集。旧照片和已部署的地面映射可以继续留存。

采集和求解需要 OpenCV ArUco 模块。Jetson 系统的 OpenCV 4.5 可处理仓库 A4 7×5 版。
脚本统一用从图案左上角开始、逐行向下的角点 ID。当前偶数行印刷布局需要 OpenCV 4.6
或更新版本。

### 2.3 求解外参与地面映射

脚本默认读取仓库根目录的 `configs/runtime.match.yaml`，从
`geometry.intrinsics_path` 获取内参，并通过 `load_runtime_config()` 与
`CameraCalibration` 的同一套校验加载 JSON。支持 pinhole、pinhole_rational
和 fisheye，默认拒绝 `quality.usable=false`、分辨率不匹配或配置未启用的内参。

默认用法：

```bash
python -m rescue_vision.calibration.calibrate_extrinsics_ground \
  --config configs/runtime.match.yaml \
  --session src/rescue_vision/calibration/calibration_captures/ground_mapping_YYYYMMDD_HHMMSS
```

也可以显式指定另一份运行配置：

```bash
python -m rescue_vision.calibration.calibrate_extrinsics_ground \
  --config configs/runtime.match.yaml \
  --board-calibration src/rescue_vision/calibration/calibration_captures/ground_mapping_YYYYMMDD_HHMMSS/board_calibration.json
```

`--intrinsics` 仅作为诊断或临时覆盖；未指定时不得再按时间戳自动挑选内参：

```bash
python -m rescue_vision.calibration.calibrate_extrinsics_ground \
  --intrinsics src/rescue_vision/calibration/output/intrinsics_YYYYMMDD_HHMMSS/selected_calibration.json
```

脚本会逐张读取 JSON 中的原始图片并自动寻找角点。检测失败、图片尺寸或焦点与内参
不匹配、站位重复/共线、holdout 位于 fit 覆盖外、站位数量不足或板原点坐标无效时
直接停止，不生成可部署标定。求解必须读取采集目录相邻的 `session.json`。
求解命令同样支持 `--max-detection-scale`；采集和求解应使用相同或更大的值。

脚本每次运行创建新的时间戳目录，不覆盖已部署结果：

```text
output/ground_mapping_YYYYMMDD_HHMMSS_ffffff/
├── ground_mapping.json
├── ground_mapping.npz
└── diagnostics/
    ├── ground_mapping_diagnostics.json
    ├── *_corners.png
    └── bev_preview.png
```

运行时 `ground_mapping.json` 只保留地面投影所需的标识、矩阵、质量、完整
外参和 BEV 范围；`ground_to_image`、4×4 矩阵、姿态单应矩阵和逐点误差等可
由现有字段计算或仅用于验收的内容放在 `ground_mapping_diagnostics.json`。
其顶层 `calibration_id` 和 `model_type` 必须分别等于内参 JSON 的对应字段，
不再重复嵌套 `intrinsics` 对象。

运行时地面映射 JSON 的结构为：

```json
{
  "calibration_id": "intrinsics_YYYYMMDD_HHMMSS",
  "model_type": "pinhole_rational",
  "image_size": [2304, 1296],
  "coordinate_frame": {
    "origin": "midpoint_between_drive_wheel_contact_points",
    "x": "robot_forward",
    "y": "robot_left",
    "z": "up",
    "unit": "mm"
  },
  "image_to_ground": [[...], [...], [...]],
  "quality": {"usable": true, "physically_valid": true},
  "extrinsics": {
    "rotation_robot_to_camera": [[...], [...], [...]],
    "translation_robot_to_camera_mm": [...]
  },
  "bev": {
    "x_min_mm": -300.0,
    "x_max_mm": 2500.0,
    "y_min_mm": -1200.0,
    "y_max_mm": 1200.0,
    "mm_per_pixel": 5.0
  }
}
```

`coordinate_frame` 是运行时强校验的一部分；缺少它、原点不匹配或轴定义不匹配
的旧标定产物必须重新生成。`image_to_ground` 表示去畸变像素到机器人地面毫米坐标，
由站位均衡筛点后优化得到的物理外参唯一推导。直接单应拟合只用于异常点筛选、初始化
和一致性诊断；PnP 外参同时由 `GroundProjector` 统一用于机器人系
三维点重投影和像素射线与已知高度平面求交。部署前必须使用未参与拟合的
保留点实测地面误差、复核 BEV 有效范围，并检查
`pose_reprojection_rmse_px`；只验证地面单应性不足以启用目标三维模板拟合。

多图 JSON 绑定每张原图文件名、尺寸条件和站位坐标；更换任一图片、分辨率、焦点或
棋盘规格后必须重新生成标定。输出同时保存物理有效性、误差门限、
`quality.usable`、`model_type` 与可读 `calibration_id`。内参命令可用
`--calibration-id` 显式命名，未指定时使用输出目录名。默认门限可通过
`--maximum-mean-inlier-error-mm`、`--maximum-inlier-error-mm`、
`--maximum-pose-rmse-px`、`--maximum-holdout-mean-error-mm` 和
`--maximum-holdout-error-mm`、`--maximum-leave-one-out-mean-error-mm`、
`--maximum-mapping-disagreement-mm` 显式调整并落盘。RANSAC 使用去畸变像素阈值；
每站空间均衡取样，按去畸变像素误差逐点筛选（默认3 px），不再因本站合格点比例不足
而整站淘汰；少于8个合格点的站位也保留其合格点。重新拟合后所有站位重新逐点筛选，
物理外参及留一拟合的站内点数上限在筛点后施加，避免先抽样漏掉少量合格点。
没有合格点的站位保留诊断但不参与物理外参拟合；留一站位误差仅评估该站已筛出的合格点，
独立holdout仍评估全部检测点。逐站内点数、比例和像素误差始终如实记录。
旧命令须移除 `--minimum-station-inlier-ratio`，其对应Python参数也已移除；
至少三个站位须提供初始合格点，最终仍检查物理外参、独立holdout与全BEV映射一致性。
运行时 `GroundProjector.from_json(...)` 会拒绝 `quality.usable=false`、非物理
有效位姿、错误图像尺寸、模型或 `calibration_id` 不匹配的产物。
基础矩阵往返和 BEV 四角方向已有自动测试；实际安装仍必须使用独立保留点
测量地面误差。

## 产物管理与运行接入

### 3.1 产物管理

原始采集和临时输出不提交 Git。最终部署应保留一份经过验收的配置，并同时记录：

- 相机序列/硬件标识、分辨率和焦点；
- 标定日期和 OpenCV 版本；
- 内参与地面映射误差摘要；
- 可复现的相机机械定位方式。

如果这些元数据无法对应，宁可重新标定，也不要混用两次标定产物。

### 2026-11-27 红区增量外参接入

正式 `configs/runtime.match.yaml` 加载 `output/ground_mapping_safe_zone_refined_20261127/ground_mapping.json`，
路径相对本模块。以 00:14 实际加载的 `ground_mapping_charuco_safe_zone_20261120` 外参为起点，
使用 00:41 的 `safe_zone_20261127_004117_738730` 会话前五站和 11 月 26 日 ChArUco 数据约束小幅修正。
第 5 站轮轴中心按用户实测改为场地 `(150, 590) mm`、航向 `90°`，原输入保存在 `station.json` 的修正记录中。
红区第 6 站与一张 ChArUco 图留出检验。内参绑定仍为 Jetson CAM1、模式 1、2304×1296、DAC 410，
保留原 `new_K` 和模型前向 210 mm 补偿。拟合外参的相机位置变化为机器人系 `(-4.45, +9.16, -8.27) mm`，
合计 13.12 mm，相对旋转 2.59°。

| 地面点误差，单位 mm | 修正前平均 / 最大 | 修正后平均 / 最大 |
| --- | ---: | ---: |
| 红区全部 6 站，60 帧 | 131.3 / 293.1 | 58.2 / 99.7 |
| 红区留出第 6 站，10 帧 | 57.7 / 69.6 | 44.1 / 55.5 |
| ChArUco 留出图，24 点 | 12.8 / 16.6 | 5.4 / 9.3 |

用原图和采集时的模型关键点回放正式投影，安全区定位通过帧数由 50/60 增至 60/60，
D3 同帧入口几何由 30/60 增至 40/60。红区误差以人工摆位和模型观测为依据。蓝区、动态抓取、
整车投递及目标设备端到端时延未验证。

复现命令为 `.venv/bin/python src/rescue_vision/calibration/output/ground_mapping_safe_zone_refined_20261127/fit.py`。
该本地目录还保存运行用映射、逐站误差和输入校验和 `diagnostics.json`、逐帧 `replay.jsonl`。
运行装配通过，重启正式 match 生效。其他设备须部署该映射及匹配的内参 JSON。

### 2026-10-21 安全区关键点外参接入

用户调整相机倾角后，正式 `configs/runtime.match.yaml` 接入：

```yaml
geometry:
  ground_mapping_path: ../src/rescue_vision/calibration/output/ground_mapping_safe_zone_consensus_20261021/ground_mapping.json
```

仅使用本次 `safe_zone_20261021_183330_024845` 会话，内参与固定焦点仍为
`intrinsics_20260723_154106`、0.9687536954879761，2304×1296、CAM/DISP0。
用户实测红区K0为FieldPoint(0,1140)，K1/K2为本次正对红区时的(-330,1140)/(330,1140) mm。
仅更新正式match红区地标；蓝区沿用原配置，未据红区测量推断蓝区距离。

| 站位 | 轮轴中心FieldPoint mm、航向deg | 采用 | 平均/最大地面误差mm |
| --- | --- | --- | --- |
| 1 | (0,0), 90 | 是，20帧 | 31.85 / 46.75 |
| 2 | (0,300), 90 | 是，20帧 | 24.99 / 33.99 |
| 3 | (-300,0), 90 | 否，20帧 | 144.04 / 148.07 |
| 4 | (300,300), 90 | 是，20帧 | 23.25 / 29.28 |
| 5 | (0,500), 90 | 是，18帧有点、2帧无区 | 9.47 / 12.11 |

第3/4站横移输入的符号经用户确认后更正，原输入与更正原因保留在本站JSON。
站位为人工近似摆位，分别等权使用每站三个关键点的多帧均值。
比较五站中所有非退化组合后采用1/2/4/5站：第3站与该组平均差异144.04 mm。
12个均值点拟合平均22.39 mm、最大46.75 mm、RMS25.53 mm，像素重投影RMSE21.78 px。
这些是按输入位姿计算的拟合误差，混有摆位与模型误差，不能解释为独立精度。
第5站原计划独立验证，后由用户明确授权纳入选组；本次**没有独立验收站**。
用户明确接受上述平均/最大误差，产物 `quality.accepted_exceptions` 记录采用依据及局限，
没有放宽运行时质量/元数据检查或覆盖旧产物。

保留生产检测器现有 `MODEL_GROUND_FORWARD_BIAS_MM=210`：求解投影器时先从目标
GroundPoint.x减210 mm，正式模型观测再加一次210 mm，避免外参接入后重复补偿。
矩阵均由同一R/t和内参new_K推导，仍通过 `GroundProjector` 加载；不改模型标签、
像素坐标、帧号与采集/结果单调ns。该产物是带既有模型补偿的有效映射，
不能当作重新测量的机械安装位置或无补偿的标定板外参。
拟合相机位置为(-158.118,-1.888,188.606) mm，原产物为(-169.044,1.983,141.425) mm；
高度变化包含手摆、模型与补偿误差，物理高度和近距离抓取精度**未验证**。

本地同目录保存 `fit.py`、`intrinsics.json`、`previous_ground_mapping.json`、
`candidate_comparisons.json` 及 `diagnostics.json`，后者记录每点、每站误差及源文件SHA-256。
复现：`.venv/bin/python src/rescue_vision/calibration/output/ground_mapping_safe_zone_consensus_20261021/fit.py`。
原图、采集JSON和输出资产均不提交Git；其他设备须同步部署新JSON及匹配内参。
`load_runtime_config(...).build_geometry()` 装配及正式检测器关键点投影回放已验证，
均不打开相机、Hailo或UART；实际采集已完成并关闭资源。
重启正式match生效，无CLI/schema迁移；新外参下独立远/近点实测、运动抓取及端到端时延未验证。

### 2026-10-19 正式 match 切回10月1日外参

当时正式 match 按用户要求重新装载10月1日外参，之后切换到10月21日安全区产物。切回时的配置如下：

```yaml
geometry:
  ground_mapping_path: ../src/rescue_vision/calibration/output/ground_mapping_charuco_near_20261001_20261001_131202_054943/ground_mapping_charuco_near_20261001.json
```

使用 `load_runtime_config("configs/runtime.match.yaml").build_geometry()` 实际装配通过，
内参ID、图像尺寸、质量与物理外参一致性校验通过；主相机内参、锁焦及210mm模型前向修正保持原值。
装配得到相机机器人系位置 `(-169.044,1.983,141.425) mm`（x前、y左、z上），
普通match启动日志 `ground_mapping` 可核对该值及解析后的产物路径。
配置不会热更新运行中的进程，重启正式match后生效；其他设备须具备同路径产物及匹配内参。
真机精度**未验证**。

### 2026-10-19 正式 match 采用新外参（历史记录）

此前正式 match 曾按用户要求，仅用 `charuco_20261019_1810` 重新计算并装载，现已切回上方10月1日产物：

```yaml
geometry:
  ground_mapping_path: ../src/rescue_vision/calibration/output/ground_mapping_charuco_20261019_only/ground_mapping_charuco_20261019_only.json
```

六张ChArUco图是唯一外参观测来源，未读取或使用安全区采集数据。
内参直接来自当前生产 `intrinsics_20260723_154106/selected_calibration.json`。
站位原输入按用户确认的厘米乘10转为mm；方格35mm、标记25mm及边距20/19mm保持原值。
前五站按5px RANSAC筛出101/120点并求物理外参，第六站独立外推检查。
内点重投影RMSE 2.972px，第六站地面平均/最大误差4.423/7.340mm；仅代表标定板覆盖范围。
相机在机器人系位置为 `(-167.118,-5.653,141.735) mm`（x前、y左、z上）。

普通match启动日志 `ground_mapping` 输出解析后的外参路径、内参ID和实际加载的相机位置，
当时应显示 `camera_position_robot_mm=(-167.117702,-5.653496,141.734557)`。
该日志读取已装配的投影器；修改配置不热更新旧进程，须重启正式match。
`match_run`精简入口继续关闭日志。

ChArUco采集焦点1.021119356与内参绑定焦点0.968753695不同；用户知悉后明确要求采用，
部署文件 `quality.usable=true` 表示该采用决定，`quality.accepted_exceptions` 保留焦点差异。
没有修改原始采集、内参、通用校验或主相机锁焦；既有模型前向210mm修正继续沿用。
远场和真机精度**未验证**。像素仍使用原new_K去畸变坐标，地面映射由同一R/t推导。

复现脚本、部署JSON、源文件校验和、逐站误差和报告位于
`output/ground_mapping_charuco_20261019_only/`，本地标定资产不提交Git；其他设备须同步部署JSON和匹配内参。
无CLI/schema迁移，`build_camera_pipeline()`/`build_geometry()`装配不打开硬件，资源释放和采集时间语义不变。

### 3.2 接入 `configs/runtime.match.yaml`

内参验收后先启用去畸变；地面映射完成并通过保留点验证后再单独启用：

```yaml
geometry:
  intrinsics_enabled: true
  intrinsics_path: ../src/rescue_vision/calibration/output/intrinsics_YYYYMMDD_HHMMSS/selected_calibration.json
  ground_mapping_enabled: true
  ground_mapping_path: ../src/rescue_vision/calibration/output/ground_mapping_YYYYMMDD_HHMMSS_ffffff/ground_mapping.json
```

从仓库根目录执行一次真实装配检查：

```bash
python - <<'PY'
from rescue_vision.config import load_runtime_config

config = load_runtime_config("configs/runtime.match.yaml")
geometry = config.build_geometry()
if geometry is None:
    raise RuntimeError("内参未启用")

print("intrinsics:", geometry.camera_model.calibration.calibration_id)
print("ground mapping:", geometry.ground_projector is not None)
PY
```

这一步比只解析 YAML 更重要：它会真正读取产物并检查运行分辨率、标定质量、
模型类型和 `calibration_id`。应用代码随后只使用 `geometry.camera_model`
与 `geometry.ground_projector`，不再直接解释 JSON 字段。
