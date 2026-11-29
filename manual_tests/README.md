## match 对抗航向及直线恢复

使用正式配置的调试入口
`.venv/bin/rescue-vision-match --config configs/runtime.match.yaml --log-dir logs --local-preview`，
采集有载 D1/D2 对抗、普通转向及轮里程打滑。对齐 `match_contact`、
`match_severe_yaw`、`match_heading_recovery`、底盘目标速度和新安全区位姿。
记录设备采样周期、对抗证据到直线退出的时延、退出后首个实发动作，以及新位姿确认时延。
严重偏航时检查能否带着原载荷转向、重新取得本方安全区位姿，再从新位姿规划。
断档与单帧插值用离线遥测复现并按同一日志字段核对。真机切换及控制时延未验证。
[运行判据和回放口径](../src/rescue_vision/localization/README.md#对抗后航向与场地定位可靠性)

## 紫色出发区自动更新近场包络

保持小车静止、空爪闭合，让紫色地面铺满爪内视野，运行
`.venv/bin/python manual_tests/update_near_gripper_envelope.py`。
默认采集 9 张原图后自动更新现用 profile，保存旧配置、紫地掩码及新旧线对照；
`--preview-only` 只生成对照。沿用正式近场相机参数，不打开 UART 或控制运动。
现场核对绿色新线是否沿着实体内壁、是否完整保留阴影下的地面，白挡板是否没有截断后端。
完整命令、输出和回退以[标定说明](../src/rescue_vision/calibration/README.md#紫色出发区自动更新近场爪内包络)为准。

## match 发车前近场夹爪校准

空爪放在紫色出发区，运行 `rescue-vision-match --config configs/runtime.match.yaml --near-preview`。
核对 `match_gripper_calibration=applied` 后的橙线贴合两侧实体内壁和爪尖。分别在等待完成和等待期间
按 PA11 或 Enter，记录采集至校准完成、发车请求至首个非零指令的时延，以及等待期间底盘制动状态。
对照非紫底、已检出爪内物块和近场缺帧时的 `fallback`，核对开场仍能推进。
记录包络、控制周期及近场采集年龄，危险蓝单列。真机发车流程未验证。
[流程与参数](../src/rescue_vision/app/README.md#发车前近场夹爪校准)

## Jetson 双摄同帧交付计时

`jetson_capture_stages.py` 从正式配置装配两台 Jetson 相机与感知线程，用 5 ms 模拟轮询读取结果。
默认采样 20 秒、热身 2 秒。实采使用现有 Argus 元数据插件，入口只在测试子进程内插入探针，
沿用实际相机设置、BGR 管道与观测时间戳。运行前结束占用相机的进程。

```bash
plugin=output/argus-metadata/gst-nvarguscamera/libgstrescuenvarguscamerasrc.so
run_dir=$(mktemp -d output/jetson-capture-stages.XXXXXX)
.venv/bin/python manual_tests/jetson_capture_stages.py \
  --metadata-plugin "$plugin" --output-dir "$run_dir/probes"
.venv/bin/python manual_tests/jetson_capture_stages.py \
  --metadata-plugin "$plugin" --output-dir "$run_dir/baseline" --baseline
```

依赖 Jetson 的 PyGObject、C 编译器和[同帧元数据插件](../deployment/jetson/README.md#argus-同帧反馈)。
命令只打开相机和感知，退出时释放相机、检测器及采集进程。输出目录必须是新路径。
`--baseline` 在同一 Argus 元数据运输下关闭探针，可用于估计计时扰动。
每轮保存配置快照、`perception.jsonl`、`capture_stages.jsonl`、原始探针和 `report.json`。
分段口径、时钟同步与实测见[双摄交付分项](../docs/match感知耗时诊断.md#2026-11-18-双摄交付分项)。

## 远场 Argus/ISP 分项预览

默认只打开 `configs/runtime.match.yaml` 的远场相机，预览经Argus/ISP处理的原尺寸BGR，
不加载去畸变、模型或UART。这里的 `raw_pixel` 是原图像素坐标，不是Bayer RAW。
省略的采集参数沿用正式配置，省略 `--isp-modules` 就保留已安装ISP，且不重启Argus。

```bash
.venv/bin/python manual_tests/far_camera_preview.py
```

先看实际命令和处理方案，可添加 `--dry-run`；此模式不写会话文件、不打开相机、不安装ISP或重启服务。
只连接远场时先用 `nvargus_nvraw --lps` 核对Source Index；实际枚举为0时加 `--sensor-id 0`，不修改正式双路接线配置。

`--isp-modules` 选择四项中的任意组合，未列出的自定义阶段关闭。显式选 `lsc` 可临时开启正式 ISP 中默认关闭的暗角补偿：

| 名称 | 启用时 | 未选中时 |
| --- | --- | --- |
| `black-level` | 仓库IMX708黑电平，默认RAW10的64 | 显式将黑电平设0 |
| `awb` | 仓库中的AWB参考系数 | 移除这组覆盖，沿用供应商默认AWB调参；自动白平衡仍独立运行 |
| `ccm` | 仓库中的颜色矩阵 | 显式使用单位矩阵 |
| `lsc` | 仓库IMX708 Wide暗角表，默认增量强度1.35 | 显式关闭暗角补偿 |
| `none` | 不启用上述四项 | 其他ISP阶段仍由Argus运行，不能与其他名称一起使用 |

ISP系数只从 `deployment/jetson/rescue_imx708_cam1.isp` 读取；不另存第二份参考系数。
已安装文件中的其他参数保留。选择ISP模块会临时替换CAM1专用ISP并重启 **整个** `nvargus-daemon`，
开始前须关闭match、双路预览等其他相机客户端。非root用户先执行 `sudo -v`；脚本用 `sudo -n` 执行安装和服务重启。
正常退出、Ctrl+C、SIGTERM、采集启动失败或运行异常都会先关闭相机，再恢复原文件内容、属主和权限并重启Argus。
如果原文件不存在则移除本次临时文件；备份和恢复信息始终留在会话目录，SIGKILL/掉电不能自动恢复。

下面各次独立运行，保持同一光照和构图；固定2 ms、0 EV便于逐项比较，Q/Esc或Ctrl+C退出：

```bash
# 关闭这四项自定义处理
.venv/bin/python manual_tests/far_camera_preview.py --isp-modules none --exposure-us 2000 --ev 0
# 只加入黑电平
.venv/bin/python manual_tests/far_camera_preview.py --isp-modules black-level --exposure-us 2000 --ev 0
# 再加入AWB参考；也可以单独选择awb或ccm
.venv/bin/python manual_tests/far_camera_preview.py --isp-modules black-level awb --exposure-us 2000 --ev 0
# 再加入颜色矩阵
.venv/bin/python manual_tests/far_camera_preview.py --isp-modules black-level awb ccm --exposure-us 2000 --ev 0
# 再加入暗角补偿；最后单独比较EV和曝光
.venv/bin/python manual_tests/far_camera_preview.py --isp-modules black-level awb ccm lsc --exposure-us 2000 --ev 0
.venv/bin/python manual_tests/far_camera_preview.py --isp-modules black-level awb ccm lsc --exposure-us 2000 --ev 1
.venv/bin/python manual_tests/far_camera_preview.py --isp-modules black-level awb ccm lsc --exposure-us 4000 --ev 0
```

采集控制独立组合，不会改写YAML：

| 参数 | 含义 |
| --- | --- |
| `--exposure-us 4000` / `--exposure-us auto` | 固定微秒曝光／恢复自动曝光 |
| `--ev 0` | 曝光补偿，范围−2～+2 EV |
| `--analogue-gain 1 16` / `--digital-gain 1 1` | 模拟／ISP数字增益范围，两端相等即固定；省略保留配置中的自动策略 |
| `--white-balance auto` / `--white-balance off` | 实际白平衡模式，与上表的AWB参考系数独立；也支持daylight等模式 |
| `--tnr off` / `--tnr fast` / `--tnr high-quality` | 时域降噪；`--tnr-strength` 可设−1或0～1 |
| `--ee off` / `--ee fast` / `--ee high-quality` | 锐化；`--ee-strength` 可设−1或0～1 |
| `--colorimetry default` / `bt601` / `bt709` | NV12转BGR的矩阵协商 |
| `--black-level-dn 64` | RAW10黑电平，须选中 `black-level` |
| `--lsc-strength 1.0` | 暗角表增量强度，须选中 `lsc`；0为单位增益，1.35为仓库原表 |
| `--focus-position 480` / `--rotation-deg 180` | 镜头DAC／画面方向 |
| `--sensor-id 0` / `--sensor-mode 1` / `--fps 20` | 临时覆盖Argus枚举、模式和帧率 |

每次自动新建 `output/far_preview_时间戳/`；也可用 `--output-dir` 指定不存在的目录。
`settings.json` 保存有效相机参数、Argus命令、ISP选择与哈希，`isp.effective` 保存有效专用ISP，`runtime.yaml` 是输入配置快照；
`statistics.jsonl` 每秒记录一帧的灰度中位数、任一通道255占比和可用曝光/增益/AWB反馈。
`--record-interval-seconds 0.5` 通过有界后台记录器保存未叠字、未缩放的PNG及同帧元数据到 `recording/`。
`--headless --duration-seconds 5` 可关闭窗口做限时采集，GUI退出仍用Q/Esc。

默认系统取流不提供真实逐帧曝光/增益，统计中对应项为null，不用请求值冒充实际值。
需要反馈时加 `--argus-metadata-plugin /绝对路径/libgstrescuenvarguscamerasrc.so`，
构建见[Argus同帧反馈](../deployment/jetson/README.md#argus-同帧反馈)。
所有帧时间保留主机完整收帧的MONOTONIC ns语义；`received_age_ms` 不代表曝光端到端延迟。

异常中断后可用会话目录的 `isp.restore.json` 核对原路径、属主、权限与原文件是否存在；
原文件存在时用 `sudo install -o 原UID -g 原GID -m 原权限 会话目录/isp.original 原路径` 恢复，
原文件不存在时只删除本次生成的专用文件，然后 `sudo systemctl restart nvargus-daemon`。
软件已覆盖各阶段独立性、命令装配、启动/服务重启失败后的恢复和原图记录。
11月18日Orin Nano / R36.4.4、远场ID1/模式1实采：`--headless --duration-seconds 3 --tnr off --ee off --exposure-us 4000 --ev 0`
首轮收到59帧2304×1296图像并正常释放，结束后近场原采集进程仍在运行。
最终版本另加 `--record-interval-seconds 0.5` 复测3秒收到60帧、保存6张原尺寸PNG，记录丢弃0；有效ISP副本与哈希一致。
两次均保持已安装ISP、不重启Argus。完整复跑日志与会话在 `output/far_preview_verify.X7Vo9F/`。
真实ISP各项切换的成像效果、GUI、运动拖影、危险蓝召回和曝光端到端时延均未验证。

## 远场去畸变与检测预览

`far_camera_perception.py` 复用前节全部相机/ISP参数，默认同时开启去畸变与正式Pose检测。
运行时仍只打开远场相机；不打开UART、不装配运动控制。省略ISP参数就沿用已安装文件，不重启Argus。

```bash
.venv/bin/python manual_tests/far_camera_perception.py
# 也可以在原脚本逐项打开：仅去畸变／去畸变后检测
.venv/bin/python manual_tests/far_camera_preview.py --undistort
.venv/bin/python manual_tests/far_camera_preview.py --detect
# 原有采集/ISP参数继续独立生效
.venv/bin/python manual_tests/far_camera_perception.py --exposure-us 4000 --ev 0 --tnr fast --ee fast
# 无设备检查，或限时无窗口实采并保存同帧原图/叠加图
.venv/bin/python manual_tests/far_camera_perception.py --dry-run
.venv/bin/python manual_tests/far_camera_perception.py --headless --duration-seconds 3 --record-interval-seconds 0.5
```

去畸变仅使用运行配置的 `CameraModel`，保持全尺寸 `new_K` 画布及114填充。
检测器由 `build_target_pose_detector()` 装配，复用正式阈值、HSV几何、爪内排除及场地特征处理；
观测框、置信度与K0、场地K1/K2复用正式绘图。相机在独立进程持续取流，处理串行消费最新帧，
处理较慢时跳过中间帧，不积压图像，也不改变帧号或采集时间。
初始化、去畸变、推理、结果回调或绘图异常都关闭相机与检测器，再退出临时ISP作用域。
当前脚本未补做Jetson几何标定；已有标定会按原配置校验，不静默回退。

`settings.json` 新增 `processing`、运行YAML的SHA256和稳定的 `settings_id`，
标识当前配置、有效专用ISP及相机/模型设置。每个推理结果写入 `detection_quality.jsonl`：
帧号、原采集时间及其时钟来源、结果时间、标定ID、过期状态、完整模型框/关键点，
以及六类各自的数量、平均/最低置信度、可靠K0数和有效/预期关键点数；危险蓝单列。
四类任务和中心十字只统计K0，安全区统计K0/K1/K2；没有检测时置信度为null，不能当作漏检率。
同一条记录附带未叠字原图的灰度/截断率及可用的相机反馈，模型置信度不代表准确率。

后续ISP优化可接入 `FarCameraProcessor(on_result=...)`：回调收到只读原图、同帧去畸变图、
结构化检测与分类别诊断的 `FarDetectionSample`，在绘图前调用；`as_record()` 即上述JSONL契约。
回调是同步接口，后续调参工作应提交到旁路，关闭采集后由外层切换ISP，不能在回调内直接重启Argus。
当前只预留结果接口与证据，不自动计算总分或改变ISP。真实ISP参数作用于后续采集；
保存的BGR已经过ISP，不能用它重放传感器ISP来制造“同一原始曝光的不同ISP结果”。

启用 `--record-interval-seconds` 后，原图仍在 `recording/`，去畸变或检测叠加图在 `processed/`；
两路保存相同帧号和采集时间，各自声明raw_pixel/undistorted_pixel。
`processed/` 是可视化证据，包含叠加标记，不能直接当作训练原图。
11月18日Orin Nano / R36.4.4、TensorRT10.3、默认正式配置无窗口3秒实采，
完成11次去畸变/检测、过期丢弃0，保存5对同帧PNG且写盘丢弃0，正常释放相机和推理资源。
证据及复跑日志在 `output/far_perception_verify.xcxlxB/`。
本次仅验证链路和图像保存；GUI、ISP分项切换效果、各类准确率/危险蓝召回及曝光端到端时延未验证。

### 2026-11-18 固定视野 ISP 对照

本机 IMX708 Wide 和 TensorRT 10.3 在最新固定视野完成 25 轮实采，每轮预热 2 秒、统计 10 秒。
人工描框覆盖 8 绿、4 黑、4 橙、4 蓝，单列 7 个边沿目标和其中 2 个远处黑三角。
1,047 个有效推理帧按去畸变像素框 IoU ≥ 0.30 一对一匹配，用原检测阈值 0.25 统计各类效果。

当前场景优选 **4 ms、0 EV、关闭暗角补偿**。保留 RAW10 黑电平 64、AWB 参考、颜色矩阵、自动增益和白平衡，以及默认降噪、锐化和色彩转换。

```bash
.venv/bin/python manual_tests/far_camera_perception.py \
  --exposure-us 4000 --ev 0 --isp-modules black-level awb ccm \
  --headless --duration-seconds 12 --record-interval-seconds 1
```

基线 130 帧与该组合 89 帧对照，边沿召回 85.6% → 85.7%，边沿平均置信度 0.698 → 0.741（漏检按 0 计）。
最右蓝块 0.744 → 0.890，危险蓝召回 99.8% → 100%、精确率 78.3% → 80.0%，四类精确率 93.6% → 93.3%。
绿和橙召回均 100%，黑为 75%。右后方黑三角在全部整帧试验中漏检。
对抽样的 27 张图分别做同帧局部放大后，该黑三角均超过阈值。基线整帧分数中位数 0.048，裁剪后为 0.834。

此组参数已成为正式默认值，安装后可直接运行 `far_camera_perception.py`。默认装配与回退见
[正式远场 ISP](../deployment/jetson/README.md#正式远场-isp2026-11-18)。原图、人工标注、逐帧 JSONL、汇总和复跑脚本保存在
`output/far_isp_tuning_20261118.FN5E4H/`。该结果适用于本次机位和照明，运动拖影、跨场景召回和端到端时延未验证。

## D3侧面投递验收（未验证）

使用 `configs/runtime.match.yaml` 和既有正式match监督/急停流程，分别带单绿、单黑、绿黑组合及单橙，覆盖红蓝两侧。
分别在两半区入口外、朝场地中心 200 mm 内放蓝块，核对 D1 校准后只有沿目的半区入口中点左右各 50 mm 内触发。
核对两侧端点、横向超出 1 mm、红蓝镜像及入口纵深 200 mm 外缘。蓝块 K0 在入口线上、区内或距入口 201 mm 时核对继续 D2。
将门前物块换成橙块，核对运输单橙且橙块 K0 位于伤员区入口外条带时触发。运输绿/黑、橙块在物资区门前或只有旧图及缺 K0 时，核对继续 D2。
完整框和三个关键点有效时，核对 `d3_delivery_triggered` 的 `trigger_coordinates=entrance` 及横向位置和门前纵深。
仅缺一个未用于 D1 标定的角点时，核对地图回退的 `trigger_coordinates=field`。分别记录蓝类与橙类漏检及误触发。
分别配置不同的直达与折线D3，核对日志路线/终点、单橙镜像及蓝方中心对称点与推入方向；直达斜线切到安全区净空时先沿D1横线到折线D3的x，
停稳转向后到折线D3的完整坐标，记录实际停车超程和边缘余量；直达路线仍使用原直达点。
不能把蓝块推入安全区/场外。记录最终直线进到点容差时的 `disabled_at_d3`，核对晚到的近场帧在制动、推入及退区返回期间不触发误夹恢复，折线中间点仍按途中设置检查。

对照D2配置检查同速度、时长、加减速和真实停稳；D3 前推及制动保持 transport 半夹。
退出以 `exit_distance_m / return_backup_speed_m_s` 秒开环倒车，核对倒车起步至制动停稳使用与 D2 相同的平行夹爪角度。
记录实际距离及制动超程。退区停稳后核对先下发closed开度，等待配置的全行程时间后才允许转向；闭爪等待与转向不依赖新图，真实运动/遥测失效仍不得交接。
按当前 IMU 航向的最短转角闭爪对准红方 −90°、蓝方 +90°。加入正负航向偏差检验实际转角。
对准停稳后，核对两队都朝场地中间按编码器前进 `return_forward_distance_m` 后开始搜索，每次只计一趟。
分别修改 `exit_distance_m` 和 `return_forward_distance_m` 核对名义退距与反馈前进距离。前进路径越界时应退出并报告实际原因。
接近 D3 和退区/返回路径出现蓝块观测时检查行驶决策持续推进，场界受阻时须退出失败动作。记录退出超时后的路线及同区域重新出现的触发证据。
核对 D3 到点停稳、0°／180° 初转和后续单次修正全程闭爪。分别制造框偏左、偏右、已居中、下沿裁切和左右裁切，核对转向符号、幅度和修正次数。
加入转向中采集但在停稳后返回的帧，核对只用停稳后采集的框。修正指令发出后暂停新图，核对停稳后仍可推进。记录像素偏差、目标航向、观察耗时和真机入区余量。斜退时核对场界净空。
航向到位后的闭爪、半开及定时推入停稳，与同配置D2逐项对照轮速、加减速及时间；核对D3半夹前推、平行夹爪退区、退出停稳后先闭爪再朝场地中间对准和闭爪返回，
没有全开指令或角度覆盖，交回搜索后按搜索阶段开度。叠加入口蓝块闪烁、近场空帧/混夹投影和无新图，
不能因D3额外未来推入线检查切回D1。急停、关键里程/航向缺失及真实未停稳仍按D2对应阶段拒绝运动或交接。
叠加300～600 ms感知延迟、250～400 ms帧间隔、外围闪烁和无新图，记录Pi控制周期、采集/发布/动作年龄及端到端时延。
软件不同速率回归不能证明上述真机蓝类表现、带载净空、机械推入或实际退离距离，均未验证。
参数以[D3配置](../src/rescue_vision/config/README.md#d3侧面投递)为准，流程以[正式设计](../docs/正式流程设计.md#d3侧面投递)为准。

## 碰撞检测与短退续作验收（未验证）

使用`configs/runtime.match.yaml`，沿用本页正式match监督/物理急停流程。
先架空检查反向命令，再低速、带软障碍进行受控受阻测试，最后带载验证。

1. 覆盖直行、原地转向和单轮受阻/被推反转：核对日志命令/反馈、持续时间和缺失行程。
   当次决策应请求后退并闭爪，默认目标200 mm、0.50 m/s，实际停稳后原目标继续，载荷保留。
   分别从闭爪、transport半开和指定张爪角度触发，核对退离到完成/受阻/超时交接均只发闭爪，之后正常任务再决定开度。
   正常起步、制动、短接触和抓取接触分别统计误触发；另测轮子空转但车体受阻的漏检。
   特别复测20:42/20:45的转向后直行、同方向制动再加速、前进后转向：
   400 ms响应窗口内不误退，小幅目标修正下的真实受阻仍按原120 ms确认，不能靠不断重开窗口掩盖持续卡住。
2. D2末段放置实际斜坡，受阻超过300 ms仍按原定时推送、平行开爪和制动顺序完成，
   不应出现`collision_retreat`或原`MotionStallError`；普通前往D2及退区重新监测。
3. 在倒退路径加入危险实体/场界阻挡，或令倒退持续受阻：应制动并退出失败动作重新规划，
   旧碰撞事件不得立即再次启动倒退；同区域再次出现也不能依靠重置截止原地空转。
   急停、遥测失效、重复/积压样本及旧图分别验证，恢复截止不续期。
4. 叠加300–600 ms感知延迟、250–400 ms帧间隔、外围闪烁和无新图的异步规划完成，
   检查控制仍以5–10 ms轮询推进，恢复和续作不等下一张图。
   记录证据到反向命令/真实轮子反转时延、倒退距离、控制周期P50/P95/P99、
   观测年龄与端到端时延；危险类侵入/漏检单列。

默认门限见[配置说明](../src/rescue_vision/config/README.md#碰撞检测与恢复)；
软件回归不能证明实车碰撞识别、斜坡通过、制动距离或上述时延，均未验证。

## 近场抓取制动曲线验收（未验证）

使用当前 `configs/runtime.match.yaml`，单绿／单黑／单橙、多物资及带载补夹分别检查约60、200、400 mm前进行程。
正式速度上限0.9 m/s、起步加速度1.6 m/s²、正常减速度0.8 m/s²、终点容差2 mm；指令周期和执行响应各40 ms，遥测年龄另计。
记录张爪到首次非零轮速、实测速度峰值、制动开始、真实停稳和闭爪时刻，以及计划／实际行程、最终实体位置和抓获率。
核对等待日志的 `stop_reason`、`braking_distance_mm`、`response_ms`、`stop_tolerance_mm`、
采集／准备年龄、确认进度、静止起点及截止；正常制动必须持续零目标，不重新前进补足余量。
单块90%入爪须同轮闭爪、软制动，制动期间保持闭爪；多块及补夹在各类别达到90%的独立轮廓数
覆盖已有载荷与本次计划时，也须在几何终点前同轮关爪、软制动。已有一绿补一绿时，只见原来一绿不能触发，
第二块仍在爪口也不能触发；两块都达到90%即关爪，不等多帧确认。粘连未分离或断帧时继续原定距，停稳关爪。
在300～600 ms感知延迟、250～400 ms帧间隔、外围闪烁及无新图时检查推进；主相机结果缺席不应延长已锁存制动。
真实运动、旧帧、危险侵入及遥测无效／重复／断档仍拒绝不成立的闭爪交接；停稳超时应退出当前动作，不自动重放旧计划。
Pi目标设备控制周期、两路端到端延迟／观测年龄、停车误差、实体抓获及危险类推移均未验证。
2 mm是进入制动的容差，不是实际停车误差承诺；实测响应与减速度偏差须据本节记录调整动作profile及抓取减速度。

## 抓取终点停稳即闭爪验收（未验证）

使用 `configs/runtime.match.yaml` 与现有受监督／物理急停流程，复测单绿、单黑、单橙、多物资及带载补夹。
遮挡近场或使轮廓未达提前制动比例时，到已检查终点必须制动；编码器／IMU确认停稳后当轮提交闭爪，
不得继续等图或追加合爪前单橙行程。近场已满足比例时仍可提前制动；可靠半夹在合爪后按原路径检查修正。
在300～600 ms感知延迟、250～400 ms结果帧间隔下，对照5～10 ms控制轮询与实际UART闭爪命令，
分别记录停稳证据、命令提交与机械闭合完成时间、Pi控制周期、两路采集年龄和抓获率。
真实运动、遥测失效／重复／断档及明确路径危险仍拒绝；合爪后旧图不确认载荷，蓝色危险单列。
软件回归不能替代真机时延、制动和实体抓获验证；无需配置迁移，重启生效。

远场固定快门HSV回放使用 `far_camera_hsv.py`，直接读取保存的去畸变JPEG和模型预标注，

## 近场80%包络制动验收（未验证）

使用 `configs/runtime.match.yaml` 与现有监督/急停流程，复测单绿、单黑、横/纵/斜橙、多物资及带载补夹。
确认 `near_envelope_occupied_brake` 在计划物块达到80%时出现，可早于编码器行程上限；
不足80%不得正常触发，达到80%后缺图/外围闪烁不得恢复前进，真实停稳后提交闭爪。
近场失联时不得越过已检查几何上限；危险侵入、旧图、遥测断档/无效/重复样本另测。
记录可见轮廓占比、采集/发布/制动/停稳/关爪时间、实际刹停距离、抓获率和Pi控制周期，危险漏检单列。
80%是可见面积比例，遮挡及处理延迟对实体夹取的影响尚未验证；运输载荷60%判据应保持。

无需打开硬件或窗口。命令、逐类结果与限制见[远场HSV标定](../docs/远场相机HSV标定.md)。

# 人工与硬件验收脚本

## 安全区单帧位置与航向测试

```bash
.venv/bin/python manual_tests/safe_zone_calibration.py
# 可指定消歧用的大致位姿，并保存每次 Enter 的同帧证据：
.venv/bin/python manual_tests/safe_zone_calibration.py \
  --config configs/runtime.match.yaml --prior-pose 100 415 90 \
  --output-dir output/safe_zone_calibration
```

本入口需要可用图形桌面。Windows SSH 连接当前 Jetson 的 VNC 桌面时，可以在命令前加
`DISPLAY=:3 XAUTHORITY=/home/cable/.Xauthority`。若只是采集安全区像素关键点，
另用[安全区采样入口](../src/rescue_vision/calibration/README.md#安全区关键点采集仅采集)。

只打开配置中的远场相机与 TensorRT。窗口显示去畸变画面、任务检测、安全区框及 K0/K1/K2；
默认用去畸变图推理，加 `--raw-inference` 可做原图对照。投影复用同一 `CameraModel` 和 `GroundProjector`。
停车后点击预览窗口，按 Enter 对**当前显示帧**调用正式 `SafeZoneCornerLocalizer`，
采用与 D1 相同的 `approach_from_field=True` 排除入口背面镜像解。终端输出场地位置 mm、
航向 deg/rad、拟合残差、所用角点、各点机器人地面坐标及采集/结果年龄；
缺区、缺点、几何不成立、身份歧义或旧帧输出具体拒绝原因，失败时不返回旧位姿。

`--prior-pose X_MM Y_MM HEADING_DEG` 只为对称候选消歧，省略时读取运行配置的
`localization.fusion.initial_pose`；每次独立求解，不把上次结果当作新的先验。
场地原点为中心十字，`+x` 向右、`+y` 指向红区，0° 朝 `+x`、+90° 朝红区。
机器人地面点为轮轴中心的 `x` 向前、`y` 向左，图像点为 `undistorted_pixel`。
所有时间戳保留主机单调 ns；静置并等待新检测帧再按 Enter，不能用旧图冒充当前位置。

`--output-dir` 可选，指定后每次按 Enter 保存同名原图 PNG、检测图 PNG 和 JSON，
按请求时间、帧号及采集时间关联；原图为原生 `raw_pixel`，检测图为 `undistorted_pixel`。
Q/Esc、关闭窗口或 Ctrl+C 退出；正常退出及异常路径均释放相机、推理后端和窗口。
此脚本检验单帧定位几何，不运行 match 的停稳/多帧确认和运输状态机，不打开近场、UART 或电机。
Jetson CAM1、TensorRT 和 VNC 窗口已实测，触发后用现有运行配置输出一帧位置和航向并保存同帧证据。
无硬件回归覆盖求解、拒绝、键盘留证和资源释放。实测定位误差及 Pi/Hailo 预览未验证。

## 近场高速暂停验收（未验证）

使用当前正式配置（阈值0.5 m/s）和原受监督/物理急停流程，带两绿一黑复测返程、
正反直行和原地转向；任一轮达到阈值时，近场检测应停止发布，不能因半夹、空爪或违规图张爪。
日志应说明 `disabled_by_speed`、实测轮速、阈值和恢复采集下界；延迟300～600 ms的在途结果
在升速后不得触发动作，降速后须等恢复之后采集的新图。恢复低速后分别验证半夹、三帧空爪、
混橙及蓝色危险（单列）检查恢复；主相机路径危险和明确急停仍执行。
记录原图、舵机命令、检测次数、实际载荷、Pi控制周期及采集到动作端到端时延，不能用软件测试替代。
低速停稳间隙仍允许半夹修正，本次不改变爪尖识别或微张开度。参数迁移见
[近场检测速度限制](../src/rescue_vision/config/README.md#近场检测速度限制)。

## 只执行比赛流程验收（未验证）

使用同一 `configs/runtime.match.yaml`、场地布局及原受监督/物理急停流程，对照原match与
[精简入口](../src/rescue_vision/app/README.md#只执行比赛流程)。精简入口不显示ready提示，
预检完成后仍用PA11或Enter放行；不要把安静终端当作已经通过预检的证据。

1. 确认没有新流程日志、D2 JSONL、数据集和误夹图，没有GUI窗口与图传服务器；
   两路相机和规划仍工作，完整复跑开场、单绿、黑绿补夹、伤员、D1/D2投递和退区。
2. 用外部录像/UART命令观测对比真实非零动作和耗时；控制轮询周期及端到端时延
   须另用独立探针测量，不能从没有日志推断时延，也不能将轮速命令刷新间隔当控制周期。
3. 短暂失观、慢图、危险侵入、关键遥测无效和明确急停仍按同一任务/运动规则处理。
   在赛前等待和运动中分别Ctrl+C，检查真实制动、相机/模型/UART释放。
4. 精简入口无运行诊断；问题复现时切回普通match留证。软件回归不替代Pi性能与比赛效果验收。

## 终端与文件日志隔离验收（未验证）

用 `configs/runtime.match.yaml` 和原正式入口，沿用本页监督/物理急停流程，先低速或架空轮复测。
正常输出与终端暂停接收约25 s分别运行；暂停前已有非零动作时，UART处理和运动状态应继续推进，
停稳观察阶段也应按新编码器/IMU与图像推进或按原截止退出，不能随终端暂停一起停止轮询。
终端阻塞期间单独从文件查看日志，记录 `control_timing` P50/P95/最大周期、
`uart_overflow_dropped_frames` 增量、主/近场采集年龄和从采集到动作的端到端时延；
输出恢复后核对 `session_log_dropped` 及退出时的两路丢弃统计。
输出失效只禁用对应端，另一端应记录实际错误；阻塞输出下退出仍须执行原停车/设备释放。
软件注入已覆盖文件堵塞/失效与5/10 ms控制、300/600 ms延迟、250/400 ms帧间隔，
不以这些模拟结果替代Pi实际控制周期和实体动作验证。无需改YAML，重启进程生效。

## 补夹闭爪解团验收（未验证）

使用 `configs/runtime.match.yaml` 和正式 match 入口，沿用本页受监督流程与物理急停。
先完成首次单绿交付，再分别带1件/2件绿黑物资进入补夹。

1. 同视野同时摆放可抓组合和需要解团的团：可抓组合（含正常对准）必须先被采用；
   移走该组合后，有合法接触计划的团应闭爪对准、前推，不能仅因需要解团就返程。
2. 全程录制舵机指令和近场载荷；解团不得张爪、不得丢失或重复累计已有物资。
   前推停稳后隐藏原目标或改变编号，另一可达绿/黑组应按剩余容量接管；普通解团不后退。
3. 加入300～600 ms处理延迟、250～400 ms帧间隔和外围闪烁，检查5～10 ms控制轮询
   可消费无新图时返回的后台方案。日志核对采集/准备年龄、确认进度、静止起点、
   `greedy_breakup_complete_replan_supplies`、任务截止和本趟已扫转角；换会话不得续期。
4. 无合法接触/抓取方案应短观察后扫描/返程；超时后同区换号再出现不得重启相同等待。
   新危险将被推入安全区/离场、真实运动、旧停车前图、遥测失效、满载和伤员混夹另测。
5. 计划三绿但实际只收进一件/两件，确认有效合爪后近场按实际数释放容量；场上绿黑合计够补满时，
   用黑块或混合组合完成补夹，不追补原计划颜色。把余量设为少于缺口时应直接运输；已经实测三件后再遮挡一件不重开补夹。
   再次补夹失败或同一目标换号时沿用原退出和扫描预算，不重新空转一圈。
6. 按实物真值记录载荷保持率、补夹成功率、发现到非零动作、停稳到提交、
   Pi控制周期P50/P95/P99及两路采集到动作的端到端时延，危险类漏检单列。

无配置迁移，重启进程生效；以上真机效果与性能均未验证。

## 01:06 抓取与错误投递修复验收（真机未验证）

使用当前 `configs/runtime.match.yaml` 和既有监督比赛流程，复测首次单绿、真实黑绿补夹、
竖直单橙、区内已有橙块以及两种颜色的D1/D2接近。行为权威见
[正式流程设计](../docs/正式流程设计.md#近场相机抓取终点与复核)，接口和日志见
[应用说明](../src/rescue_vision/app/README.md)。

- 单绿阴影不新增黑载荷；物资面积比1.10仍计一件，超过1.10才进位。完成真实黑块补夹后，
  绿块先出现、黑轮廓稍晚出现不应抹掉合法黑绿载荷。
- 单橙到已检查终点停稳即闭爪；合爪后复核仍半夹时按原完整路径检查继续修正。
  确认每段真实位移、终点及时合爪、固定截止及受阻退出，不因等待入口图推迟闭爪或释放合法半夹。
  对比日志原计划K0、最新主相机K0和近场爪尖，测量竖块底面误差、推移和实际制动距离。
- D1校准解在入口场内侧；D1提交后外围物块不接管D2。故意从偏差先验接近对方区，
  未校准D1直行和已校准D2分别复测：本段开始后新图明确对方颜色应闭爪停稳，
  消费停稳新图重定位，再向正确目的区发出非零动作；不能等D1终点才纠错。
  缺点时应在帧级窗口后换视角，不能停在原地重开相同等待。
- 区内已有橙块只在连续闭爪的物资投递中凭主/近场证据作背景处理；实际重新开合、
  新获取和真实橙色混夹仍复核。蓝色危险物单列检出/漏检，路径侵入仍拒绝。

记录控制周期P50/P95/P99、主/近场采集年龄、停稳到新动作耗时及运输目的区；
软件不同速率回归和保存地标回放不能替代上述实体入爪、误投递与目标设备时延验收。

## 主路按需渲染验收（未验证）

用当前`configs/runtime.match.yaml`及原比赛监督流程对照：不开`--local-preview`、
仅开采集或`--near-preview`时，主路日志不应出现`render_ms_*`；远程启用但无客户端
也不绘图。连接perception客户端后新帧开始图传，默认仅有框/类别/关键点，断开后停止
主路绘图（允许已在绘制的一帧完成计算但不发布）；保留本地主预览时断开远程仍继续显示。
确认各采集图和预标注JSON仍更新，近场控制、控制周期及采集年龄不受显示开关阻塞。
已关闭需求后的下一统计窗口仍可能包含前一窗口开始的绘图；应观察后续稳定窗口。
耗时测量复用[逐帧感知诊断](../docs/match感知耗时诊断.md)，未执行Pi/GUI/TCP验收。

## 原图模型检测对照

`pose_raw_comparison.py` 用当前`configs/runtime.match.yaml`对同帧原图和去畸变图运行
同一TensorRT模型，只打开主相机与TensorRT；保存六类输出、关键点差异和真实平均耗时，
可选择窗口预览或已知原图离线输入。历史 Pi/Hailo 实测覆盖当时视角的 30 帧。
命令、实测结果、坐标语义与未覆盖场景见[原图Pose对照](../docs/原图Pose对照测试.md)。

## 正式 match 感知逐帧计时

`match_perception_profile.py` 在原正式比赛入口中采集主相机、推理后端、ROI后处理、
近场和渲染耗时，另记录结果首次到达控制循环的年龄；`--report`离线计算算术平均值。
用 `--replay configs/runtime.match.yaml` 配合双路原图可离线运行正式感知线程，并测量
模拟控制轮询中的首次观测年龄和重复读取时的观测年龄。回放仍使用当前配置的推理引擎。
沿用当前`configs/runtime.match.yaml`及原启动参数、PA11或Enter放行和硬件资源释放流程。
运行命令、字段加法关系、已有日志证据及验证限制统一见
[感知耗时诊断](../docs/match感知耗时诊断.md)。无硬件回归及 Jetson 双路离线计时已验证。

## 相对动作减速度继承验收（未验证）

使用当前正式运行配置及既有监督/物理急停流程，分别复测空载开场、带载 D1/D2 转向、
解团/换位、D2 末段推进和退出。记录当前配置值，不把历史 6 m/s²、50 rad/s² 当成实测参数。
普通动作日志的 `motion_action_profile` 和 `acceleration_limits` 应继承 motion 全局减速度；
阶段专用覆盖出现时，两者对应动作的制动预测和下发值必须一致，结束后恢复全局。
统计轮速/角速度的实际刹车曲线、到位误差、反向修正次数、停稳至下一非零动作时间、
控制周期 P50/P95/P99 和采集到结果年龄；同时复测真实运动、遥测断档及危险侵入的拒绝行为。
若实物减速度或执行响应与配置不符，调整唯一全局/阶段配置并重测完整路径与制动距离。
迁移字段见[运行配置说明](../src/rescue_vision/config/README.md)，当前真实制动与带载收益未验证。

本目录中的脚本用于相机、桌面显示、标定图片和本地数据的人工验收。自动测试注入无硬件替身。

配置驱动的相机脚本默认使用 Jetson 正式配置，部分直接打开 Pi 相机的脚本用于旧硬件检查。

- `camera_capture.py`：抓取单帧。
- `near_camera_detection.py`：白挡板近场 OpenCV 整批回放验收或双 CSI 最新帧预览；显示单帧爪内载荷，命令和实拍结果见[近场识别验收](../docs/近场相机识别验收.md)。不加载 TensorRT、标定或 UART。
- `near_camera_preview.py`：只打开近场相机，实时叠加四类外观轮廓、夹爪尖端和单帧爪内载荷；`--show-raw` 同时显示原图，`Q/Esc` 退出。运行命令见[近场单路检测预览](../docs/近场相机识别验收.md#近场单路检测预览)。
- `camera_stream.py`：实时预览和 FPS；窗口聚焦后按 `Enter` 保存当前全分辨率原始帧，`Q/Esc` 退出。
- `camera_undistort.py`：默认与 perception 预览共用 `configs/runtime.match.yaml` 的主相机和内参；支持 `--config PATH`、`--intrinsics PATH`，见[仅预览去畸变图](#仅预览去畸变图)。
- `picamera_minimal.py`：直接使用 Picamera2 的最小检查。
- `geometry_projection.py`：使用本地测试图片人工检查 BEV 和点投影。
- `tensorrt_pose.py --undistorted-image PATH`：用正式配置检查单张全尺寸去畸变图像的任务目标、K0、地面投影、ROI HSV 和场地特征摘要。
- `target_ground_geometry.py`：旧接触锚点实验工具，不兼容 v3 K0 底面中心语义；仅用于复现旧结果，不作为新版模型验收入口。
- `dataset_perception.py`：按数据清单批量运行 TensorRT，覆盖式写出观测 JSONL，保留 Pose 类别、HSV 候选/覆盖率、UNKNOWN 和质量信息。
- `camera_undistort_perception.py`：按正式运行配置连续执行相机、去畸变、TensorRT Pose、ROI HSV 掩码和 K0/地面点叠加预览；终端打印中心十字 K0、安全区 K0/K1/K2 的去畸变像素与机器人地面坐标，预览窗口也叠加对应地面坐标，按 `Q/Esc` 退出；偶发过期帧会标红并丢弃，不会终止预览。
- `remote_link.py --config PATH`：在树莓派侧以 `remote.role: server` 监听电脑端客户端，连接后发送协议要求的最小会话状态，并持续打印收到的 control；该状态有意声明所有业务能力不可用，所以正式客户端应保持控制禁用。仅验证连接可使用 `observe_only`；用自制底层客户端检查 control 帧时使用 `debug_control`。
- `remote_video.py --config PATH`：发送真实相机的最新 JPEG 帧和周期会话状态，接收电脑端的原图/perception 图像模式请求，但不接收或执行运动、夹爪和采集控制。
- `remote_capture.py`：兼容旧人工命令的薄包装；正式入口为 `rescue-vision-manual-capture`。
- `motion_minimal.py`：按配置以低速直行一小段，打开 UART 后先等待 v2
  `SOFT_BRAKE accepted` 安全同步，周期刷新轮速并在退出时柔和停车。
- `keyboard_drive.py`：终端键盘操控前进/后退/转弯，相机与 TensorRT Pose 模型
  结果经独立旁路线程回传（终端打印类别/置信度/地面点，可选 `--display`
  窗口），`Esc`/`q` 退出，`空格`停车；`X` 切换夹爪运输姿态。
- `rescue-vision-motion-sequence`：受监督 TUI 定距动作试验；用 `--distance-m` 配置目标距离
  （默认 1.5 m），输入 `a1`、`a2`，程序自动计算峰值速度、加速时间和减速时间并控制车辆前进。默认只打开 UART
  和底盘，增加 `--local-preview` 可同时启动相机/TensorRT 本地识别窗口；不采用 `motion` 的速度/加速度上限，
  但仍受协议可编码范围约束，运行中按 `q`/`Esc` 软刹车。
- `imu_rotation_monitor.py`：按配置低速原地旋转，周期打印 STM32 原始传感器系
  `gyro_z`、编码器和状态位；只发送轮速心跳，`Ctrl+C` 或异常时柔和停车。
- `imu_static_calibration.py`：收集静止有效 IMU 样本，输出传感器坐标系陀螺零偏、
  噪声、温度和 `sensor_to_robot_rotation` 矩阵；可在物理急停和全程监督下直接
  控制正/反原地旋转，用编码器角度复核 `gyro_z_sign`，不需要先另存运动 JSONL。
- `safe_zone_straight_diagnostic.py`：只执行配置中的 `LEAVE_START` 越障直行段，
  实时打印轮速目标/实际值、ODOMETRY_IMU 序号与双时钟间隔、编码器、IMU、UART
  队列和 STM32 状态；发现连续 overrun 时停车。
- `stm32_monitor.py`：默认只读监测配置中的 STM32 COBS/CRC16 UART，周期显示
  编码器/IMU、系统状态、实际频率、序号丢帧和协议错误；可选只发送一次
  `QUERY_STATUS`，不发送运动或夹爪命令。
- `pid_tune.py`：通过 UART 文本协议（115200）标定左右轮速度比例系数，使
  「相同轮速指令走直线」；按多个速度各直行 1.5 m、积分实测轮速更新 scale、
  原地转 90° 进入下一轮。

手动驾驶默认关闭编码器/IMU 融合；需要地图定位时在命令中添加
`--enable-localization`。这不会改变静态场地图发布，只控制融合与 `map/state`
位姿发布；v3 场地结果会在实测地标和定位门禁满足时提交视觉纠偏。

运行前先执行 `python -m pip install -e .`，并确保系统包和显示环境可用。

## 相机预览与单帧拍摄

手动装料后随机短动并自动采图使用 `near_motion_capture.py`，命令和流程见
[随机短动采集](../docs/数据采集工具使用.md#随机短动采集)。真机复核时先用 `--rounds 1`，
核对软刹车后张爪、放行后全程保持所选爪姿、每段实际位移与转角和 Ctrl+C 制动，检查物块位置变化、JPEG 清晰度和保存频率。
分别以默认停顿和 `--pause-s 0` 复核段间切换，确认 IMU 无效时仍可进入采图流程。

近场相机单独实时预览、窗口内按 Enter 保存原图使用 `near_camera_capture.py`，
命令、输出路径和按键说明见[近场独立手动拍照](../docs/数据采集工具使用.md#近场相机独立手动拍照)。
真机窗口交互和实拍效果未验证。

在树莓派桌面环境下运行：

```bash
PYTHONPATH=src .venv/bin/python manual_tests/camera_stream.py \
  --output-dir output/camera_snapshots
```

点击 `camera` 预览窗口使其获得键盘焦点，每按一次 `Enter` 保存一张 PNG，可连续拍摄；
按 `Q/Esc` 或终端 `Ctrl+C` 退出并释放相机和窗口。目录自动创建，文件名包含本地时间
（微秒）和相机帧号，终端打印保存路径、帧号和采集时间 `timestamp_ns`（单调时钟）。
相机沿用此脚本的 `rpicam-vid` 后端、2304×1296、30 FPS、焦点 1.0；预览缩小至
1152×648，保存的是当前显示帧对应的全尺寸原始畸变图（`raw_pixel`），不含叠加。
这些图片用于视野检查或原图采样；正式去畸变数据采集使用[数据采集手册](../docs/数据采集工具使用.md)。
硬件画面、窗口按键和实际写盘耗时须在树莓派人工验证。

## 双 CSI 相机预览

`dual_camera_preview.py` 同时预览两路原图；`dual_camera_perception.py` 同时显示
两路原图及各自处理图，共四个窗口。两者只打开相机（后者另打开 TensorRT），不打开 UART、
不发送底盘或夹爪命令。配置统一从 `configs/runtime.match.yaml` 读取，原图脚本不加载标定。

Jetson 远场 IMX708 使用 CAM1，近场 IMX219 使用 CAM0。
配置使用 `sensor_id`、`sensor_mode` 和各自的曝光、分辨率及帧率；远场焦点使用
`focus_device` 和 `focus_position`。接线见[双相机硬件验收](#jetson双相机硬件验收)。

在 Jetson 桌面分别运行：

```bash
.venv/bin/python manual_tests/dual_camera_preview.py
.venv/bin/python manual_tests/dual_camera_perception.py
```

两个脚本共用相机资源，依次运行。Jetson 的接口从 YAML 的 `sensor_id` 读取。
`--preview-width 720` 只调整主路显示，近场原图和叠加图按原生 820×616 显示。

主路使用现有 `CameraModel`、`GroundProjector` 和 `TargetPoseDetector`，显示全尺寸
去畸变输入上的六类检测与场地关键点；任务目标、中心十字和安全区的 K0 旁叠加
去畸变像素 `u/v`、置信度 `p` 和可用的机器人地面 `x/y mm`（x向前、y向左）。
任务 K0 低于配置阈值时标为 `K0 bbox`，显示检测器实际使用的框底回退点及原模型分数。
近场路直接在原图运行同一个 TensorRT 后端，叠加模型框和可靠关键点的编号、原图像素及
置信度，明确标记 `raw_pixel`；它不加载内外参、不去畸变、
不生成地面点，也不把原图结果伪装成正式去畸变观测。现有模型训练于主相机去畸变图，
IMX219 的识别效果（尤其危险类漏检）**未验证**，本工具用于检查，不能当作近场控制已接入。

两路各保留一张最新待处理帧，在独立线程中轮流使用一个 TensorRT 后端，采集和窗口轮询
不等待推理。原图与处理图可能对应不同帧，窗口标明序号及采集年龄；终端每秒报告
每路收到的帧数及最新结果的采集年龄、结果发布时间年龄、采集到结果和处理耗时（ms），
近场蓝色危险类检出数单列。Jetson 的采集时间戳取主机收到完整帧的单调 ns。
按 Q/Esc、关闭窗口或 Ctrl+C 退出，异常也关闭相机进程、推理线程、TensorRT 和窗口。

通过 SSH 做有界无窗口验证：

```bash
.venv/bin/python manual_tests/dual_camera_preview.py \
  --config configs/runtime.match.yaml --headless --duration-seconds 5
.venv/bin/python manual_tests/dual_camera_perception.py \
  --config configs/runtime.match.yaml --headless --duration-seconds 6
```

采集可在原图入口增加 `--record-dir`。传入新目录，两路分别保存原尺寸无叠加 PNG、
`frames.jsonl` 和 `session.json`，根目录保存运行 YAML 快照。每路默认每 0.5 秒提交
一帧，`--record-interval-seconds 0` 尝试提交每个实际读到的帧。写盘在线程中执行，
队列满时统计丢弃次数。两路各用自己的帧号和单调时间，不按相同帧号对齐。

```bash
.venv/bin/python manual_tests/dual_camera_preview.py \
  --config configs/runtime.match.yaml --headless --duration-seconds 10 \
  --record-dir "output/dual-csi-$(date +%Y%m%d_%H%M%S)"
```

Pi 与 Jetson 的对照采样见[采集手册](../docs/数据采集工具使用.md#pi-与-jetson-对照采集)。

2026-11-10 在 R36.4.4 / TensorRT 10.3.0 上使用默认配置无窗口运行 6 秒，
两路各约 20 FPS，并正常释放相机及推理资源。每秒日志样本中，主机收齐帧到结果发布
远场为 84–108 ms，近场为 29–74 ms。四类均无检出，蓝色危险类召回、GUI 与控制端到端时延未验证。

同日在远程桌面 `DISPLAY=:2` 复现 Argus `Failed to create FrameConsumer`。
仅从 GStreamer 子进程移除桌面显示变量后，两路正常启动。系统 OpenCV 4.5.4 GTK3
对开着的窗口返回 `WND_PROP_VISIBLE=-1`，预览用图像区域确认窗口是否仍存在。
桌面及无窗口各运行 6 秒，远场/近场分别收到 118/118 和 121/122 帧。另一次桌面运行中，
四个窗口持续刷新，关闭任一窗口后两路相机和全部窗口正常释放。

桌面每秒日志的五个样本中，从主机收齐帧到结果发布，远场为 133–232 ms、近场为 41–70 ms。
轮询到最新结果时的采集年龄分别为 194–334 ms 和 103–249 ms。蓝色危险类及绿、黑、橙
均无检出。真实场地识别精度、曝光到输出和控制端到端时延未验证。

2026-10-01 最初检查只证明双路交付帧数及处理结果更新，未检查近场画面内容，
因此不能作为有效图像证据。后续用户 GUI 截图发现近场条纹，确认是 RpicamSource 将
带行尾填充的 YUV420 当作紧密数据读取，导致行和帧边界错位。
Pi 5 下 1640×1232 实际 Y 步长为 1664、每帧 3,075,072 字节；800×480 为 896、
每帧 645,120 字节。帧源现已按 PiSP 平面布局读完整帧并移除填充，保留请求尺寸。
修复后同时采集两路各 12 次，已人工查看保存的近场画面，蓝块、夹爪和底板恢复正常。
彩色 Y/U/V 填充、连续两帧及主路 2304 宽度由无硬件回归覆盖。
另已同时打开两个 Picamera2 相机，各取 5 帧。
这些是短时可用性检查，不是整车端到端时延或识别质量验收；长时间双路负载、GUI 按键/
关闭窗口、近场类别指标和重启后枚举均**未验证**。

## STM32 串口监测

所有 UART 测试沿用系统设备权限；`Permission denied` 的统一配置及当前会话生效方法见
[UART 普通用户权限](../deployment/jetson/README.md#uart-普通用户权限)。本机权限已修复，
动作测试仍可直接无参数运行。

持续被动监测，按 `Ctrl+C` 退出：

```bash
python manual_tests/stm32_monitor.py \
  --config configs/runtime.match.yaml
  --verbose
```

默认每秒打印汇总和最新一帧定位/状态。只运行 10 秒：

```bash
python manual_tests/stm32_monitor.py \
  --config configs/runtime.match.yaml \
  --duration-seconds 10
```

打开后发送一次不刷新运动看门狗、也不控制执行器的状态查询：

```bash
python manual_tests/stm32_monitor.py \
  --config configs/runtime.match.yaml \
  --query-status
```

需要逐帧查看时添加 `--verbose`；正常链路约产生 110 行/秒，不适合作为默认
显示。`SUMMARY` 中的 `cobs_drop` 表示 COBS 定界/解码丢弃，
`protocol_error` 表示 CRC、长度、类型、方向、枚举或状态位错误，
`*_missing/duplicate/regression` 分别表示遥测序号缺失、重复或倒退。串口可能
按批到达，因此定位时间必须看 `ODOM sample_us`，不能用终端打印间隔积分。
监测器显示的是 STM32 线路原始传感器坐标系 `gyro_z`；正式融合会先按
`localization.fusion.imu_calibration` 做温度零偏、交叉轴/比例和安装旋转，再应用
`motion.odometry.gyro_z_sign`。人工左右转一次确认变换后的极性：若原始数据左转为负、
右转为正，配置 `-1`；若左转为正、右转为负，配置 `1`。矩阵必须先用静止重力方向和
已知姿态标定，不能用单次搬运姿态直接填写。

数据采集不另建重复的硬件脚本：用
`rescue-vision-record --frames 200 --display` 执行真机短录，再用
`rescue-vision-check-recording RECORDING --display` 可视化回放并完成图片
解码、帧率、丢帧和元数据验收。完整步骤见
[`docs/数据采集工具使用.md`](../docs/数据采集工具使用.md)。

## 最小运动检查

在架空轮，或已确认物理急停可立即触发且操作员全程监督的条件下运行：

```bash
python manual_tests/motion_minimal.py \
  --config configs/runtime.match.yaml \
  --supervised-physical-stop-ready
```

默认以 `0.05 m/s` 前进 `1 s`。可用 `--speed-m-s` 和
`--duration-seconds` 调整测试值，但仍受 `motion` 配置硬限制约束。脚本会在
运动前完成运动序号安全同步，运动期间持续调用 `MotionController.update()`，
同时非阻塞排空 STM32 回传，
因此不能用一次 `drive()` 后长时间 `sleep` 替代；正常结束、Ctrl+C 或异常都会
先发送 `SOFT_BRAKE`，这不能替代物理急停或固件看门狗。

## 夹爪姿态数字切换

固定底盘，在仓库根目录运行。每次输入一个数字并按 Enter，可以连续切换姿态。

```bash
.venv/bin/python manual_tests/gripper_postures.py
```

| 输入 | 姿态 |
| --- | --- |
| `1` | 全开 |
| `2` | 运输 |
| `3` | 闭合 |
| `4` | 左右夹臂平行 |
| `0` 或 `q` | 退出 |

默认读取 `configs/runtime.match.yaml`，可用 `--config` 切换。加 `--dry-run` 可交互预览
左右舵机目标角度，单位为度。真机模式只打开 UART，进入菜单前同步软刹车，首次有效输入才发送夹爪目标。
退出、Ctrl+D 或 Ctrl+C 时关闭 UART，STM32 保持最后的夹爪目标。终端显示的是发出的目标角度，
夹臂实际到位需现场观察。真机动作未验证。

## 夹爪零位偏置换算

在仓库根目录运行。脚本先显示当前配置实际会下发的闭爪目标角，然后接受多组输入。

```bash
PYTHONPATH=src .venv/bin/python manual_tests/gripper_offsets.py
```

默认读取 `configs/runtime.match.yaml`，可用 `--config` 指定实际使用的 YAML。
输入能让夹爪闭合的左、右舵机目标角，单位为度。每行一组，支持空格或逗号分隔，输入 `q` 退出。
例如默认配置输入 `89 80`，得到 `left_offset_deg: 3` 和 `right_offset_deg: -2`。
每次按基准闭爪角独立计算，直接用输出替换 `motion.gripper` 下已有偏置。脚本只读配置，无需连接小车。
[偏置生效范围](../src/rescue_vision/config/README.md#夹爪姿态标定)

## 小幅前进、旋转与夹爪开合

`motion_smoke.py` 复用正式配置的 UART、`MotionController` 和夹爪端点，只打开串口。
先预览计划，不打开设备或发送命令：

```bash
.venv/bin/python manual_tests/motion_smoke.py --dry-run
```

只验证左右夹臂平行时运行 `.venv/bin/python manual_tests/motion_smoke.py --parallel-gripper`。
底盘保持零速，结束后夹爪保持平行。加 `--dry-run` 查看当前 YAML 对应的舵机目标。真机平行度未验证。[角度配置](../src/rescue_vision/config/README.md#平行夹爪角度)

直接无参数运行即使用脚本所在仓库的 `configs/runtime.match.yaml` 执行完整序列，无额外启动确认。
沿用最小运动检查的操作员监督和物理急停约定：

```bash
.venv/bin/python manual_tests/motion_smoke.py
```

默认顺序为：闭爪 → 前进 → 张爪 → 闭爪 → 左转 → 前进 → 右转 → 张爪 → 闭爪。
两段前进均为 `0.05 m/s × 1 s`，名义各约 50 mm；左右原地转向各为
`0.3 rad/s × 0.6 s`，名义各约 10.3°。可用 `--speed-m-s`、`--forward-seconds`、
`--angular-velocity-rad-s`、`--turn-seconds` 调整；角速度逆时针为正，右转使用负值。
需要更换运行配置时可选用 `--config`。动作按主机单调时钟计时，沿用配置的轮距、
轮速下限、速度和加减速度限制，
实际距离和转角受起停、轮滑及机械响应影响，不用于定距/定角精度验收。

张闭爪使用 `motion.gripper.open_*_angle_deg` / `closed_*_angle_deg`，每次保持至少
0.7 s，且不短于配置的 `full_travel_time_s`。每段底盘动作结束后发送 `SOFT_BRAKE`，
等待序号同步应答，再零速观察 0.7 s；这段固定间隔不代表编码器/IMU已确认真实停稳。
运动和零速等待中均按 10 ms 轮询，先排空回传再更新轮速。
急停锁存、当前链路故障或运动应答失联会退出本次测试，不自动重放后续动作；
历史 `rx_degraded` 沿用控制器语义，不单独阻止动作。
正常结束、Ctrl+C 或异常均请求软刹车并关闭串口。默认完整序列正常完成后保持闭爪，中断保留当时夹爪开度。
无配置迁移；无硬件回归和命令预览已验证，真机行程、转向、制动及夹爪动作**未验证**。

## 键盘操控驾驶检查

在架空轮，或已确认物理急停可立即触发且操作员全程监督的条件下运行。脚本用
终端按键操控车辆（通过 SSH 也有效），相机与 TensorRT Pose 模型的识别结果在独立
旁路线程处理并回传到终端，主线程只做轮速刷新、UART 排空和最新快照读取，
因此慢取帧、慢去畸变或慢推理不会拖慢运动安全循环：

```bash
python manual_tests/keyboard_drive.py \
  --config configs/runtime.match.yaml \
  --supervised-physical-stop-ready
```

按键：`W`/`↑` 锁存前进，`S`/`↓` 锁存后退；先按 W/S，再按住
`A`/`←` 或 `D`/`→` 即可组合左/右弧线，松开转向键后自动回正。终端没有
key-up 事件，因此纵向运动会保持到按下相反纵向键或 `空格`，不能依靠松开 W/S
停车。`Z` 夹爪打开、`X` 夹爪运输姿态、`C` 夹爪关闭，`Esc`/`q` 退出。默认速度取
`min(0.15, motion.max_linear_velocity_m_s)` m/s、转向取
`min(0.60, motion.max_angular_velocity_rad_s)` rad/s，可用 `--speed-m-s` 和
`--turn-rad-s` 覆盖，但不得超出配置硬上限。终端每 200 ms 打印一行命令名、
目标 twist、左右轮目标、夹爪目标角度、目标类别/置信度/地面点、中心十字与
安全区数量，以及 STM32 电机/看门狗/急停/停车原因状态。

每次运行都会先打印日志路径，并把底盘指令变化实时输出为 `control_log=...`，同时
通过有界旁路线程写入 `--log-dir` 下按时间命名的 `keyboard_drive_*.jsonl`（默认
`logs/`）。日志保存相对单调时间、控制器实际采用的 twist、目标左右轮速，以及
100 Hz 累计编码器和 Z 轴陀螺仪遥测。退出时先写零速并软刹车，然后继续记录至编码器
稳定或 1.5 s 有界截止，使制动尾程也进入参考轨迹。夹爪键不属于车辆运动轨迹，不写入
该日志。

将车辆放回同一起点、确认相同运行配置和清空运动区域后，可回放底盘轨迹：

```bash
python manual_tests/keyboard_drive.py \
  --config configs/runtime.match.yaml \
  --replay logs/keyboard_drive_YYYYmmdd_HHMMSS_ffffff.jsonl \
  --supervised-physical-stop-ready
```

脚本会在打开 UART 前校验日志 schema、设备时间单调性、编码器有效位、首尾零速、
轮速上限，以及轮距、轮径、每转计数、陀螺仪方向、速度/加速度限制和左右轮权重；
随后要求人工输入 `REPLAY`。当前 v3 日志是唯一支持格式；它在运动指纹中分别记录
线/角加减速度四项限制，旧 v1/v2 日志会被拒绝。
回放不启动相机或 TensorRT，而是以记录轮速为前馈、以左右轮累计行程误差为反馈，并用记录
和现场 IMU 相对航向误差作有界差速修正。参考时间结束后继续闭环收敛到左右轮各 5 mm、
航向 3° 的终点容差，最长额外等待 3 s；现场编码器/IMU 超过 200 ms 未更新、控制链路
异常或终点无法收敛均会软刹车并报错。过程中按 `空格`、`q`、`Esc`、`Ctrl+C` 或
SIGTERM 也会软刹车。

这种方式能抵消调度抖动、轮速建立差异及一部分左右轮误差，但编码器无法观测轮胎相对
地面的纵向/横向打滑，IMU 相对航向也不是场地绝对位置。地面、负载和轮胎条件应尽量与
录制时一致，车辆必须回到相同起点，并由操作员全程监督；需要场地绝对轨迹重复精度时，
还需接入已完成真机验收的视觉绝对定位闭环。

需要在图像中显示场地绝对坐标和航角时，先在 `runtime.yaml` 中完成并启用
`localization.fusion`，再添加 `--enable-localization`。窗口会显示融合得到的
`field_xy=(x,y)mm` 和 `heading=...deg`；它们是场地全局坐标，不是机器人局部
地面坐标。未启用或尚未收到有效编码器/IMU数据时显示
`pose=unavailable`，不会伪造位姿。

本地有显示器时可加 `--display` 弹出叠加识别框的 OpenCV 窗口（窗口聚焦时也可
用 `q`/`Esc` 关闭）。运行前必须在 `runtime.yaml` 中启用 `uart`、`motion` 和
`tensorrt`；夹爪键需要 `motion.gripper` 已标定并启用，其中 `X` 的运输姿态还要
配置 `motion.gripper.transport_*_angle_deg`。未配置地面标定时目标无
`g=(x,y)mm`，仍可正常识别与显示。正常退出、`Ctrl+C`、`SIGTERM` 或异常都会
先 `SOFT_BRAKE` 停车，再关闭相机、TensorRT 和串口；这不能替代物理急停或固件
看门狗。

## IMU 原地旋转监视

在架空轮，或已确认物理急停可立即触发且操作员全程监督的条件下运行。脚本默认
以 `0.15 rad/s` 左转，并持续到 `Ctrl+C`；`gyro_z` 是 STM32 线路原始传感器坐标系
值，单位为 `rad/s`，不会在显示层重复应用树莓派的 `imu_calibration`：

```bash
PYTHONPATH=src .venv/bin/python \
  manual_tests/imu_rotation_monitor.py \
  --config configs/runtime.match.yaml \
  --angular-velocity-rad-s 0.15 \
  --direction left \
  --supervised-physical-stop-ready
```

右转把 `--direction` 改为 `right`。`--print-interval-seconds` 只控制终端输出频率，
不改变轮速刷新周期。脚本会在打开 UART 后先完成 `SOFT_BRAKE accepted` 安全同步，
运动期间持续调用 `MotionController.update()` 和排空 UART；`Ctrl+C`、命令拒绝、急停
锁存或其他异常均进入软停车。观察机器人系校准后的值应使用当前融合入口的
`localization.fusion.imu_calibration`，不要把原始 `gyro_z` 直接与机器人系航向比较。

## 轮子启动 `sample_overrun` 检查


该脚本只打开 UART，不打开相机、TensorRT 或远程控制；必须在架空轮、物理急停就绪
且人员全程监督时运行。它先完成 `SOFT_BRAKE` 序号同步，再以低速启动轮子，
持续排空 `ODOMETRY_IMU`，首次收到 `sample_overrun` 就停车并打印遥测序号、
STM32 采样时间和编码器计数：

```bash
PYTHONPATH=src .venv/bin/python \
  manual_tests/motion_sample_overrun.py \
  --config configs/runtime.match.yaml \
  --speed-m-s 0.05 \
  --duration-seconds 5 \
  --supervised-physical-stop-ready
```

检测到异常时默认返回 0 但输出 `RESULT=sample_overrun_detected`，方便现场收集
日志；需要让脚本以失败状态退出时增加 `--fail-on-overrun`。该脚本不会忽略或
降级 `sample_overrun`，不能用来证明固件采样链路已经合格。若状态中的
`reply_queue_full` 或 `tx_degraded` 为真，脚本会立即停车并退出；
`rx_degraded` 仍会打印并记录，但不再作为树莓派后续有效运动控制的单独门禁，
因为它是本次 STM32 启动期间的历史接收告警。`SOFT_BRAKE` 序号重同步不会清除
这些 STM32 粘滞告警。
排除串口接线、波特率、非法帧或多个进程同时读取串口后，必须复位或重新上电
STM32，再重新运行检查。

## IMU 零偏、安装矩阵与自转复核

### 陀螺仪移位后的自动复核

仅改变车体上的安装位置、朝向不变时，先复核，不直接覆盖标定。下面的命令会预热5秒、
静止采样10秒，再自动在地面上低速左转、右转各90°；无需手动转车。测试前退出占用
同一串口的 match/监控程序，保持车体静止、周围留出转动空间，并全程监督：

```bash
PYTHONPATH=src .venv/bin/python \
  manual_tests/imu_static_calibration.py \
  --config configs/runtime.match.yaml \
  --output /tmp/imu_verify.json \
  --duration-seconds 10 \
  --rotation-angle-deg 90 \
  --rotation-direction both \
  --rotation-angular-velocity-rad-s 0.20 \
  --verify-runtime \
  --stationary-vehicle-confirmed
```

`runtime_stationary` 输出当前方向配置下的静止漂移（°/s）与累计漂移（°）、编码器变化
范围及陀螺数据完整性。`runtime_rotation` 分别输出当前配置积分角度、编码器角度、
二者误差（均为°）、方向是否一致及陀螺数据完整性；制动后的尾段也纳入统计。
`gyro_complete=false` 时，误差与方向比较为空，不能根据运行时回退的编码器航向判断
陀螺正常；完整的来源计数见 JSON 的 `heading_sources`。静止阶段若编码器变化范围非0，
应重新保持静止采样，不能将这次均值解释为零偏。程序不设通用合格阈值：结合实际动作的
角度容差评估漂移和左右转误差，编码器轮距/轮径与地面打滑仍会影响对照精度。

复核直接复用正式 match 的 `HeadingTracker`，使用当前配置的
`(raw_gyro_z - motion.odometry.gyro_z_bias_rad_s) × motion.odometry.gyro_z_sign`，
不应用这次新测出的零偏或安装矩阵；原始统计仍独立保存。参数权威与迁移见
[正式match的Z轴标定](../src/rescue_vision/config/README.md#正式match的z轴标定)。
报告写入 `/tmp/imu_verify.json`，同目录 `.jsonl` 保存含阶段标记的逐帧原始遥测及实际
里程计和Z轴标定配置。设备 `sample_timestamp_us` 用于积分，主机 `received_timestamp_ns` 为单调ns、
用于检查遥测年龄。同名 JSON 或 JSONL 已存在时，自动改用带时间戳的新文件名，
并打印本次实际路径，保留上次证据；原命令可直接重复运行。
编码器控制的旋转允许IMU有效位短暂闪烁，但最新遥测和最后有效IMU各自都必须在
`motion.action_profile.max_telemetry_age_s` 内（正式配置160 ms）；无效、超期或重复设备样本
不延长IMU有效期，无效IMU仍不参与标定。编码器无效、陀螺饱和、持续IMU失联或遥测过期
仍终止动作，不通过扩大超时继续旋转。
`Ctrl+C`、急停、遥测失效/过期或命令失败都会执行软刹车并关闭 UART；中途失败时保留已写入
的 JSONL，并另写 `status=failed` 的 JSON。它包含失败阶段、静止统计、已完成的旋转阶段、
未完成旋转的进度及拒绝计数、两种遥测年龄和最后一帧原始数据；不能视作完整标定报告。
程序不写运行配置；无需迁移。自动旋转与异常退出已做无硬件回归。
2026-11-17 23:42已完成新安装位置的30秒静止与左右90°实测，结果及人工写入配置的范围见
[标定记录](../src/rescue_vision/config/README.md#2026-11-17-静止imu标定)；完整航向精度未验证。

2026-11-17 23:32的复核在左转约11.89°时因单帧 `flags=12` 退出，报错时接收年龄仅8 ms。
同次静止3002帧中2941帧有效、61帧IMU无效，最长连续两帧；旧脚本把单帧无效直接判为
旋转不可用，现已按上述独立年龄处理。有效位闪烁的供电、连接或下位机原因尚未确定。

若提示 `imu_invalid`，先看实际 `sensor_flags`，不能把全零数据当作零偏正常。
`12 = 0x0c` 表示左右编码器有效、`IMU_VALID` 未置位，与安装矩阵或角速度符号无关。
例如 `76 = 0x4c` 表示双编码器有效、`SAMPLE_OVERRUN` 置位、`IMU_VALID` 未置位；
若同时采样时间始终为0，陀螺与加速度也全0，说明没有上报可用IMU采样，修改标定不能修复。
移位后先查供电与连接，再查下位机IMU初始化和采样。恢复后可先做2秒被动检查，
该命令不发运动/夹爪指令：

```bash
PYTHONPATH=src .venv/bin/python manual_tests/stm32_monitor.py \
  --config configs/runtime.match.yaml --duration-seconds 2
```

确认采样时间递增、出现 `imu_valid`，静止加速度有重力分量后，再运行自动复核。

### 重新标定

静止阶段车辆必须断开驱动动作并保持完全静止；脚本会先发送安全同步的软刹车，
默认预热 5 秒、采样 30 秒，输出原始传感器坐标系的陀螺零偏、噪声和由静止重力
方向求得的安装旋转矩阵。矩阵打印为 `sensor frame → robot frame`，并写入报告：

```bash
PYTHONPATH=src .venv/bin/python \
  manual_tests/imu_static_calibration.py \
  --config configs/runtime.match.yaml \
  --output /tmp/imu_static_calibration.json \
  --stationary-vehicle-confirmed
```

如需脚本直接控制正、反各一整圈并用编码器角度复核极性，应让车体在地面实际旋转，
确认可立即触发物理急停、人员全程监督，然后显式增加；架空轮只转轮子不能复核陀螺角度：

```bash
PYTHONPATH=src .venv/bin/python \
  manual_tests/imu_static_calibration.py \
  --config configs/runtime.match.yaml \
  --output /tmp/imu_calibration.json \
  --rotation-angle-deg 360 \
  --rotation-direction both \
  --rotation-angular-velocity-rad-s 0.20 \
  --stationary-vehicle-confirmed
```

脚本会在每个方向达到配置编码器角度后停车，并打印每一方向的编码器角度、陀螺
积分角度、比例诊断和合并后的安装矩阵极性 `matrix_gyro_z_sign` 与原始Z轴极性
`sensor_z_gyro_z_sign`。`recommended_config.motion.odometry.gyro_z_sign` 使用后者。
如果比例偏离 1，只作为动态量程/比例
复核结果，不会擅自把不完整的单轴结果写入三轴 `gyro_cross_axis_scale`。

静止重力只能确定安装矩阵的横滚/俯仰，绕竖直轴的偏航在单一姿态中不可观测；脚本
会明确打印这一状态，并采用最小旋转。若安装同时改变了平面偏航，需要再提供已知的
机器人轴向基准后补充矩阵，不能只凭这次静止采样覆盖配置。温漂补偿按需求保持关闭
（温度系数为零）。报告中的 `recommended_config` 只包含正式平面Z轴运动标定字段，
不再输出关闭的融合配置；原始三轴统计和安装矩阵留在报告顶层供诊断。
人工复核后复制到实际运行配置，再用独立低速正反转确认。

## 越障安全区直行诊断

该脚本不启动相机、TensorRT、目标搜索或解团，只执行
`motion.cluster_breakup.departure_speed_m_s` 和
`motion.cluster_breakup.departure_distance_m` 定义的 `LEAVE_START` 直行段。
它会按 `motion.odometry.max_consecutive_overrun_samples` 允许配置的连续 overrun
数量，打印每个 overrun 的遥测序号、`sample_timestamp_us` 间隔、树莓派接收间隔、
编码器差分、三轴 IMU、状态位及当时轮速；超过该预算即停止（`null` 时不因超期
停止，只打印诊断）。运行条件必须是架空轮，或
物理急停可立即触发且操作员全程监督：

```bash
PYTHONPATH=src .venv/bin/python \
  manual_tests/safe_zone_straight_diagnostic.py \
  --config configs/runtime.match.yaml \
  --supervised-physical-stop-ready
```

`--speed-m-s`、`--distance-m` 可覆盖本次诊断值，但默认优先使用配置中的越障直行
参数。`RESULT=departure_distance_reached` 表示达到编码器定距；退出码为 `2` 表示
本次出现过 sample overrun 或连续 overrun 导致停止。`sample_dt_ms` 是 STM32 采样
时间间隔，`host_dt_ms` 是树莓派接收时间间隔，不能用终端输出间隔代替。

## 左右轮比例系数标定（走直线）

该脚本面向 UART 文本协议（115200、`\r\n` 结尾）的底盘固件：`m<L>,<R>` 设
双轮速度、`b0,0` 柔和刹车、`p<Kp>,<Ki>,<Kd>` 设共享速度环 PID、`v` 查询，
并周期回传 `t<ms>,<实测左速>,<实测右速>,...`。它不复用仓库 v3 二进制
`MotionController`，直接按上述文本协议收发。左右轮速度正值均表示前进；若
实测速度方向相反，先核对固件方向，不要在脚本里加符号翻转。

目标「给左右轮发送相同速度即可走直线」无法靠一组共享 PID 补偿左右轮机械
不对称，因此脚本标定的是**每轮一个、与速度无关的比例系数**（scale），放在
树莓派侧：下发时套用 `m<v*scaleL>,<v*scaleR>`。每轮先直行 `--distance-m`，
持续积分实测左右轮路程，结束后按「实测 / (指令 × scale)」更新两个 scale，
再原地转 `--turn-angle-deg`、等待 `--settle-seconds` 进入下一速度轮次，验证
同一组 scale 在 0.05–0.20 m/s 各速度下均走直线。

在架空轮，或已确认物理急停可立即触发且操作员全程监督的条件下运行：

```bash
PYTHONPATH=src .venv/bin/python \
  manual_tests/pid_tune.py \
  --device /dev/ttyAMA10 \
  --wheel-track-m 0.19 \
  --speeds-m-s 0.05,0.10,0.15,0.20 \
  --supervised-physical-stop-ready
```

- `--wheel-track-m` 必须填入实测轮距，仅用于航向偏差换算和转 90° 时长。
- `--speeds-m-s` 每个值必须落在 `[0.05, 0.20] m/s`；`--passes` 可对整组速度
  重复多轮以收敛。
- 可选 `--set-pid 3.5,0.25,0` 在标定前发一次 `p<Kp>,<Ki>,<Kd>`（范围
  Kp/Ki ∈ [0,20]、Kd ∈ [0,5]），仅设置共享速度环，不参与左右平衡。
- 每轮打印 `ROUND ... heading_dev_deg=... scales=(旧)->(新)`；`heading_dev_deg`
  为正值表示左轮走得多、车辆向左偏。最终 `PID_TUNE_DONE` 给出
  `left_scale/right_scale` 和 `right_over_left`，把这两个比例系数写入后续
  直行代码即可。
- scale 只保存在树莓派侧运行内存；断电不影响本脚本，但也不写入固件。正常
  结束、Ctrl+C、超时或异常都先发 `b0,0`，这不替代物理急停。

## 编码器/IMU 连续融合真车验收

先用 `stm32_monitor.py` 确认 `ODOMETRY_IMU` 稳定达到 100 Hz、传感器原始轴方向和
单位正确、静止加速度模长约为 `9807 mm/s²`，再用
`localization.fusion.imu_calibration` 完整转换后检查机器人系约为
`(0, 0, +9807) mm/s²`，并实测填写 `motion.wheel_track_m`、`motion.odometry` 和
`localization.fusion.initial_pose`。未完成标定前不得启用
`localization.fusion.enabled`。

启用后运行 `rescue-vision-manual-capture`，通过远程场地图记录每段开始/结束位置、
航向、融合估计时间和主机接收时间。依次验收：

1. 静止至少 30 秒，记录零偏收敛和停车位置/航向漂移。
2. 定距直线、原地正反各一整圈、正反弧线，分别重复至少 5 次。
3. 在物理急停和全程监督下制造短时 IMU invalid、正向遥测丢帧和 STM32 重启；
   核对轮式降级、协方差增长和地图清除。视觉重锚定必须使用正式 v3 模型、
   实测安全区地标和远场标定，不能用局部精修或合成结果替代。
4. 真车往返后测量编码器+IMU 推算的闭环位置与航向误差，并记录 P50/P95
   定位年龄，并单列中心十字与安全区视觉纠偏误差。

每项必须保存真实 `motion.jsonl`、相机 recording、测量基准和失败样例。当前只有
合成轨迹 pytest，真车误差、长期温漂、UART 延迟分布和树莓派性能均为“未验证”。

## 仅预览去畸变图

```bash
python manual_tests/camera_undistort.py
# 显式指定比赛配置。
python manual_tests/camera_undistort.py --config configs/runtime.match.yaml
```

默认与 `camera_undistort_perception.py` 同样读取 `configs/runtime.match.yaml`，
通过 `build_camera_model()` 加载 `geometry.intrinsics_path`；不创建 TensorRT 或地面投影。
相机后端、物理接口、分辨率、帧率、曝光和焦点均读取该配置的 `camera`，
替代原脚本固定的30 FPS、焦点1.0和枚举编号0。原有 `--intrinsics PATH` 仍可覆盖内参，
该路径相对当前工作目录；相机参数继续读取 `--config` 指定的运行配置。
内参不可用或与运行分辨率不匹配时直接报错，默认须启用 `geometry.intrinsics_enabled`。

全尺寸原图经 `CameraModel` 转为去畸变图，仅显示时缩至1152×648；不计算地面坐标，
帧号和采集单调ns保持帧源语义。窗口按 `q` 退出，退出或异常均停止相机并关闭窗口。
2026-10-20仅接远场 IMX708 的实机验证：当前设备路径为 `i2c@88000`（CAM/DISP0），
本地配置主相机接口0、近场预留接口1；无窗口调用实际入口，成功采集并去畸变一张2304×1296帧后正常退出。
桌面窗口、长期连续取流与识别效果未验证；单帧启动耗时不能作为稳定FPS或端到端性能指标。

## 相机、去畸变和 TensorRT 联调

默认读取 `configs/runtime.match.yaml`。通过 `--config PATH` 可指定其他部署配置。
启动前需要可用内参和已部署的 TensorRT engine、manifest。检测器接管推理后端，
相机启动失败也会释放后端。模型资产和旧配置迁移见[Jetson 部署](../docs/Jetson部署.md#推理与配置)。

持续预览：

```bash
python manual_tests/camera_undistort_perception.py \
  --config configs/runtime.match.yaml
```

检查目标地面中心和足迹：

```bash
python manual_tests/target_ground_geometry.py \
  --config configs/runtime.match.yaml
```

运行前必须在实际配置中启用内参、带完整相机外参的地面映射、TensorRT 和
`perception.target_ground_geometry.enabled`。画面使用全尺寸去畸变图；中心和
足迹叠加通过地面投影重新映射到该图像，坐标输出为机器人地面系毫米，`x`
向前、`y` 向左。终端默认每 0.5 秒输出一次 JSONL；可用
`--print-interval 0.1` 提高输出频率，或用 `--frames 20` 处理有限帧数。
拟合失败会保留 `quality`、分数和 `center_ground_mm: null`，不会用检测框中心
代替拟合结果。

无人值守地检查 20 帧后退出：

```bash
QT_QPA_PLATFORM=offscreen \
python manual_tests/camera_undistort_perception.py \
  --config configs/runtime.match.yaml \
  --frames 20
```

画面左上角显示从相机时间戳到 Pose 推理、HSV 分类和掩码后处理全部完成的
`age`，以及全尺寸去畸变耗时。超过
`processing.max_observation_age_ms` 的结果会显示为红色 `STALE dropped`
并被丢弃；这属于实时安全降级，不应通过盲目增大阈值消除。

## 最小图传检查

树莓派侧可保持 `remote.access_mode: observe_only`：

```bash
python manual_tests/remote_video.py \
  --config configs/runtime.match.yaml \
  --timeout-seconds 30 \
  --video-fps 10 \
  --jpeg-quality 80
```

脚本先启动配置中的真实相机，客户端连接后首条发送会话状态，其中
`video_modes` 声明当前是否配置 TensorRT perception；电脑端通过
`control/video/mode` 选择 `raw` 或 `perception`，再按
`observation/video/frame` 发送带实际 `mode` 的最新 JPEG。若单帧超过
`remote.max_payload_bytes` 会明确失败；应降低 JPEG quality、相机分辨率或
合理提高双方一致的 payload 上限，不能静默截断。

## 受监督手动驾驶采集检查

仅在赛外调试配置中设置 `remote.access_mode: debug_control`：

```bash
rescue-vision-manual-capture \
  --config configs/runtime.match.yaml \
  --output-root /data/rescue-targets/remote_test \
  --supervised-physical-stop-ready
```

入口始终声明 `motion_control`、`video_stream`、`vehicle_state`、
`capture_control` 和 `capture_status`；只有运行配置完成并启用机械标定时才
声明 `gripper_control`。它接收手动运动、持续夹爪扳机状态与采集命令。采集操作：

- `start`：在 `<output-root>/recordings/` 创建新的标准 recording
  会话，持续记录经过配置去畸变的帧及 `motion.jsonl`；
- `stop`：冲洗队列并完整关闭当前记录；
- `snapshot`：在 `<output-root>/snapshots/` 保存 JPEG 和同名 JSON 元数据；
- `mark_event`：录制期间向当前会话的 `events.jsonl` 追加事件。

每个请求先发布 `accepted`，执行完成后发布
`completed` / `rejected` / `failed`。相同 `request_id` 只重发原终态，不会
重复创建文件。`--output-root` 是树莓派本地测试参数，不在线上传输；电脑端
仍不得提交路径。入口退出时先停车，再关闭尚未结束的记录、相机和通信资源。
它是同时只服务一个客户端的赛外入口，不是正式比赛应用。断线会先停车并关闭
当前记录，随后可接受一个新连接；车端不会主动重连，也不会恢复旧死手使能。
夹爪真机检查前必须先标定左右舵机的安全开合范围和固定速度全行程时间，写入
`motion.gripper` 后再启用。按住左/右扳机时持续发送张开/闭合按压状态，松开
时发送两个状态均为 `false`；释放、命令超时或断线只停止角度继续变化，不会
自动开合，也不能直接套用协议说明书中的示例角度。逐次核对 UART/车辆状态中
的左右目标角之和始终为 `motion.gripper.angle_sum_deg`，包括从不满足该和约束的旧目标首次开始运动时。

## 正式流程 PA11 / Enter 发车闸门（真机未验证）

在架空轮完成首轮检查，再把车辆放到空旷场地并保持物理急停可立即触发。运行正式
`rescue-vision-match` 命令，按以下步骤验收：

1. `start_gate=ready` 必须在 UART 零速同步、有效编码器/IMU 遥测、相机/TensorRT 首帧和
   预检全部成功后出现；提示前不得有非零轮速。
   正式入口在零速同步后应先下发闭爪。用开启和关闭 `startup_gripper_calibration` 的配置分别复测，
   在预热期间按 PA11，核对发车与首条非零轮速均不早于日志的 `closed_after_ns`。
   删除看门狗的固件报告 `watchdog_ms=0` 时状态仍应正常接收；预检不得要求看门狗启用。
   `preflight_checks failed=()` 表示预检通过；失败时应列出具体检查项，而非仅 `preflight_failed`。
2. 在提示处等待至少 30 s，确认双轮目标和实际速度持续为零、25 Hz 零速心跳与 100 Hz
   遥测不中断，相机感知和可选预览/观察图传仍持续更新。
3. 手动运行命令完成预热；在等待处输入非空文字并回车不得启动。分别用空白 Enter
   和 PA11 接地稳定 30 ms 发车；日志应分别有 `source=enter` 和 `source=pa11 sequence=N`。
   同轮同时触发只允许出现一次 `start_gate=released`，比赛计时及开场不得重复启动。
   复测21:18问题：准备期近场出现蓝／橙时，首条夹爪命令应为闭爪（角度读取实际配置），
   诊断为 `disabled_during_opening`，随后按配置执行开场转向/直行，不能转入 `misgrasp_open`。
   记录 `start_gate=released timestamp_ns` 到首条非零轮速命令及编码器实际起步的延迟，分别
   报告至少 20 次的 P50/P95/最大值。
4. 分别在等待期间锁存急停、断开相机/推理和制造 UART 同步丢失，确认程序拒绝发车并进入
   软刹车清理；按钮不得清除急停。恢复外设后重新运行命令并用 PA11 或 Enter 启动。
5. Ctrl+C、SIGTERM 和预览窗口 Q/Esc 仍能手动结束，随后软刹车并释放 UART、相机和线程。
   对 `rescue-vision-match-run` 和 `rescue-vision-grab-transport` 各复测一次，确认共用运行时行为一致。
6. 在准备相机期间按键，以及 STM32 上电前已接地各测一次：请求可以先记为 `pending`，
   但非零动作和比赛计时必须在预检通过后发生；记录从 ready 到起步的时延。
7. 持续接地不重复，松开稳定 30 ms 再接地才产生下一请求；启动后再次按键、注入同序号
   DMA 重试帧，任务均不得重启。CRC 错误、错误长度和不完整帧不放行，下一合法帧仍可解析。
8. 主机持续运行时重启 STM32，确认系统状态计时倒退后重新接受序号 0；仅重开串口或
   软刹车不重建去重历史。比赛运行中即使确认控制器重启，按钮仍不能自动开始第二轮。

仅检查按钮线路时，结束 match 后复用被动监测入口：

```bash
.venv/bin/python manual_tests/stm32_monitor.py --config configs/runtime.match.yaml
```

应输出 `START_REQUEST sequence=0`；默认不发命令、不启动任务。与 match 共用同一串口，
两者分别运行。固件线路向量及 PA11/GND 接线见[通信协议 §5.4](../docs/树莓派与单片机通信协议v3.md#54-pa11-启动请求-start_request0x83)。

自动回归只验证放行边界与资源维护调用，不能证明 Raspberry Pi 调度延迟、STM32 实际响应
时间或轮胎起步延迟；这些结果在完成上述测量前均记为未验证。

## 固定流程解团检查

正式 `rescue-vision-match` 的动态解团延迟回归见下节；本节的固定试验入口不使用动态策略。

### 正式流程解团闭环验收（真机未验证）

针对 `match_20260914_1650.log` 的修复复测：抓取 UART 运动命令/应答和双轮编码器，
确认终点制动只发一次 `SOFT_BRAKE`，应答后零轮速继续按 25 Hz 刷新，不能用软件缓存零轮速
代替实测。测量 0.5 m 前进和 0.3 m 后退的制动距离；终点后轻微回滚不应重启该段。
持续运动、遥测断档或传感器无效应在 `segment_stop_deadline_ns` 到期后持续输出
`breakup_stop_unconfirmed` 并保持软制动，不能自动倒车，也不能进入永久停车态。恢复有效遥测并
连续确认真实停稳后，流程须自动继续后退并接回标记物块，无需重启。

运行 `rescue-vision-match --config configs/runtime.match.yaml
--local-preview --log-dir logs`，确认解团严格按以下顺序运行：

1. 启动结束后有适合单绿时直接夹取；必须解团时车辆先真实停稳，连续有效轮编码器/IMU
   证据确认停车，零速命令不能替代它。
2. 近场准备器在抓取受阻后找到带可靠 K0 的接触核心，并检查整段危险目标、场界、安全区和
   机器人包络。确认前保存团内得分物块的类别、实测坐标与采集时间。
3. 当前核心通过 `match.breakup_confirmation_frames` 个不同有效帧后冻结计划，必要时按 IMU 对准；
   全程闭爪按冻结行程前进、停稳，再按配置后退并停稳。用同一摆位对比固定增加量填 0 和正式配置值，
   路径净空充足时核对前推计划差值与实测里程。再把团摆到只能短推的位置，复核最终计划的净空。
   期间遮挡外围物块并制造 tracker 换号，标记不能清空；后退后新观测应重新关联原得分目标，
   输出 `breakup_complete_replan_grasp_task` 并接回对准与夹取检查，不重新无目标扫描。
4. 注入真实轮计数变化、IMU旋转、遥测断档/无效、重复帧、外围目标闪烁和危险侵入，确认
   旧几何不会冻结；确认超时后退出当前区域并扫描其它候选。
5. 控制轮询、感知延迟和帧间隔仍按 AGENTS 的时序场景测量，分别记录非零动作发生时间、
   观测年龄、确认帧数和前推/后退实际里程。蓝色危险类单列记录误纳入、最大推移与越界/入区风险。
6. 分别复现误夹释放区短解团和近场橙色短推。固定摆位，每次只改对应的前推增加量，对照填 0 和正式配置值的
   冻结行程和实测距离。再摆到受边界或蓝块推移限制的位置，核对缩短后的行程或退出动作。

静止证据、日志字段和状态机约束以 [AGENTS.md](../AGENTS.md) 及
[正式流程设计](../docs/正式流程设计.md) 为准。自动回归不能证明真实碰撞效果或 Pi/Hailo 性能。

### 固定入口步骤

只在空旷、已划出中心目标区、物理急停可立即触发且人员全程监督时运行：

```bash
rescue-vision-cluster-breakup \
  --config configs/runtime.match.yaml \
  --supervised-physical-stop-ready
```

若 `runtime.yaml` 启用了 `remote`，该流程必须使用 `role: server` 和
`access_mode: observe_only`。它不会等待电脑端连接；连接成功后只向观察端发送
`observation/video/frame` 中的 perception 识别可视化 JPEG，默认每秒最多一帧，
并通过 `observation/map/state` 发送编码器+IMU的 `FieldPoint` 位姿 JSON；两条
观察旁路都不参与运动决策。

首次上车把 `departure_distance_m`、`breakup_speed_m_s`、
`breakup_distance_m`、`gripper_open_retreat_distance_m` 和
`retreat_distance_m` 调到保守小值，并依次验收：

1. 架空轮确认左右编码器有效、前进累计路程为正、配置的左右搜索方向正确；
2. 不放目标，只验证定距越障后左转，超时和 Ctrl-C 均停车；
3. 放置静止目标团但禁用电机，核对联合框中心和 K0 前向距离触发位置；
4. 低速短行程张爪推送，确认张爪退出配置距离后停车合爪，再执行闭爪退离；
5. 解团后连续两帧识别绿色，终端打印 `green_found` 并停车。

记录实际路程误差、目标团居中误差、张爪触发距离、每类物块最大位移及是否出现
夹持、钻车底或接近场界/安全区。该检查没有通过前不得提高冲散速度或用于比赛。
若报 `departure_timeout`，查看每秒 `progress`：两轮距离接近零表示电机未动或
编码器未累计；左右距离异号表示固件方向违反“前进均为正”的协议；两轮同号但
中心距离不足则核对减速带卡阻、轮半径、每圈计数和阶段超时，不要直接扩大超时。
若 `motor_output=false`，继续查看 `stop_reason`、`watchdog` 和 `estop`；先修复
固件使能、急停复位或命令拒绝原因，不得通过伪造里程或跳过定距门禁继续流程。


## 正式流程近场接管验收（未验证）

运行 `rescue-vision-match` 时，确认搜索态先按固定
`motion.gripper.transport_*` 开口检查前向扫掠走廊。目标从远场进入 `near_field_grasp.max_range_mm` 后状态变为
`transport_near_field_grasp`，且交接阶段保持 `TRANSPORT`，不先发全开口。首趟只摆放一个
绿色物资，随后分别摆放绿黑混合组、单橙色伤员和蓝色危险阻挡物，核对首趟单绿、后续绿黑最多 3 个、
橙色只能单独抓取。橙色抓取后核对路线终点为 `match.safe_zone_injured_target_field_mm`，
绿黑仍使用 `match.safe_zone_fallback_target_field_mm`；确认伤员进入己方伤员区而不是物资区。同时核对
动态开爪角度、编码器定距、静态安全区/场界门禁、软刹车和会话 ID 日志。开爪后不应因
单帧漏检或 `rx_degraded` 自行停车；里程计缺失、明确路径阻挡或急停必须停车并按日志原因
恢复/重选。抓取完成仍记录 `capture_confirmed=False`，真实接触与交付需另行人工验收。

`rescue-vision-grab-transport` 仍是单绿联调入口，不用它验证橙色正式流程。

首趟完成后，在安全区入口外摆放橙块，令交接点车心距实际边线小于 200 mm，夹取路径仍有夹臂净空。
分别在红蓝安全区确认能直接夹取。换成抓取受阻的场景，确认车心处于外扩范围内时跳过解团并重选。
车心移出外扩范围且留足实体扫掠净空后复测解团，记录车心位置、控制周期及主路采集至结果时延。

一般阶段绿/黑收拢完成后，验证补夹扫描可接收全场目标，不因 `max_range_mm` 截断；候选按机器人
地面距离优先。确认一个补夹目标后人为放入更近目标，车辆仍保持原目标；遮挡或移除原目标后，
才允许按正常对准→接近→近场确认链接管下一个目标。记录原目标失观时间、接管目标、观测年龄、
确认进度和实际返程原因；纯逻辑测试不能替代带载留存和二次开爪真机验证。

## 多目标近场收拢验收（未验证）

在物理急停与全程监督条件下运行 `rescue-vision-gripper-width --config
configs/runtime.match.yaml --supervised-physical-stop-ready --local-preview --once
--log-dir logs/near_field`。
参数及动作契约以 [app README](../src/rescue_vision/app/README.md) 为权威。

1. 架空或固定底盘，测量左右安全开闭端点、实际最大开口、夹臂厚度/轮廓、夹爪前端
   参考线和目标结束位置，复核 `target_final_x_mm`、`corridor_start_x_mm` 与横向余量；
   检查合爪方向。先单绿、单黑、单橙，再并排绿绿、黑黑、绿黑及三物资，记录计划跨度、开口、
   实际开口、最远 K0、橙色纵向包络最近端/跨度、行程和最终留存数量。
2. 在矩形前进走廊内外、开口两侧及目标组之间摆放蓝色危险块，危险类单列报告；
   再检查橙色与绿黑同组、橙色多目标、未知/颜色冲突和缺失 K0。以监督停止避免实际
   危险转运，确认橙色只形成单目标计划，记录误纳入和漏检，不能只报告总体成功率。
3. 测试走廊内额外绿黑被纳入后总数不超过 3；测试 4 个、最大开口边界、纵向间距较大、
   掩码投影受顶部影响、强阴影和短暂遮挡。确认危险记忆未因一帧消失而清空。
4. 验证对准允许范围、滞回、唯一确认窗口的 `confirmation_frames` 和总预算
   `alignment_timeout_ms`（超时应带原因回到搜索）。选不出方案时应只等
   `no_plan_wait_ms` 就带原因换候选/解团，不得占用整个提交预算空等；实测成功提交
   链路（停稳→当前帧→异步结果→开爪）耗时，确认它仍落在 `alignment_timeout_ms` 内。
   同一帧重复提交不得增加确认进度；快控制/慢感知、
   短暂漏帧和一次规划旁路异常不得把已取得的确认永久清零。若出现新的明确危险或不合法组合，
   旧确认必须失效。在橙色目标周围 50 mm 内摆放有可靠 K0 的其它物块，确认橙色计划被硬拒绝；另测缺少地面位置的目标，确认它不会被无依据当作禁区阻挡。再验证静止规划阶段的危险/未知目标拒绝、编码器
   中断/停滞、相机/规划旁路失效和 GUI 关闭。张爪后运动模糊或新 `unknown` 不应单独
   重检并打断已冻结的前进计划；单独注入 `rx_degraded` 不应停止动作，明确急停应停止
   底盘。检查退出条件、恢复所需新帧及夹爪最后角度。
5. 确认 `--once` 完成退出、普通模式合爪后保持而不掉头/重新抓取，退出释放 UART、
   相机与线程。记录 `capture_confirmed=False`，通过独立人工观察记录真实收拢结果。
6. 在目标 Raspberry Pi/Hailo 上让 perception 持续运行，记录日志中的
   `perception_timing`：采集→提交、队列等待、推理、后处理、采集→结果和渲染的
   P50/P95，以及 `submitted/processed/replaced/stale_dropped`。近场每秒状态日志还应核对
   `session`、`confirmation`、`plan_age_ms` 和 `preparation_age_ms`，确认未把两种年龄混写。
   同时记录采集→计划→
   运动命令端到端年龄、设备温度、内存和控制循环间隔；分别核验有/无预览、日志
   阻塞及最密集目标布局。这些现场指标仍为**未验证**，不得仅凭
   `processing.max_observation_age_ms` 配置值宣称已满足延迟要求。

当前 4 mm 总开口余量、`target_final_x_mm`、`corridor_start_x_mm`、10 mm 横向走廊余量
和推进行程均为试验初值；上述项目及整车真实净空、抓取效果、危险类指标、目标硬件性能
均未验证。合成 pytest 仅证明逻辑，不可替代这些记录。

### 延迟几何开爪回归（真机未验证）

使用 `configs/runtime.match.yaml`，对孤立单绿完成对准和停车。记录真实
`plan_age_ms`、`preparation_age_ms`、`stationary_since_ms`、`motion_age_ms` 和
`gyro_z_rad_s`：在300～450 ms视觉延迟、有效静止遥测持续更新时，应完成确认并出现
`open_group_width`，随后定距前进、合爪并进入原d1运输。分别开/关预览和详细日志测量
端到端P50/P95，不把合成延迟回归当作实车性能结果。
拍摄后移动底盘、断开遥测或重放数秒旧计划，均不得依据旧几何开爪；重新停稳并得到
新计划后应恢复。危险进入走廊和伤员混运仍应拒绝，危险类单列。

### 1930日志的选目标/循环对准回归（真机未验证）

首次交付后放置近场单橙、其侧后方绿块、远方黑块及黑块路径中的蓝块。橙块实际
夹爪扫掠与绿块包络分离时，应选择近橙、完成必要对准并进入确认；不得重复
`near_field_group_preview` → `green_collecting_10_point_reference` → 路径拒绝的循环。
将邻居移入橙块扫掠、移到橙块正后方贴邻或替换为蓝色/未知，应拒绝橙块，危险类单列。
测量搜索至开爪时间、无动作时间、重复选中同一不可执行目标次数及端到端观测年龄。
日志K0布局的合成回归不能证明现场像素包络或真实夹获率。

## 20260912 match 现场回归

按正式 match 入口使用当前实车配置与监督急停，保留控制周期、感知延迟和动作日志：

- 首次单绿阶段保留侧方不可达候选及正前方可达绿色，验证失败后换目标，不能不断重开近场会话。
- 已完成首趟后，在约 260～450 mm 放两绿、绿黑、两黑及三个绿黑组合，验证近场按容量开爪收拢；
  人为短暂遮挡使 tracker 重新编号，不能持续沿旧参考点接近。
- 单绿旁放蓝块，分别验证蓝块在实际扫掠外可单抓绿色、侵入车体/夹爪路径时拒绝；超过容量不得混夹。
- 安全区退出后验证搜索转满一圈优先闭爪回中心，途中出现新目标时仍走到中心并停稳后再选目标。
  在中心 20 mm 容差内布置无可抓目标场景，红蓝方分别验证首圈后朝己方的 1.0 m/s、0.4 s 指令，
  再各扫一圈后朝对方及己方的 0.8 s 指令。核对换位方向、真实位移、净空、停稳及中途控制暂停后的退出。
  使用 `search_patrol_own` / `search_patrol_opponent` 日志对齐底盘反馈和录像。
  [回中心搜索](../docs/正式流程设计.md#回中心搜索)
- 记录有界状态推进时间、控制周期分位数、采集年龄与结果发布时间。无硬件 pytest 不替代以上实车验收。

### 远场解团对准与实际穿入回归

使用 `configs/runtime.match.yaml`，在现有受监督真机流程中
摆放 600–800 mm 外的侧偏绿黑混合团，加入外围成员遮挡，再测试浅黑核接触核心。
记录采集/发布/遥测时间、控制周期 P50/P95、冻结航向误差、编码器前后行程、标记物块位置与
刹车超调；确认旋转期间迟到的 K0 不使瞄准点漂移，连续前推跨过首次接触位置，达到
0.5 m 终点才停稳闭爪后退 0.3 m。超过固定动作接触范围的远场团必须先正常接近，不能盲推。
另测危险块侵入场界/安全区推移路径、遥测断档与超时同团重现。
自动回归采用 5/10 ms 控制轮询、300/600 ms 感知延迟和 250/400 ms 帧间隔；
它不能替代目标硬件端到端延迟、实际制动及解团效果验收，以上真机项目目前**未验证**。

靠边进展验收补充：以 2032 日志截图附近的 `(979,-158)` mm、约 `-69.3°` 朝向为
参考布置绿蓝混合团，实测 K0 和场地边界后验证：夹取受蓝块阻挡时，合法解团应在
对准/停稳/确认预算内实际前推；真实车体、夹爪或蓝块推移越界仍须拒绝并有效换位。
核对 `blocked_path` 与实测实体扫掠，不能只看等待原因。该布置的几何重建是合成回归，
现场边界误差、实际危险块位移和动作成功率仍**未验证**。

2240 日志修复追加验收：在场地一侧旋转观察远场单橙，记录采集年龄与当前 K0、确认搜索/换位能转入接近；
带一块物资扫描时让首个候选失观或受阻，确认失败区域换号后仍被排除，并在原扫描预算内接近其它近场/远场绿黑；
摆放中心间距略大于旧侧邻门限但实际张爪可覆盖的并列绿黑，确认等待局部确认后优先共同收拢，剩余容量为一时仍只选一块。
这些场景必须同时检查危险侵入拒绝和目标设备控制周期、采集到动作端到端延迟；当前未验证。

## 2315 抓取任务整链验收（未验证）

使用实际运行配置与已有监督急停流程运行正式 match，分别记录有/无预览、稀疏与密集布局。
流程与参数权威为[正式流程设计](../docs/正式流程设计.md#抓取任务与动作顺序)。

1. 单绿与单橙从远场进入近场，加入短时遮挡、换号及外围目标闪烁；检查任务身份、总截止时间连续。
2. 稳定单帧经过300–1500 ms感知/准备延迟后，应按当前真实静止证据提交动作，不追加锁组往返；
   记录采集、感知完成、准备完成、命令下发四个时间戳。
3. 抓取受阻时验证同场景安全恢复，记录前推/实际穿入/退离量；退离后出现
   `breakup_complete_replan_grasp_task`，用新几何再抓取，不整圈扫描。接触后目标移动/换号单独记录。
4. 无安全恢复、无改善、恢复次数耗尽或任务到期时，应发生实际换目标/经检查的换位；
   同位置、原地转向或新ID不能清除失败。复现场景143–148秒循环与track=52重复接管。
5. 增组扫掠合法时优先多抓，蓝块使增组不合法时仍抓合法单块；覆盖首趟、单橙、容量、
   已携带/已交付排除。带载补夹不得启动解团。
6. 在计划计算后移动机器人、制造遥测失效、核心缺失及危险侵入，验证旧场景不能提交；
   不把单帧漏检、rx_degraded或显示/日志异常单独作为停车理由。
7. 记录发现→首次有效动作、停稳→抓取提交、解团完成→再次抓取提交、实际抓获率、
   控制周期P50/P95/P99/最大值与 `stationary_reason`。危险类漏检/侵入及最大推移独立报告。

自动回归仅验证逻辑；上述目标硬件时延、真实制动、接触效果与危险类指标均**未验证**。
若后台Python计算仍造成控制长尾，依据剖析结果决定独立进程或释放GIL的实现，不能直接把线程等同实时隔离。

## D2 定时推进与停稳开爪

手摆车辆对准安全区，预留前进、短退、原地转向、倒车和制动空间。脚本只打开 UART，执行正式 D2 的推进和退区。
默认读取 `configs/runtime.match.yaml`，可传 `--config` 更换。推进速度和时长分别取
`match.safe_zone_d2_to_final_speed_m_s`、`match.safe_zone_d2_to_final_duration_s`，加减速也沿用 D2 末段配置。

```bash
PYTHONPATH=src .venv/bin/python manual_tests/d2_timed_push.py --first-retreat-distance-m 0.2 --dry-run
PYTHONPATH=src .venv/bin/python manual_tests/d2_timed_push.py --first-retreat-distance-m 0.2 --supervised-physical-stop-ready
```

闭爪行程完成后开始前推。推进复用正式 D2 的轮速反馈制动曲线，临近截止提前收速，到期持续零目标；行进中关键遥测失效则中止并软刹车。
编码器和 IMU 确认停稳后切平行姿态。等开爪行程完成后保持平行，短退、停稳，再按 IMU 修正到红方 +90°／蓝方 −90°。
手测默认把启动时手摆的车头作为本方入区航向。已测得不同初始场地航向时，可传 `--initial-heading-deg`，例如红方车头实际为 85° 时传 `85`。
校向并停稳后，按正式 D2 的 `match.return_backup_speed_m_s` 与 `match.safe_zone_exit_distance_m` 定时直退，
当前为 1.5 m/s、名义 2.0 m。到期请求零速，停稳后结束。正常结束、Ctrl+C 或控制链路故障时请求软刹车并释放 UART。
省略 `--first-retreat-distance-m` 时沿用 YAML。独立手测从末段直接开始，正式视觉联调可覆盖停稳后的近场复核和补推。

输出首次零速、平行开爪、短退、校向和原倒车各阶段的相对时间，以首次前进目标为起点。
可用录像核对实际夹臂到位、轮速和停车位置。真机行程、制动和夹爪时序未验证。

## 安全区末段定时推进验收（未验证）

使用 `configs/runtime.match.yaml`，分别覆盖绿/黑、单橙、红蓝方、普通投递、门前路线移交和张爪推送联调。
确认全部载荷以 YAML 的 `match.safe_zone_d2_to_final_speed_m_s` 巡航，
以 `match.safe_zone_d2_to_final_duration_s` 为推进截止时长，关闭航向保持时角速度请求为零，
从首次前进决策开始计时；旧帧、重复轮询、编码器越过原距离终点不提前停止或重启计时。
用 `push_phase=brake`、目标与实测轮速核对截止前开始收速及到期零目标。普通 D2 推进和制动全程闭爪。停稳后若需补推，核对全程闭爪及各段独立从首次前进计时。
启用 `green_turn_enabled` 时，绿块补推应在短退停稳后原地快转左约 45°、右约 90°，再校正本方入区航向后前推。
核对前两段目标角速度、实测峰值、停稳角度及旋转净空。转向中断时先校向再闭爪倒车。黄块补推短退停稳即前推。
无需补推时，检查平行开爪、定距短退、校正本方入区航向、定时直退和最终停稳的顺序。
原单橙独立速度及末段制动距离缩短量不再控制这段，变更通用速度或时长后重启生效；另配0.8秒复测到期停车时间。
录屏并结合D2高频遥测记录速度请求起止时刻、实际速度、带载前进行程、制动距离、物块完全入区比例及
轮子距安全区单面斜坡的净空。计时是请求时长，不能把速度乘时间当作实测行程。
同时验证关键遥测失效、真实运动/旋转、重复设备样本不能冒充停稳，急停仍拒绝动作；
复测推进中 IMU 时间戳冻结和遥测短时断流，核对 `match_final_push_feedback_gap`、恢复后的实际停稳与首条倒车指令，
以及 D3 平行退出姿态。分别记录断档至制动、有效反馈恢复至倒车的耗时。
记录控制周期、端到端延迟和观测年龄。软件仿真不能证明轮子净空和物块已入区，
上述真机验证均未执行；行为以[正式流程设计](../docs/正式流程设计.md#安全区视觉纠偏)为准。

## 20260913 1651 现场回归（未验证）

对应 `logs/match_20260913_1651.log` 的三个现象：解团只转向不推进、首轮不选近处孤立单绿、
看见黑核却反复 `search_cluster` 甚至 `relocate_forward`。软件改动与无硬件回归见
[正式流程设计](../docs/正式流程设计.md#解团恢复与重新抓取) 与
[后续优先级](../docs/后续优先级.md#20260913-1651-现场问题的修复验收未验证)。
现场日志判读基准：该场 611 s 内近场交接 72 次、带原因重选 41 次（38 次
`scene_evidence_unavailable`）、真实解团推挤仅 2 次，推挤前累计绝对转角 5.9 圈。

1. 正前方摆放密集绿黑团（含互相阻挡、开口不足的接触），记录从进入近场到第一次实际推挤的
   时间、转角与 `breakup_forward` 次数。修复前 5 份需要对准转向的接触计划全部被弃，
   应确认现在 `grasp_recovery_turn_frozen` 之后直接出现 `breakup_plan_frozen` 并前推，
   不回到 `transport_near_field_grasp` 重扫。**同时测量推挤次数上升后的实际穿入量、
   场界余量与双方安全区净空**——推挤变频繁是这次改动的预期副作用，必须单独验收。
2. 制造近场提交阶段的短暂丢帧（遮挡一帧、把 `near_field_grasp` 准备结果延迟到 800 ms 之后），
   确认已锁定成员的会话不再在 800 ms 处退出，而是在提交窗口内完成开爪；同时确认
   「完全没有方案」的路由仍在短窗口内带原因退出，不占用提交预算空等。
3. 复现 `scene_evidence_unavailable`：确认同一片区域先出现一次
   `near_field_reobserve_without_motion:...`（保留 `grasp_task` 与交接目标、不新增
   `_near_field_failures`），第二次失败才以 `near_field_route:reselect:...` 退出并记录失败。
   记录两次尝试之间的实际间隔，确认不再是 7～15 s 空转加 300 mm 前移；确认退出仍有界。
4. 首轮场景只放一个近处孤立绿块和一个远处绿块，读取日志新增的 `approach_seed=` 字段，
   逐项记录近处孤立单绿被淘汰的第一个门禁（或 `accepted`）。**在拿到这份日志前不改排序键**：
   现有证据只能证明「首轮最近单绿」规则位于不可达代码路径，不能证明是哪一条谓词淘汰了它。

## 夹爪颜色与运输调整验收（未验证）

使用 `configs/runtime.match.yaml --near-preview`、固定近场相机，核对当前内边界和闭合包络不覆盖夹爪外地面。
分别测试单绿亮面/暗面、不同方向与交叉点画线、黑块与线相连、绿旁误入真实黑/橙/蓝、单橙前端混入两绿。
对照 2010 实拍检查蓝色模型误标不单独开爪、真实爪内蓝色仍触发；近场边界应覆盖真实爪内混夹，爪外目标仍须被排除，并单列颜色漏检造成的蓝色误夹漏报。
确认仅有效冲突触发开爪—后退250 mm—重选；危险类漏检单列，不用合成图证明现场召回。
记录 `near_cargo` 的 observed/planned、数量质量、采集/结果年龄及终点锁存时刻，实测制动前冲、机械行程和后退距离。
验证最后目标的整个可见包络进入后才制动合爪，首块/已有载荷不提前触发；贴挡板裁剪、接触组件和尖端遮挡单列。
另外验证2+1累计、3个跳过补夹、红/蓝方bbox偏左/偏右只见对侧两点仍推进、退区无安全区图也立即搜索。
Pi/Hailo控制周期与端到端延迟须在该负载下重新测量；已有pytest结果不能代替真机验收。

### 安全区两点标定时延复测

使用 `configs/runtime.match.yaml` 受监督运行，记录 D1 停稳到 D2 启动的 P50/P95、
一次成功率及整趟恢复总耗时。分别触发 D1 换观察点和回中央折线，核对每段先原地对准停稳，再闭爪直行，
记录 1.0 m/s 巡航上限下的实测速度、横向偏差、带载净空和停车超程；以上真机指标未验证。阶段/时间语义以
[正式流程设计](../docs/正式流程设计.md#安全区视觉纠偏)为准。

1. 红蓝方分别覆盖 bbox 偏左 K0/K2、偏右 K0/K1、第三点闪烁、框边贴边/裁剪。
   完整框及所选点在左右及下沿有 12 px 余量且定位几何成立时应首个有效帧推进，无额外追框；
   bbox仅露出侧边时即使两点存在也先转向恢复视野。复现红方36.5°/蓝方−36.5°，
   确认先向90°/−90°调整而非倒退、迟到框不截断冻结转向、停稳新图才提交。
   框/所选点裁剪、错误基线、场外位姿及明确对方身份仍拒绝，实测定位/投放误差及带载转向净空。
2. 覆盖颜色待定且两点有效、颜色待定且裁切、完整框点对无解、持续只有对方区，以及无框。
   核对完整且几何成立时完成 D1，短观察窗口缺完整框时原地转向，持续无解时扫视或换位。
   核对车心在视野调整期间的位移、停稳新图才提交的条件、保载情况及对方区解被拒绝。
3. 叠加 300–600 ms 感知延迟、250–400 ms 采集间隔及 5–10 ms 轮询。
   无定位方案仅等处理延迟加约两帧间隔；首帧/确认/区域截止不随轮询或缺点续期。
   同一区域 6 s 到期前有效结果优先提交，否则闭爪前往另一 D1 偏移线，实际到位才重开一次预算。
   另一个地点仍失败应朝目的区对准、闭爪倒退退出，记录真实行程、制动和净空。
   `calibration_evidence_required` 重新搜索，扫视用尽后排除刚失败的位置并换位，局部换位用尽后回中央。
4. 分别验证急停、危险实体侵入恢复路径、场界/安全区阻挡、真实运动、旧帧、无效/重复遥测、
   遥测断档；记录拒绝原因和明确恢复条件，不伪造运动、停稳或交付。单列危险类漏检。
5. 在 D1 的 Y 校准带内，分别从横向范围内以及范围外合爪带载。范围外应出现
   `gripper_closed_d1_x_outside_calibration_range`，随后闭爪驶向 D1。
   记录起点、实际停车点、停稳至首个有效新帧的时间及 D2 落点。
   退离中断后恢复只走原起点的剩余行程；始终缺定位时载荷保留、交付计数不增加。
5. 保存设备有效位与原帧，定位 `sensor_flags=12` 的固件来源；比较 Pi 控制周期、
   采集到结果时延与观测年龄，不能用合成回归替代目标设备结论。

## 1932 抓取与安全区纠偏回归（未验证）

使用 `configs/runtime.match.yaml` 及正式 match 入口，沿用上文的实体急停和受监督流程。

- 已带单绿面对可达绿/黑候选：录屏核对是否实际补夹，日志核对扫描时长不包含对准和规划等待；
  证据短暂失联后同一目标应在新帧恢复资格，不应原地重启整段等待或耗尽整圈扫描预算。
- 复现 2111 两个补夹候选交替但受蓝块/容量限制的场景：明确不可抓立即重选，
  `greedy_deadline_ns` 不随会话变化；无可行补夹时按原尝试预算返回运输。
  `active_ids` 只能出现在真正提交之后，预览成员见 `preview_ids`。
- 补夹目标进入爪内后继续完成合爪；画面获数与本趟软件累计对应，不能提前以
  `carried_or_delivered_member` 返航。执行中出现真实蓝色侵入、关键遥测失效时单独验证风险响应。
- 橙黑误夹释放后，黑块被橙块遮挡时，应以可见可靠接触点优先短推解团；无安全接触方案时
  有界退出并换目标/换位，不立即重复夹同一橙块。完整危险范围和安全区净空仍须检查。
- D1 处人为形成航位与视觉偏差，录屏核对实际左右分区、校准后场地点/航向及 D2 路线；
  有效地标不得再被旧航位的固定跳变阈值拒绝。缺关键点、严重投影失配仍不得伪造校准。
- 记录发现到非零动作、停稳到提交、释放到解团的时间，以及控制周期 P50/P95/P99、
  感知端到端延迟与采集年龄。软件合成回归不能替代这些真机结果。

## match 训练集旁路验收（未验证）

按[采集手册](../docs/数据采集工具使用.md#match-流程中的可选预标注采集)添加
`--capture-dataset`，使用同一现场场景分别不传/传入该参数运行，检查：

1. 比较 `control_timing` 的 p95/max 和感知端到端时延，确认编码/写盘不阻塞控制。
2. 慢行/停稳产生同名 JPEG/JSON，高于线速或角速门限（含倒车/反向旋转）不保存对应曝光帧。
3. 在 X-AnyLabeling 打开目录，确认框与关键点匹配原图、实例分组正确；六类分别复核，危险类单列漏检。
4. 正常退出检查计数与文件对完整性；用不可写的新输出路径验证仅报告采集故障、比赛动作仍推进。

无硬件测试覆盖队列阻塞、延迟速度对齐、标签结构和 I/O 失败；不能证明目标设备性能或实际模糊程度。

2010 耗时复测：正式 match 使用 40 编码器计数累计静止容差（约 0.138 mm），
检查真实移动仍使旧帧失效；测量 D1 停稳到校准完成、D2 对准到前进的 P50/P95，
单列反向修正次数与实测最终角误差。与 2010 相同的 0.0784 rad 过冲场景比较耗时，
确认按剩余角度加减速修正后没有新增振荡。以上目标硬件指标未验证。

## 1924 安全区长等待优化复测（未验证）

使用 `configs/runtime.match.yaml` 运行受监督 match，记录夹取结束、D1 停稳、两帧校准和 D2 启动时间。
完整框内优先角点缺失或距离不匹配时，另一点对通过定位器应直接确认；确认期间第三点闪烁不应清零。
连续缺点/拟合失败时，跨观察、停稳和转向的 `attempt_deadline_ns` 不应续期；正式 6 s 到期后，
有效第二帧仍优先提交，否则停稳、保持载荷闭爪并执行配置的 100 mm 倒车，真实完成后再启动校准。
核对实际倒车净空、行程和制动；持续控制状态不可用时应报告具体原因，不能伪造换位完成。
采集每设备样本的有效位、编码器、IMU及时间，定位 `sensor_flags=12` 的固件原因；无效样本仍不得参与静止确认。
报告目标设备控制周期、采集到结果 P50/P95、有效校准耗时和失败换位耗时；危险侵入、急停及真实运动单列验证。

## 2148 连贯动作现场复测（未验证）

复用本页正式 match 的监督与急停流程，下次正常启动加载 `configs/runtime.match.yaml`，
使用 `--local-preview --near-preview --log-dir logs`；当前已启动的进程不会热更新。

1. 按 2148 实拍布局复测抓取交接：比较刹车尾段、`stationary_since_ns`、
   `stop_deadline_ns`、确认进度和采集/准备年龄，确认真实停稳后首个合法结果直接开爪，
   失败后实际换目标/视野，不原地重复开一段同样的零速等待。
2. 复现安全区外缘/场界余量已有重叠。搜索满圈后闭爪回中心，到点停稳后验证新目标接管。
   记录真实净空和最终场地位置。
3. 复测开场直线结束时大航向误差与小幅过冲：比较实际 IMU 进度、轮速、制动和完成时间；
   原 ±9.4 mm/s 空转应消失，最终角度及实际停稳仍需满足现有容差。
   以红方从 2 号区按默认方向复测两段前进，录像核对出减速带后车心距出发对角线的横向距离。
   用 `opening_cross_track_mm` 和 `opening_steering_offset_rad` 核对两段走同一条线，第二段实际收回偏差。
   用 `opening_route` 核对第一段停稳后执行 `heading_correction`。4 号区默认回正到 135°，蓝方沿原线前进，
   红方再右转 8° 后沿 127° 前进。开启反向时，4 号区回正到 −45°，红方仍右转 8°，倒车沿 127° 行驶。
4. 检查 `uart_overflow_dropped_frames` 出现后，新遥测仍持续到达；记录观测年龄、
   控制周期 P50/P95/P99、命令应答与静止证据的失效/恢复，真实失联和急停仍不得误放行动作。
5. 完整跑 180 s，录像逐件统计已交付块、误夹/空抓、每趟获数及搜索/抓取/运输时间。
   危险类漏检、误夹及侵入单列。软件计划成员、软件运输计数和合成测试均不能证明清场。

当前所有上述目标硬件收益与三分钟实物清场均**未验证**。

## 近场实际载荷与半夹修正（未验证）

复现01:23单橙半夹，在主相机微张爪范围边缘摆放绿块、黑块或另一个橙块：
近场连续三张合爪后采集的图仍确认同一个合法单橙半夹时，应微张爪并前进30 mm，不因主相机相交预测后退或释放。
再让邻块真实入爪或成为可用半夹候选，确认混伤员/多橙/超量仍选择退离或违规恢复；
复现01:37右侧蓝块约 `(59.7,-124.1) mm`：只与车体圆相交、实际夹臂净空时，合法半夹应前进30 mm。
蓝块进入实际夹臂前进扫掠或爪内仍拒绝。记录真实侧方净空、混夹率、收进率及目标设备端到端时延；均未验证。
自定义运行配置删除 `match.half_clamp_mixed_check_distance_mm`，重启生效。

用单个黑块分别测试普通抓取和补夹：记录实际张爪/前进命令相对原夹取角左减4°、右加4°，
合爪仍回原标定；在端点处核对实际可用行程。再测单绿、单橙、双黑及黑绿组没有额外4°。
把邻物移到扩大的张爪扫掠边缘，核对避让退离与新图复核；记录真实开口、抓获和夹臂净空。
参数权威见[单黑额外张开](../src/rescue_vision/config/README.md#单黑额外张开)。

当前绿/橙/蓝HSV已按七批near采集放宽，黑色两组HSV和专用几何保持严格值。
用明/暗面、低饱和反光、不同照明和倾斜入爪测试三色主体是否完整；真实双块接缝、混夹、蓝色危险仍须检查。
同时摆放红地毯、紫色边条、白挡板和夹臂阴影，分别记录各类误报/漏检、数量误差及误退出。
危险蓝色结果单列，不用软件计数替代实体交付；范围、七批来源及标注回放见[HSV校准](../docs/近场相机识别验收.md#2026-10-08-多批近场hsv范围)。

按23:39实拍复现主体H=6～7、局部H=8～9的单橙，确认近场不挖空主体或计为双橙；
真正双橙接缝、混夹、蓝块及红安全区背景另测。重夹后只有已携带单橙轮廓未解且无可用半夹时，
应以 `near_half_adjustment_known_orange_count_uncertain` 闭爪续运，不能等到超时释放；
新抓取的未解入爪不能据此冒充确认。旧图/断帧/仍半夹和明确违规仍退出，截止当轮有效新图先消费。
实拍来源与自定义profile迁移见[近场验收](../docs/近场相机识别验收.md#2026-10-07-2339-单橙误分割与重夹复核)。

使用 `configs/runtime.match.yaml --near-preview`，保持相机分辨率/安装和当前包络 profile 一致。
首次有效交付后测试计划两绿而实际两绿一黑、计划多块而实际少块、单伤员：合规时按实际容量与分区运输。
单绿、单黑分别测试普通抓取和带已有绿块补夹：本次现场终点162/128 mm时，`grasp_candidate.target_final_x_mm` 应为145.8/115.2 mm，
相同K0起点的计划行程应多16.2/12.8 mm；达到已检查终点前不能因首次近场占据提前合爪，
到终点后仍要求可用近场入爪及真实停稳证据。用尺/录像核对实物夹深，混合组/双绿/双黑仍用原终点。
复现合爪后两绿暂时粘连且额外黑块：日志应保留数量下限和未确认标志，直接运输但暂停补夹，
后续分离为两绿一黑时更新为实际三块；不得因尚未分离而解团，也不得提前声称观测到三块。
同时在搜索、换位和到达 D2 前的运输放入明确爪内违规组合，检查进入释放恢复，实际张爪时旧帧不误触发。
D1 校准、恢复及 D1→D2 运输继续爪内复核，抓取位置越过 D1 同样检查。
到达 D2、进入张爪前停稳后暂停爪内复核，D2 及末段的近场观测不应中断投递；退区恢复搜索后重新检查。

分别将绿块或黑核跨放在爪尖，确认预览显示 `HALF ON TIPS` 时车辆仍闭爪继续原流程。改放单橙，连续三张确认合法后，半开爪以100 mm/s开环前进300 ms后停稳闭爪。
单橙跨线时组合违规，或检测到可靠蓝块半夹，以100 mm/s半开爪按 `match.half_clamp_illegal_retreat_distance_m` 开环后退（默认60 mm/600 ms），停稳后闭爪；空爪应回搜索。
仅跨旧夹臂内弧、白板后方边界、尖端连线的延长线或两个不同物块分处前后，不得触发；任一侧面积≤5%或一般缺尖端且无目标遮挡证据也不得触发。专门把块放在闭爪尖端上，遮挡一侧/两侧尖端时应显示 `closed_profile_occluded` 和紫色近似前端线；
不得把这些端点标成实测。移入爪内、轮廓完全在边界后方时不触发半夹。开爪/机械行程内即使预览显示模板候选也不执行修正。
连续重复同帧不得重复开合。复现 22:54 暂时看不清爪尖、闭爪续运后同一橙块仍卡在爪尖的场景。
确认有新的半夹证据可在运输中再次修正，连同重夹后直接续做最多执行三段。停稳期间撤销的动作不占次数。
达到上限闭爪交回运输，随后出现可靠蓝块半夹仍能短退。用日志的 `half_adjustment_count` 对照实际开合和位移。
闭爪运输合法单绿时加入爪外不规则或接触未分离轮廓，确认车辆继续运输当前载荷。
同时检查真实爪内第二橙、超容量和蓝块仍走违规恢复，不能以轮廓不确定掩盖明确额外物块。
在抓取搜索/对准/规划等待时手动放入半夹伤员或蓝块，已有机械闭爪证据就应处理；明确非法爪内组合也应打断这些等待。
正常单橙/绿黑抓取机械完成后，确认闭爪运输或补夹扫描可直接开始，随后用合爪后采集的近场图复核实际载荷。
若首帧显示半夹、后续图显示物块已进入或看不清夹爪，确认清零并继续闭爪；持续三张确认才进入前推修正。
另测试确认后等待停稳时半夹消失，应取消开爪。断近场图时固定窗口到期仍闭爪返程，重复旧图不得续期。
半夹橙色旁放第二个橙色，分别在修正触发前、半开行程中和前进脉冲中提供近场确认的实际双橙组合：
有效闭爪图在前两种阶段到达应按配置半开后退（默认60 mm/600 ms），脉冲中迟到的闭爪图发现违规则制动释放；
主相机相交预测不触发这些动作，不要在同一次脉冲中反向精调。
主相机断帧时，闭爪停稳等待期间的新近场双橙组合同样应阻止前进；半开前采集的图迟到到达仍须检查。
另把半开后采集的几何变化延迟发布，确认不误当成闭爪半夹违规；按日志采集时间及 `reference_frame` 核对。
半夹修正不因主相机邻块相交预测改变方向；核对近场实际载荷、可用半夹候选和采集时间，实际双橙/混伤员仍违规。
复现16:42的爪内一绿、尖端半夹一绿、右侧爪外蓝块，确认车辆闭爪继续原流程。换成合法单橙半夹后，
右侧蓝块在实际夹臂扫掠外时，确认车辆微开并前进300 ms。
核对全程每次检查的剩余路程随脉冲减小；真实危险侵入仍制动。受阻/超时/仍半夹退出日志应为
`breakup_requested=False`，后退停稳进入重选，不应自动转 `breakup_forward`；明确爪内违规仍按原恢复流程。
用尺/录像测量前后真实位移（开环名义30 mm不声称精确实测），核对舵机只到配置的运输微开度、半机械行程、
编码器/IMU停稳和新采集帧复核，不能只看状态名。注入1～8 mm距离抖动/超调，动作仍只有一次固定脉冲、不得反向精调。
加入300～600 ms处理延迟、250～400 ms帧间隔、主相机短时断帧、外围目标闪烁及遥测失效。
记录5～10 ms控制周期、观测年龄、方向、规则原因和截止时间，危险类误检/漏检单列；以上硬件效果未验证。

## 张爪前避让验收（未验证）

使用 `configs/runtime.match.yaml` 运行正式抓取，先在左前/右前摆放不同距离的单绿，
覆盖尖端圆弧和夹臂中段相交、远处不相交、后退受场界/后方蓝块阻挡。
分别测试 `near_field_grasp.opening_retreat_distance_m: null` 自动距离与 `0.10` 固定100 mm。
记录 `opening_sweep_blocked`、`opening_sweep_retreat`、`opening_retreat_settled_reobserve`
及后续 `open_group_width`，用尺和录像确认闭爪后退、实际停车、再张爪，物块不被打飞。
后退后目标仍在张爪扫掠内时应退出本次尝试，不反复后退；失观、危险侵入与遥测失效分别记录。
复现 22:36 末段，把一个橙块卡在闭爪尖端，使它随车完成一次短退。停稳后核对日志
`opening_retreat_orange_followed_robot`，随后全开释放、退离并重选。对照地面固定橙块、
旧图和全开扫掠内的蓝块，确认这些情况不会触发该释放。
同时测量 Pi/Hailo 控制周期、采集到结果的端到端延迟和张爪时观测年龄；危险类单列。
自动测试的合成几何不能证明真实夹臂扫掠、轮速响应、制动位移或抓获成功率。

## 17:09 阴影和倒车边界恢复（未验证）

使用实际 `configs/runtime.match.yaml`，沿用正式match监督/物理急停启动流程。

1. 闭爪空载、单绿、单黑分别在白挡板侧缘出现阴影的朝向拍近场图；核对根部阴影
   不计入载荷、真实黑块仍被识别，并单列蓝色危险召回。
2. 在有足够前方净空的场界/安全区边缘，复核误夹恢复：原倒车终点超界时应先前移
   超出行程加约20 mm余量，再实际停稳并完成剩余倒车，不持续零速。
3. 核对 `boundary_forward_mm` 与编码器位移、释放物块是否被二次推动，记录
   控制周期与两相机采集到动作的端到端时延；前移路径出现危险或遥测失效时应拒绝。

实车位移、制动、避碰及不同照明效果尚未验证。


## 黑绿物资面积计数复测（未验证）

用当前生产profile受监督完成后续趟数的单绿/单黑、两绿一黑、一绿两黑抓取与运输，
遮挡黑块使轮廓分成多片、让绿块接触并为半夹引入无关黑轮廓质量波动；
检查 `supply_area_ratios` 的同类总面积比值按ceil取整、载荷保留峰值，合法组合闭爪持续运输，
半夹合法前进完成后重夹续运，不因无关质量未解触发张爪后退或释放区冲撞。
再放入实际面积足够的第四件、蓝色和伤员混夹，确认规则仍恢复；旧帧、运动中和无效遥测仍不能代替停稳或新采集证据。
改变物块前后位置和朝向测量估算偏差，覆盖ROI截断/遮挡以及靠下完整单块，必要时只更新
[单块面积](../src/rescue_vision/config/README.md#近场物资面积计数)。记录实物真值、误释放率、实际交付件数、
控制周期、端到端延迟与观测年龄；危险类漏检单列，软件仿真与保存照片回放不替代这些真机验证。

## 电脑端对方车辆检测接入（未验证）

电脑端按[远程连接文档](../docs/对方车辆远程连接.md#电脑端启动)启动服务并监听 `0.0.0.0:8765`。
确认两端使用同一主相机内参JSON原始文件，固定相机、焦点、裁剪与安装位置；车端安装
`requirements.txt`。如启用令牌，两端配置同一 `RESCUE_OPPONENT_TOKEN` 环境变量。

在有桌面的车端启动实时可视化（只开主相机，不控制车辆）：

```bash
.venv/bin/python manual_tests/opponent_remote.py --config configs/runtime.match.yaml --preview
```

窗口持续显示接收结果对应的去畸变上传画布、黄色车辆框、候选编号与原始分数，
顶部显示数量、帧号、采集/准备年龄或不可用原因。框只叠加到原帧号、采集时间、尺寸均匹配的图像；
过期、断线或匹配图已被缓存淘汰时隐藏框，成功空结果显示数量0。
预览缓存最多16张缩小后的图，按结果有效期清理；不会修改源图或把旧框画到新相机帧上。
Q/Esc或Ctrl+C退出并回收相机、连接线程与窗口。远程连接和推理在后台；
即使相机暂时无新帧，窗口仍刷新状态并响应退出。

加 `--image /绝对路径/rectified.jpg --preview` 可预览已有全尺寸去畸变图的检测。
预览默认无结果数/总时间限制，可加 `--count 10` 或 `--deadline-s 60` 限制；
显式设0表示不限。需要桌面/显示转发；真实GUI、电脑GPU结果及无线时延未验证。

先在车端用已有全尺寸去畸变图做有20秒总期限的三帧协议测试：

```bash
.venv/bin/python manual_tests/opponent_remote.py --config configs/runtime.match.yaml --image /绝对路径/rectified.jpg
```

省略 `--image` 则只打开配置中的主相机，通过现有 `CameraModel` 去畸变，不开TensorRT、串口或控制车辆。
`--url ws://电脑IP:8765/opponent` 可临时覆盖地址；无 `--preview` 时仍默认三帧/20秒。
无预览模式每个有效结果输出完整候选/互证JSON、帧号、发布时间与采集年龄；预览只定期输出状态。
收到指定结果数或期限到后关闭相机和线程。
静态图会重新标记测试时间，仅用于协议，不能作为实车观测或时延证据。

再运行正式 `match --config configs/runtime.match.yaml --local-preview`，核对原图/去畸变两种
模式都复用同一相机，主路六类、近场与运动持续推进；日志/状态区显示远程结果数、帧号与观测年龄。
画面中有车、无车、多车各留对应输出；分数不是概率，框在上传1280×720去畸变画布上。
分别在电脑服务关闭时启动 match、在运行中断开服务，确认显示 `opponent=disabled`，本地运动继续。恢复服务后重启 match，检查重新收到新帧。
还须覆盖800 ms内无有效结果、首帧预热、标定错误和退出，测量实际发送FPS、JPEG体积、CPU/内存、
采集到发布年龄P50/P95/P99与控制周期P99，和关闭远程时对照；危险蓝类召回另测，不能用网络ping代替。

2026-10-25车端 TCP 连接 `192.168.137.1:8765` 被拒绝，真实握手、相机上传、电脑GPU结果与无线时延未验证。
2026-11-22 已用正式地址取得主相机实拍检测结果。按[正式比赛避让](../docs/对方车辆远程连接.md#正式比赛避让)分别切换两个开关。
一团旁放对车，另一团留空，检查小车选到另一团；带货去 D1 时让对车横穿，记录两车最小距离、临时点和最终 D1 落点。
同时检查对车驶离、短时遮挡、绕行侧出现危险蓝、原路线可直接通过时的实际动作。

## Jetson双相机硬件验收
2026-11-06实际接线为近场IMX219接CAM0、远场IMX708接CAM1，
使用`configs/runtime.jetson.match.yaml`；不要套用上文Pi的CAM/DISP编号或rpicam命令。
两路单独取帧、同时60秒约20 FPS及退出修复后的重复启停/双路30秒已通过。
随后已修复基础偏灰偏色及镜头通信，固定焦点480通过扫焦/启停实拍；
颜色精校、安装距离复核、Jetson标定和曝光端到端延迟仍待现场验证；
步骤、实测数据与回退统一见[Jetson相机验收](../deployment/jetson/README.md#重启后最终采集结果2026-11-06)。
同日STM32 UART双向通信、零速同步、重复打开及PA11请求接收通过，
IMU有效位闪烁、实际运动及整车流程仍待验证，见[UART验收](../deployment/jetson/README.md#uart验收2026-11-06)。
2026-11-09悬空左右轮/双轮正反转、差速、软刹车和夹爪开合已执行，用户反馈正常；
首帧同步、COBS无效数据和速度换算偏差需复核，落地运动与急停仍未验证。
指令、反馈、退出状态与证据统一见[悬空动作验收](../deployment/jetson/README.md#电机与舵机悬空验收2026-11-09)。
