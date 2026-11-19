# 亚博 Orin Nano Super：相机驱动与验收

2026-11-05完成离线驱动候选；2026-11-06近场CAM0、远场CAM1双路采集通过。
当前结论与剩余问题见[最终采集结果](#重启后最终采集结果2026-11-06)、[UART验收](#uart验收2026-11-06)及[悬空动作验收](#电机与舵机悬空验收2026-11-09)；前面的阶段记录保留失败及修复过程。
本目录准备可复现的内核模块、混合相机设备树和 UART 规则；构建工具不安装模块、
不加载模块、不修改 `/boot`、不重启、不打开相机或串口。

## UART 普通用户权限

`/dev/rescue-stm32` 与 `/dev/ttyTHS1` 是同一个设备。专用 udev 规则将其设为
`root:dialout`、`0660`；应用使用普通用户打开，需要该用户具有 `dialout` 权限。
此设置对正式流程、手动驾驶、监测器、动作测试及直接 PySerial 脚本共同生效。

首次部署时，将运行程序的用户加入组（在该用户终端执行）：

```bash
uart_user="$(id -un)"
sudo usermod -aG dialout "$uart_user"
getent group dialout
```

组成员资格会持久保存，新登录会话或重启后生效；已经打开的桌面、SSH 和终端进程
不会自动更新附加组。需要在当前会话立即使用时，对实际串口设备补充用户读写 ACL：

```bash
sudo setfacl -m "u:$uart_user:rw" /dev/rescue-stm32
test -r /dev/rescue-stm32 && test -w /dev/rescue-stm32
getfacl -p /dev/ttyTHS1
```

ACL 作用于真实设备，所有别名和 Python 入口立即受益。其他串口使用各自的实际设备路径；
设备重新创建后使用新登录会话的 `dialout` 权限。保留 `0660` 权限和设备独占打开，
运行应用无需 `sudo`，不在 Python 打开失败时自动提权或修改权限。
普通用户可被动检查，以下命令不发送执行器指令：

```bash
.venv/bin/python manual_tests/stm32_monitor.py \
  --config configs/runtime.match.yaml --duration-seconds 3
```

### 2026-11-16 权限修复记录

`motion_smoke.py` 在打开设备时出现 `Permission denied`，根因为运行用户未加入
`dialout`；11月10日验收曾使用临时组身份，没有解决日常启动权限。
本次补齐持久组成员资格，并对本机7个 `dialout` 所属 UART 节点添加当前用户 ACL，
现有会话和 `/dev/rescue-stm32` 别名均通过读写权限检查。
以重新初始化附加组的普通用户进程确认 `dialout` 已生效，未重启。

用正式配置及本地 `configs/runtime.match.yaml` 分别完成3次 `UartFrameChannel` 打开/接收/关闭，
累计325帧；再用直接 PySerial 分别打开别名与 `/dev/ttyTHS1`，各接收64字节。
8次均无权限错误、正常释放串口，发送字节数为0。未复跑非零运动或夹爪动作，
不将权限检查当作其他串口的通信验收。
权限前后状态与被动复验记录保存在本机忽略目录 `output/uart_access_20261116/`。
无运行配置或通信协议迁移；其他主机需按本节设置其运行用户和设备。

## 已核实的固件身份（11月5日初始方案，当前接线见下文）

| 来源 | 本机结果 | 解释 |
| --- | --- | --- |
| 模块 EEPROM（CRC8有效） | `699-13767-0003-301 H.1` | Orin Nano 8GB模块 |
| 载板 EEPROM | 全FF，CRC无效 | 无法据此读出亚博PCB修订号，不伪造板号 |
| 当前设备树 compatible | `nvidia,p3768-0000+p3767-0005-super` | 正在使用P3768兼容启动配置；不等于PCB实物鉴定 |
| UEFI / L4T / kernel | 36.4.3 / R36.4.3 / 5.15.148-tegra | 保持原计算栈，不升级或降级 |
| extlinux默认项 | JetsonIO，CSI Camera IMX219 Dual | 本机当前软件是双IMX219配置 |
| 主相机计划端口 | CAM0，`cam_i2cmux/i2c@0`，当前I²C适配器10 | 模式路由serial_b、lane_polarity=6，继承本机NVIDIA参考overlay |
| 近场计划端口 | CAM1，`cam_i2cmux/i2c@1`，当前I²C适配器9 | 保留IMX219原驱动和五个原有模式 |
| 40针UART | BOARD8/10 → `3100000.serial` → 当前`ttyTHS1` | 亚博教程与本机sysfs吻合；不使用调试控制台ttyTCU0 |

亚博官方同时销售SUB/官方版本，并说明其载板接口布局与NVIDIA参考板一致。
本次软件以已检查的P3768兼容DTB为依据，实际PCB丝印与电气接线仍留待接入时确认。
`prepare.py`根据firmware of_node解析I²C编号，不把网上其他机器的CAM0=9硬编码为本机事实。

## 已实现

- `imx708/nv_imx708.c`：从固定版本RidgeRun JetPack6源码移植的tegracam传感器模块。
  补齐2304×1296 2×2 binning模式，寄存器来自固定版本Raspberry Pi官方IMX708驱动；
  模式ID0为4608×2592、ID1为2304×1296，后者声明20/30/56 FPS；现已验证Argus 20 FPS，30 FPS未验证。
- 修正上游基线中的芯片ID读取地址/值、模拟增益公式和曝光重复除以单位因子的计算。
  帧长与曝光按真实行长/时钟换算，曝光限制在帧长减48行内，binned模式以2行为步长。
  这使2000 μs在585.6 MHz/7824行长下对应148行，而不是0行。
  公共整数换算函数由可执行C测试验证，寄存器表的宽、高、行长、帧长也有自动检查。
- `imx708/dw9807-vcm.c`：从Raspberry Pi官方驱动回移的DW9817支持，使用V4L2
  `FOCUS_ABSOLUTE` DAC码0..1023。修复5.15接口差异及短I²C传输错误传播。
  提供手动固定焦点控制；没有实现自动对焦算法，也没有推断Pi的屈光度到DAC的映射。
- `imx219-cam0-imx708-cam1.dts`：先在副本中合并本机双IMX219 overlay，再禁用CAM1
  IMX219、接入IMX708和DW9817；保留CAM0 IMX219。验证双向CSI endpoint、复位GPIO及模式时序。
- `99-rescue-stm32.rules`：针对已核实的`3100000.serial`控制器建立候选
  `/dev/rescue-stm32`，限制ModemManager只忽略该设备。规则尚未安装，不探测串口。
  UART协议继续复用现有230400、8N1、无流控的SerialCarChannel，无需第二份通信实现。

传感器和焦点驱动的GPL版权通知与COPYING保留在`imx708/`，来源和提交哈希在`sources.json`。
上游NITO仅作为外部样例放在构建目录，未提交或写入系统ISP目录。
它没有经过本机Argus或IMX708 Wide光学配置验证，不能视作已调好的ISP。

## 纯软件构建

系统已具备本内核headers、NVIDIA OOT headers/Module.symvers、gcc、make和dtc。
在Jetson车端工程执行，输出必须是新目录：

```bash
cd /home/cable/rescue_vision
.venv/bin/python deployment/jetson/prepare.py \
  --output "output/driver-build-$(date +%Y%m%d_%H%M%S)"
```

可用`--isp-sample /path/to/imx708.nito`附带样例，工具会按`sources.json`校验SHA256，
仅复制到输出目录。工具支持 R36.4.4 / P3767-0003 和 R36.4.3 / P3767-0005，
均校验运行内核 `5.15.148-tegra` 和基准 DTB compatible。R36.4.4 的 CAM1 按
`sysfs-device-tree` 定位，R36.4.3 同时按运行设备树查到的 I²C 总线设置 `devname`。
可用 `--base-dtb` 和 `--reference-overlay` 指定本机的基准 DTB 和 NVIDIA 双 IMX219 overlay。
`build-manifest.json` 保存源文件、构建工具、内核符号表、模块、DT、ISP 和启动输入的身份。

11月5日旧接线方案的历史输出（不能用于当前接线）：

```text
/home/jetson/rescue_migration_20261105_6njjmlyg/driver-build-final/
  imx708/nv_imx708.ko
  imx708/dw9807-vcm.ko
  imx708-cam0-imx219-cam1.dtbo
  rescue-imx708-imx219.dtb
  99-rescue-stm32.rules
  imx708.nito                         # 未验证的上游ISP样例
  build-manifest.json
  build.log / dtc.log
```

两个模块均通过原生编译、modpost符号检查和`5.15.148-tegra`vermagic检查，未加载。
dtc针对尚未合并的fragment给出graph提示；最终合并后的CAM0双向连接已检查，CAM1五个模式未改。

## Argus 同帧反馈

从 [NVIDIA R36.4.4 BSP 源码](https://developer.nvidia.com/embedded/jetson-linux-r3644)
的 `public_sources.tbz2` 提取 `Linux_for_Tegra/source/gst-nvarguscamera_src.tbz2`。
在 Jetson 上使用 Multimedia API 头文件、GStreamer 1.20 开发包和 PyGObject。构建脚本
校验 NVIDIA 源码包的 SHA-256，并将带元数据的独立插件构建到新目录。

```bash
bash deployment/jetson/argus/prepare.sh /path/to/gst-nvarguscamera_src.tbz2 output/argus-metadata
```

在实验 YAML 的 `camera`、`near_camera` 段分别设置 `argus_metadata_plugin`，
指向生成的 `output/argus-metadata/gst-nvarguscamera/libgstrescuenvarguscamerasrc.so`
绝对路径，或相对 YAML 所在目录的路径。脚本保留系统插件和服务，启用选项只影响
使用该 YAML 的相机子进程。采集命令见[双 CSI 相机预览](../../manual_tests/README.md#双-csi-相机预览)。
字段与时间定义见[相机模块](../../src/rescue_vision/camera/README.md#jetson与统一相机创建)。

## 应用侧配置与生命周期

现有Jetson候选配置继续保留`lens_position: null`。新增可选字段：

```yaml
camera:
  backend: jetson
  sensor_id: 1      # 远场接CAM1；混合驱动下已核验Argus编号
  sensor_mode: 1      # IMX708的2304×1296模式；已实机核验
  image_size: [2304, 1296]
  fps: 20
  exposure_time_us: 2000
  lens_position: null
  focus_device: /dev/rescue-far-focus  # 需安装99-rescue-focus.rules
  focus_position: 480  # 当前桌面实拍已核验；安装后仍需复核工作距离
```

480已通过当前桌面离散扫焦与重复启停；不等于比赛安装距离的标定。两个focus字段须成对；Pi后端不接受它们。
`camera/jetson_focus.py`设置并读回控制值，在采集生命周期内持有fd以避免runtime-PM将镜头停放，
异常退出也关闭fd。帧中的`focus_position`是驱动控制读回，明确不表示光学测量；
曝光、裁剪与Pi屈光度未知时仍为null。UART配置仍引用待安装规则产生的稳定别名。

## 验证范围与后续

本次做内核编译、设备树离线合并/检查、C数值测试及伪ioctl/伪相机/伪UART测试。
没有加载模块、应用overlay、刷写固件、打开传感器/UART、发送运动指令或做真实硬件回归。
软件构建成功不能证明供电、CSI锁定、帧率、ISP颜色、光学对焦或STM32实际通信。
现有`calibration_binding()`在没有真实Argus型号/裁剪/焦点元数据时继续拒绝伪造绑定，
旧Pi标定不会因此自动变成Jetson有效标定。

11月5日离线阶段计划：接入硬件后备份系统并选择激活候选模块、混合DTB与对应ISP文件。
当前extlinux还有双IMX219 overlay；不能简单叠加一个冲突的IMX708配置。
本工具生成的完整合并DTB已包含双IMX219基础和本项目替换，未来启用时须使用独立启动项，
同时保留原JetsonIO启动项供回退。本次不修改这些系统设置。

## 一手资料

- [亚博套件官方仓库](https://github.com/YahboomTechnology/Jetson-ORIN-NANO-SUPER)
- [亚博CSI配置教程](https://www.yahboom.net/study/Orin-Nano-SUPER/13745)
- [亚博UART教程](https://www.yahboom.net/study/Orin-Nano-SUPER/13743)
- [NVIDIA R36.4.3 EEPROM格式](https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/HR/JetsonEepromLayout.html)
- [RidgeRun IMX708源码](https://github.com/RidgeRun/NVIDIA-Jetson-IMX708-RPIV3/tree/292b5c1667c09ea2055faf212aa3b1c5e570025a)
- [Raspberry Pi IMX708模式](https://github.com/raspberrypi/linux/blob/bba53a117a4a5c29da892962332ff1605990e17a/drivers/media/i2c/imx708.c)
- [Raspberry Pi DW9817支持](https://github.com/raspberrypi/linux/blob/bba53a117a4a5c29da892962332ff1605990e17a/drivers/media/i2c/dw9807-vcm.c)

## 2026-11-06 当前接线与首次硬件验收

用户实际连接：近场IMX219接CAM0、远场IMX708 Wide接CAM1。当前源码仅维护这套接线：

| 角色 | 物理接口 / 固件I²C | CSI路由 | 应用配置 |
| --- | --- | --- | --- |
| 近场IMX219 | CAM0 / `i2c@0` / 10 | 保留NVIDIA原路由与五种模式 | `sensor_id: 0`、`sensor_mode: 3`，820×616、20 FPS |
| 远场IMX708 | CAM1 / `i2c@1` / 9 | serial_c、port-index 2、lane_polarity 0、reset GPIO 0xa0 | `sensor_id: 1`、`sensor_mode: 1`，2304×1296、20 FPS |

设备枚举发现`imx219 10-0010`（`/dev/video0`），近场出图符合实物桌面视野。
旧启动项尝试在CAM1探测IMX219并返回-121；IMX708尚无设备节点，不能据此判定排线损坏。
软件已按本机参考设备树修正CAM1复位、双向CSI连接、模块身份和模式，保留CAM0；
17项驱动/配置软件测试通过，连同Jetson迁移回归共35项通过；原生内核构建与最终设备树检查通过。

使用生产`JetsonSource`，固定请求曝光3500 μs：

- 三次启停各采集约8秒，每次163帧，20.013～20.038 FPS，首帧0.825～0.919秒。
- 另一次60秒连续采集1203帧，20.016 FPS，应用序号无跳号；帧间隔P50/P95/最大
  为49.925/52.183/56.285 ms。
- 60秒测量中主机完整收帧到调用方读取的年龄P95为0.719 ms，**不是曝光到输出的端到端延迟**。
- stop返回约64～115 ms；Argus日志存在客户端被SIGTERM终止后的清理警告，
  后续会话可以再次取帧，但尚不能宣称优雅退出验收通过。

以上仅验证近场采集，不代表安装视角、颜色/夹爪几何、危险类识别或旧Pi标定可用。
远场身份、取帧、焦点、ISP以及双路同时运行、端到端延迟均未验证；未打开UART或发送运动命令。
证据位于本机忽略目录`output/jetson-camera-acceptance-20261106/`，含`near-initial.json`、
`near-60s.json`及PNG；不提交实拍和构建产物。

### 已准备的系统启动与回退

当前构建目录为`output/jetson-camera-acceptance-20261106/driver-build/`。
已安装本内核的`nv_imx708.ko`、`dw9807-vcm.ko`到
`/lib/modules/5.15.148-tegra/updates/rescue-camera/`并执行depmod；尚未加载。
已添加独立`RescueCameras`启动项，使用
`/boot/dtb/rescue-imx219-cam0-imx708-cam1-20261106.dtb`，不再叠加双IMX219 overlay。
用户已明确同意现在重启，默认项已切换为`RescueCameras`；原`JetsonIO`仍可在菜单选择，
原内核/initrd/DTB/overlay未覆盖。本记录为重启前检查点。
启动配置备份为`output/jetson-camera-acceptance-20261106/system-backup/extlinux.conf`，
安装清单及DTB SHA256见`system-install.json`。ISP样例仅在构建目录中，未安装。

首次重启前的计划是切换到`RescueCameras`并重启，枚举两路和镜头subdevice，先做单路原图、
再做双路采集/重复启停；不能直接运行match。若新启动项异常，在启动菜单选原
`JetsonIO`，或恢复上述extlinux备份。恢复旧项后只有近场可用是预期结果。

### 续验：区分CSI输出时钟与传感器内部时钟

首次重启后两路均枚举：`imx219 10-0010`和`imx708 9-001a`，IMX708芯片ID通过。
远场Argus和直接V4L2采集均超时。保持接线/路由/寄存器不变，单独把内核接收端
MIPI时钟改为450 MHz后，V4L2连续5帧有效，2304×1296实测约56.02 FPS；
原始图可见真实桌面，证据为`far-mipi-test.log/.raw`及`far-raw-diagnostic.png`。
后者是诊断去马赛克图，不代表ISP调色、焦点或标定验收。

根因是Tegra把`pix_clk_hz * RAW位数 / lane数 / 2`用作DPHY接收时钟，
原585.6/595.2 MHz是IMX708内部VT时钟，不能当作CSI像素吞吐率。
现在设备树两模式使用180 Mpixel/s，对应两lane、RAW10、450 MHz DDR链路；
曝光/帧长计算独立使用寄存器模式的585.6/595.2 MHz，20 FPS和2000 μs的
计算仍分别为3742行/148行。C数值回归及实际设备树合并共17项通过，原生模块构建通过。
原始帧成功后，内存中临时修改参数仍未让Argus出图；第二次重启同步正式DTB后成功，见下文。

该修正不改变lane polarity或连续时钟设置。试过连续时钟、禁用元数据和重新生成Argus缓存，
未单独解决Argus超时，不将这些试验作为正式修复。缓存已备份在证据目录的
`argus-cache-before-clock-fix/`。参考：[NVIDIA时钟说明](https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/SD/CameraDevelopment/SensorSoftwareDriverProgramming.html)。

### 重启后最终采集结果（2026-11-06）

**基础采集通过，完整视觉验收尚未通过。** 使用生产`JetsonSource`及运行配置对应的
ID/模式、20 FPS、请求曝光近场3500 μs/远场2000 μs；未运行比赛、打开UART或控制车辆。

| 角色 | 设备 / 模式 | 输出 | 双路60秒帧数 / FPS | 帧间隔P50 / P95 / 最大（ms） |
| --- | --- | --- | --- | --- |
| 近场CAM0 | IMX219 `10-0010`，video0，sensor 0/mode 3 | 820×616 BGR | 1202 / 19.997 | 50.007 / 52.642 / 70.427 |
| 远场CAM1 | IMX708 `9-001a`，video1，sensor 1/mode 1 | 2304×1296 BGR | 1203 / 20.015 | 49.913 / 54.168 / 69.237 |

两路应用接收序号均无跳号；这不是传感器帧计数，不能据此证明传感器零丢帧。
主机完整收帧至调用方读取的年龄P95分别0.697/2.564 ms，**不是曝光端到端延迟**。
此前单路各两次10秒也成功，近场首帧0.878～0.948秒，远场1.288～1.346秒。

退出修复：原SIGTERM导致Argus残留会话警告；现以`gst-launch -e`、SIGINT请求EOS，
读线程继续排空到EOF，2秒未退出才强制结束。修复后两路各三次3秒启停均成功，
退出0.815～0.867秒；再双路30秒各602帧，近场20.002/远场20.010 FPS，应用无跳号。
该轮Argus日志无CameraProvider未销毁、残留清理、InvalidState或连接重置，
本次启动内核无`uncorr_err`/`corr_err`。37项相关软件测试通过，包含EOS写满管道和进程不响应测试。

证据根目录为`output/jetson-camera-acceptance-20261106/`：

- `clock-postboot/postboot-report.json`：修正时钟并重启后的单路/双路60秒测量与实拍PNG。
- `graceful-exit/postboot-report.json`及`argus.log`、`kernel.log`：退出修复后的复测、日志与实拍。
- `final-system-state.json`：启动配置、设备/媒体图及最终DTB/模块SHA256；实拍和构建产物不入Git。

当前默认启动项`RescueCameras`使用
`/boot/dtb/rescue-imx219-cam0-imx708-cam1-clock-20261106.dtb`，
模块来自`driver-csi-clock/`，安装在`/lib/modules/5.15.148-tegra/updates/rescue-camera/`。
原`JetsonIO`和primary启动项、内核及initrd保持可回退；最初配置备份在
`system-backup/extlinux.conf`，时钟修正前配置/模块备份在`system-backup-clock/`。
一次性`rescue-camera-acceptance.service`已禁用，测试进程已退出，nvargus-daemon仍active。
后续重启不自动占用相机。

该轮发现、随后已修复的问题：远场实拍偏灰偏色，ISP样例未安装；DW9817驱动虽绑定`9-000c`，
启动有I²C -121且媒体图没有可用镜头subdevice，当时focus字段为null；后续修复与当前配置见文末。
真实曝光/裁剪/焦点元数据和Jetson标定仍未具备，旧Pi标定不能当作本次已验证结果。
安装视角、近场夹爪几何、危险类指标、曝光到推理/动作时延及STM32均未验证。

## UART验收（2026-11-06）

**UART双向通信、零速同步、重复打开及PA11请求接收通过；实际运动和整车验收未验证。**
使用`configs/runtime.jetson.match.yaml`装配现有`UartFrameChannel`和`MotionController`，
230400、8N1、无流控；未发送非零轮速或舵机目标，未启动match或相机。

确认`/sys/class/tty/ttyTHS1/device`指向`3100000.serial`，无其它进程占用，
`nvgetty`及`serial-getty@ttyTHS1`均inactive，用户属于dialout组。
已将本目录`99-rescue-stm32.rules`安装到`/etc/udev/rules.d/`并重新加载、触发该设备，
验证`/dev/rescue-stm32 -> ttyTHS1`和`ID_MM_DEVICE_IGNORE=1`。未重启，重启后的别名恢复未验证。
配置只修正设备注释，没有协议或参数迁移；其它主机仍需安装此专用规则。

先直接设备监测10秒并发送一次`QUERY_STATUS`：995帧里程计/IMU、99帧状态，
无COBS/协议错误及序号缺失；查询没有独立ACK，不能仅凭周期状态证明查询成功。
随后直接设备`SOFT_BRAKE accepted`往返38.342 ms。再通过正式别名独立打开三次，
每次零速同步后以5 ms休眠轮询20秒，并在上下文退出时关闭串口：

| 轮次 | 里程计/IMU帧 | 状态帧 | 零速ACK往返（ms） | IMU无效帧 | 轮询P50 / P95 / P99 / 最大（ms） |
| --- | --- | --- | --- | --- | --- |
| 1 | 1996 | 200 | 37.090 | 36 | 5.108 / 7.391 / 7.663 / 8.226 |
| 2 | 1996 | 200 | 38.257 | 26 | 5.106 / 7.366 / 7.568 / 8.138 |
| 3 | 1996 | 200 | 34.117 | 27 | 5.104 / 7.325 / 7.556 / 8.034 |

三轮均约99.8 Hz里程计/IMU、10.0 Hz状态；COBS丢弃、协议错误、接收队列丢弃、
会话内两种遥测的序号缺失/重复/倒退均为0。没有用关闭串口期间的缺帧评估连续性。
设备采样间隔均10 ms；主机收帧有批量到达，间隔P95约41.5 ms、P99约48.7 ms、最大49.240 ms。
这些轮询/收帧指标仅来自UART验收，不是完整match控制周期或采样到动作端到端延迟；
两端时钟未对齐，未声称测得绝对采集年龄。

用户按PA11一次，收到一帧`StartRequest(request_sequence=1)`，只记录、不发车。
全部5988帧编码器有效；89帧（1.49%）`sensor_flags=12`，表示IMU无效、双编码器有效，
最长连续2帧；其余5899帧为13，无饱和或sample_overrun位。IMU温度字段始终0，
不能当作真实温度验收。第一轮右编码器范围0～33，之后稳定32，左侧始终−2；
未发送非零指令，不能以此证明轮速方向、距离或机械制动性能。

状态始终保留历史`rx_degraded`，未出现`tx_degraded`、`reply_queue_full`或急停锁存；
零速同步后状态为soft_brake，舵机目标保持80°/100°。`watchdog_timeout_ms=0`，
不代表固件具备断线自动停车。`rx_degraded`仅记录诊断，不作为独立运动门禁。
后续需查明IMU有效位闪烁和温度字段来源，复测重启后的接收告警及别名，
另验轮速/IMU方向、实际制动、急停、夹爪、带双相机/推理负载的时延及完整发车流程。

原始证据保存在本机忽略目录`output/uart_acceptance_20261106/`：
`rescue-uart-initial.log`、`rescue-uart-sync.log`、`telemetry.jsonl`、`summary.json`、
`aggregate.json`、`run.log`及当次`acceptance.py`；原始遥测不入Git。
可重复基础监测（默认不发送命令，退出会释放串口）：

```bash
.venv/bin/python manual_tests/stm32_monitor.py \
  --config configs/runtime.jetson.match.yaml --duration-seconds 60
```

系统回退只需在停止串口使用后移除本次安装的专用规则并重新加载udev；
恢复前需同步选择实际设备路径，不能让配置继续依赖已移除的别名。未改启动固件或下位机固件。


## 远场镜头控制修复（2026-11-06）

镜头现已注册为媒体图中的`dw9807 9-000c`，由`99-rescue-focus.rules`提供稳定别名
`/dev/rescue-far-focus`。传感器先注册`lens-focus`异步通知，再由Tegra绑定完整设备图；
镜头驱动初始保持suspended，设备枚举只打开节点时不访问I²C，显式设置焦点才激活VCM。
这避免了相机模块尚未供电时的-121。相同DAC值每次写入也重新执行，以恢复断电后的焦点。

生产帧源等到首帧才打开镜头，退出先停放镜头、后停止相机供电。当前桌面实拍
360/420/480/540/600/700/850各DAC均设置/读回一致，图像清晰度随焦点明显变化；
480在本次离散扫描中最清晰。三次重新打开均成功，退出0.817～0.868秒，修复后无新增I²C错误。
配置已启用DAC 480；它不是Pi屈光度换算，现场安装和工作距离变化后需要复核。
原生模块编译与38项相机/迁移回归通过；证据在
`output/jetson-camera-optics-20261106/focus-check/`及同级日志，实拍不入Git。

模块更新不需要修改DTB，原模块备份在同级`system-backup/`。部署时先停止相机和
nvargus-daemon，安装两个新模块至`/lib/modules/5.15.148-tegra/updates/rescue-camera/`并depmod，
安装上述udev规则并重载；卸载旧传感器/镜头模块、加载新模块，重启nvargus-daemon。
回退须同时恢复两个旧模块，并将运行配置focus字段恢复null；不要让旧驱动接收新调焦流程。

### 2026-11-19 正式远场扫焦

当前安装机位保持构图，远场以 2304×1296、20 FPS 采集，固定请求 4 ms、模拟增益 8×、
数字增益 1×、日光白平衡。对比 DAC 320、380、420、450、480、510、550、620，
420 在远处物块和安全区边缘三个固定区域的图像梯度能量最高，为 480 的 2.05–2.89 倍，
夹爪在 480 更清楚。原图、采集设置及区域统计保存在本机 `output/far-focus-sweep.u1fRGS/`。

当日变更摆放后，用已安装的正式 CAM1 ISP、4 ms、0 EV、自动增益与白平衡重新取样，
仅扫 DAC 380–430。先对 14 档各采若干帧（共 96 张），再对 395、405、410、415、418、420
交替复测，每档 4 轮、每轮 4 张。保留原图、实际曝光和增益，使用正式去畸变与 TensorRT Pose 离线复跑。
在同一参考图人工描框 5 个绿块、4 个黑三角（左侧 3 个）、4 个伤员橙、2 个危险蓝，
后方互相遮挡的绿块组未计入。按正式阈值 0.25、同类 IoU ≥ 0.30 一对一匹配，复测结果如下。

| DAC | 左侧黑三角 | 全部黑三角 | 边缘黑平均置信度，漏检按 0 计 |
| --- | ---: | ---: | ---: |
| 395 | 17/48 | 33/64 | 0.153 |
| 405 | 27/48 | 43/64 | 0.257 |
| **410** | **32/48** | **48/64** | **0.268** |
| 415 | 30/48 | 46/64 | 0.218 |
| 418 | 30/48 | 46/64 | 0.196 |
| 420 | 23/48 | 39/64 | 0.159 |

每档绿 80/80、橙 64/64、**危险蓝 32/32**。410 时最左黑三角和相邻一对中靠右的黑三角各为
16/16，靠左的那枚在六档复测中都未单独检出。选 410 时远处物块边缘清晰度与 420 接近，
优先采用边缘黑实测检出表现。原图、同帧反馈、逐框记录、标注和复跑脚本保存在本机
`output/far-dac-installed-isp.UTgBY6/`。

正式 `configs/runtime.match.yaml` 的 `camera.focus_position` 改为 410，重启采集生效。
可用 `manual_tests/far_camera_preview.py --focus-position 410` 单独预览，回退时将配置改回 420 并重启采集。
新焦点下的内参和地面投影精度、运动场景的检出表现与端到端时延未验证。

## 远场ISP修复（2026-11-06/07）

远场灰雾来自缺失的黑电平修正；只补黑电平后仍明显偏绿，加入参考白平衡/颜色矩阵后改善。
使用`rescue_imx708_cam1.isp`按设备树badge仅作用于CAM1，Argus日志确认找到该文件。
RAW10黑电平64来自[Raspberry Pi IMX708 Wide参数](https://github.com/raspberrypi/libcamera/blob/main/src/ipa/rpi/vc4/data/imx708_wide.json)；
白平衡和颜色矩阵采用[NVIDIA/RidgeRun公开参考系数](https://github.com/RidgeRun/NVIDIA-Jetson-IMX477-RPIV3/blob/master/li-camera-calibration-files/camera_overrides.isp)，
不复制IMX477镜头阴影表，并关闭未知镜头阴影校正。来源文件SHA256记录在`sources.json`。
这解决当前实拍的基础偏灰偏色；参考系数不是本镜头色卡标定，场地四类/危险类精度尚未验收。

同桌面对照原图的灰度P1/P50/P99由96/124/212变为17/96/222，暗部恢复；
这只是图像直方图，不是色差或召回率。近场灰度P1/P50保持25/81，专用覆盖没有改动CAM0参数。
实拍及逐轮指标保存在`output/jetson-camera-optics-20261106/`的`baseline/`、`black-level/`、
`awb-reference/`和`final-acceptance/`；`final-acceptance.py`通过生产配置与`build_camera_source`装配。

安装后远场三次3秒采集均61帧，首次出图并完成调焦0.928～0.963秒，退出0.816～0.868秒。
随后两路同时60秒：近场1202帧/19.999 FPS，远场1201帧/20.001 FPS，应用序号均无跳号；
帧间隔P95分别51.768/52.257 ms、最大54.096/58.279 ms。
主机完整收帧至读取年龄P95分别0.808/2.402 ms，**不是曝光端到端延迟**。
最终镜头模块重载后内核无新增I²C错误，最终复测Argus无Error、残留会话清理或异常断连；
传感器先于镜头、镜头先于传感器两种加载顺序均绑定成功。38项相关回归通过，
加入ISP暂存后18项驱动/配置回归及完整原生构建再次通过。

在停止相机后安装，随后重启Argus即可生效，无需改动启动项或重启Jetson：

```bash
sudo install -o root -g root -m 664 deployment/jetson/rescue_imx708_cam1.isp /var/nvidia/nvcam/settings/rescue_imx708_cam1.isp
sudo systemctl restart nvargus-daemon
```

不要命名为全局`camera_overrides.isp`，否则会影响近场。NITO样例仍不安装。
`prepare.py`现在随模块暂存这份文本ISP和镜头规则，并记录ISP校验和，仍不会自动安装。
回退此项只需将本次新增的badge文件移出settings目录再重启Argus；原先没有此文件。
镜头模块回退与focus配置见前节，原模块/缓存已备份。此次未重启整机，冷启动后的复验尚未执行。
颜色精校、镜头边缘阴影、安装工作距离下焦点、Jetson几何标定和曝光端到端时延仍需现场验证。

### 远场亮度对齐（2026-11-10）

实拍与树莓派参考截图的白地中央亮度接近，Jetson 的画面两侧明显偏暗。CAM1 专用
`rescue_imx708_cam1.isp` 当时启用了亮度暗角补偿。把树莓派 IMX708 Wide 的 PiSP 亮度表按传感器
坐标重采样为 Argus 10×10 控制点，四个 Bayer 通道使用相同增益。对比两种暗角补偿强度
与 +0.7、+1.0、+1.3 EV，当次白地实拍采用 1.35 倍增益增量和 +1.0 EV。
当时远场快门请求 2000 µs。近场使用原来的 ISP 和曝光设置。
来源、校验和与增益公式见 [sources.json](sources.json)。

取去畸变白地横向五个区域的 8 位灰度中位数。

| 画面 | 左侧 | 左内侧 | 中央 | 右内侧 | 右侧 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jetson 改前实拍 | 122 | 151 | 210 | 149 | 123 |
| Jetson 改后实拍 | 187 | 197 | 206 | 197 | 194 |
| 树莓派参考截图 | 191 | 196 | 209 | 196 | 189 |

本机已安装新版远场 ISP 并重启 Argus。默认配置无窗口预览 6 秒，远场/近场收到
121/122 帧。每秒样本中主机收齐帧至结果发布为远场 107–157 ms、近场 45–60 ms，
读取最新结果时的采集年龄分别为 127–180 ms 和 78–174 ms。远场每次采样均发布
1 绿、2 黑、1 橙、2 蓝色危险观测。蓝色危险类召回、色差和曝光至控制端的延迟未验证。
同场景的改前、改后各一张去畸变图经正式检测器复跑，均检出两处蓝色且 HSV 掩码有效。
两张图各有一个黑色目标的 HSV 分割证据不足，模型类别仍保留。

前后对照、运行日志和旧 ISP 备份保存在本机忽略目录
`output/jetson-camera-brightness-20261110.ymX77v/`。
其他 Jetson 按上文命令安装同一 badge 的 ISP 并重启 Argus。回退时恢复旧 ISP，
将远场 `exposure_compensation_ev` 改为 0，然后重启 Argus 和采集进程。

### 正式远场 ISP（2026-11-18）

正式配置采用 **4 ms、0 EV、关闭暗角补偿**。相机曝光来自 `configs/runtime.match.yaml`。
CAM1 专用 `rescue_imx708_cam1.isp` 关闭两处暗角补偿开关，保留 RAW10 黑电平 64、AWB 参考及颜色矩阵。
增益和白平衡由 Argus 自动调整，降噪、锐化及 NV12 转换沿用默认值。保留历史补偿表供预览时显式选用。
固定视野检测对照见[实采结果](../../manual_tests/README.md#2026-11-18-固定视野-isp-对照)。

按上文安装命令更新 CAM1 专用文件，重启 Argus 后再启动正式流程或预览。已部署设备需重新安装该文件。
本机已安装并重启，Argus 日志确认加载 CAM1 覆盖，系统文件与仓库 SHA256 一致。
`manual_tests/dual_camera_preview.py --config configs/runtime.match.yaml --headless --duration-seconds 3` 实采 61 张远场、62 张近场。
`manual_tests/far_camera_perception.py --config configs/runtime.match.yaml --headless --duration-seconds 12 --record-interval-seconds 2`
使用已安装 ISP 完成 53 帧远场推理并正常退出，保存 6 对原图和叠加图。整段每帧输出 8 绿、3 黑、4 橙，危险蓝输出 5～6 个框。
日志、逐帧结果和旧文件备份在 `output/far_isp_deploy_20261118.5FwaSB/`。
回退到此次部署前的亮度补偿设置时，将其中的 `isp.before` 安装回同一位置并重启 Argus。
运动、不同照明下的检测召回及曝光到控制的时延未验证。

### 远场暗角标定对照（2026-11-19）

用 7 批树莓派、5 批 Jetson 的相近起跑机位采集图拟合白地横向亮度差。
先在去畸变图取白地亮度并按各帧中央归一，再用运行配置的 `CameraModel` 映回原图，
把 180° 旋转还原到传感器坐标。利用现有 PiSP 宽角表约束二维形状，生成中心约 1×、
四个 Bayer 通道相同的 10×10 亮度表，峰值分别为 1.45×、1.82× 和 2.10×。
跨日期照片用于估算补偿幅度，四角系数借用镜头表形状，实际平场和分色暗角仍需灰板复测。

Orin Nano / R36.4.4、IMX708 Wide CAM1 模式 1、2304×1296、20 FPS、DAC 480。
每轮 10 秒，去掉前 3 秒，使用同帧 Argus 曝光/增益反馈和 TensorRT 10.3 FP16 正式检测器。
固定增益组使用 4 ms、模拟 9×、数字 1×、日光白平衡。仅切换暗角补偿，
中档使白地左/中/右由 122/190/117 变为 156/207/151。恢复自动增益后，
Argus 会降模拟增益，改善的一部分表现为中央变暗。

以下各组快门均为 4 ms，模拟增益和白平衡自动。取同机位原图白地三块的 8 位灰度中位数。
两侧波动是左右区域逐像素计算时间标准差后的中位数，包含照明波动。

| 试验 | 左 / 中 / 右灰度 | 两侧 / 中央 | 模拟 / 数字增益 | 左 / 右时间波动 |
| --- | ---: | ---: | ---: | ---: |
| 正式基线，0 EV | 121 / 190 / 116 | 62% | 9.23× / 1.00× | 1.30 / 1.26 |
| 轻档，0 EV | 126 / 179 / 122 | 69% | 7.25× / 1.00× | 1.58 / 1.45 |
| 中档，0 EV | 129 / 172 / 124 | 74% | 6.16× / 1.00× | 1.96 / 1.78 |
| 强档，0 EV | 131 / 168 / 127 | 77% | 5.44× / 1.00× | 2.37 / 2.24 |
| **轻档，+0.15 EV** | **130 / 184 / 125** | **69%** | **7.76× / 1.00×** | **1.63 / 1.57** |
| 中档，+0.15 EV | 134 / 178 / 129 | 74% | 6.73× / 1.00× | 1.97 / 1.83 |

轻档 +0.15 EV 是下一轮复测候选。三轮基线两侧均为中央的约 62%，轻档提高约 7 个百分点，
左右各比表中基线亮 9 级。数字增益上限在该轮锁为 1×，自动模拟增益低于表中基线，
任一通道达到 255 的像素比例中位数为 0%。中档 +0.15 EV 两侧各亮 13 级，中央更暗、边缘波动更大。
中档在 +0.15 EV 下试过 Fast 0.65 与 High Quality 降噪，两者的边缘时间波动均高于默认降噪。

16 轮同一静止布局进入统计。人工标注能单独描框的 4 绿、1 黑、4 橙、4 危险蓝，
使用正式检测阈值 0.25，按同类 IoU ≥ 0.30 一对一匹配。表中基线和轻档 +0.15 EV
都检出 3 绿、1 黑、3 橙、1 危险蓝。最右危险蓝平均置信度 0.848 → 0.841，最右黑 0.771 → 0.778。
三枚远处小蓝在这组基线和候选中均漏检。末尾三轮因棋盘进入画面或机位移动被排除。
纯静态结果适用于该视野，平场、其他照明、转向拖影、危险蓝真实召回和曝光到控制时延未验证。

本机证据在 `output/far-lsc-calibration-20261119.mdZU9I/`。目录内的 `fit.py`、
`fit.json`、三份 ISP 候选、运行命令、配置副本、同帧 PNG、逐帧 JSONL 和 `measurements.json`
可重做或审阅对照。复跑轻档：

```bash
trial=output/far-lsc-calibration-20261119.mdZU9I
bash "$trial/capture.sh" mild_repeat \
  --isp-modules black-level awb ccm lsc --isp-template "$trial/mild.isp" \
  --ev 0.15 --digital-gain 1 1
```

分项预览临时安装 CAM1 专用 ISP，退出后已验明系统文件恢复到正式版本。运行配置无需迁移。
复跑的资源和现场操作见[远场分项预览](../../manual_tests/README.md#远场-argusisp-分项预览)。

## 电机与舵机悬空验收（2026-11-09）

**悬空电机正反转、差速、软刹车及夹爪开合基本功能通过，操作员反馈“正常工作”。**
用户确认车辆安全悬空并授权电机/舵机动作。使用`configs/runtime.jetson.match.yaml`、
现有`MotionController`与`/dev/rescue-stm32`；没有改动控制算法、配置参数或下位机固件。
本次未开相机或match，不能代表落地运动精度、带载制动、夹持力或整车验收。

首次打开后立即发出的零速同步未在1秒内收到ACK，程序未执行非零轮速或舵机动作；
退出补发的软刹车收到accepted，编码器保持0。保留失败证据后重新打开，
先接收300 ms遥测再同步，本轮全部动作完成；尚未定位首次失应答原因，
这一次重试成功不能证明固定等待300 ms能解决启动问题，也未将等待加入生产链路。

电机各段1.5秒、目标幅值50 mm/s；段间软刹车后继续收包1秒，复用
`StationaryMotionEvidence`验证有效编码器/IMU停稳，累计编码器容差40计数。
左右单轮测试中另一轮计数保持不变，各非零目标的编码器符号均正确：

| 动作 | 左/右目标（mm/s） | 动作段左/右编码器增量 | 后约1秒编码器换算速度（mm/s） |
| --- | --- | --- | --- |
| 左轮正转 | 50 / 0 | 25529 / 0 | 63.51 / 0 |
| 左轮反转 | −50 / 0 | −25435 / 0 | −63.91 / 0 |
| 右轮正转 | 0 / 50 | 0 / 24632 | 0 / 61.73 |
| 右轮反转 | 0 / −50 | 0 / −24632 | 0 / −61.86 |
| 双轮前进 | 50 / 50 | 25474 / 24991 | 63.80 / 62.69 |
| 双轮后退 | −50 / −50 | −25789 / −25302 | −64.04 / −62.85 |
| 左转轮速组合 | −50 / 50 | −25407 / 25281 | −63.61 / 63.26 |
| 右转轮速组合 | 50 / −50 | 25928 / −25508 | 64.56 / −63.67 |

速度使用STM32采样时间、当前60000计数/圈和33 mm轮半径换算，未独立测量轮速或轮径。
发出的速度载荷最大确为50 mm/s，而换算速度绝对值61.73～64.56 mm/s，偏高23.5%～29.1%；
应复核上下位机计数/轮径单位和低速闭环，不据此直接修改速度权重。
八次软刹车后，主机记录的停稳区间起点距发送命令约501～627 ms；
该数值包含收帧批量到达、IMU有效位和静止判据影响，不等同机械制动时间或落地制动距离。

夹爪依次发送左右角度63°/117°、80°/100°、0°/180°、63°/117°、80°/100°，
每档保持1.5秒。五条命令均accepted，后续状态中的目标角度一致，操作员反馈正常。
固件没有舵机实际位置反馈；本次不校准实际角度、配置的0.1秒全行程时间或夹持力。

成功轮约30.2秒：3005帧编码器/IMU、300帧状态，279条轮速、10条软刹车、5条舵机
合计294条命令全部收到accepted，无缺ACK、合法遥测序号缺失/重复/倒退、协议校验错误或队列溢出。
**COBS层丢弃12段无效数据**，来源未定位，不能宣称本轮线路无错误；需复测电机工作时接线、共地与干扰。
命令发送到主机完整收ACK的P50/P95/P99/最大为22.13/42.11/45.16/50.41 ms；
同阶段轮询间隔为5.12/7.58/7.91/39.24 ms。这些是UART测试数据，不是完整视觉控制时延。

52/3005帧（1.73%）IMU有效位未置位，最长连续2帧；双编码器均有效，无sample_overrun。
历史`rx_degraded`仍在，温度仍恒0；继续记录诊断，不以该历史位单独禁止运动。
悬空车体没有按轮差实际转动，IMU旋转方向/比例仍未验证。未执行急停锁存或断线制动试验；
状态`watchdog_timeout_ms=0`仍表示固件没有通信超时自动停车。

最终软刹车ACK和停稳已确认，编码器稳定在310/−511，夹爪目标80°/100°，
串口已关闭且无占用。证据保存在本机忽略目录`output/actuator_acceptance_20261109/`：
`acceptance.py`、`events.jsonl`、`summary.json`、`analysis.json`和`run.log`；
`initial_sync_failure/`保存首次失败的脚本和完整记录。原始数据不入Git。
后续需复核首帧同步失应答、COBS无效数据、速度换算偏差、IMU有效位和温度，
再验落地低速、物理急停、带载制动及双相机/推理负载；本轮没有需要回退的运行参数变更。

## R36.4.4 双相机复验（2026-11-10）

本机为 P3768/P3767-0003 Super、L4T R36.4.4、内核 `5.15.148-tegra`。
原 `NanoStock` 启动项没有启用相机设备树，两路已接但 Argus 均返回 `No cameras available`。
用本机内核头编译 IMX708 和 DW9817，基于当前 `0003` DTB 叠加本机 NVIDIA 双 IMX219 overlay
及仓库的混合 overlay。CAM0 保留原五个模式，CAM1 改用 IMX708；按 R36.4.4 参考树保留
`sysfs-device-tree` 定位传感器，移除旧 overlay 的固定 `devname`。现可用上文构建入口复建。

安装 CAM1 专用 ISP、镜头 udev 规则及混合设备树后重启。使用 `configs/runtime.rejet.match.yaml`
的相机配置经生产 `build_camera_source()` 采集，两路各三次单独启停，退出耗时 0.817～0.867 秒。

| 角色 | 实际视频节点 / Argus ID、模式 | 输出 | 双路60秒帧数 / FPS | 帧间隔 P95 / 最大（ms） | 主机收帧至读取 P95（ms） |
| --- | --- | --- | --- | --- | --- |
| 近场 CAM0 IMX219 | `/dev/video0` / 0、3 | 820×616 BGR | 1202 / 20.006 | 53.37 / 77.06 | 0.79 |
| 远场 CAM1 IMX708 | `/dev/video2` / 1、1 | 2304×1296 BGR | 1202 / 20.006 | 56.40 / 67.96 | 2.97 |

`video1`、`video3` 是元数据节点；两路应用序号均无跳号。主机收帧年龄不包含曝光和 ISP 延迟。
远场焦点 DAC 480 设置并读回，Argus 确认加载专用 ISP。所有采集进程已退出，内核日志未见
CSI 帧错误或相机 I²C 错误；Argus 枚举仍有 `ModuleNotPresent` 和 ISP 配置映射告警，来源未验证，
本轮未造成采集失败。38 项软件回归和原生时序测试通过，未打开 UART 或启动比赛程序。

实拍中两路夹爪方向与现有视觉参考不一致：近场爪尖指向图像下方，远场夹爪位于画面上缘。
基础采集通过；完整视觉未验收。须复核安装方向和工作距离，再复核近场模板、远场内外参和夹爪掩模；
颜色精校、危险类召回和曝光端到端延迟均未验证。

默认启动项为 `RescueCamerasR3644`，使用 `/boot/dtb/RescueCamerasR3644.dtb`；一次性验收服务已禁用。
若需回退，在启动菜单选 `NanoStock`，或恢复 `/boot/extlinux/extlinux.conf.before-rescue-r3644-20261110`
至 `/boot/extlinux/extlinux.conf` 后重启。验收报告、日志、样图和构建产物保存在本机忽略目录
`output/rejet-camera-acceptance-20261110.bDrxhI/`，不入 Git。

### 恢复树莓派像素方向（2026-11-10）

正式配置对远场 IMX708 和近场 IMX219 都设置了 `rotation_deg: 180`。
`nvvidconv` 在发布 BGR 帧前完成旋转，输出仍分别为 2304×1296 和 820×616。
同场景对照中，补偿后的远场和近场原图与各自未补偿图旋转 180° 后的灰度相关系数
分别为 0.9940 和 0.9993。远场夹爪回到画面下缘，近场爪尖恢复朝上。

默认配置在远程桌面连续预览 6 秒，两路各收到 118 帧并正常退出。每秒日志样本的
主机收帧至结果发布耗时为远场 146–236 ms、近场 41–71 ms，轮询到结果时的采集年龄
分别为 275–421 ms 和 88–226 ms。蓝色危险类未检出，真实召回未验证。
远场几何标定、近场模板对齐精度和曝光到控制端到端延迟仍待独立验收。

## R36.4.4 U1 串口复验（2026-11-10）

现场使用 U1。本机 sysfs 确认 `3100000.serial` 对应 `/dev/ttyTHS1`。安装仓库的
`99-rescue-stm32.rules`，核实 `/dev/rescue-stm32` 指向该设备，且 `ID_MM_DEVICE_IGNORE=1`。
当前登录会话无 `dialout` 组，验收进程以用户 `cable` 和 `dialout` 组运行。系统启动项无需修改。

使用 `configs/runtime.rejet.match.yaml` 与生产 `UartFrameChannel`、`MotionController`，串口为
230400、8N1。被动监听 10 秒收到 999 帧里程计/IMU 和 100 帧状态。另独立打开三次，
零速收发共收到 3170 帧里程计/IMU、318 帧状态和 6 条 `SOFT_BRAKE accepted`。
这三轮零速应答耗时 7.5～40.6 ms，双编码器和 IMU 确认停稳。均无 COBS 丢弃、协议错误、
接收队列溢出或会话内遥测序号缺失。IMU 有效位未置位 46/3170 帧，温度字段仍为 0。

`motor_output_enabled` 表示驱动允许输出，软刹车停稳后仍可置位。初次验收误以为此位须清零，
虽然三个停车 ACK 都已收到、编码器未见运动，仍误报停车失败。后续按停车状态和连续编码器/IMU
证据判断，原始误报保留在 `initial-output-enable-assumption/`。固件报告 `watchdog_timeout_ms=0`。

落地动作按用户开始指令执行。双轮前进/后退目标各 50 mm/s，原地左转/右转为左右轮各 25 mm/s
反向组合，每段 0.65 秒。段间软刹车并确认停稳，最后张爪、闭爪。操作员确认实际运动和夹爪正常。

| 动作 | 停稳后左 / 右轮编码器换算行程（mm） | 轮差估计转角 |
| --- | ---: | ---: |
| 前进 | 39.2 / 46.0 | 1.7° |
| 后退 | −39.3 / −42.7 | −0.8° |
| 左转 | −19.6 / 24.2 | 10.7° |
| 右转 | 20.7 / −25.3 | −11.2° |

落地轮行程和转角按配置轮径、轮距换算，未用尺或外部角度基准复核。四段软刹车后，
主机记录的停稳区间起点距发令 290～499 ms，包含遥测传输和接收调度。夹爪目标回读依次为
0°/180° 和 80°/100°，固件无实际角度反馈。最终停车 ACK 与连续停稳均已确认，串口已释放。

运动会话的 68 条命令均收到 `accepted`，ACK 往返 P95 为 41.9 ms，控制轮询 P95 为 7.6 ms。
收到 1125 帧里程计/IMU、114 帧状态。接收端丢弃 39 段 COBS 数据和 4 帧无效协议数据，
里程计序号缺 6 帧，出现在后退、旋转及相关制动阶段，状态序号连续、接收队列无溢出。
随后静止 5 秒以相同刷新策略发送 114 条零轮速，另有 2 条软刹车，116 条全收到 ACK，
无 COBS 丢弃、协议错误或遥测序号缺失。当前结果把异常缩小到执行动作时的工况，
尚未定位电机供电、共地、线束或固件等具体来源。急停和带载制动未验证。

报告、逐帧数据与验收脚本位于本机忽略目录 `output/rejet-uart-acceptance-20261110.YMAtki/`。
回退时先结束串口会话，再撤下本次安装的 udev 规则并重新加载，重启后恢复系统原有设备路径。
