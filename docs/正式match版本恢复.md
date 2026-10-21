# 正式 match 2026-10-21 版本恢复

固定标签：`match-stable-2026-10-21`。这是用户确认运行较好、要求保留的正式
`match` 现场版本，代码基线提交为 `4bf25c7`。以后修改 `main` 不会移动这个标签。
请勿移动或覆盖标签及其 Release 附件。

源码与正式配置保存在 Git；未纳入 Git 的运行资产保存在
[同标签的 GitHub Release](https://github.com/FecyJ/rescue_vision/releases/tag/match-stable-2026-10-21)。
恢复必须同时取得源码和 `match-stable-2026-10-21-assets.tar.gz`，不能只下载源码 ZIP。
附件只包括正式 match 使用的内参、10月21日安全区外参、固定空爪参考，以及
`simreal_v2` 的 HEF、ONNX 后处理和张量映射，共六个文件。
逐文件路径、SHA-256、大小和当前依赖版本见
[资产清单](match-stable-2026-10-21-assets.json)。

本次保留现场现有代码和参数，没有为通过测试修改控制行为；NB、策略变体、本地
`configs/runtime.yaml`、测试所用采集素材、日志和训练数据不属于这份恢复保证。
仓库已有的源码、测试和历史提交仍正常保留。

## 在新目录恢复

以下命令在新目录创建 `rescue_vision/` 和同级 `hailo-models/`，不覆盖正在修改的仓库。
需要 Git、curl 及网络；仓库公开，无需为下载设置令牌。

```bash
mkdir -p ~/match-restore-20261021
cd ~/match-restore-20261021
git clone --branch match-stable-2026-10-21 --single-branch \
  https://github.com/FecyJ/rescue_vision.git rescue_vision
curl -fLO https://github.com/FecyJ/rescue_vision/releases/download/match-stable-2026-10-21/match-stable-2026-10-21-assets.tar.gz
curl -fLO https://github.com/FecyJ/rescue_vision/releases/download/match-stable-2026-10-21/SHA256SUMS
sha256sum -c SHA256SUMS
tar -xzf match-stable-2026-10-21-assets.tar.gz
cd rescue_vision
```

必须保留这两个目录的同级关系；正式 YAML 的模型路径相对配置文件解析。
无需创建 `configs/runtime.yaml`，正式入口默认读取 `configs/runtime.match.yaml`。
内参、外参和空爪参考恢复到它们原有路径，不需要改运行配置。

## 恢复树莓派环境

现场环境为 Raspberry Pi OS Trixie、aarch64、Python 3.13.5，HailoRT 4.23.0、
ONNX Runtime 1.21、OpenCV 4.10.0。完整版本记录在资产清单中。
在相同树莓派系统的软件源安装相机、数值库、ONNX Runtime 和匹配的 HailoRT：

```bash
sudo apt update
sudo apt install -y git curl python3-venv python3-numpy python3-opencv \
  python3-picamera2 python3-onnxruntime rpicam-apps \
  hailort=4.23.0 python3-hailort=4.23.0-1
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
```

若软件源不再提供记录的 HailoRT 版本，需另行取得匹配安装包和驱动；附件不包含
操作系统镜像、系统安装包或 STM32 固件。树莓派系统仍在、只是代码丢失时，直接
复用原系统依赖即可。整张 SD 卡重装的可恢复性未验证。

更换系统时核对 `/boot/firmware/config.txt` 的现有配置，避免重复追加：

```ini
camera_auto_detect=0
dtoverlay=imx708,cam0
dtoverlay=imx219
dtparam=uart0=on
dtoverlay=uart0-pi5
```

主相机 IMX708 接 CAM/DISP0，近场 IMX219 接 CAM/DISP1；当前 `/dev/serial0`
指向 `/dev/ttyAMA10`。保留原串口权限与 STM32 配套固件。相机位置、焦点、分辨率、
夹爪机械结构变化后，备份标定不能直接视为新硬件的有效标定。

## 不打开设备的恢复检查

在恢复后的仓库根目录运行：

```bash
.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_camera_detection import (
    load_near_camera_detector_config,
    load_near_camera_empty_reference,
)

root = Path.cwd()
manifest = json.loads((root / 'docs/match-stable-2026-10-21-assets.json').read_text())
for entry in manifest['files']:
    path = root.parent / entry['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], path
config = load_runtime_config(root / 'configs/runtime.match.yaml')
config.build_geometry()
config.build_match_sequence()
near = load_near_camera_detector_config(root / 'configs/near_camera.white_board.yaml')
assert load_near_camera_empty_reference(near.empty_reference_path) is not None
print('正式 match 资产校验与无硬件装配通过')
PY
```

该检查不打开相机、Hailo 或串口，不会启动车辆。正式运行仍按
[正式入口说明](../src/rescue_vision/app/README.md#rescue-vision-match-使用方法)
完成预检与发车：

```bash
.venv/bin/rescue-vision-match --team-color red --start-area 2
```

颜色和启动区按实际场地选择；默认不采集数据。硬件、线程和连接由原有
`match_runtime` 生命周期管理，退出仍按原有流程制动和释放资源。

## 验证边界

本次执行了 Python 编译检查，并核对正式配置、资产校验和无硬件装配。
最小配置/地图测试结果为 145 通过、2 失败：旧测试仍要求末段推进 1.1 s 和拒绝
普通解团后退参数，而这份现场配置使用 0.8 s 并支持普通解团后退。
测试失败不代表已做全车验证，也不据此改动用户要求保留的现场版本。
额外扩大回归（排除 NB 专属测试）发现更多既有失败后中止；已执行部分为
1692 通过、197 失败，没有全量测试通过结论。失败日志保留在本次操作的本地临时目录，
不作为运行恢复所需数据上传。
新 SD 卡重装、实际发车、危险类漏检及端到端时延均未验证。

以后回退时优先在新目录检出这个标签，并下载同标签附件；无需对现有开发分支执行
`reset --hard` 或覆盖其未提交工作。
