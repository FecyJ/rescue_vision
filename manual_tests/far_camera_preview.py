"""Argus/ISP stages can be selected independently before live far-camera preview."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import signal

from rescue_vision.camera.build import build_camera_source
from rescue_vision.camera.jetson_tuning import (
    ArgusControls, ISP_MODULES, PROCESSING_MODES, WHITE_BALANCE_MODES, render_isp, temporary_isp,
)
from rescue_vision.camera.tuning_preview import run_tuning_preview
from rescue_vision.config import load_runtime_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError(f"必须为有限数值：{value}")
    return parsed


def exposure_us(value: str) -> int | None:
    if value == "auto":
        return None
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"曝光须为正整数微秒或 auto：{value}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(
        "远场 Argus 原图预览。省略参数沿用 runtime.match.yaml 和已安装 ISP；"
        "--isp-modules 显式选择 ISP 模块，临时安装并重启 Argus，退出恢复。"
    ))
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/runtime.match.yaml")
    parser.add_argument("--exposure-us", dest="exposure_time_us", type=exposure_us, default=argparse.SUPPRESS,
                        help="固定曝光微秒，或 auto；省略沿用配置")
    parser.add_argument("--ev", dest="exposure_compensation_ev", type=finite_float, default=argparse.SUPPRESS)
    parser.add_argument("--analogue-gain", dest="analogue_gain_range", nargs=2, type=finite_float,
                        default=argparse.SUPPRESS, metavar=("MIN", "MAX"))
    parser.add_argument("--digital-gain", dest="isp_digital_gain_range", nargs=2, type=finite_float,
                        default=argparse.SUPPRESS, metavar=("MIN", "MAX"))
    parser.add_argument("--white-balance", choices=WHITE_BALANCE_MODES, help="实际白平衡模式，独立于 ISP awb 参考参数")
    parser.add_argument("--tnr", choices=PROCESSING_MODES, help="时域降噪模式；省略保留系统默认")
    parser.add_argument("--tnr-strength", type=finite_float, help="-1 或 [0,1]，省略保留系统默认")
    parser.add_argument("--ee", choices=PROCESSING_MODES, help="锐化模式；省略保留系统默认")
    parser.add_argument("--ee-strength", type=finite_float, help="-1 或 [0,1]，省略保留系统默认")
    parser.add_argument("--colorimetry", choices=("default", "bt601", "bt709"), default=argparse.SUPPRESS)
    parser.add_argument("--focus-position", type=int, default=argparse.SUPPRESS, help="DW9817 DAC [0,1023]")
    parser.add_argument("--rotation-deg", type=int, choices=(0, 180), default=argparse.SUPPRESS)
    parser.add_argument("--sensor-id", type=int, default=argparse.SUPPRESS, help="仅接远场时可按枚举覆盖为0")
    parser.add_argument("--sensor-mode", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--fps", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--argus-metadata-plugin", type=Path, default=argparse.SUPPRESS,
                        help="可选同帧反馈插件；启用后输出实际曝光/增益/AWB，路径见部署文档")
    parser.add_argument("--isp-modules", nargs="+", choices=("none", *ISP_MODULES),
                        help="只启用列出的自定义阶段；none 关闭四项。省略时不改已安装 ISP")
    parser.add_argument("--black-level-dn", type=int, help="black-level 的 RAW10 值；省略用仓库系数64")
    parser.add_argument("--lsc-strength", type=finite_float, help="LSC 增益增量系数；省略用仓库表的1.35")
    parser.add_argument("--isp-template", type=Path, default=PROJECT_ROOT / "deployment/jetson/rescue_imx708_cam1.isp")
    parser.add_argument("--isp-file", type=Path, default=Path("/var/nvidia/nvcam/settings/rescue_imx708_cam1.isp"))
    parser.add_argument("--output-dir", type=Path, help="新建会话目录，默认 output/far_preview_时间戳")
    parser.add_argument("--record-interval-seconds", type=finite_float, help="后台保存原尺寸PNG及同帧元数据；0尝试保存所有帧")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration-seconds", type=finite_float)
    parser.add_argument("--preview-width", type=int, default=1280)
    parser.add_argument("--dry-run", action="store_true", help="只打印实际取流命令和ISP方案，不写文件、重启或打开相机")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_runtime_config(args.config)
    if config.camera.backend != "jetson":
        parser.error(f"需要 Jetson Argus，相机后端为 {config.camera.backend!r}")
    camera_fields = asdict(config.camera)
    updates = {key: value for key, value in vars(args).items() if key in camera_fields}
    for key in ("analogue_gain_range", "isp_digital_gain_range"):
        if key in updates:
            low, high = updates[key]
            if low < 1 or high < low:
                parser.error(f"{key} 需要 1 <= MIN <= MAX，实际为 {updates[key]}")
            updates[key] = (low, high)
    if "colorimetry" in vars(args):
        updates["nv12_colorimetry"] = None if args.colorimetry == "default" else args.colorimetry
    if "argus_metadata_plugin" in updates:
        updates["argus_metadata_plugin"] = updates["argus_metadata_plugin"].resolve()
    settings = replace(config.camera, **updates)
    if settings.focus_position is not None and not 0 <= settings.focus_position <= 1023:
        parser.error(f"focus-position 须在 [0,1023]：{settings.focus_position}")
    if args.headless and args.duration_seconds is None and not args.dry_run:
        parser.error("--headless 需要 --duration-seconds")
    if args.duration_seconds is not None and args.duration_seconds <= 0:
        parser.error(f"duration-seconds 须为正数：{args.duration_seconds}")
    if args.preview_width <= 0:
        parser.error(f"preview-width 须为正数：{args.preview_width}")
    if args.record_interval_seconds is not None and args.record_interval_seconds < 0:
        parser.error(f"record-interval-seconds 须非负：{args.record_interval_seconds}")
    if args.isp_modules and "none" in args.isp_modules and len(args.isp_modules) != 1:
        parser.error("ISP none 不能与其他模块一起使用")
    content = None
    installed = args.isp_file.read_text() if args.isp_file.exists() else None
    try:
        controls = ArgusControls(args.white_balance, args.tnr, args.tnr_strength, args.ee, args.ee_strength)
        source = build_camera_source(settings, argus_controls=controls)
        if args.isp_modules is not None:
            modules = frozenset(args.isp_modules).difference({"none"})
            content = render_isp(args.isp_template.read_text(), modules,
                                 previous=installed or "",
                                 lsc_strength=args.lsc_strength, black_level_dn=args.black_level_dn)
        elif args.lsc_strength is not None or args.black_level_dn is not None:
            parser.error("--lsc-strength / --black-level-dn 需要 --isp-modules 选中对应模块")
    except ValueError as error:
        parser.error(str(error))
    plan = {
        "config": str(args.config.resolve()), "camera": asdict(settings),
        "argus_controls": asdict(controls), "command": source.command(),
        "isp_modules": args.isp_modules if args.isp_modules is not None else "installed (unchanged)",
        "isp_file": str(args.isp_file.resolve()), "restart_argus": content is not None,
        "isp_sha256": hashlib.sha256((content if content is not None else installed).encode()).hexdigest()
        if content is not None or installed is not None else None,
        "lsc_strength": args.lsc_strength, "black_level_dn": args.black_level_dn,
        "frame_time_semantics": "host BGR received MONOTONIC ns; not exposure timestamp",
    }
    print(json.dumps(plan, indent=2, default=str), flush=True)
    if args.dry_run:
        return
    session_dir = (args.output_dir if args.output_dir is not None else
                   PROJECT_ROOT / "output" / f"far_preview_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    session_dir.mkdir(parents=True, exist_ok=False)
    (session_dir / "runtime.yaml").write_bytes(args.config.read_bytes())
    (session_dir / "settings.json").write_text(json.dumps(plan, indent=2, default=str) + "\n")
    if content is not None or installed is not None:
        (session_dir / "isp.effective").write_text(content if content is not None else installed)

    def interrupted(*_: object) -> None:
        raise KeyboardInterrupt

    previous_sigterm = signal.signal(signal.SIGTERM, interrupted)
    try:
        if content is not None:
            print(f"临时修改 {args.isp_file} 并重启全部 Argus 会话；备份/恢复信息：{session_dir}", flush=True)
        print("Q/Esc 或 Ctrl+C 退出；原图为 raw_pixel，不加载去畸变、模型或 UART。", flush=True)
        with temporary_isp(args.isp_file.resolve(), content, session_dir):
            run_tuning_preview(source, session_dir, headless=args.headless,
                               duration_s=args.duration_seconds, preview_width=args.preview_width,
                               record_interval_s=args.record_interval_seconds,
                               label=f"far sensor={settings.sensor_id} raw_pixel / Q: quit")
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    main()
