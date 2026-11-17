"""近场相机原图实时预览；窗口内按 Enter 保存当前帧。"""
from __future__ import annotations

from rescue_vision.camera.build import build_camera_source

import argparse
import os
from datetime import datetime
from pathlib import Path
from time import monotonic

import cv2

from rescue_vision.camera.frame import CameraFrame, FrameSource


from rescue_vision.config import load_runtime_config


def _open_preview_window(title: str) -> None:
    """启动相机前建窗；没有可用图形显示时直接报告实际环境值，而不是等到 imshow 抛 GTK 内部错误。"""
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    except cv2.error as error:
        raise RuntimeError(
            f"无法创建 OpenCV 预览窗口：DISPLAY={os.environ.get('DISPLAY')!r}，"
            f"WAYLAND_DISPLAY={os.environ.get('WAYLAND_DISPLAY')!r}，"
            f"XAUTHORITY={os.environ.get('XAUTHORITY')!r}。"
            "纯 SSH 会话没有图形显示：请在 Jetson/树莓派桌面终端运行，用 ssh -X 登录，"
            f"或把 DISPLAY 和 XAUTHORITY 指向你正在查看的桌面。底层错误：{error}"
        ) from error


def _preview_window_closed(title: str) -> bool:
    """窗口是否已被关闭。

    GTK3 后端对 WND_PROP_VISIBLE 固定返回 -1（表示不支持，不是“不可见”），
    所以 -1 时改看窗口矩形；窗口销毁后 getWindowImageRect 的宽或高为 -1。
    """
    try:
        visible = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)
    except cv2.error as error:
        if error.code != cv2.Error.StsNullPtr:
            raise
        return True
    if visible >= 0:
        return visible < 1
    return cv2.getWindowImageRect(title)[2] < 0


def run_capture(source: FrameSource, output_dir: Path, *, title: str) -> None:
    """拥有帧源生命周期，保存原生 raw_pixel；退出或异常均释放相机和窗口。"""
    output_dir.mkdir(parents=True, exist_ok=False)
    latest: CameraFrame | None = None
    saved = 0
    try:
        _open_preview_window(title)
        source.start()
        last_received_s = monotonic()
        print(f"照片目录：{output_dir.resolve()}", flush=True)
        print("点击预览窗口后按 Enter 拍照；Q/Esc、关闭窗口或 Ctrl+C 退出。", flush=True)
        while True:
            try:
                frame = source.read(timeout=0)
            except TimeoutError:
                if monotonic() - last_received_s > 3.0:
                    raise TimeoutError(f"{title} 超过 3 s 没有新帧")
            else:
                latest = frame
                last_received_s = monotonic()
                cv2.imshow(title, frame.image_bgr)

            key = cv2.waitKey(10) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if latest is not None:
                if _preview_window_closed(title):
                    break
                if key in (10, 13):
                    path = output_dir / f"{saved + 1:06d}_{latest.sequence}_{latest.timestamp_ns}.jpg"
                    if not cv2.imwrite(str(path), latest.image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise OSError(f"照片写入失败：{path}")
                    saved += 1
                    print(f"已保存 {saved} 张：{path}", flush=True)
    finally:
        try:
            source.stop()
        finally:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="只打开近场相机实时预览，按 Enter 保存原图 JPEG。")
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--output", type=Path, help="新建照片目录，默认 data/时间戳_near_manual")
    parser.add_argument("--near-csi-port", type=int, choices=(0, 1), help="覆盖 near_camera.csi_port")
    args = parser.parse_args()
    settings = load_runtime_config(args.config).near_camera
    if settings is None:
        parser.error(f"{args.config} 缺少 near_camera 配置")
    port = settings.csi_port if args.near_csi_port is None else args.near_csi_port
    if args.near_csi_port is not None:
        if settings.backend == "jetson":
            parser.error("--near-csi-port only applies to Pi; set Jetson sensor_id in YAML")
        from dataclasses import replace
        settings = replace(settings, csi_port=port)
    source = build_camera_source(settings)
    output_dir = args.output if args.output is not None else (
        Path("data") / f"{datetime.now():%Y%m%d_%H%M%S_%f}_near_manual"
    )
    # Jetson 按 sensor_id 选相机，没有 Pi 的 csi_port，标题不能写 DISPNone。
    camera = f"sensor{settings.sensor_id}" if settings.backend == "jetson" else f"DISP{port}"
    title = f"near CAM/{camera} raw_pixel - Enter: capture / Q: quit"
    try:
        run_capture(source, output_dir, title=title)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
