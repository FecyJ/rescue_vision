"""近场相机原图实时预览；窗口内按 Enter 保存当前帧。"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from time import monotonic

import cv2

from rescue_vision.camera.frame import CameraFrame, FrameSource
from rescue_vision.camera.picamera2_source import Picamera2Source
from rescue_vision.camera.rpicam_source import RpicamSource
from rescue_vision.config import load_runtime_config


def run_capture(source: FrameSource, output_dir: Path, *, title: str) -> None:
    """拥有帧源生命周期，保存原生 raw_pixel；退出或异常均释放相机和窗口。"""
    output_dir.mkdir(parents=True, exist_ok=False)
    latest: CameraFrame | None = None
    saved = 0
    try:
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
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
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
    source_class = Picamera2Source if settings.backend == "picamera2" else RpicamSource
    source = source_class(
        image_size=settings.image_size,
        fps=settings.fps,
        exposure_time_us=settings.exposure_time_us,
        lens_position=settings.lens_position,
        csi_port=port,
    )
    output_dir = args.output if args.output is not None else (
        Path("data") / f"{datetime.now():%Y%m%d_%H%M%S_%f}_near_manual"
    )
    try:
        run_capture(source, output_dir, title=f"near CAM/DISP{port} raw_pixel - Enter: capture / Q: quit")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
