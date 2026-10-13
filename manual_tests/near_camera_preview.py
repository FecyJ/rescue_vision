"""只打开近场相机，实时预览 OpenCV 检测轮廓和夹爪尖端。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from time import monotonic, monotonic_ns, sleep

import cv2

from dual_camera_preview import PreviewWorker, display_frame, validate_args
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.camera.picamera2_source import Picamera2Source
from rescue_vision.camera.rpicam_source import RpicamSource
from rescue_vision.config import load_runtime_config
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector, render_near_camera_observation
from rescue_vision.perception.types import TargetClass


def main() -> None:
    parser = argparse.ArgumentParser(description="近场相机检测可视化；不打开主相机、Hailo 或 UART。")
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--profile", type=Path, default=Path("configs/near_camera.white_board.yaml"))
    parser.add_argument("--empty-reference", type=Path, help="人工确认的同安装条件空爪采集 JPEG")
    parser.add_argument("--near-csi-port", type=int, choices=(0, 1), help="覆盖 near_camera.csi_port")
    parser.add_argument("--preview-width", type=int, default=1000)
    parser.add_argument("--show-raw", action="store_true", help="同时显示近场原图")
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--headless", action="store_true", help="不打开窗口；须指定运行时长")
    args = parser.parse_args()
    validate_args(parser, args)
    settings = load_runtime_config(args.config).near_camera
    if settings is None:
        parser.error(f"{args.config} 缺少 near_camera 配置")
    profile = load_near_camera_detector_config(args.profile)
    if settings.image_size != profile.image_size:
        parser.error(f"near_camera 尺寸 {settings.image_size} 与 profile {profile.image_size} 不匹配")
    reference = None
    if args.empty_reference is not None:
        image = cv2.imread(str(args.empty_reference))
        if image is None:
            raise OSError(f"无法读取空爪参考图：{args.empty_reference}")
        sequence, timestamp_ns = map(int, args.empty_reference.stem.split("_"))
        reference = CameraFrame(sequence, timestamp_ns, image)
    detector = NearCameraDetector(profile, empty_reference=reference)

    def process(_stream: int, frame: CameraFrame) -> CameraFrame:
        result = detector.detect(frame)
        preview = frame.image_bgr if args.headless else render_near_camera_observation(frame.image_bgr, result)
        return replace(frame, image_bgr=preview, metadata={
            **frame.metadata,
            "near_result_timestamp_ns": result.published_timestamp_ns,
            "near_processing_ms": result.processing_ms,
            "left_tip_available": result.left_tip is not None,
            "right_tip_available": result.right_tip is not None,
            **{f"{kind.value}_detections": sum(t.appearance_class is kind for t in result.targets)
               for kind in TargetClass},
        })

    source_class = Picamera2Source if settings.backend == "picamera2" else RpicamSource
    port = settings.csi_port if args.near_csi_port is None else args.near_csi_port
    source = source_class(image_size=settings.image_size, fps=settings.fps,
                          exposure_time_us=settings.exposure_time_us,
                          lens_position=settings.lens_position, csi_port=port)
    worker = PreviewWorker(process)
    title = f"near CAM/DISP{port} detections"
    raw_title = f"near CAM/DISP{port} raw_pixel"
    counts = 0
    latest = None
    try:
        with ExitStack() as stack:
            stack.enter_context(source)
            worker.start()
            stack.callback(worker.stop)
            started = last_received = reported = monotonic()
            print("近场检测预览已启动；Q/Esc 或 Ctrl+C 退出。", flush=True)
            while args.duration_seconds is None or monotonic() - started < args.duration_seconds:
                try:
                    frame = source.read(timeout=0)
                except TimeoutError:
                    if monotonic() - last_received > 3:
                        raise TimeoutError(f"near CAM/DISP{port} 超过 3 s 没有新帧")
                else:
                    counts += 1
                    last_received = monotonic()
                    worker.submit(0, frame)
                    if args.show_raw and not args.headless:
                        display_frame(raw_title, frame, args.preview_width)
                latest = worker.latest().get(0)
                if latest is not None and not args.headless:
                    display_frame(title, latest, args.preview_width)
                now = monotonic()
                if latest is not None and now - reported >= 1:
                    metadata = latest.metadata
                    detections = {kind.value: metadata[f"{kind.value}_detections"] for kind in TargetClass}
                    print(f"frames={counts} seq={latest.sequence} CPU={metadata['near_processing_ms']:.1f}ms "
                          f"capture_age_ms={(monotonic_ns()-latest.timestamp_ns)/1e6:.1f} "
                          f"detections={detections} "
                          f"tips=L:{metadata['left_tip_available']} R:{metadata['right_tip_available']}", flush=True)
                    reported = now
                if args.headless:
                    sleep(0.005)
                else:
                    if cv2.waitKey(5) & 0xFF in (27, ord("q"), ord("Q")):
                        break
                    if latest is not None and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if args.show_raw and counts and cv2.getWindowProperty(raw_title, cv2.WND_PROP_VISIBLE) < 1:
                        break
            if args.headless and latest is None:
                raise RuntimeError(f"运行时长内没有完成近场检测：frames={counts}")
    except KeyboardInterrupt:
        pass
    finally:
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
