"""车端 v1 协议联调与同帧检测预览；无图参数则复用配置的主相机。"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import cv2

from rescue_vision.app.manual_capture import build_camera_pipeline
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.camera.viewer import OpenCvFrameViewer
from rescue_vision.config import load_runtime_config
from rescue_vision.perception.opponent_remote import RemoteOpponent, opponent_status_line
from rescue_vision.perception.opponent_visualization import OpponentPreviewFrames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--url", help="覆盖 YAML 的 ws(s)://电脑IP:8765/opponent")
    parser.add_argument("--image", type=Path, help="同一标定全尺寸去畸变图；仅静态协议测试")
    parser.add_argument("--preview", action="store_true", help="持续可视化返回检测，Q/Esc或Ctrl+C退出")
    parser.add_argument("--count", type=int, help="有效结果数；0不限，默认预览不限/无预览3")
    parser.add_argument("--deadline-s", type=float, help="总期限秒；0不限，默认预览不限/无预览20")
    args = parser.parse_args()
    count = args.count if args.count is not None else (0 if args.preview else 3)
    deadline_s = args.deadline_s if args.deadline_s is not None else (0 if args.preview else 20)
    if count < 0 or not math.isfinite(deadline_s) or deadline_s < 0:
        parser.error("count 和 deadline-s 必须为非负数（0表示不限）")
    config = load_runtime_config(args.config)
    remote_config = replace(config.opponent_remote, enabled=True,
                            url=args.url or config.opponent_remote.url)
    image = None if args.image is None else cv2.imread(str(args.image))
    if args.image is not None and image is None:
        parser.error(f"无法读取图像：{args.image}")
    pipeline = None
    if image is None:
        pipeline = build_camera_pipeline(config)
        model = pipeline.camera_model
    else:
        model = config.build_camera_model()
    if model is None or config.geometry.intrinsics_path is None:
        parser.error("需要 geometry.intrinsics_enabled=true")
    remote = RemoteOpponent(remote_config, calibration_path=config.geometry.intrinsics_path, camera_model=model)
    viewer = OpenCvFrameViewer("Remote opponent detections") if args.preview else None
    preview_frames = (OpponentPreviewFrames(upload_width=remote_config.upload_width,
                                           max_age_ms=remote_config.max_age_ms) if args.preview else None)
    received, sequence, previous = 0, 0, None
    next_report, next_submit = 0.0, 0.0
    deadline = time.monotonic() + deadline_s if deadline_s else math.inf
    user_stopped = False
    remote.start()
    try:
        if pipeline is not None:
            pipeline.source.start()
        while (not count or received < count) and time.monotonic() < deadline:
            prepared = None
            if pipeline is not None:
                try:
                    frame = pipeline.source.read(timeout=.05)
                except TimeoutError:
                    frame = None
                if frame is not None and time.monotonic() >= next_submit:
                    prepared = pipeline.prepare(frame)
            elif time.monotonic() >= next_submit:
                # Re-stamping a static image is only allowed in this smoke tool.
                prepared = CameraFrame(sequence, time.monotonic_ns(), image)
                sequence += 1
            if prepared is not None:
                if remote.submit(prepared) and preview_frames is not None:
                    preview_frames.submit(prepared)
                next_submit = time.monotonic() + 1 / remote_config.max_fps
            state = remote.poll()
            if state.available and state.observation is not previous:
                previous = state.observation
                if not args.preview:
                    print(json.dumps({"frame_sequence": previous.frame_sequence,
                                      "capture_age_ms": (time.monotonic_ns() - previous.captured_timestamp_ns) / 1e6,
                                      "published_timestamp_ns": previous.published_timestamp_ns,
                                      "result": previous.result}, default=dict), flush=True)
                received += 1
            elif state.reason.startswith(("configuration_error:", "worker_failed:")):
                raise RuntimeError(state.reason)
            if time.monotonic() >= next_report:
                print(opponent_status_line(state, time.monotonic_ns()), flush=True)
                next_report = time.monotonic() + 2
            if viewer is not None and not viewer.show(preview_frames.render(state, time.monotonic_ns())):
                user_stopped = True
                break
            if pipeline is None:
                time.sleep(.01)
        if count and received < count and not user_stopped:
            raise TimeoutError(f"只收到 {received}/{count} 个有效结果，最近状态：{remote.poll().reason}")
    except KeyboardInterrupt:
        pass
    finally:
        remote.request_stop()
        try:
            if pipeline is not None:
                pipeline.source.stop()
        finally:
            try:
                if not remote.join(remote_config.timeout_s + 1):
                    print("opponent=unknown reason=shutdown_timeout", flush=True)
            finally:
                if viewer is not None:
                    viewer.close()


if __name__ == "__main__":
    main()
