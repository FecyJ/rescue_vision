"""车端 v1 协议联调；静态图仅测通信，无图参数则复用配置的主相机。"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import cv2

from rescue_vision.app.manual_capture import build_camera_pipeline
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.perception.opponent_remote import RemoteOpponent, opponent_status_line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--url", help="覆盖 YAML 的 ws(s)://电脑IP:8765/opponent")
    parser.add_argument("--image", type=Path, help="同一标定全尺寸去畸变图；仅静态协议测试")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--deadline-s", type=float, default=20)
    args = parser.parse_args()
    if args.count < 1 or args.deadline_s <= 0:
        parser.error("count 和 deadline-s 必须为正数")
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
    received, sequence, previous = 0, 0, None
    next_report = 0.0
    deadline = time.monotonic() + args.deadline_s
    remote.start()
    try:
        if pipeline is not None:
            pipeline.source.start()
        while received < args.count and time.monotonic() < deadline:
            if pipeline is not None:
                try:
                    frame = pipeline.source.read(timeout=.05)
                except TimeoutError:
                    continue
                remote.submit(pipeline.prepare(frame))
            else:
                # Re-stamping a static image is only allowed in this smoke tool.
                remote.submit(CameraFrame(sequence, time.monotonic_ns(), image))
                sequence += 1
            state = remote.poll()
            if state.available and state.observation is not previous:
                previous = state.observation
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
            if pipeline is None:
                time.sleep(.01)
        if received < args.count:
            raise TimeoutError(f"只收到 {received}/{args.count} 个有效结果，最近状态：{remote.poll().reason}")
    finally:
        remote.request_stop()
        try:
            if pipeline is not None:
                pipeline.source.stop()
        finally:
            if not remote.join(remote_config.timeout_s + 1):
                print("opponent=unknown reason=shutdown_timeout", flush=True)


if __name__ == "__main__":
    main()
