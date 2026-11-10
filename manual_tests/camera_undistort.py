"""按与 perception 预览相同的运行配置加载内参，实时验收去畸变图。"""

from __future__ import annotations

from rescue_vision.camera.build import build_camera_source

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2


from rescue_vision.config import load_runtime_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/runtime.match.yaml")
    parser.add_argument("--intrinsics", type=Path, help="覆盖运行配置中的内参文件。")
    args = parser.parse_args()
    config = load_runtime_config(args.config)
    if args.intrinsics is not None:
        config = replace(config, geometry=replace(
            config.geometry,
            intrinsics_enabled=True,
            intrinsics_path=args.intrinsics,
        ))
    camera_model = config.build_camera_model()
    if camera_model is None:
        raise RuntimeError(
            "geometry.intrinsics_enabled must be true for live undistortion."
        )

    camera = build_camera_source(config.camera)

    frame_count = 0
    start_time = perf_counter()

    try:
        camera.start()

        while True:
            frame = camera.read()

            # 在这里调用后续视觉模块
            image = frame.image_bgr

            # 去畸变
            undistorted_image = camera_model.undistort_image(image)

            # 仅用于调试显示，缩小可降低桌面显示开销
            preview = cv2.resize(
                undistorted_image,
                (1152, 648),
            )

            cv2.imshow("camera", preview)

            frame_count += 1
            elapsed = perf_counter() - start_time

            if elapsed >= 1.0:
                print(
                    f"FPS: {frame_count / elapsed:.1f}, "
                    f"sequence: {frame.sequence}, "
                    f"timestamp_ns: {frame.timestamp_ns}"
                )

                frame_count = 0
                start_time = perf_counter()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        try:
            camera.stop()
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
