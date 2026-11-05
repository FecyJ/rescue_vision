"""Compare same-frame raw and undistorted model input; never open UART or motion."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
from time import monotonic_ns

import cv2

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.evaluation.pose_input_comparison import compare_pose_inputs, draw_comparison, summarize_comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--raw-image", type=Path, help="Known raw main-camera image; otherwise read the live main camera")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--warmup-pairs", type=int, default=3)
    parser.add_argument("--match-radius-px", type=float, default=80)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--save-every", type=int, default=5, help="Save a side-by-side JPEG every N frames; 0 disables it")
    parser.add_argument("--preview-width", type=int, default=960)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.frames <= 0 or args.warmup_pairs < 0 or args.save_every < 0 or args.preview_width <= 0:
        parser.error("frames/preview-width must be positive; warmup-pairs/save-every must be non-negative")
    if not math.isfinite(args.match_radius_px) or args.match_radius_px <= 0:
        parser.error("match-radius-px must be finite and positive")
    config = load_runtime_config(args.config)
    camera = config.build_camera_model()
    if camera is None:
        parser.error("comparison requires the configured CameraModel")
    directory = args.output_dir or Path("output") / f"pose_raw_comparison_{datetime.now():%Y%m%d_%H%M%S_%f}"
    directory.mkdir(parents=True, exist_ok=False)
    records = []
    interrupted = False
    with ExitStack() as stack:
        # GUI cleanup is registered before first display, including exception paths.
        if args.display:
            stack.callback(cv2.destroyAllWindows)
        backend = config.build_inference_backend()
        if backend is None:
            raise RuntimeError("Raw comparison needs enabled Hailo or TensorRT inference")
        stack.callback(backend.close)
        if args.raw_image is not None:
            image = cv2.imread(str(args.raw_image))
            if image is None:
                raise FileNotFoundError(f"Cannot decode raw image: {args.raw_image}")
            source = None
        else:
            # The canonical pipeline supplies the configured raw FrameSource; do not
            # call prepare(), which would undistort the proposed raw model input.
            from rescue_vision.app.manual_capture import build_camera_pipeline
            source = build_camera_pipeline(config).source
            stack.callback(source.stop)
            source.start()
        samples = stack.enter_context((directory / "frames.jsonl").open("x", encoding="utf-8"))
        try:
            for index in range(args.frames):
                frame = (source.read(timeout=2.0) if source is not None else
                         CameraFrame(index, monotonic_ns(), image, {"image_coordinate_system": "raw_pixel"}))
                if index == 0:
                    # Warm both paths identically; measured pairs alternate order.
                    for warmup in range(args.warmup_pairs):
                        compare_pose_inputs(frame, camera, backend,
                                            detection_threshold=config.perception.detection_threshold,
                                            keypoint_threshold=config.perception.k0_threshold,
                                            match_radius_px=args.match_radius_px, raw_first=warmup % 2 == 0)
                result = compare_pose_inputs(frame, camera, backend,
                                             detection_threshold=config.perception.detection_threshold,
                                             keypoint_threshold=config.perception.k0_threshold,
                                             match_radius_px=args.match_radius_px, raw_first=index % 2 == 0)
                record = {**result.record, "source": "live" if source is not None else str(args.raw_image),
                          "timestamp_source": frame.metadata.get("timestamp_source"),
                          "capture_to_pair_end_ms": (monotonic_ns()-frame.timestamp_ns)/1e6}
                records.append(record)
                samples.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                save = args.save_every > 0 and index % args.save_every == 0
                if save or args.display:
                    preview = draw_comparison(frame, result, args.preview_width)
                    if save:
                        path = directory / f"pair_{index:04d}.jpg"
                        if not cv2.imwrite(str(path), preview):
                            raise OSError(f"Could not save comparison: {path}")
                        raw_path = directory / f"raw_{index:04d}.jpg"
                        if not cv2.imwrite(str(raw_path), frame.image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                            raise OSError(f"Could not save raw input: {raw_path}")
                    if args.display:
                        cv2.imshow("RAW vs UNDISTORTED | Q/Esc to exit", preview)
                        if cv2.waitKey(1) & 0xff in (ord("q"), 27):
                            break
        except KeyboardInterrupt:
            interrupted = True
    report = summarize_comparisons(records)
    report.update(config=str(args.config.resolve()), calibration_id=camera.calibration.calibration_id,
                  source="live" if args.raw_image is None else str(args.raw_image),
                  match_radius_px=args.match_radius_px, warmup_pairs=args.warmup_pairs,
                  interrupted=interrupted)
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"raw_pose_comparison_output={directory.resolve()}")


if __name__ == "__main__":
    main()
