"""Profile formal match perception live, replay raw images, or summarize a saved JSONL."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from rescue_vision.evaluation.match_perception_profile import (
    MatchPerceptionProfiler, ProfileWriter, read_report,
)


def replay(args: argparse.Namespace) -> None:
    from rescue_vision.config import load_runtime_config
    from rescue_vision.evaluation.match_perception_replay import PacedImageSource, run_replay

    config = load_runtime_config(args.replay)
    if config.near_camera is None:
        raise ValueError("Replay requires a configured near camera")
    main_fps = config.camera.fps if args.fps is None else args.fps
    near_fps = config.near_camera.fps if args.fps is None else args.fps
    main_source = PacedImageSource.from_files(
        args.main_image, image_size=config.camera.image_size, fps=main_fps,
        delivery_delay_ms=args.delivery_delay_ms,
    )
    near_source = PacedImageSource.from_files(
        args.near_image, image_size=config.near_camera.image_size, fps=near_fps,
        delivery_delay_ms=args.delivery_delay_ms,
    )
    output = args.output or Path("output") / f"match_replay_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    with ProfileWriter(output) as writer:
        writer.submit({"event": "replay_config", "settings": {
            "config": str(args.replay), "engine": str(config.tensorrt.engine_path),
            "main_images": [str(path) for path in args.main_image],
            "near_images": [str(path) for path in args.near_image],
            "near_profile": str(args.near_profile),
            "near_detection_mode": config.near_detection.mode,
            "near_model_manifest": (
                str(config.near_detection.model_manifest_path) if config.near_detection.mode == "model" else None
            ),
            "near_empty_reference_override": None if args.near_empty_reference is None else str(args.near_empty_reference),
            "main_fps": main_fps, "near_fps": near_fps, "delivery_delay_ms": args.delivery_delay_ms,
            "duration_s": args.seconds, "control_period_ms": args.control_ms, "render": args.render,
            "full_frame_undistort_backend": (
                None if config.match.raw_inference_enabled else config.match.full_frame_undistort_backend
            ),
        }})
        run_replay(config, main_source, near_source, writer.submit, duration_s=args.seconds,
                   near_profile=args.near_profile, near_empty_reference=args.near_empty_reference,
                   control_period_ms=args.control_ms, render=args.render)
    if writer.error is not None:
        raise RuntimeError(f"Profile output failed: {writer.error}")
    print(f"match_perception_replay={output.resolve()}", file=sys.stderr)
    report = read_report(output)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    status = report.get("replay_status", {})
    if not (status.get("main_result_seen") and status.get("near_result_seen")):
        raise SystemExit("Replay did not observe results from both cameras. See the JSONL and replay_status.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSONL path; default output/match_profile_TIMESTAMP.jsonl")
    parser.add_argument("--report", type=Path, help="Summarize an existing JSONL without opening hardware")
    parser.add_argument("--replay", type=Path, metavar="CONFIG", help="Replay images using this match config")
    parser.add_argument("--main-image", type=Path, action="append", help="Raw main image, repeat to cycle images")
    parser.add_argument("--near-image", type=Path, action="append", help="Raw near image, repeat to cycle images")
    parser.add_argument("--near-profile", type=Path, default=Path("configs/near_camera.white_board.yaml"))
    parser.add_argument("--near-empty-reference", type=Path)
    parser.add_argument("--seconds", type=float, default=10.0, help="Replay duration after a 1 s warmup")
    parser.add_argument("--control-ms", type=float, default=5.0, help="Replay polling interval in milliseconds")
    parser.add_argument("--fps", type=float, help="Override both configured replay frame rates")
    parser.add_argument("--delivery-delay-ms", type=float, default=0.0, help="Injected delay before a replay frame can be read")
    parser.add_argument("--render", action="store_true", help="Enable the render worker during replay, without a window")
    parser.add_argument("match_args", nargs=argparse.REMAINDER, help="After --, pass the normal rescue-vision-match arguments")
    args = parser.parse_args()
    if args.replay is not None:
        if args.report is not None or args.match_args or not args.main_image or not args.near_image:
            parser.error("--replay requires --main-image and --near-image, and runs separately from --report and live match")
        replay(args)
        return
    if args.main_image or args.near_image:
        parser.error("--main-image and --near-image require --replay")
    if args.report is not None:
        if args.match_args or args.output is not None:
            parser.error("--report cannot be combined with match arguments or --output")
        print(json.dumps(read_report(args.report), indent=2, ensure_ascii=False))
        return
    match_args = args.match_args
    if match_args[:1] == ["--"]:
        match_args = match_args[1:]
    if not match_args:
        parser.error("pass normal match arguments after --, including --config")
    output = args.output or Path("output") / f"match_profile_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    from rescue_vision.app.match import main as match_main
    original_argv = sys.argv
    try:
        with ProfileWriter(output) as writer:
            profiler = MatchPerceptionProfiler(writer.submit)
            with profiler.installed():
                sys.argv = ["rescue-vision-match", *match_args]
                print(f"match_perception_profile={output.resolve()}", flush=True)
                match_main()
    finally:
        sys.argv = original_argv
        if "writer" in locals():
            print(f"match_profile_finished output={output.resolve()} dropped={writer.dropped} error={writer.error}", flush=True)
    if writer.error is not None:
        raise RuntimeError(f"Profile output failed: {writer.error}")
    print(json.dumps(read_report(output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
