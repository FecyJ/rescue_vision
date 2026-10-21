"""Run the existing formal match with per-frame timing, or summarize its JSONL."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from rescue_vision.evaluation.match_perception_profile import (
    MatchPerceptionProfiler, ProfileWriter, read_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSONL path; default output/match_profile_TIMESTAMP.jsonl")
    parser.add_argument("--report", type=Path, help="Summarize an existing JSONL without opening hardware")
    parser.add_argument("match_args", nargs=argparse.REMAINDER, help="After --, pass the normal rescue-vision-match arguments")
    args = parser.parse_args()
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
