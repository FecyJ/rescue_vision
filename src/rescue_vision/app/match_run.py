"""只执行正式比赛流程的入口，关闭观察、记录和性能统计旁路。"""
from __future__ import annotations

import argparse
from pathlib import Path

from rescue_vision.app.match import MatchStartArea
from rescue_vision.app.match_runtime import _add_pre_match_feature_arguments, _run_hardware


def main() -> None:
    parser = argparse.ArgumentParser(description="Run match without observers or logging.")
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--start-area", choices=("1", "2", "3", "4"))
    parser.add_argument("--team-color", choices=("red", "blue"))
    _add_pre_match_feature_arguments(parser)
    args = parser.parse_args()
    _run_hardware(
        args.config,
        right_tip_inner_edge=args.right_tip_inner_edge,
        d2_heading_hold=args.d2_heading_hold,
        d2_retry=args.d2_retry,
        finals_single_pickup=args.finals_single_pickup,
        start_area=None if args.start_area is None else MatchStartArea.parse(args.start_area),
        team_color=args.team_color,
        observers_enabled=False,
    )


if __name__ == "__main__":
    main()
