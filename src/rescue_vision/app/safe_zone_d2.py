"""从手摆位置开始，执行正式安全区标定、D2 推进和短距退区。"""
from __future__ import annotations

import argparse
from pathlib import Path

from rescue_vision.app.match_runtime import _run_hardware


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one formal D2 delivery from a hand-placed D1 view.")
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--team-color", choices=("red", "blue"), help="省略时使用 YAML 队色。")
    parser.add_argument("--local-preview", action="store_true")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument(
        "--exit-distance-scale", type=float, default=0.75,
        help="名义退区距离占正式配置的比例，须大于 0 且小于 1，默认 %(default)s。",
    )
    args = parser.parse_args()
    if not 0.0 < args.exit_distance_scale < 1.0:
        parser.error(f"--exit-distance-scale must be between 0 and 1, got {args.exit_distance_scale:g}.")
    _run_hardware(
        args.config,
        team_color=args.team_color,
        local_preview=args.local_preview,
        log_dir=args.log_dir,
        safe_zone_d2_exit_scale=args.exit_distance_scale,
        mode_name="safe_zone_d2",
        log_file_prefix="match_safe_zone_d2_",
        preview_title="Safe zone D2 perception",
    )


if __name__ == "__main__":
    main()
