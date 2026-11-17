"""Far-camera Argus/ISP preview with undistortion and production Pose detection."""
from __future__ import annotations

from far_camera_preview import main as preview_main


def main(argv: list[str] | None = None) -> None:
    preview_main(argv, perception_default=True)


if __name__ == "__main__":
    main()
