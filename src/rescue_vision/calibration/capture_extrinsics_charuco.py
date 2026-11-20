#!/usr/bin/env python3
"""Interactively capture fixed-camera ChArUco ground-calibration images."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import time
from typing import Any, Literal, Sequence

import cv2
import numpy as np

from rescue_vision.calibration.calibrate_extrinsics_ground import (
    CAPTURES_DIR,
    ground_calibration_frame_metadata,
    save_json,
)
from rescue_vision.calibration.capture_chessboard_images import preview_command
from rescue_vision.calibration.charuco_board import (
    CharucoDetection,
    charuco_detection_jitter_px,
    create_charuco_board,
    detect_charuco_board,
    dictionary_from_name,
)
from rescue_vision.camera.build import build_camera_source
from rescue_vision.camera.calibration_binding import calibration_camera_settings, capture_binding, focus_label
from rescue_vision.config import load_runtime_config


WINDOW_NAME = "ChArUco Ground Extrinsic Calibration Capture"


@dataclass(frozen=True, slots=True)
class CapturedCharucoImage:
    name: str
    image_path: Path
    board_origin_outer_corner_global_mm: tuple[float, float]
    role: Literal["fit", "holdout"]
    charuco_corner_count: int
    marker_count: int


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture fixed-camera multi-position ChArUco calibration images."
    )
    parser.add_argument(
        "--session",
        type=Path,
        default=None,
        help="Empty output directory; default is a timestamped calibration session.",
    )
    parser.add_argument("--squares-x", type=int, default=12)
    parser.add_argument("--squares-y", type=int, default=9)
    parser.add_argument("--square-size-mm", type=float, default=15.0)
    parser.add_argument(
        "--marker-size-mm",
        type=float,
        default=10.0,
        help="Printed ArUco marker side length inside each square.",
    )
    parser.add_argument(
        "--dictionary",
        default="DICT_4X4_100",
        help="OpenCV ArUco dictionary, e.g. DICT_4X4_100.",
    )
    parser.add_argument(
        "--minimum-charuco-corners",
        type=int,
        default=8,
        help="Minimum visible ChArUco corners accepted per image; default: 8.",
    )
    parser.add_argument(
        "--board-rotation-degrees",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help=(
            "Counter-clockwise in-plane rotation applied after converting the "
            "camera-facing printed board axes into the field frame."
        ),
    )
    parser.add_argument(
        "--max-detection-scale",
        type=float,
        default=2.0,
        help="Maximum temporary enlargement for small/distant boards.",
    )
    parser.add_argument(
        "--minimum-sharpness",
        type=float,
        default=50.0,
        help="Minimum full-frame Laplacian variance accepted for capture.",
    )
    parser.add_argument(
        "--stability-frames",
        type=int,
        default=3,
        help="Consecutive detections required before accepting a capture.",
    )
    parser.add_argument(
        "--maximum-corner-jitter-px",
        type=float,
        default=2.0,
        help="Maximum common-corner displacement across stability frames.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--lens-position", type=float, default=None,
                        help="Override the fixed Pi lens position in diopters; Jetson uses the DAC in the YAML.")
    parser.add_argument("--terminal", action="store_true", help="Capture with Enter in the terminal, without a GUI.")
    parser.add_argument("--preview-scale", type=float, default=0.5)
    return parser.parse_args(argv)


def _prompt_float(
    prompt: str,
    *,
    minimum: float,
    input_fn: Callable[[str], str] = input,
) -> float:
    while True:
        try:
            value = float(input_fn(prompt).strip())
        except (EOFError, KeyboardInterrupt):
            raise
        except ValueError:
            print("请输入数字。")
            continue
        if not math.isfinite(value) or value < minimum:
            print(f"请输入不小于 {minimum:g} 的有限数字。")
            continue
        return value


def prompt_edge_margins(
    *,
    input_fn: Callable[[str], str] = input,
) -> tuple[float, float]:
    """Prompt symmetric long/short-direction margins in millimetres."""

    print(
        "请输入标定板外框到最外侧方格边缘的边距。"
        "本脚本假设左右长边方向边距相同、上下短边方向边距相同。"
    )
    long_margin_mm = _prompt_float(
        "长边方向边距（左/右均同，mm）：",
        minimum=0.0,
        input_fn=input_fn,
    )
    short_margin_mm = _prompt_float(
        "短边方向边距（下/上均同，mm）：",
        minimum=0.0,
        input_fn=input_fn,
    )
    return long_margin_mm, short_margin_mm


def prompt_capture_count(
    *,
    input_fn: Callable[[str], str] = input,
) -> int:
    """Prompt the station count required by the multi-image solver."""

    while True:
        try:
            count = int(input_fn("采集张数（至少 4，最后一张作 holdout）：").strip())
        except (EOFError, KeyboardInterrupt):
            raise
        except ValueError:
            print("请输入整数。")
            continue
        if count < 4:
            print("至少需要 4 张：至少 3 张 fit 和 1 张 holdout。")
            continue
        return count


def parse_global_coordinate(text: str) -> tuple[float, float]:
    """Parse ``x y`` or ``x,y`` field coordinates in millimetres."""

    normalized = text.strip().replace(",", " ")
    values = normalized.split()
    if len(values) != 2:
        raise ValueError("坐标必须是两个数字，例如 300 800 或 300,800。")
    try:
        coordinate = (float(values[0]), float(values[1]))
    except ValueError as error:
        raise ValueError("坐标必须只包含数字。") from error
    if not all(math.isfinite(value) for value in coordinate):
        raise ValueError("坐标必须是有限数字。")
    return coordinate


def prompt_global_coordinate(
    index: int,
    total: int,
    *,
    input_fn: Callable[[str], str] = input,
) -> tuple[float, float]:
    """Prompt the marked OpenCV board-origin corner in the field frame."""

    while True:
        try:
            text = input_fn(
                f"第 {index}/{total} 站：输入 OpenCV 板原点侧外框角全局坐标 "
                "x y（mm）："
            )
            return parse_global_coordinate(text)
        except (EOFError, KeyboardInterrupt):
            raise
        except ValueError as error:
            print(f"坐标无效：{error}")


def edge_margin_document(
    long_margin_mm: float,
    short_margin_mm: float,
) -> dict[str, float]:
    """Expand symmetric direction margins into the solver's four-side schema."""

    if not math.isfinite(long_margin_mm) or long_margin_mm < 0.0:
        raise ValueError(f"long_margin_mm must be non-negative, got {long_margin_mm!r}.")
    if not math.isfinite(short_margin_mm) or short_margin_mm < 0.0:
        raise ValueError(
            f"short_margin_mm must be non-negative, got {short_margin_mm!r}."
        )
    return {
        "left": float(long_margin_mm),
        "right": float(long_margin_mm),
        "bottom": float(short_margin_mm),
        "top": float(short_margin_mm),
    }


def capture_role(index: int, total: int) -> Literal["fit", "holdout"]:
    if not 0 <= index < total:
        raise ValueError(f"index must be in [0, {total}), got {index}.")
    return "holdout" if index == total - 1 else "fit"


def create_session_directory(session: Path | None) -> Path:
    if session is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = CAPTURES_DIR / f"ground_mapping_{stamp}"
    else:
        session_dir = session.expanduser().resolve()
    if session_dir.exists() and any(session_dir.iterdir()):
        raise FileExistsError(
            f"Output session {session_dir} already exists and is not empty; "
            "choose a new --session directory."
        )
    (session_dir / "images").mkdir(parents=True, exist_ok=False)
    (session_dir / "detected").mkdir()
    return session_dir


def open_board_preview(window_name: str, *, terminal: bool) -> bool:
    if terminal:
        return False
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    except cv2.error as error:
        print(f"预览窗口无法打开，改用终端按 Enter 拍摄。{str(error).strip()}", flush=True)
        return False
    return True


def make_preview(
    frame: np.ndarray,
    saved_count: int,
    target: int,
    focus: str,
    status: str,
    preview_scale: float,
    reference: tuple[float, float],
) -> np.ndarray:
    preview = frame.copy()
    lines = [
        f"Saved: {saved_count}/{target}",
        focus,
        "Space/Enter: capture    Q/Esc: quit",
        status,
        f"OpenCV-origin outer corner: ({reference[0]:.1f}, {reference[1]:.1f}) mm",
    ]
    for index, text in enumerate(lines):
        cv2.putText(
            preview,
            text,
            (30, 45 + index * 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0) if index < 3 else (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
    if preview_scale != 1.0:
        preview = cv2.resize(
            preview,
            None,
            fx=preview_scale,
            fy=preview_scale,
            interpolation=cv2.INTER_AREA,
        )
    return preview


def build_charuco_calibration_document(
    session_dir: Path,
    *,
    squares_x: int,
    squares_y: int,
    square_size_mm: float,
    marker_size_mm: float,
    dictionary_name: str,
    minimum_charuco_corners: int,
    board_rotation_degrees: int,
    long_margin_mm: float,
    short_margin_mm: float,
    images: Sequence[CapturedCharucoImage],
) -> dict[str, Any]:
    if squares_x < 2 or squares_y < 2:
        raise ValueError("squares_x and squares_y must both be >=2.")
    if not math.isfinite(square_size_mm) or square_size_mm <= 0.0:
        raise ValueError("square_size_mm must be positive and finite.")
    if not math.isfinite(marker_size_mm) or not 0.0 < marker_size_mm < square_size_mm:
        raise ValueError("marker_size_mm must be positive and smaller than square_size_mm.")
    if minimum_charuco_corners < 8:
        raise ValueError("minimum_charuco_corners must be >=8.")
    if board_rotation_degrees not in {0, 90, 180, 270}:
        raise ValueError("board_rotation_degrees must be 0, 90, 180 or 270.")
    margin = edge_margin_document(long_margin_mm, short_margin_mm)
    image_documents = []
    for image in images:
        relative = image.image_path.resolve().relative_to(session_dir.resolve())
        image_documents.append(
            {
                "name": image.name,
                "image": relative.as_posix(),
                "board_origin_outer_corner_global_mm": list(
                    image.board_origin_outer_corner_global_mm
                ),
                "role": image.role,
                "charuco_corner_count": image.charuco_corner_count,
                "marker_count": image.marker_count,
            }
        )
    return {
        "coordinate_frame": ground_calibration_frame_metadata(),
        "board": {
            "board_type": "charuco",
            "chessboard_size_squares": [squares_x, squares_y],
            "square_size_mm": float(square_size_mm),
            "marker_size_mm": float(marker_size_mm),
            "dictionary": dictionary_name,
            "minimum_charuco_corners": minimum_charuco_corners,
            "reference": "opencv_board_origin_outer_corner",
            "printed_face": "camera",
            "board_rotation_degrees": board_rotation_degrees,
            "edge_margin_mm": margin,
        },
        "images": image_documents,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.preview_scale <= 0.0 or not math.isfinite(args.preview_scale):
        raise ValueError("--preview-scale must be positive and finite.")
    if args.minimum_charuco_corners < 8:
        raise ValueError("--minimum-charuco-corners must be >=8.")
    if not math.isfinite(args.max_detection_scale) or args.max_detection_scale < 1.0:
        raise ValueError("--max-detection-scale must be finite and >=1.")
    if not math.isfinite(args.minimum_sharpness) or args.minimum_sharpness <= 0.0:
        raise ValueError("--minimum-sharpness must be positive and finite.")
    if args.stability_frames < 2:
        raise ValueError("--stability-frames must be >=2.")
    if (
        not math.isfinite(args.maximum_corner_jitter_px)
        or args.maximum_corner_jitter_px <= 0.0
    ):
        raise ValueError("--maximum-corner-jitter-px must be positive and finite.")

    settings = calibration_camera_settings(load_runtime_config(args.config).camera, args.lens_position)
    board = create_charuco_board(
        (args.squares_x, args.squares_y),
        args.square_size_mm,
        args.marker_size_mm,
        args.dictionary,
    )
    # Resolve the dictionary before opening the camera so a typo fails early.
    dictionary_from_name(args.dictionary)
    long_margin_mm, short_margin_mm = prompt_edge_margins()
    target = prompt_capture_count()
    session_dir = create_session_directory(args.session)
    images_dir = session_dir / "images"
    detected_dir = session_dir / "detected"
    records: list[CapturedCharucoImage] = []
    board_json_path = session_dir / "board_calibration.json"
    save_json(
        board_json_path,
        build_charuco_calibration_document(
            session_dir,
            squares_x=args.squares_x,
            squares_y=args.squares_y,
            square_size_mm=args.square_size_mm,
            marker_size_mm=args.marker_size_mm,
            dictionary_name=args.dictionary,
            minimum_charuco_corners=args.minimum_charuco_corners,
            board_rotation_degrees=args.board_rotation_degrees,
            long_margin_mm=long_margin_mm,
            short_margin_mm=short_margin_mm,
            images=records,
        ),
    )

    source = build_camera_source(settings)
    window_created = False
    try:
        source.start()
        window_created = open_board_preview(WINDOW_NAME, terminal=args.terminal)
        print("Waiting for exposure and white balance to settle...")
        time.sleep(2.0)
        binding = capture_binding(source, source.read())
        focus = focus_label(binding)
        save_json(
            session_dir / "session.json",
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "runtime_config": str(args.config.resolve()),
                "camera_backend": settings.backend,
                "image_size": list(source.image_size),
                "image_coordinate_system": "raw_pixel",
                "pixel_format": "BGR",
                "board_type": "charuco",
                "chessboard_size_squares": [args.squares_x, args.squares_y],
                "square_size_mm": args.square_size_mm,
                "marker_size_mm": args.marker_size_mm,
                "dictionary": args.dictionary,
                "minimum_charuco_corners": args.minimum_charuco_corners,
                "board_rotation_degrees": args.board_rotation_degrees,
                "printed_face": "camera",
                "max_detection_scale": args.max_detection_scale,
                "minimum_sharpness": args.minimum_sharpness,
                "stability_frames": args.stability_frames,
                "maximum_corner_jitter_px": args.maximum_corner_jitter_px,
                "long_margin_mm": long_margin_mm,
                "short_margin_mm": short_margin_mm,
                "target_valid_images": target,
                **binding,
            },
        )
        print(f"Output: {session_dir.resolve()}")
        print("每个站位输入 OpenCV 板原点侧外框角坐标后，将 ChArUco 板放好并拍摄。")
        if window_created:
            print("预览窗口按 Enter/Space 或在终端按 Enter 拍摄。")
        else:
            print("终端模式：标定板放好后按 Enter 拍摄；输入 q 退出并保留已完成 JSON。")
        print("最后一张自动为 holdout。\n")

        for index in range(target):
            reference = prompt_global_coordinate(index + 1, target)
            status = "棋盘放置完成后按 Enter/Space；需要检测到足够 ChArUco 角点。"
            while True:
                if not window_created:
                    choice = input(
                        f"第 {index + 1}/{target} 站：标定板放好后按 Enter 拍摄"
                        "（输入 q 退出）："
                    ).strip()
                    if choice.lower() in {"q", "quit", "exit"}:
                        return
                    frame = source.read().image_bgr
                else:
                    frame = source.read().image_bgr
                    preview = make_preview(
                        frame,
                        len(records),
                        target,
                        focus,
                        status,
                        args.preview_scale,
                        reference,
                    )
                    cv2.imshow(WINDOW_NAME, preview)
                    command = preview_command()
                    if command == "quit":
                        return
                    if command is None:
                        continue
                    if command == "capture_fresh":
                        frame = source.read().image_bgr
                print(f"第 {index + 1}/{target} 站：正在检测 ChArUco 角点…", flush=True)
                detection = detect_charuco_board(
                    frame,
                    board,
                    minimum_corners=args.minimum_charuco_corners,
                    max_detection_scale=args.max_detection_scale,
                )
                if detection is None:
                    status = (
                        f"Rejected: fewer than {args.minimum_charuco_corners} "
                        "ChArUco corners; move board closer or improve light."
                    )
                    print(status)
                    continue
                stability_detections: list[CharucoDetection] = [detection]
                for _ in range(args.stability_frames - 1):
                    stability_frame = source.read().image_bgr
                    stability_detection = detect_charuco_board(
                        stability_frame,
                        board,
                        minimum_corners=args.minimum_charuco_corners,
                        max_detection_scale=args.max_detection_scale,
                    )
                    if stability_detection is None:
                        break
                    stability_detections.append(stability_detection)
                if len(stability_detections) != args.stability_frames:
                    status = "Rejected: ChArUco detection was not stable across frames."
                    print(status)
                    continue
                jitter_px = charuco_detection_jitter_px(
                    stability_detections,
                    minimum_common_corners=args.minimum_charuco_corners,
                )
                if jitter_px > args.maximum_corner_jitter_px:
                    status = (
                        f"Rejected: corner jitter {jitter_px:.2f}px exceeds "
                        f"{args.maximum_corner_jitter_px:.2f}px."
                    )
                    print(status)
                    continue
                sharpness = float(
                    cv2.Laplacian(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                        cv2.CV_64F,
                    ).var()
                )
                if sharpness < args.minimum_sharpness:
                    status = (
                        f"Rejected: sharpness {sharpness:.1f} is below "
                        f"{args.minimum_sharpness:.1f}."
                    )
                    print(status)
                    continue

                image_name = f"charuco_{index + 1:03d}.png"
                image_path = images_dir / image_name
                detected_path = detected_dir / image_name
                if not cv2.imwrite(str(image_path), frame):
                    raise OSError(f"Failed to write captured image {image_path}")
                detected_preview = frame.copy()
                if detection.marker_corners:
                    cv2.aruco.drawDetectedMarkers(
                        detected_preview,
                        [corners.astype(np.float32) for corners in detection.marker_corners],
                        detection.marker_ids.reshape(-1, 1).astype(np.int32),
                    )
                cv2.aruco.drawDetectedCornersCharuco(
                    detected_preview,
                    detection.charuco_corners.reshape(-1, 1, 2).astype("float32"),
                    detection.charuco_ids.reshape(-1, 1),
                )
                if not cv2.imwrite(str(detected_path), detected_preview):
                    raise OSError(f"Failed to write detection preview {detected_path}")

                records.append(
                    CapturedCharucoImage(
                        name=f"station_{index + 1:02d}",
                        image_path=image_path,
                        board_origin_outer_corner_global_mm=reference,
                        role=capture_role(index, target),
                        charuco_corner_count=len(detection.charuco_ids),
                        marker_count=len(detection.marker_ids),
                    )
                )
                save_json(
                    board_json_path,
                    build_charuco_calibration_document(
                        session_dir,
                        squares_x=args.squares_x,
                        squares_y=args.squares_y,
                        square_size_mm=args.square_size_mm,
                        marker_size_mm=args.marker_size_mm,
                        dictionary_name=args.dictionary,
                        minimum_charuco_corners=args.minimum_charuco_corners,
                        board_rotation_degrees=args.board_rotation_degrees,
                        long_margin_mm=long_margin_mm,
                        short_margin_mm=short_margin_mm,
                        images=records,
                    ),
                )
                print(
                    f"Saved {image_name}; role={records[-1].role}; "
                    f"charuco={len(detection.charuco_ids)}, "
                    f"markers={len(detection.marker_ids)}, "
                    f"scale={detection.detection_scale:.1f}, sharpness={sharpness:.1f}, "
                    f"jitter={jitter_px:.2f}px"
                )
                break

        print(f"\nFinished. Valid images saved: {len(records)}/{target}")
        print(f"Board JSON: {board_json_path}")
        print(f"Images:    {images_dir}")
        print(f"Overlays:  {detected_dir}")
    finally:
        try:
            source.stop()
        finally:
            if window_created:
                cv2.destroyWindow(WINDOW_NAME)


if __name__ == "__main__":
    main()
