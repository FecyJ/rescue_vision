#!/usr/bin/env python3
"""Capture raw chessboard images for intrinsics from a window or a terminal.

Board:
- 12 x 9 physical squares
- 11 x 8 internal corners

Window controls:
- Space / Enter: capture and validate one image
- Q / Esc: quit
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import select
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rescue_vision.camera.build import build_camera_source
from rescue_vision.camera.frame import FrameSource
from rescue_vision.camera.picamera2_source import Picamera2Source
from rescue_vision.config import CameraConfig, load_runtime_config


CALIBRATION_DIR = Path(__file__).resolve().parent
CAPTURES_DIR = CALIBRATION_DIR / "calibration_captures"

IMAGE_SIZE = (2304, 1296)  # (width, height)
PATTERN_SIZE = (11, 8)      # internal corners
WINDOW_NAME = "Chessboard Calibration Capture"
# GTK waitKeyEx can return X11 Return and KP_Enter keysyms.
CAPTURE_KEYS = {32, 10, 13, 0xFF0D, 0xFF8D}
DETECTION_TIMEOUT_S = 6.0

CHESSBOARD_FLAGS = (
    cv2.CALIB_CB_NORMALIZE_IMAGE
    | cv2.CALIB_CB_EXHAUSTIVE
    | cv2.CALIB_CB_ACCURACY
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture chessboard images using the runtime main camera."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/runtime.match.yaml"),
        help="Runtime YAML with main camera settings.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CAPTURES_DIR,
        help="Root output directory.",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=50,
        help="Target number of valid images.",
    )
    parser.add_argument(
        "--terminal",
        action="store_true",
        help="Capture with Enter in the terminal without opening a preview window.",
    )
    parser.add_argument(
        "--lens-position",
        type=float,
        default=None,
        help=(
            "Override the fixed Raspberry Pi LensPosition in diopters. "
            "Jetson uses camera.focus_position from the runtime YAML."
        ),
    )
    parser.add_argument(
        "--preview-scale",
        type=float,
        default=0.5,
        help="Preview window scale relative to 2304x1296, default: 0.5.",
    )
    parser.add_argument(
        "--max-detection-scale",
        type=float,
        default=2.0,
        help=(
            "Maximum temporary image enlargement used when the board is "
            "small in the frame; default: 2.0."
        ),
    )
    parser.add_argument(
        "--detection-timeout-s", type=float, default=DETECTION_TIMEOUT_S,
        help="Maximum wait for a frame's corner detection, in seconds.",
    )
    args = parser.parse_args()
    if args.target < 1:
        parser.error(f"--target must be positive, got {args.target}")
    if not np.isfinite(args.preview_scale) or args.preview_scale <= 0:
        parser.error(f"--preview-scale must be positive and finite, got {args.preview_scale}")
    if not np.isfinite(args.detection_timeout_s) or args.detection_timeout_s <= 0:
        parser.error(f"--detection-timeout-s must be positive and finite, got {args.detection_timeout_s}")
    return args


def create_session_directory(root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    session_dir = root / f"chessboard_2304x1296_{stamp}"
    (session_dir / "images").mkdir(parents=True)
    (session_dir / "detected").mkdir()
    return session_dir


def lock_focus(camera: Any, requested_position: float | None) -> float:
    """Choose one focus position, then keep the camera in manual focus."""
    from libcamera import controls
    if requested_position is None:
        print("\nPlace the chessboard near the main working distance.")
        input("Press Enter to run autofocus once...")

        success = camera.autofocus_cycle()
        lens_position = float(camera.capture_metadata()["LensPosition"])

        print(f"Autofocus success: {success}")
        print(f"Autofocus LensPosition: {lens_position:.4f}")
    else:
        lens_position = requested_position

    camera.set_controls(
        {
            "AfMode": controls.AfModeEnum.Manual,
            "LensPosition": lens_position,
        }
    )
    time.sleep(0.3)

    actual = float(camera.capture_metadata()["LensPosition"])
    print(f"Locked LensPosition: {actual:.4f}\n")
    return actual


def _detection_scales(max_scale: float) -> tuple[float, ...]:
    if not np.isfinite(max_scale) or max_scale < 1.0 or max_scale > 4.0:
        raise ValueError(
            f"max_detection_scale must be in [1.0, 4.0], got {max_scale!r}."
        )
    candidates = [1.0, 1.5, 2.0, 3.0, max_scale]
    return tuple(
        sorted(
            {
                round(float(scale), 6)
                for scale in candidates
                if scale <= max_scale
            }
        )
    )


def _scaled_gray(gray: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return gray
    return cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )


def _normalize_detected_corners(
    corners: np.ndarray | None,
    scale: float,
) -> np.ndarray | None:
    if corners is None:
        return None
    values = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if len(values) != PATTERN_SIZE[0] * PATTERN_SIZE[1]:
        return None
    if scale != 1.0:
        values /= scale
    if not np.all(np.isfinite(values)):
        return None
    return values.reshape(-1, 1, 2).astype(np.float32)


def _find_full_pattern(
    gray: np.ndarray,
    *,
    scale: float,
    flags: int,
) -> np.ndarray | None:
    found, corners = cv2.findChessboardCornersSB(
        _scaled_gray(gray, scale),
        PATTERN_SIZE,
        flags=flags,
    )
    if not found:
        return None
    return _normalize_detected_corners(corners, scale)


def _find_larger_pattern(
    gray: np.ndarray,
    *,
    scale: float,
) -> np.ndarray | None:
    """Use SB's larger-pattern mode to recover a full board at small scale.

    A smaller requested pattern lets OpenCV search an oversized board.  We
    accept the result only when all 11x8 physical internal corners are
    returned; accepting an arbitrary partial lattice would lose its absolute
    row/column offset and could produce a plausible but wrong extrinsic pose.
    """

    larger_flags = CHESSBOARD_FLAGS | cv2.CALIB_CB_LARGER
    detection_gray = _scaled_gray(gray, scale)
    for requested_pattern in ((7, 5), (5, 4), (3, 3)):
        if hasattr(cv2, "findChessboardCornersSBWithMeta"):
            found, corners, _meta = cv2.findChessboardCornersSBWithMeta(
                detection_gray,
                requested_pattern,
                flags=larger_flags,
            )
        else:
            found, corners = cv2.findChessboardCornersSB(
                detection_gray,
                requested_pattern,
                flags=larger_flags,
            )
        if not found:
            continue
        normalized = _normalize_detected_corners(corners, scale)
        if normalized is not None:
            return normalized
    return None


def _find_legacy_pattern(
    gray: np.ndarray,
    *,
    scale: float,
) -> np.ndarray | None:
    detection_gray = _scaled_gray(gray, scale)
    found, corners = cv2.findChessboardCorners(
        detection_gray,
        PATTERN_SIZE,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    normalized = _normalize_detected_corners(corners, scale) if found else None
    if normalized is None:
        return None
    refined_gray = detection_gray
    refined = cv2.cornerSubPix(
        refined_gray,
        normalized * scale,
        winSize=(5, 5),
        zeroZone=(-1, -1),
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.01,
        ),
    )
    return _normalize_detected_corners(refined, scale)


def detect_chessboard(frame_bgr, *, max_detection_scale: float = 2.0):
    """Detect the complete 11x8 board, using safe small-board fallbacks.

    The primary detector is unchanged.  If a distant board is too small for
    the original pass, the same full pattern is retried on 1.5x/2x images,
    then OpenCV's ``CALIB_CB_LARGER`` and legacy adaptive-threshold detector
    are tried.  Every accepted result still contains all 88 corners.
    """

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    scales = _detection_scales(max_detection_scale)

    corners = _find_full_pattern(
        gray,
        scale=1.0,
        flags=CHESSBOARD_FLAGS,
    )
    if corners is not None:
        return True, corners, sharpness

    for scale in scales[1:]:
        corners = _find_full_pattern(
            gray,
            scale=scale,
            flags=CHESSBOARD_FLAGS,
        )
        if corners is not None:
            return True, corners, sharpness

    for scale in scales:
        corners = _find_larger_pattern(gray, scale=scale)
        if corners is not None:
            return True, corners, sharpness

    for scale in scales:
        corners = _find_legacy_pattern(gray, scale=scale)
        if corners is not None:
            return True, corners, sharpness

    return False, None, sharpness


def make_preview(
    frame: np.ndarray,
    saved_count: int,
    target: int,
    focus_label: str,
    status: str,
    preview_scale: float,
) -> np.ndarray:
    preview = frame.copy()

    lines = [
        f"Saved: {saved_count}/{target}",
        focus_label,
        "Space/Enter: capture    Q/Esc: quit",
        status,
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


def preview_command() -> str | None:
    key = cv2.waitKeyEx(1)
    if key in (ord("q"), ord("Q"), 27):
        return "quit"
    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        if line.strip().lower() == "q":
            return "quit"
        if line and not line.strip():
            return "capture_fresh"
    return "capture" if key in CAPTURE_KEYS else None


def _detect_in_worker(image: np.ndarray, max_scale: float, sender: Connection) -> None:
    # The parent owns Ctrl+C and releases both camera and worker in order.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(2)
    with sender:
        sender.send(detect_chessboard(image, max_detection_scale=max_scale))


def check_corners(
    image: np.ndarray,
    *,
    max_detection_scale: float,
    timeout_s: float,
    quit_requested: Callable[[], bool] | None,
) -> tuple[bool, np.ndarray | None, float]:
    """Run the native OpenCV search outside the UI process so it can be stopped."""
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    with receiver, sender:
        worker = context.Process(
            target=_detect_in_worker,
            args=(image, max_detection_scale, sender),
        )
        deadline_s = time.monotonic() + timeout_s
        worker.start()
        sender.close()
        try:
            while True:
                remaining_s = deadline_s - time.monotonic()
                if remaining_s <= 0:
                    raise TimeoutError
                if receiver.poll(min(.025, remaining_s)):
                    return receiver.recv()
                if quit_requested is not None and quit_requested():
                    raise KeyboardInterrupt
        finally:
            worker.join(.1)
            if worker.is_alive():
                worker.terminate()
                worker.join(.25)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
            worker.close()


def save_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def capture_images(
    source: FrameSource,
    session_dir: Path,
    *,
    settings: CameraConfig,
    config_path: Path,
    target: int,
    preview_scale: float,
    max_detection_scale: float,
    detection_timeout_s: float,
    terminal: bool,
) -> int:
    images_dir = session_dir / "images"
    detected_dir = session_dir / "detected"
    records_path = session_dir / "images.jsonl"

    try:
        source.start()
        print("Waiting for exposure and white balance to settle...")
        time.sleep(2.0)
        first_frame = source.read()
        lens_position = first_frame.metadata.get("lens_position")
        focus_position = first_frame.metadata.get("focus_position")
        binding = (
            source.calibration_binding()
            if isinstance(source, Picamera2Source)
            else {}
        )
        if focus_position is not None:
            focus_label = f"Focus DAC: {focus_position}"
        elif lens_position is not None:
            focus_label = f"LensPosition: {lens_position}"
        else:
            focus_label = "Focus readback unavailable"

        session_info = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "runtime_config": str(config_path.resolve()),
            "camera_backend": settings.backend,
            "sensor_id": first_frame.metadata.get("sensor_id"),
            "sensor_mode": first_frame.metadata.get("sensor_mode"),
            "rotation_deg": settings.rotation_deg,
            "image_size": list(source.image_size),
            "image_coordinate_system": "raw_pixel",
            "pixel_format": "BGR",
            "pattern_size_internal_corners": list(PATTERN_SIZE),
            "physical_square_count": [12, 9],
            "focus_position": focus_position,
            "focus_source": first_frame.metadata.get("focus_source"),
            "lens_position": lens_position,
            "camera_model": None,
            "sensor_pixel_array_size": None,
            "scaler_crop": first_frame.metadata.get("scaler_crop"),
            **binding,
            "target_valid_images": target,
            "preview_scale": preview_scale,
        }
        save_json(session_dir / "session.json", session_info)

        if terminal:
            print(f"Terminal capture ({focus_label}). Enter: capture. q or Ctrl+C: quit.")
        else:
            print("Preview window: Space / Enter to capture, Q / Esc to quit.")
            if sys.stdin.isatty():
                print("In this terminal, press Enter to capture or type q and press Enter to quit.")
        print(f"Output: {session_dir.resolve()}\n")

        saved_count = 0
        attempt_count = 0
        status = "Move and tilt the board before each capture."
        quit_requested = None if terminal else lambda: preview_command() == "quit"

        while saved_count < target:
            requested_ns = None
            if terminal:
                try:
                    choice = input(
                        f"[{saved_count}/{target}] Hold the board still and press Enter (q to quit): "
                    ).strip().lower()
                except EOFError:
                    break
                if choice == "q":
                    break
                if choice:
                    continue
                requested_ns = time.monotonic_ns()
            else:
                frame = source.read()
                preview = make_preview(
                    frame.image_bgr,
                    saved_count,
                    target,
                    focus_label,
                    status,
                    preview_scale,
                )
                cv2.imshow(WINDOW_NAME, preview)
                command = preview_command()
                if command == "quit":
                    break
                if command is None:
                    continue
                if command == "capture_fresh":
                    requested_ns = time.monotonic_ns()

            if requested_ns is not None:
                frame = source.read()
                while frame.timestamp_ns < requested_ns:
                    frame = source.read()

            attempt_count += 1
            image = frame.image_bgr
            status = f"Checking frame {frame.sequence} for all 88 corners..."
            print(status, flush=True)
            if not terminal:
                cv2.imshow(WINDOW_NAME, make_preview(
                    image, saved_count, target, focus_label, status, preview_scale,
                ))
            try:
                found, corners, sharpness = check_corners(
                    image, max_detection_scale=max_detection_scale,
                    timeout_s=detection_timeout_s, quit_requested=quit_requested,
                )
            except TimeoutError:
                status = f"Frame {frame.sequence} timed out after {detection_timeout_s:g} s. Reposition and retry."
                print(status, flush=True)
                continue
            except KeyboardInterrupt:
                break

            if not found:
                status = (
                    "Rejected: full 11x8 corners not detected; "
                    f"sharpness={sharpness:.1f}"
                )
                print(status)
                continue

            filename = f"chessboard_{saved_count:03d}.png"
            image_path = images_dir / filename
            preview_path = detected_dir / filename

            detected_preview = image.copy()
            cv2.drawChessboardCorners(
                detected_preview,
                PATTERN_SIZE,
                corners,
                True,
            )
            if not cv2.imwrite(str(preview_path), detected_preview):
                raise OSError(f"Failed to write chessboard overlay: {preview_path}")
            if not cv2.imwrite(str(image_path), image):
                raise OSError(f"Failed to write chessboard image: {image_path}")

            record = {
                **frame.metadata,
                "index": saved_count,
                "attempt": attempt_count,
                "filename": filename,
                "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                "sequence": frame.sequence,
                "timestamp_ns": frame.timestamp_ns,
                "sharpness_laplacian_variance": sharpness,
            }

            with records_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

            saved_count += 1
            status = f"Saved {filename}; sharpness={sharpness:.1f}"
            print(
                f"{status}, exposure={record.get('exposure_time_us')} us, "
                f"gain={record.get('analogue_gain')}"
            )

        print(f"\nFinished. Valid images saved: {saved_count}")
        print(f"Images:   {images_dir.resolve()}")
        print(f"Overlays: {detected_dir.resolve()}")
        print(f"Metadata: {records_path.resolve()}")
        return saved_count

    finally:
        source.stop()


def main() -> None:
    args = parse_args()
    _detection_scales(args.max_detection_scale)
    settings = load_runtime_config(args.config).camera
    if settings.image_size != IMAGE_SIZE:
        raise ValueError(f"Intrinsics capture requires {IMAGE_SIZE}, got {settings.image_size}")
    if settings.backend == "jetson":
        if args.lens_position is not None or settings.focus_position is None:
            raise ValueError(
                "Jetson capture requires a fixed camera.focus_position in the runtime YAML "
                f"and no --lens-position, got {settings.focus_position=} and {args.lens_position=}"
            )
    else:
        if args.lens_position is not None:
            settings = replace(settings, lens_position=args.lens_position)
        if settings.lens_position is None:
            raise ValueError("Pi capture requires a fixed LensPosition, got None")
    source = build_camera_source(settings)
    if not args.terminal:
        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        except cv2.error as error:
            display = os.environ.get("DISPLAY")
            wayland_display = os.environ.get("WAYLAND_DISPLAY")
            raise SystemExit(
                f"Cannot open the chessboard preview ({error.err or error}). "
                f"DISPLAY={display!r}, WAYLAND_DISPLAY={wayland_display!r}. "
                "Run from a desktop or VNC terminal, or supply that desktop's "
                "DISPLAY and XAUTHORITY."
            ) from None

    try:
        capture_images(
            source,
            create_session_directory(args.output),
            settings=settings,
            config_path=args.config,
            target=args.target,
            preview_scale=args.preview_scale,
            max_detection_scale=args.max_detection_scale,
            detection_timeout_s=args.detection_timeout_s,
            terminal=args.terminal,
        )
    except KeyboardInterrupt:
        pass
    finally:
        if not args.terminal:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
