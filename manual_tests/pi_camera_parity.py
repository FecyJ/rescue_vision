"""Record the Pi rpicam YUV420 path with the metadata written for each output."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import time

from rescue_vision.camera.csi import resolve_csi_camera_index
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.camera.recording import FrameRecorder
from rescue_vision.camera.rpicam_source import RpicamSource
from rescue_vision.config import load_runtime_config


def read_rpicam_metadata(path: Path) -> list[dict[str, str]]:
    """Read rpicam's txt format, which includes values such as rectangle text."""
    records = []
    current = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if current:
                records.append(current)
                current = {}
            continue
        key, separator, value = line.partition("=")
        if not separator or key in current:
            raise ValueError(f"{path}: invalid rpicam metadata line {line!r}")
        current[key] = value
    if current:
        records.append(current)
    return records


def convert_capture(
    source: RpicamSource, directory: Path, *, config_snapshot: dict, role: str, every: int,
) -> None:
    raw_path = directory / f"{role}.yuv"
    controls = read_rpicam_metadata(directory / f"{role}.metadata.txt")
    count, remainder = divmod(raw_path.stat().st_size, source.frame_size)
    if remainder or count != len(controls) or not count:
        raise ValueError(f"{raw_path}: {count} full frames, {remainder} extra bytes and "
                         f"{len(controls)} metadata records")
    timestamps = [int(row["SensorTimestamp"]) for row in controls]
    if any(first >= second for first, second in zip(timestamps, timestamps[1:])):
        raise ValueError(f"{role}: rpicam SensorTimestamp must increase in output order")

    # SensorTimestamp is CLOCK_BOOTTIME. Bracket it against the application
    # MONOTONIC clock on the capturing host before writing the recording.
    before = time.monotonic_ns()
    boottime = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    after = time.monotonic_ns()
    offset = (before + after) // 2 - boottime
    with raw_path.open("rb") as video, FrameRecorder(
        directory / role, image_size=source.image_size, session_tags={"camera_role": role},
        config_snapshot={**config_snapshot, "encoded_frames": count, "record_every_n_frames": every,
                         "monotonic_minus_boottime_ns": offset, "clock_bracket_ns": after - before},
    ) as recorder:
        for sequence in range(0, count, every):
            video.seek(sequence * source.frame_size)
            raw_frame = video.read(source.frame_size)
            control = controls[sequence]
            metadata = {
                "camera_backend": "rpicam_vid",
                "camera_index": source.camera_index,
                "image_coordinate_system": "raw_pixel",
                "yuv_stride_bytes": source.yuv_stride,
                "timestamp_source": "libcamera_sensor_timestamp_boottime_mapped_to_monotonic",
                "sensor_timestamp_ns": timestamps[sequence],
                "requested_exposure_time_us": source.exposure_time_us,
                "requested_lens_position": source.lens_position,
                "scaler_crop_libcamera": control.get("ScalerCrop"),
            }
            for key, name, cast in (
                ("ExposureTime", "exposure_time_us", int), ("FrameDuration", "frame_duration_us", int),
                ("AnalogueGain", "analogue_gain", float), ("DigitalGain", "digital_gain", float),
                ("LensPosition", "lens_position", float), ("ColourTemperature", "colour_temperature_k", int),
            ):
                metadata[name] = cast(control[key]) if key in control else None
            if "ColourGains" in control:
                red, blue = json.loads(control["ColourGains"])
                metadata.update(colour_gain_red=red, colour_gain_blue=blue)
            frame = CameraFrame(sequence, timestamps[sequence] + offset, source.decode_yuv420(raw_frame), metadata)
            if not recorder.record(frame, timeout=5):
                raise TimeoutError(f"{role}: could not queue frame {sequence} for PNG encoding")


def run_capture(args: argparse.Namespace) -> None:
    if args.frames < 1 or args.every < 1:
        raise ValueError(f"--frames and --every must be positive, got {args.frames} and {args.every}")
    config = load_runtime_config(args.config)
    cameras = {"main": config.camera, "near": config.near_camera}
    if any(camera is None or camera.backend != "rpicam_vid" for camera in cameras.values()):
        raise ValueError("Both camera and near_camera must use backend: rpicam_vid")
    args.output.mkdir(parents=True, exist_ok=False)
    config_bytes = args.config.read_bytes()
    (args.output / "runtime.yaml").write_bytes(config_bytes)
    for name, command in (
        ("version", ["rpicam-vid", "--version"]),
        ("cameras", ["rpicam-vid", "--list-cameras"]),
        ("packages", ["dpkg-query", "-W", "rpicam-apps*", "libcamera*", "libpisp*"]),
    ):
        with (args.output / f"{name}.txt").open("wb") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=10, check=name != "packages")

    sources = {}
    commands = {}
    for role, camera in cameras.items():
        source = RpicamSource(camera.image_size, camera.fps, camera.lens_position,
                              exposure_time_us=camera.exposure_time_us,
                              camera_index=resolve_csi_camera_index(camera.csi_port))
        sources[role] = source
        commands[role] = source.command(output=str(args.output / f"{role}.yuv")) + [
            "--frames", str(args.frames), "--verbose", "2", "--metadata-format", "txt",
            "--metadata", str(args.output / f"{role}.metadata.txt"),
        ]
    (args.output / "commands.json").write_text(json.dumps(commands, indent=2) + "\n", encoding="utf-8")

    with ExitStack() as stack:
        processes = {}
        try:
            for role, command in commands.items():
                log = stack.enter_context((args.output / f"{role}.log").open("wb"))
                processes[role] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + max(args.frames / camera.fps for camera in cameras.values()) + 15
            for role, process in processes.items():
                status = process.wait(timeout=max(0.0, deadline - time.monotonic()))
                if status != 0:
                    raise RuntimeError(f"{role}: rpicam-vid exited {status}. See {args.output / (role + '.log')}")
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

    tuning = {}
    for role, source in sources.items():
        log = (args.output / f"{role}.log").read_text(encoding="utf-8", errors="replace")
        for name in re.findall(r"Using tuning file (.+?\.json)", log):
            path = Path(name)
            if path.is_file():
                tuning[name] = sha256(path.read_bytes()).hexdigest()
        convert_capture(source, args.output, config_snapshot={
            "camera": asdict(cameras[role]), "runtime_sha256": sha256(config_bytes).hexdigest(),
            "command": commands[role],
        }, role=role, every=args.every)
    (args.output / "tuning_sha256.json").write_text(json.dumps(tuning, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Camera-only YAML using the Pi baseline")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the original streams and records")
    parser.add_argument("--frames", type=int, default=160, help="Requested output frames per camera")
    parser.add_argument("--every", type=int, default=10, help="Save every Nth BGR frame to the FrameRecorder session")
    args = parser.parse_args()
    run_capture(args)


if __name__ == "__main__":
    main()
