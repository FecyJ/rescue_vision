"""Measure same-frame Jetson capture stages with the production perception workers."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
import ctypes
from dataclasses import replace
from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch

from rescue_vision.camera import jetson_argus
from rescue_vision.camera.build import build_camera_source
from rescue_vision.camera.jetson_source import JetsonSource
from rescue_vision.config import load_runtime_config
from rescue_vision.evaluation.match_perception_profile import ProfileWriter, read_report, summarize_records
from rescue_vision.evaluation.match_perception_replay import run_replay


PADS = (
    ("argus_out", "camera", "src"),
    ("vic_in", "converter", "sink"),
    ("vic_out", "converter", "src"),
    ("color_in", "videoconvert0", "sink"),
    ("color_out", "videoconvert0", "src"),
    ("appsink_in", "frames", "sink"),
)
STAGES = tuple(stage for stage, _, _ in PADS) + ("bgr_write",)
COUNTER_SOURCE = """
#include <stdint.h>
uint64_t read_counter(void) {
    uint64_t ticks;
    __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(ticks) :: "memory");
    return ticks;
}
uint64_t read_frequency(void) {
    uint64_t hz;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(hz));
    return hz;
}
"""


def probe_child(path: Path, capacity: int, args: list[str]) -> None:
    """Add nonblocking buffer probes to the unmodified Argus transport child."""
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    rows = {stage: deque(maxlen=capacity) for stage in STAGES}
    dropped = dict.fromkeys(rows, 0)

    def record(stage, pts, ts, capture_key):
        if len(rows[stage]) == capacity:
            dropped[stage] += 1
        rows[stage].append((pts, ts, capture_key))

    def stamp(_pad, info, stage):
        ts = monotonic_ns()
        buffer = info.get_buffer()
        capture_key = None
        if stage in ("argus_out", "appsink_in"):
            meta = buffer.get_custom_meta("RescueArgusCapture")
            if meta is not None:
                fields = meta.get_structure()
                capture_key = [fields.get_value(name) for name in ("argus_capture_id", "argus_frame_number")]
        record(stage, int(buffer.pts), ts, capture_key)
        return Gst.PadProbeReturn.OK

    parse = Gst.parse_launchv

    def parse_and_probe(elements):
        pipeline = parse(elements)
        for stage, element, pad_name in PADS:
            pipeline.get_by_name(element).get_static_pad(pad_name).add_probe(
                Gst.PadProbeType.BUFFER, stamp, stage
            )
        return pipeline

    @contextmanager
    def traced_output(fd, mode):
        # The transport writes length, JSON metadata, then one packed BGR
        # payload. Timestamp entry to that last write, after extract_dup.
        part = 0
        metadata = None
        with open(fd, mode) as output:
            def write(payload):
                nonlocal part, metadata
                if part == 1:
                    metadata = json.loads(payload)
                if part == 2:
                    ts = monotonic_ns()
                    written = output.write(payload)
                    record("bgr_write", metadata["gst_pts_ns"], ts,
                           [metadata["argus_capture_id"], metadata["argus_frame_number"]])
                else:
                    written = output.write(payload)
                part = (part + 1) % 3
                return written

            yield SimpleNamespace(write=write, flush=output.flush)

    with ExitStack() as stack:
        stack.enter_context(patch.object(Gst, "parse_launchv", parse_and_probe))
        stack.enter_context(patch.object(jetson_argus, "open", traced_output, create=True))
        stack.enter_context(patch.object(sys, "argv", [sys.argv[0], *args]))
        jetson_argus.main()
    with path.open("x") as output:
        json.dump({"pads": {name: list(data) for name, data in rows.items()}, "dropped": dropped}, output)


def counter_clock(output_dir: Path):
    library = output_dir / "read-counter.so"
    subprocess.run(
        ["cc", "-O2", "-shared", "-fPIC", "-x", "c", "-", "-o", str(library)],
        input=COUNTER_SOURCE, text=True, check=True,
    )
    counter = ctypes.CDLL(str(library))
    counter.read_counter.restype = counter.read_frequency.restype = ctypes.c_uint64
    frequency = counter.read_frequency()

    def bracket():
        start = monotonic_ns()
        counter_ns = counter.read_counter() * 1_000_000_000 // frequency
        end = monotonic_ns()
        return end - start, counter_ns - (start + end) // 2

    return bracket


def capture_stages(row: dict, pads: dict[str, dict[int, list]] | None) -> dict[str, float]:
    """Validate the PTS join against both capture IDs and the receiver's copy."""
    sof, eof, host = (row[f"{name}_ns"] for name in ("sof", "eof", "host"))
    stamps = {"sof": sof, "eof": eof}
    if pads is not None:
        pts = row["pts_ns"]
        points = {stage: pads[stage].get(pts) for stage in STAGES}
        if any(point is None for point in points.values()):
            missing = [stage for stage, point in points.items() if point is None]
            raise ValueError(f"PTS {pts} is missing probes {missing}")
        for stage in ("argus_out", "appsink_in", "bgr_write"):
            if points[stage][1] != row["capture_key"]:
                raise ValueError(f"PTS {pts} capture key mismatch at {stage}: {points[stage][1]!r}")
        stamps.update({stage: point[0] for stage, point in points.items()})
    stamps["host"] = host
    ordered = list(stamps.items())
    pairs = zip(ordered, ordered[1:])
    intervals = {}
    for (start, start_ns), (end, end_ns) in pairs:
        if end_ns < start_ns:
            raise ValueError(f"Out-of-order timestamps for sequence {row['sequence']}: {stamps}")
        intervals[f"{start}_to_{end}"] = (end_ns - start_ns) / 1e6
    intervals["sof_to_host"] = (host - sof) / 1e6
    intervals["eof_to_host"] = (host - eof) / 1e6
    if pads is not None:
        intervals["appsink_in_to_host"] = (host - stamps["appsink_in"]) / 1e6
    return intervals


def read_pads(path: Path) -> dict[str, dict[int, list]]:
    trace = json.loads(path.read_text())
    if any(trace["dropped"].values()):
        raise RuntimeError(f"Probe trace at {path} overflowed: {trace['dropped']}")
    indexed = {}
    for stage, rows in trace["pads"].items():
        timestamps = {}
        previous = -1
        for pts, timestamp, capture_key in rows:
            if pts == (1 << 64) - 1 or pts <= previous:
                raise ValueError(f"{path} {stage} PTS not strictly increasing: {pts} after {previous}")
            timestamps[pts] = [timestamp, capture_key]
            previous = pts
        indexed[stage] = timestamps
    return indexed


def summarize(output_dir: Path, baseline: bool) -> dict:
    with (output_dir / "perception.jsonl").open() as source:
        records = [json.loads(line) for line in source]
    # Use the same measurement window as the two perception workers.
    start = next(row["control_timestamp_ns"] for row in records if row["event"] == "control_poll")
    end = max(row["control_timestamp_ns"] for row in records if row["event"] == "control_poll")
    roles = ("main", "near")
    pads = {role: None if baseline else read_pads(output_dir / f"{role}_pads.json") for role in roles}
    samples = {
        (row["role"], row["sequence"], row["capture_timestamp_ns"]): row
        for row in records if row["event"] == "camera_sample"
    }
    with (output_dir / "capture_stages.jsonl").open("x") as log:
        for row in records:
            if row["event"] != "camera_sample" or not start <= row["capture_timestamp_ns"] <= end:
                continue
            stages = capture_stages(row, pads[row["role"]])
            log.write(json.dumps({
                **row, "event": f"{row['role']}_capture_stages",
                "phase": "match", "durations_ms": stages,
            }) + "\n")
    event_roles = {
        "main": "main", "control_first_seen": "main",
        "near": "near", "near_control_first_seen": "near",
    }
    perception = []
    for row in records:
        event = row["event"]
        if event == "camera_sample":
            continue
        if event in event_roles and row["phase"] == "match":
            key = (event_roles[event], row["frame_sequence"], row["capture_timestamp_ns"])
            sof = samples[key]["sof_ns"]
            durations = row["durations_ms"].copy()
            durations["sof_to_result"] = (row["result_timestamp_ns"] - sof) / 1e6
            submit_ns = row.get("timestamps_ns", {}).get("submit_ns")
            if submit_ns is not None:
                durations["sof_to_submit"] = (submit_ns - sof) / 1e6
            if "control_timestamp_ns" in row:
                durations["sof_to_first_seen"] = (row["control_timestamp_ns"] - sof) / 1e6
            row = {**row, "durations_ms": durations}
        perception.append(row)
    report = summarize_records(perception)
    for role in roles:
        if not report["replay_status"][f"{role}_result_seen"]:
            raise RuntimeError(f"Missing {role} perception results")
    if report["dropped_records"] != 0 or not report["writer_status_present"]:
        raise RuntimeError(f"Incomplete perception trace: {report['dropped_records']} drops")
    if error := report["replay_status"].get("near_capture_error") or report["replay_status"].get("near_detection_error"):
        raise RuntimeError(f"Near worker failed: {error}")
    report["capture"] = read_report(output_dir / "capture_stages.jsonl")["groups"]
    return report


def run(args: argparse.Namespace) -> dict:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True)
    config = load_runtime_config(args.config)
    roles = {}
    for role, settings in (("main", config.camera), ("near", config.near_camera)):
        if settings is None or settings.backend != "jetson":
            raise ValueError(f"{role} requires an Argus camera, got {settings!r}")
        source = build_camera_source(replace(settings, argus_metadata_plugin=args.metadata_plugin.resolve()))
        roles[source] = role
    main, near = roles
    bracket = counter_clock(output_dir)
    shutil.copyfile(args.config, output_dir / "runtime.snapshot.yaml")
    shutil.copyfile(args.near_profile, output_dir / "near.snapshot.yaml")
    command = JetsonSource._capture_command
    read = JetsonSource.read

    def capture_command(source, fd):
        original = command(source, fd)
        if args.baseline:
            return original
        capacity = int(source.fps * (args.seconds + 15))
        return [original[0], str(Path(__file__).resolve()), "_child",
                str(output_dir / f"{roles[source]}_pads.json"), str(capacity), *original[3:]]

    with ProfileWriter(output_dir / "perception.jsonl") as writer, ExitStack() as stack:
        @wraps(read)
        def read_with_clock(source, *positional, **keywords):
            frame = read(source, *positional, **keywords)
            width_ns, offset = min(bracket() for _ in range(5))
            metadata = frame.metadata
            writer.submit({
                "event": "camera_sample", "phase": "capture", "durations_ms": {}, "role": roles[source],
                "capture_timestamp_ns": frame.timestamp_ns, "sequence": frame.sequence,
                "host_ns": frame.timestamp_ns, "tsc_bracket_ns": width_ns, "tsc_offset_ns": offset,
                "sof_ns": metadata["sensor_sof_tsc_ns"] - offset,
                "eof_ns": metadata["sensor_eof_tsc_ns"] - offset,
                "pts_ns": metadata["gst_pts_ns"],
                "capture_key": [metadata["argus_capture_id"], metadata["argus_frame_number"]],
                "metadata": dict(metadata),
            })
            return frame

        writer.submit({"event": "replay_config", "settings": {
            "config": str(args.config), "near_profile": str(args.near_profile),
            "plugin": str(args.metadata_plugin), "plugin_sha256": sha256(args.metadata_plugin.read_bytes()).hexdigest(),
            "engine": str(config.tensorrt.engine_path), "undistort": config.match.full_frame_undistort_backend,
            "probes": not args.baseline, "seconds": args.seconds, "warmup_s": 2,
            "main_fps": main.fps, "near_fps": near.fps, "control_period_ms": 5,
            "render": False, "injected_delay_ms": 0, "argv": sys.argv,
        }})
        stack.enter_context(patch.object(JetsonSource, "read", read_with_clock))
        stack.enter_context(patch.object(JetsonSource, "_capture_command", capture_command))
        run_replay(config, main, near, writer.submit, near_profile=args.near_profile,
                   duration_s=args.seconds, warmup_s=2, control_period_ms=5)
    return summarize(output_dir, args.baseline)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.match.yaml"))
    parser.add_argument("--near-profile", type=Path, default=Path("configs/near_camera.white_board.yaml"))
    parser.add_argument("--metadata-plugin", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--baseline", action="store_true", help="Use the same transport without pad probes")
    args = parser.parse_args()
    if not args.metadata_plugin.is_file():
        parser.error(f"Metadata plugin does not exist: {args.metadata_plugin}")
    if not 0 < args.seconds <= 120:
        parser.error(f"--seconds must be greater than 0 and at most 120, got {args.seconds}")
    report = run(args)
    encoded = json.dumps(report, indent=2, ensure_ascii=False)
    (args.output_dir / "report.json").write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_child"]:
        probe_child(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
    else:
        main()
