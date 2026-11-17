"""Far-camera preview and image statistics, using an injected latest-frame source."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
from time import monotonic, monotonic_ns

import cv2
import numpy as np

from .frame import CameraFrame, FrameSource
from .recording import FrameRecorder
from .viewer import OpenCvFrameViewer


def frame_statistics(frame: CameraFrame) -> dict:
    """Image-domain statistics; received age is not exposure-to-output latency."""
    gray = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2GRAY)
    return {
        "sequence": frame.sequence,
        "frame_timestamp_ns": frame.timestamp_ns,
        "timestamp_source": frame.metadata.get("timestamp_source"),
        "received_age_ms": (monotonic_ns() - frame.timestamp_ns) / 1e6,
        "median_gray": float(np.median(gray)),
        "any_channel_clipped_pct": float(np.any(frame.image_bgr == 255, axis=2).mean() * 100),
        **{key: frame.metadata.get(key) for key in (
            "requested_exposure_time_us", "exposure_time_us", "analogue_gain", "digital_gain",
            "awb_gain_r", "awb_gain_g_even", "awb_gain_g_odd", "awb_gain_b", "awb_cct_k",
        )},
    }


def run_tuning_preview(
    source: FrameSource,
    session_dir: Path,
    *,
    headless: bool = False,
    duration_s: float | None = None,
    preview_width: int = 1280,
    record_interval_s: float | None = None,
    label: str = "far camera / raw_pixel",
) -> None:
    """Own camera, optional bounded PNG writer and GUI; close all on every exit."""
    counts = 0
    next_record_ns = 0
    with ExitStack() as stack:
        metrics = stack.enter_context((session_dir / "statistics.jsonl").open("w"))
        recorder = None
        if record_interval_s is not None:
            recorder = stack.enter_context(FrameRecorder(
                session_dir / "recording", image_size=source.image_size,
                config_snapshot={"preview_session": str(session_dir.resolve())},
                session_tags={"camera_role": "far", "image_coordinate_system": "raw_pixel"},
            ))
        # Register before start so a partially opened source is still closed.
        stack.callback(source.stop)
        source.start()
        viewer = None if headless else stack.enter_context(OpenCvFrameViewer(
            label, maximum_size=(preview_width, preview_width),
        ))
        started_s = last_received_s = next_report_s = monotonic()
        previous_report_s, previous_count = started_s, 0
        latest: CameraFrame | None = None
        status = "Waiting for first frame"
        while duration_s is None or monotonic() - started_s < duration_s:
            try:
                frame = source.read(timeout=0.05)
            except TimeoutError:
                if monotonic() - last_received_s > 3.0:
                    raise TimeoutError("远场相机超过 3 s 没有新帧")
            else:
                latest = frame
                counts += 1
                last_received_s = monotonic()
                if recorder is not None and frame.timestamp_ns >= next_record_ns:
                    recorder.record(frame)
                    next_record_ns = frame.timestamp_ns + round(record_interval_s * 1e9)
                if last_received_s >= next_report_s:
                    report = frame_statistics(frame)
                    report["fps_since_report"] = (None if previous_count == 0 else
                                                  (counts - previous_count) / (last_received_s - previous_report_s))
                    previous_report_s, previous_count = last_received_s, counts
                    next_report_s = last_received_s + 1.0
                    encoded = json.dumps(report, allow_nan=False)
                    metrics.write(encoded + "\n")
                    metrics.flush()
                    print(encoded, flush=True)
                    status = (f"seq={frame.sequence} Y={report['median_gray']:.0f} "
                              f"clip={report['any_channel_clipped_pct']:.2f}% "
                              f"exposure_us={report['exposure_time_us']} "
                              f"gain={report['analogue_gain']}/{report['digital_gain']}")
            if viewer is not None and latest is not None:
                # Measurements and recorded PNGs use the unmodified native frame.
                scale = min(1.0, preview_width / latest.image_bgr.shape[1])
                preview = cv2.resize(latest.image_bgr, None, fx=scale, fy=scale)
                cv2.putText(preview, status, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                if not viewer.show(preview, delay_ms=5):
                    break
        if counts == 0:
            raise RuntimeError(f"预览期间没有收到远场图像：duration_s={duration_s}")
    if recorder is not None:
        print(f"PNG written={recorder.written_frames} dropped={recorder.dropped_frames}", flush=True)
    print(f"远场预览结束：frames={counts} session={session_dir}", flush=True)
