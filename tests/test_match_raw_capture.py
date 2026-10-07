from __future__ import annotations

from queue import Empty, Queue
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock

import numpy as np
import pytest

from rescue_vision.app.cluster_breakup import CameraPerceptionPump
from rescue_vision.camera.frame import CameraFrame


@pytest.mark.parametrize("enabled", [False, True])
def test_match_raw_capture_flag_is_opt_in(monkeypatch, enabled) -> None:
    import sys
    from rescue_vision.app import match, match_runtime
    run = Mock()
    monkeypatch.setattr(match_runtime, "_run_hardware", run)
    args = ["match", "--config", "configs/runtime.match.yaml", "--supervised-physical-stop-ready",
            "--capture-dataset", "--capture-near-dataset"]
    if enabled:
        args.append("--capture-raw-dataset")
    monkeypatch.setattr(sys, "argv", args)
    match.main()
    assert run.call_args.kwargs["capture_raw_dataset"] is enabled
    assert run.call_args.kwargs["capture_dataset"] and run.call_args.kwargs["capture_near_dataset"]


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("processing_delay_s", [.3, .6])
def test_raw_slot_precedes_slow_prepare_and_retains_only_latest(retain, processing_delay_s) -> None:
    class Source:
        image_size = (8, 8)
        def __init__(self):
            self.frames = Queue()
            self.stopped = False
        def start(self):
            pass
        def read(self, timeout=1):
            try:
                return self.frames.get(timeout=timeout)
            except Empty:
                raise TimeoutError from None
        def stop(self):
            self.stopped = True

    source = Source()
    perception = Mock()
    entered, finished = Event(), Event()
    raw = CameraFrame(7, 1_000_000_000, np.ones((8, 8, 3), dtype=np.uint8),
                      {"image_coordinate_system": "raw_pixel"})

    def prepare(frame):
        entered.set()
        sleep(processing_delay_s)
        transformed = CameraFrame(frame.sequence, frame.timestamp_ns,
                                  np.zeros_like(frame.image_bgr), {"image_coordinate_system": "undistorted_pixel"})
        finished.set()
        return transformed

    pump = CameraPerceptionPump(source, prepare, perception, report_timing=False, retain_raw_frame=retain)
    pump.start()
    try:
        source.frames.put(raw)
        assert entered.wait(1)
        # 5 ms control polling consumes original pixels without waiting 300/600 ms.
        for _ in range(5):
            assert pump.latest_raw_frame() is (raw if retain else None)
            sleep(.005)
        assert not finished.is_set()
        assert finished.wait(1)
        deadline = monotonic()+1
        while perception.submit.call_count < 1 and monotonic() < deadline:
            sleep(.005)
        processed = perception.submit.call_args.args[0]
        assert processed.metadata["image_coordinate_system"] == "undistorted_pixel"
        assert processed.sequence == raw.sequence and processed.timestamp_ns == raw.timestamp_ns
        assert not np.array_equal(processed.image_bgr, raw.image_bgr)
        second = CameraFrame(8, 1_300_000_000, np.full((8, 8, 3), 2, dtype=np.uint8))
        source.frames.put(second)
        deadline = monotonic()+1
        while retain and pump.latest_raw_frame() is not second and monotonic() < deadline:
            sleep(.005)
        if retain:
            assert pump.latest_raw_frame() is second
    finally:
        pump.stop()
    assert source.stopped and pump.latest_raw_frame() is None
