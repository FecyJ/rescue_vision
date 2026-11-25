from __future__ import annotations

from queue import Empty, Queue
from dataclasses import replace
from pathlib import Path
from threading import Event
import time
from unittest.mock import Mock

import numpy as np
import pytest

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.data.near_camera_capture import NearCameraCapture


def wait_until(predicate):
    deadline = time.monotonic() + 2
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert predicate()


class Source:
    image_size = (32, 24)

    def __init__(self, *, failure=None):
        self.frames = Queue()
        self.started = Event()
        self.stopped = Event()
        self.failure = failure

    def start(self):
        self.started.set()
        if self.failure == 'start':
            raise OSError('camera start failed')

    def read(self, timeout=1.0):
        if self.failure == 'read':
            raise OSError('camera read failed')
        try:
            return self.frames.get(timeout=timeout)
        except Empty:
            raise TimeoutError from None

    def stop(self):
        self.stopped.set()


def frame(ms, sequence):
    return CameraFrame(sequence, ms * 1_000_000, np.full((24, 32, 3), sequence, dtype=np.uint8))


def test_latest_raw_frame_and_enter_gate_without_blocking_control():
    source = Source()
    dataset = Mock(worker_error=None)
    capture = NearCameraCapture(source, dataset)
    capture.start()
    try:
        assert source.started.wait(1)
        before_start = frame(900, 1)
        source.frames.put(before_start)
        wait_until(lambda: capture._latest is before_start)
        capture.poll(started_timestamp_ns=1_000_000_000)
        dataset.submit.assert_not_called()
        # 300 ms frame interval, 5 ms control polling, no inference dependency.
        for i, ms in enumerate((1200, 1500, 1800), start=2):
            latest = frame(ms, i)
            source.frames.put(latest)
            wait_until(lambda: capture._latest is latest)
        for _ in range(5):
            capture.poll(started_timestamp_ns=1_000_000_000)
            time.sleep(0.005)
        assert all(call.args == (latest,) for call in dataset.submit.call_args_list)
        assert capture.worker_error is None
    finally:
        capture.stop()
    assert source.stopped.is_set()
    assert not capture._thread.is_alive()
    assert capture._latest is None
    dataset.start.assert_called_once()
    dataset.stop.assert_called_once()


@pytest.mark.parametrize('failure', ['start', 'read'])
def test_camera_failure_is_reported_and_releases_source(failure):
    source = Source(failure=failure)
    dataset = Mock(worker_error=None)
    capture = NearCameraCapture(source, dataset)
    capture.start()
    try:
        wait_until(lambda: capture.worker_error is not None)
        capture.poll(started_timestamp_ns=0)
        dataset.submit.assert_not_called()
        assert f'camera {failure} failed' in capture.worker_error
    finally:
        capture.stop()
    assert source.stopped.is_set()
    dataset.stop.assert_called_once()


def test_writer_failure_remains_visible():
    source = Source()
    dataset = Mock(worker_error='disk full')
    capture = NearCameraCapture(source, dataset)
    capture.start()
    try:
        assert capture.worker_error == 'disk full'
    finally:
        capture.stop()


def test_near_stream_reopens_after_read_failure_and_keeps_frame_order():
    class RestartingSource(Source):
        starts = 0
        stops = 0
        resume = Event()

        def start(self):
            self.starts += 1
            if self.starts == 2 and not self.resume.wait(2):
                raise TimeoutError("test did not release reopen")

        def read(self, timeout=1.0):
            item = super().read(timeout)
            if isinstance(item, OSError):
                raise item
            return item

        def stop(self):
            self.stops += 1

    source = RestartingSource()
    dataset = Mock(worker_error=None)
    capture = NearCameraCapture(source, dataset)
    capture.start()
    try:
        original = frame(1000, 118)
        source.frames.put(original)
        wait_until(lambda: capture.latest_frame() is original)
        source.frames.put(frame(1200, 119))
        wait_until(lambda: capture.latest_frame().timestamp_ns == 1_200_000_000)
        assert source.starts == 1
        source.frames.put(OSError("capture process exited"))
        wait_until(lambda: source.starts == 2)
        assert "capture process exited" in capture.worker_error
        assert source.stops == 1
        assert capture.latest_frame() is None
        capture.poll(started_timestamp_ns=0)
        dataset.submit.assert_not_called()

        source.frames.put(frame(1800, 0))
        source.resume.set()
        wait_until(lambda: capture.latest_frame() is not None)
        resumed = capture.latest_frame()
        assert resumed.timestamp_ns == 1_800_000_000
        assert resumed.sequence == 120
        assert capture.worker_error is None
        capture.poll(started_timestamp_ns=0)
        dataset.submit.assert_called_once_with(resumed)
    finally:
        source.resume.set()
        capture.stop()
    assert source.stops == 2


@pytest.mark.parametrize('option', ['capture_near_dataset', 'near_preview'])
def test_missing_near_camera_is_rejected_before_opening_hardware(monkeypatch, option):
    from rescue_vision.app import match_runtime
    from rescue_vision import config as config_module

    config = replace(config_module.load_runtime_config('configs/runtime.match.yaml'), near_camera=None)
    monkeypatch.setattr(config_module, 'load_runtime_config', lambda path: config)
    channel = Mock()
    monkeypatch.setattr(type(config.uart), 'build_channel', channel)
    with pytest.raises(RuntimeError, match=f"--{option.replace('_', '-')} requires YAML near_camera"):
        match_runtime._run_hardware(Path('configs/runtime.match.yaml'), supervised_stop_ready=True,
                                    **{option: True}, log_dir=None)
    channel.assert_not_called()


def test_preview_only_source_does_not_require_writer_and_preserves_raw_frame():
    source = Source()
    capture = NearCameraCapture(source)
    capture.start()
    try:
        assert source.started.wait(1)
        raw = frame(100, 3)
        source.frames.put(raw)
        wait_until(lambda: capture.latest_frame() is raw)
        capture.poll(started_timestamp_ns=0)
        assert capture.dataset is None
        assert capture.worker_error is None
        assert not capture.latest_frame().image_bgr.flags.writeable
    finally:
        capture.stop()
    assert source.stopped.is_set() and capture.latest_frame() is None


@pytest.mark.parametrize('poll_ms,frame_interval_ms', [(5, 250), (10, 400)])
@pytest.mark.parametrize('telemetry', ['missing', 'moving', 'invalid'])
def test_two_second_raw_capture_deduplicates_without_motion_gate(
    tmp_path, poll_ms, frame_interval_ms, telemetry,
):
    from rescue_vision.data.match_capture import MatchCaptureConfig, MatchDatasetCapture
    from rescue_vision.motion.protocol import SensorFlags
    from test_match_capture import CALIBRATION, odometry

    dataset = MatchDatasetCapture(
        MatchCaptureConfig(output_dir=tmp_path/'near', frequency_hz=0.5),
        CALIBRATION, keypoint_threshold=0.5, filter_motion=False,
    )
    capture = NearCameraCapture(Source(), dataset)
    dataset.start()
    expected = []
    try:
        capture._latest = frame(900, 1)
        capture.poll(started_timestamp_ns=1_000_000_000)
        assert dataset._queue.empty()
        # Simulated independent control and acquisition clocks; no inference needed.
        for ms in range(1000, 5000, poll_ms):
            if (ms - 1000) % frame_interval_ms == 0:
                sequence = 2 + (ms - 1000) // frame_interval_ms
                capture._latest = frame(ms, sequence)
                if ms in (1000, 3000):
                    expected.append(f'{sequence:08d}_{ms * 1_000_000}.jpg')
            if telemetry != 'missing':
                sample = odometry(ms, count=ms * 2, angular=5.0)
                if telemetry == 'invalid':
                    sample = replace(sample, sensor_flags=SensorFlags(0))
                dataset.observe_motion(sample)
            capture.poll(started_timestamp_ns=1_000_000_000)
        # Old frames and repeated reads cannot trigger another write.
        capture._latest = frame(1000, 100)
        capture.poll(started_timestamp_ns=1_000_000_000)
    finally:
        capture.stop()
    assert dataset.worker_error is None
    assert dataset.written == 2
    assert dataset.motion_skipped == dataset.dropped == 0
    assert sorted(path.name for path in dataset.output_dir.iterdir()) == expected
