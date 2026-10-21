from __future__ import annotations

import json
from queue import Queue
from threading import Event
from time import monotonic, monotonic_ns, sleep
from types import SimpleNamespace

import numpy as np
import pytest

from rescue_vision.evaluation.match_perception_profile import (
    MatchPerceptionProfiler, ProfileWriter, _TimedBackendCalls, read_report, summarize_records,
)


def test_report_uses_arithmetic_mean_and_separates_startup_and_nested_stages() -> None:
    records = [
        {"event": "main", "phase": "match", "durations_ms": {"capture_to_result": value, "inference": 5}}
        for value in (10, 10, 100)
    ]
    records.append({"event": "main", "phase": "startup", "durations_ms": {"capture_to_result": 900}})
    records.append({"event": "writer_status", "dropped": 2})
    report = summarize_records(iter(records))
    stages = report["groups"]["match/main"]["stages"]
    assert stages["capture_to_result"]["mean_ms"] == 40
    assert stages["capture_to_result"]["p50_ms"] == 10
    assert stages["inference"]["mean_ms"] == 5
    assert report["groups"]["startup/main"]["records"] == 1
    assert report["dropped_records"] == 2


def test_writer_overflow_and_io_failure_remain_diagnostic(tmp_path) -> None:
    writer = ProfileWriter(tmp_path / "bounded.jsonl", capacity=1)
    writer.submit({"event": "queued"})
    writer.submit({"event": "discarded"})
    assert writer.dropped == 1
    with writer:
        pass
    rows = [json.loads(s) for s in writer.path.read_text().splitlines()]
    assert [r["event"] for r in rows] == ["queued", "writer_status"]
    assert rows[-1]["dropped"] == 1
    writer.error = "disk failure"
    writer.submit({"event": "discarded"})
    assert writer.dropped == 2


def test_backend_instrumentation_preserves_job_and_resource_calls() -> None:
    calls = []
    job = SimpleNamespace(wait=lambda timeout: calls.append(("wait", timeout)))
    target = SimpleNamespace(run_async=lambda args, callback: job,
                             release=lambda: calls.append(("release",)))
    profiler = MatchPerceptionProfiler(lambda record: None)
    profiler._local.stages = {"hailo_submit": 0.0, "hailo_completion_wait": 0.0}
    wrapped = _TimedBackendCalls(target, profiler, {"run_async": "hailo_submit"})
    wrapped.run_async([], None).wait(10000)
    wrapped.release()
    assert calls == [("wait", 10000), ("release",)]
    assert profiler._local.stages["hailo_completion_wait"] >= 0


def test_writer_reports_real_disk_failure_without_raising_from_producer(tmp_path) -> None:
    class BrokenFile:
        closed = False

        def write(self, text):
            raise OSError("disk full")

        def close(self):
            self.closed = True

    writer = ProfileWriter(tmp_path / "failed.jsonl")
    broken = BrokenFile()
    writer._file = broken
    writer.submit({"event": "test"})
    writer._stop.set()
    writer._run()
    assert "disk full" in writer.error
    assert broken.closed
    writer.submit({"event": "after_failure"})
    assert writer.dropped == 1


def test_writer_reports_buffer_flush_failure_on_close(tmp_path) -> None:
    class FlushFailure:
        def write(self, text):
            pass

        def close(self):
            raise OSError("flush failed")

    writer = ProfileWriter(tmp_path / "flush_failed.jsonl")
    writer._file = FlushFailure()
    writer._stop.set()
    writer._run()
    assert "flush failed" in writer.error


def test_instrumented_real_detector_preserves_blue_observation_and_measures_hsv() -> None:
    from rescue_vision.camera.frame import CameraFrame
    from rescue_vision.geometry.types import UndistortedPixel
    from rescue_vision.perception.detector import TargetPoseDetector
    from rescue_vision.perception.types import HsvColorClassifierConfig, HsvRange, ModelDetection, PoseKeypoint, UndistortedBoundingBox

    detection = ModelDetection(3, 0.9, UndistortedBoundingBox(1, 1, 12, 12), (
        PoseKeypoint(UndistortedPixel(5, 10), 0.9), PoseKeypoint(None, 0), PoseKeypoint(None, 0),
    ))
    backend = SimpleNamespace(infer=lambda image: [detection], close=lambda: None)
    colors = HsvColorClassifierConfig(
        green_supply=(HsvRange((35, 70, 71), (84, 255, 255)),),
        black_core=(HsvRange((0, 0, 0), (179, 255, 70)),),
        orange_injured=(HsvRange((0, 90, 80), (20, 255, 255)),),
        blue_danger=(HsvRange((85, 50, 71), (135, 255, 255)),),
        min_color_fraction=0.15, morphology_kernel_size=3,
        open_iterations=1, close_iterations=1, min_component_area_fraction=0.002,
    )
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    frame = CameraFrame(10, monotonic_ns(), image)
    rows = []
    profiler = MatchPerceptionProfiler(rows.append)
    with TargetPoseDetector(backend, detection_threshold=0.3, k0_threshold=0.3,
                            color_classifier=colors, max_observation_age_ms=10000) as detector:
        baseline = detector.detect_realtime(frame, image)
        with profiler.installed():
            result = detector.detect_realtime(frame, image)
    assert result.observations[0].target_class is baseline.observations[0].target_class
    assert np.array_equal(result.observations[0].color_segmentation.mask,
                          baseline.observations[0].color_segmentation.mask)
    assert rows[0]["blue_danger_count"] == 1
    assert rows[0]["durations_ms"]["target_hsv"] > 0
    assert rows[0]["durations_ms"]["target_mask_cleanup"] > 0


@pytest.mark.parametrize("stale", [False, True])
def test_async_measurement_preserves_timestamps_and_records_first_consumption_once(monkeypatch, stale) -> None:
    from rescue_vision.app import match, match_runtime, manual_capture
    from rescue_vision.camera.frame import CameraFrame
    from rescue_vision.camera.rpicam_source import RpicamSource
    from rescue_vision.perception.detector import RealtimeDetectionResult, TargetPoseDetector
    from rescue_vision.perception.timing import PerceptionTiming
    from rescue_vision.perception.visualization import PerceptionFrameRenderer

    entered, release = Event(), Event()
    records: Queue = Queue()
    captured = monotonic_ns()
    frame = CameraFrame(7, captured, np.zeros((8, 8, 3), dtype=np.uint8))
    captured_timing = []

    def fake_detect(detector, input_frame, image):
        started = monotonic_ns()
        entered.set()
        assert release.wait(1)
        inferred = monotonic_ns()
        timing = PerceptionTiming(input_frame.timestamp_ns, None, started, inferred, monotonic_ns())
        captured_timing.append(timing)
        return RealtimeDetectionResult(input_frame.sequence, (), None, timing,
                                       dropped_stale_age_ms=400 if stale else None)

    monkeypatch.setattr(TargetPoseDetector, "detect_realtime", fake_detect)
    monkeypatch.setattr(TargetPoseDetector, "close", lambda self: None)
    monkeypatch.setattr(RpicamSource, "read", lambda self, **kwargs: frame)
    monkeypatch.setattr(match_runtime, "_wait_for_start_request", lambda **kwargs: captured - 1)
    decision = object()
    monkeypatch.setattr(match.MatchSequence, "step", lambda self, timestamp_ns, **kwargs: decision)
    original_submit = PerceptionFrameRenderer.submit
    profiler = MatchPerceptionProfiler(records.put_nowait)
    with profiler.installed():
        match_runtime._wait_for_start_request()
        renderer = PerceptionFrameRenderer(lambda: TargetPoseDetector.__new__(TargetPoseDetector),
                                          render_enabled=False, report_timing=False)
        source = RpicamSource(image_size=(8, 8))
        pipeline = manual_capture.CameraPipeline(source, None, None, None)
        renderer.start()
        try:
            renderer.submit(pipeline.prepare(source.read()))
            assert entered.wait(1)
            release.set()  # No new frame is submitted while the async result returns.
            deadline = monotonic() + 1
            snapshot = None
            while monotonic() < deadline:
                snapshot = renderer.latest_snapshot()
                if snapshot is not None:
                    break
                sleep(0.005)
            assert snapshot is not None
            assert snapshot.capture_timestamp_ns == captured
            assert snapshot.result_timestamp_ns == captured_timing[0].result_timestamp_ns
            assert (snapshot.dropped_stale_age_ms is not None) is stale
            sequence = SimpleNamespace(state=SimpleNamespace(value="search_cluster"))
            for _ in range(3):
                assert match.MatchSequence.step(sequence, monotonic_ns(), perception=snapshot) is decision
        finally:
            release.set()
            renderer.stop()
    assert PerceptionFrameRenderer.submit is original_submit
    rows = list(records.queue)
    main = [r for r in rows if r["event"] == "main"]
    assert len(main) == 1
    assert len([r for r in rows if r["event"] == "control_first_seen"]) == 1
    durations = main[0]["durations_ms"]
    assert main[0]["phase"] == "match"
    assert main[0]["timestamps_ns"]["submit_ns"] == snapshot.timing.submitted_timestamp_ns
    assert durations["capture_to_result"] == pytest.approx(sum(durations[name] for name in (
        "capture_to_submit", "queue_wait", "inference", "postprocess",
    )))
    assert durations["capture_to_submit"] == pytest.approx(sum(durations[name] for name in (
        "capture_to_read_end", "read_to_prepare", "prepare", "prepare_to_submit",
    )))


def test_frame_association_is_bounded_and_keeps_newest() -> None:
    profiler = MatchPerceptionProfiler(lambda record: None)
    for index in range(600):
        profiler._remember((index, index), submit_ns=index)
    assert len(profiler._frames) == 256
    assert (0, 0) not in profiler._frames
    assert profiler._frames[(599, 599)]["submit_ns"] == 599


def test_saved_report_can_be_read_without_hardware(tmp_path) -> None:
    path = tmp_path / "profile.jsonl"
    with ProfileWriter(path) as writer:
        writer.submit({"event": "main", "phase": "match", "durations_ms": {"inference": 12}})
    assert writer.error is None
    assert read_report(path)["groups"]["match/main"]["stages"]["inference"]["mean_ms"] == 12
