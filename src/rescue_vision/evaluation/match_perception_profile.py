"""Optional wall-clock instrumentation of the existing match, with offline means.

Only the diagnostic launcher installs the wrappers. No hardware is opened here.
Nested stages are inclusive and must not be added to their parent durations.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, ExitStack
from functools import wraps
import json
from math import fsum
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, local, Thread
from time import monotonic_ns
from typing import Any
from unittest.mock import patch


class ProfileWriter:
    """Bounded background JSONL writer; diagnostics never wait for disk I/O."""

    def __init__(self, path: Path, *, capacity: int = 1024) -> None:
        self.path = path
        self._queue: Queue[dict[str, Any]] = Queue(capacity)
        self._stop = Event()
        self._thread: Thread | None = None
        self.dropped = 0
        self.error: str | None = None

    def __enter__(self) -> ProfileWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Opening exclusively also catches path/permission errors before match.
        self._file = self.path.open("x", encoding="utf-8")
        self._thread = Thread(target=self._run, name="match-profile-writer", daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._file.close()
            raise
        return self

    def submit(self, record: dict[str, Any]) -> None:
        if self.error is not None:
            self.dropped += 1
            return
        try:
            self._queue.put_nowait(record)
        except Full:
            self.dropped += 1

    def _run(self) -> None:
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    record = self._queue.get(timeout=0.05)
                except Empty:
                    continue
                self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            self._file.write(json.dumps({"event": "writer_status", "dropped": self.dropped}) + "\n")
        except Exception as exc:
            self.error = repr(exc)
        finally:
            try:
                self._file.close()
            except Exception as exc:
                self.error = repr(exc)

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        assert self._thread is not None
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            self.error = "profile writer did not stop within 5 s"


def summarize_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Compute true arithmetic means from per-frame samples, separated by phase."""
    samples: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    counts: dict[str, int] = defaultdict(int)
    dropped = 0
    writer_status_present = False
    for record in records:
        if record["event"] == "writer_status":
            writer_status_present = True
            dropped += record["dropped"]
            continue
        group = f"{record['phase']}/{record['event']}"
        counts[group] += 1
        for name, value in record["durations_ms"].items():
            samples[group][name].append(value)
    groups = {}
    for group, stages in sorted(samples.items()):
        metrics = {}
        for name, values in sorted(stages.items()):
            ordered = sorted(values)
            metrics[name] = {
                "samples": len(values), "mean_ms": fsum(values) / len(values),
                "p50_ms": ordered[(len(values) - 1) * 50 // 100],
                "p95_ms": ordered[(len(values) - 1) * 95 // 100],
                "max_ms": ordered[-1],
            }
        groups[group] = {"records": counts[group], "stages": metrics}
    return {"dropped_records": dropped if writer_status_present else None,
            "writer_status_present": writer_status_present, "groups": groups}


def read_report(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        return summarize_records(json.loads(line) for line in source if line.strip())


class MatchPerceptionProfiler:
    """Scoped measurement wrappers; retain at most 256 pending main frames."""

    def __init__(self, emit: Callable[[dict[str, Any]], None]) -> None:
        self.emit = emit
        self._local = local()
        self._frames: OrderedDict[tuple[int, int], dict[str, int]] = OrderedDict()
        self._lock = Lock()
        self.started_ns: int | None = None
        self._consumed_key: tuple[int, int] | None = None

    def _remember(self, key: tuple[int, int], **timestamps: int) -> None:
        with self._lock:
            self._frames.setdefault(key, {}).update(timestamps)
            while len(self._frames) > 256:
                self._frames.popitem(last=False)

    def _emit(self, event: str, capture_ns: int, durations: dict[str, float], **details: Any) -> None:
        self.emit({
            "event": event,
            "phase": "match" if self.started_ns is not None and capture_ns >= self.started_ns else "startup",
            "capture_timestamp_ns": capture_ns, "durations_ms": durations, **details,
        })

    def timed(self, function: Callable[..., Any], name: str) -> Callable[..., Any]:
        @wraps(function)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            stages = getattr(self._local, "stages", None)
            if stages is None:
                return function(*args, **kwargs)
            start = monotonic_ns()
            try:
                return function(*args, **kwargs)
            finally:
                stages[name] += (monotonic_ns() - start) / 1e6
        return wrapped

    @contextmanager
    def installed(self) -> Iterator[None]:
        # Lazy imports keep report-only use and pytest collection device-free.
        from rescue_vision.app import match, match_runtime, manual_capture
        from rescue_vision.camera.picamera2_source import Picamera2Source
        from rescue_vision.camera.rpicam_source import RpicamSource
        from rescue_vision.camera.jetson_source import JetsonSource
        from rescue_vision.perception import color_segmentation, detector, hailo_yolo26_pose, tensorrt_yolo26_pose, visualization
        from rescue_vision.perception.near_camera import NearCameraDetector

        with ExitStack() as stack:
            def replace(owner: Any, name: str, wrapper: Callable[..., Any]) -> None:
                stack.enter_context(patch.object(owner, name, wrapper))

            original_gate = match_runtime._wait_for_start_request
            def gate(**kwargs: Any) -> int | None:
                self.started_ns = original_gate(**kwargs)
                return self.started_ns
            replace(match_runtime, "_wait_for_start_request", gate)

            def read_wrapper(original: Callable[..., Any]) -> Callable[..., Any]:
                @wraps(original)
                def read(source: Any, *args: Any, **kwargs: Any) -> Any:
                    start = monotonic_ns()
                    frame = original(source, *args, **kwargs)
                    self._local.read = (frame.sequence, frame.timestamp_ns, start, monotonic_ns())
                    return frame
                return read
            for source in (RpicamSource, Picamera2Source, JetsonSource):
                replace(source, "read", read_wrapper(source.read))

            original_prepare = manual_capture.CameraPipeline.prepare
            def prepare(pipeline: Any, frame: Any) -> Any:
                start = monotonic_ns()
                result = original_prepare(pipeline, frame)
                end = monotonic_ns()
                stamps = {"prepare_start_ns": start, "prepare_end_ns": end}
                read = getattr(self._local, "read", None)
                if read is not None and read[:2] == (frame.sequence, frame.timestamp_ns):
                    stamps.update(read_start_ns=read[2], read_end_ns=read[3])
                self._remember((frame.sequence, frame.timestamp_ns), **stamps)
                return result
            replace(manual_capture.CameraPipeline, "prepare", prepare)

            # Capture the existing submit timestamp, before pending becomes visible.
            # This preserves the production clock and avoids approximating queue wait.
            original_clock = visualization.monotonic_ns
            def clock() -> int:
                timestamp = original_clock()
                frame = getattr(self._local, "submitting", None)
                if frame is not None:
                    self._remember((frame.sequence, frame.timestamp_ns), submit_ns=max(frame.timestamp_ns, timestamp))
                return timestamp
            replace(visualization, "monotonic_ns", clock)
            original_submit = visualization.PerceptionFrameRenderer.submit
            def submit(renderer: Any, frame: Any) -> None:
                self._local.submitting = frame
                try:
                    original_submit(renderer, frame)
                finally:
                    self._local.submitting = None
            replace(visualization.PerceptionFrameRenderer, "submit", submit)

            original_detect = detector.TargetPoseDetector.detect_realtime
            def detect(instance: Any, frame: Any, *args: Any, **kwargs: Any) -> Any:
                stages: dict[str, float] = defaultdict(float, {
                    name: 0.0 for name in (
                        "letterbox", "tensor_mapping", "pose_decode", "target_hsv",
                        "target_mask_cleanup", "center_axes", "safe_zone_color",
                        "hailo_bindings", "hailo_ready_wait", "hailo_submit",
                        "hailo_completion_wait", "onnx_postprocess",
                    )
                })
                self._local.stages = stages
                try:
                    result = original_detect(instance, frame, *args, **kwargs)
                finally:
                    self._local.stages = None
                end = monotonic_ns()
                timing = result.timing
                with self._lock:
                    stamps = self._frames.pop((frame.sequence, frame.timestamp_ns), {})
                stages.update(
                    capture_to_result=timing.capture_to_result_ms,
                    inference=timing.inference_ns / 1e6,
                    postprocess=timing.postprocess_ns / 1e6,
                    result_to_detector_return=(end - timing.result_timestamp_ns) / 1e6,
                )
                stages["inference_other"] = stages["inference"] - sum(stages[name] for name in (
                    "letterbox", "tensor_mapping", "pose_decode", "hailo_bindings",
                    "hailo_ready_wait", "hailo_submit", "hailo_completion_wait", "onnx_postprocess",
                ))
                stages["postprocess_other"] = stages["postprocess"] - sum(stages[name] for name in (
                    "target_hsv", "center_axes", "safe_zone_color",
                ))
                if "submit_ns" in stamps:
                    stages["capture_to_submit"] = (stamps["submit_ns"] - frame.timestamp_ns) / 1e6
                    stages["queue_wait"] = (timing.processing_started_timestamp_ns - stamps["submit_ns"]) / 1e6
                if "prepare_end_ns" in stamps:
                    stages["prepare"] = (stamps["prepare_end_ns"] - stamps["prepare_start_ns"]) / 1e6
                    if "submit_ns" in stamps:
                        stages["prepare_to_submit"] = (stamps["submit_ns"] - stamps["prepare_end_ns"]) / 1e6
                if "read_end_ns" in stamps:
                    stages["read_call"] = (stamps["read_end_ns"] - stamps["read_start_ns"]) / 1e6
                    stages["capture_to_read_end"] = (stamps["read_end_ns"] - frame.timestamp_ns) / 1e6
                    stages["read_to_prepare"] = (stamps["prepare_start_ns"] - stamps["read_end_ns"]) / 1e6
                observations = result.observations
                self._emit("main", frame.timestamp_ns, dict(stages), frame_sequence=frame.sequence,
                           timestamps_ns=stamps, result_timestamp_ns=timing.result_timestamp_ns,
                           stale_dropped=result.stale_dropped, target_count=len(observations),
                           blue_danger_count=sum(o.target_class.value == "blue_danger" for o in observations),
                           target_roi_kpx=sum((o.box.x_max-o.box.x_min)*(o.box.y_max-o.box.y_min) for o in observations)/1000)
                return result
            replace(detector.TargetPoseDetector, "detect_realtime", detect)

            for owner, name, label in (
                (hailo_yolo26_pose, "letterbox_bgr_to_rgb", "letterbox"),
                (tensorrt_yolo26_pose, "letterbox_bgr_to_rgb", "letterbox"),
                (tensorrt_yolo26_pose, "parse_yolo26_pose_output", "pose_decode"),
                (tensorrt_yolo26_pose.TensorRTYolo26PoseBackend, "_execute", "tensorrt_roundtrip"),
                (hailo_yolo26_pose, "map_hef_outputs_to_onnx_inputs", "tensor_mapping"),
                (hailo_yolo26_pose, "parse_yolo26_pose_output", "pose_decode"),
                (detector, "segment_bgr_roi_colors", "target_hsv"),
                (color_segmentation, "_clean_mask", "target_mask_cleanup"),
                (detector.TargetPoseDetector, "_refine_center_axes", "center_axes"),
                (detector.TargetPoseDetector, "_safe_zone_identity", "safe_zone_color"),
            ):
                replace(owner, name, self.timed(getattr(owner, name), label))

            # Wrap only these concrete backend objects, forwarding resource methods.
            # Hailo wait is host wall time (scheduling/transfer/execution), not chip time.
            original_backend_init = hailo_yolo26_pose.HailoYolo26PoseBackend.__init__
            def backend_init(instance: Any, *args: Any, **kwargs: Any) -> None:
                original_backend_init(instance, *args, **kwargs)
                instance._configured_model = _TimedBackendCalls(instance._configured_model, self, {
                    "create_bindings": "hailo_bindings", "wait_for_async_ready": "hailo_ready_wait",
                    "run_async": "hailo_submit",
                })
                instance._onnx_session = _TimedBackendCalls(instance._onnx_session, self, {"run": "onnx_postprocess"})
            replace(hailo_yolo26_pose.HailoYolo26PoseBackend, "__init__", backend_init)

            original_near = NearCameraDetector.detect
            def near(instance: Any, frame: Any) -> Any:
                start = monotonic_ns()
                result = original_near(instance, frame)
                end = monotonic_ns()
                self._emit("near", frame.timestamp_ns, {"processing": (end-start)/1e6,
                           "capture_to_result": (result.published_timestamp_ns-frame.timestamp_ns)/1e6},
                           frame_sequence=frame.sequence)
                return result
            replace(NearCameraDetector, "detect", near)

            original_render = visualization.render_target_observations
            def render(image: Any, observations: Any, *args: Any, **kwargs: Any) -> Any:
                start = monotonic_ns()
                result = original_render(image, observations, *args, **kwargs)
                self._emit("render", start, {"render": (monotonic_ns()-start)/1e6})
                return result
            replace(visualization, "render_target_observations", render)

            original_step = match.MatchSequence.step
            def step(sequence: Any, timestamp_ns: int, **kwargs: Any) -> Any:
                snapshot = kwargs["perception"]
                if snapshot is not None:
                    key = (snapshot.frame_sequence, snapshot.capture_timestamp_ns)
                    if key != self._consumed_key:
                        self._consumed_key = key
                        self._emit("control_first_seen", snapshot.capture_timestamp_ns, {
                            "capture_age": (timestamp_ns-snapshot.capture_timestamp_ns)/1e6,
                            "result_to_control": (timestamp_ns-snapshot.result_timestamp_ns)/1e6,
                        }, frame_sequence=snapshot.frame_sequence, state=sequence.state.value)
                return original_step(sequence, timestamp_ns, **kwargs)
            replace(match.MatchSequence, "step", step)
            yield


class _TimedBackendCalls:
    """Instrument the specific Hailo/ONNX instance calls used by infer()."""

    def __init__(self, target: Any, profiler: MatchPerceptionProfiler, names: dict[str, str]) -> None:
        self._target, self._profiler, self._names = target, profiler, names

    def __getattr__(self, name: str) -> Any:
        member = getattr(self._target, name)
        if name not in self._names:
            return member
        measured = self._profiler.timed(member, self._names[name])
        if name != "run_async":
            return measured
        def run_async(*args: Any, **kwargs: Any) -> Any:
            return _TimedBackendCalls(measured(*args, **kwargs), self._profiler, {"wait": "hailo_completion_wait"})
        return run_async
