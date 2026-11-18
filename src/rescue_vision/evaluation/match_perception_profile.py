"""Optional wall-clock instrumentation of the existing match, with offline means.

Only the diagnostic launcher installs the wrappers. No hardware is opened here.
Nested stages are inclusive and must not be added to their parent durations.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, ExitStack
from functools import wraps
import json
from math import fsum
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, local, Thread
from time import monotonic_ns
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    from rescue_vision.perception.near_camera import NearCameraObservation
    from rescue_vision.perception.visualization import PerceptionSnapshot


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
    class_counts: dict[str, Counter[str]] = defaultdict(Counter)
    stale_counts: Counter[str] = Counter()
    dropped = 0
    writer_status_present = False
    replay_details = {}
    for record in records:
        if record["event"] == "writer_status":
            writer_status_present = True
            dropped += record["dropped"]
            continue
        if record["event"] == "replay_config":
            replay_details["replay"] = record["settings"]
            continue
        if record["event"] == "replay_status":
            replay_details["replay_status"] = record["status"]
            continue
        group = f"{record['phase']}/{record['event']}"
        counts[group] += 1
        if "class_counts" in record:
            class_counts[group].update(record["class_counts"])
        if "stale_dropped" in record:
            stale_counts[group] += int(record["stale_dropped"])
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
        if group in class_counts:
            groups[group]["class_counts"] = dict(class_counts[group])
        if group in stale_counts:
            groups[group]["stale_dropped"] = stale_counts[group]
    return {"dropped_records": dropped if writer_status_present else None,
            "writer_status_present": writer_status_present, "groups": groups, **replay_details}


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
        self._last_seen: dict[str, tuple[int, int, int]] = {}
        self._grasp_frames: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._last_grasp_seen: tuple[int, int] | None = None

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

    def record_control_input(
        self, timestamp_ns: int, *,
        snapshot: PerceptionSnapshot | None,
        near_observation: NearCameraObservation | None,
        state: str,
    ) -> None:
        if snapshot is not None:
            self._first_seen("control_first_seen", timestamp_ns, snapshot.frame_sequence,
                             snapshot.capture_timestamp_ns, snapshot.result_timestamp_ns,
                             state=state, stale_dropped=snapshot.dropped_stale_age_ms is not None)
        if near_observation is not None:
            self._first_seen("near_control_first_seen", timestamp_ns, near_observation.frame_sequence,
                             near_observation.captured_timestamp_ns, near_observation.published_timestamp_ns,
                             state=state)

    def _first_seen(
        self, event: str, now_ns: int, sequence: int, capture_ns: int, result_ns: int,
        **details: Any,
    ) -> None:
        previous = self._last_seen.get(event)
        if previous is not None and previous[:2] == (sequence, capture_ns):
            return
        self._last_seen[event] = (sequence, capture_ns, now_ns)
        durations = {"capture_age": (now_ns - capture_ns) / 1e6,
                     "result_to_control": (now_ns - result_ns) / 1e6}
        if previous is not None and (self.started_ns is None or previous[1] >= self.started_ns):
            durations["control_update_interval"] = (now_ns - previous[2]) / 1e6
        self._emit(event, capture_ns, durations, frame_sequence=sequence,
                   result_timestamp_ns=result_ns, control_timestamp_ns=now_ns, **details)

    @contextmanager
    def installed(self, *, extra_source_types: tuple[type, ...] = ()) -> Iterator[None]:
        # Lazy imports keep report-only use and pytest collection device-free.
        from rescue_vision.app import match, match_runtime, manual_capture
        from rescue_vision.app.gripper_width_sequence import GraspPreparationSession, GraspPreparationWorker
        from rescue_vision.motion.controller import MotionController
        from rescue_vision.camera.picamera2_source import Picamera2Source
        from rescue_vision.camera.rpicam_source import RpicamSource
        from rescue_vision.camera.jetson_source import JetsonSource
        from rescue_vision.perception import color_segmentation, detector, tensorrt_yolo26_pose, visualization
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
            for source in dict.fromkeys((RpicamSource, Picamera2Source, JetsonSource, *extra_source_types)):
                replace(source, "read", read_wrapper(source.read))

            original_prepare = manual_capture.CameraPipeline.prepare
            def prepare(pipeline: Any, frame: Any) -> Any:
                start = monotonic_ns()
                result = original_prepare(pipeline, frame)
                end = monotonic_ns()
                self._remember((frame.sequence, frame.timestamp_ns), prepare_start_ns=start, prepare_end_ns=end)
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
                read = getattr(self._local, "read", None)
                key = (frame.sequence, frame.timestamp_ns)
                if read is not None and read[:2] == key:
                    self._remember(key, read_start_ns=read[2], read_end_ns=read[3])
                self._local.submitting = frame
                try:
                    original_submit(renderer, frame)
                finally:
                    self._local.submitting = None
            replace(visualization.PerceptionFrameRenderer, "submit", submit)

            inference_stages = ("letterbox", "tensorrt_roundtrip", "pose_decode")
            original_detect = detector.TargetPoseDetector.detect_realtime
            def detect(instance: Any, frame: Any, *args: Any, **kwargs: Any) -> Any:
                stages: dict[str, float] = defaultdict(float, {
                    name: 0.0 for name in (
                        *inference_stages, "target_hsv",
                        "target_mask_cleanup", "center_axes", "safe_zone_color",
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
                stages["inference_other"] = stages["inference"] - sum(
                    stages[name] for name in inference_stages
                )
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
                    if "prepare_start_ns" in stamps:
                        stages["read_to_prepare"] = (stamps["prepare_start_ns"] - stamps["read_end_ns"]) / 1e6
                    elif "submit_ns" in stamps:
                        stages["read_to_submit"] = (stamps["submit_ns"] - stamps["read_end_ns"]) / 1e6
                observations = result.observations
                class_counts = Counter(o.target_class.value for o in observations)
                self._emit("main", frame.timestamp_ns, dict(stages), frame_sequence=frame.sequence,
                           timestamps_ns=stamps, result_timestamp_ns=timing.result_timestamp_ns,
                           stale_dropped=result.stale_dropped, target_count=len(observations),
                           class_counts=class_counts, blue_danger_count=class_counts["blue_danger"],
                           target_roi_kpx=sum((o.box.x_max-o.box.x_min)*(o.box.y_max-o.box.y_min) for o in observations)/1000)
                return result
            replace(detector.TargetPoseDetector, "detect_realtime", detect)

            for owner, name, label in (
                (tensorrt_yolo26_pose, "letterbox_bgr_to_rgb", "letterbox"),
                (tensorrt_yolo26_pose, "parse_yolo26_pose_output", "pose_decode"),
                (tensorrt_yolo26_pose.TensorRTYolo26PoseBackend, "_execute", "tensorrt_roundtrip"),
                (detector, "segment_bgr_roi_colors", "target_hsv"),
                (color_segmentation, "_clean_mask", "target_mask_cleanup"),
                (detector.TargetPoseDetector, "_refine_center_axes", "center_axes"),
                (detector.TargetPoseDetector, "_safe_zone_identity", "safe_zone_color"),
            ):
                replace(owner, name, self.timed(getattr(owner, name), label))

            original_near = NearCameraDetector.detect
            def near(instance: Any, frame: Any) -> Any:
                start = monotonic_ns()
                result = original_near(instance, frame)
                self._emit("near", frame.timestamp_ns, {
                    "capture_to_detection_start": (start - frame.timestamp_ns) / 1e6,
                    "processing": (result.published_timestamp_ns - start) / 1e6,
                    "capture_to_result": (result.published_timestamp_ns - frame.timestamp_ns) / 1e6,
                }, frame_sequence=frame.sequence, result_timestamp_ns=result.published_timestamp_ns,
                    class_counts=Counter(target.appearance_class.value for target in result.targets))
                return result
            replace(NearCameraDetector, "detect", near)

            original_render = visualization.render_target_observations
            def render(image: Any, observations: Any, *args: Any, **kwargs: Any) -> Any:
                start = monotonic_ns()
                result = original_render(image, observations, *args, **kwargs)
                self._emit("render", start, {"render": (monotonic_ns()-start)/1e6})
                return result
            replace(visualization, "render_target_observations", render)

            original_grasp_submit = GraspPreparationWorker.submit

            @wraps(original_grasp_submit)
            def submit(worker: Any, snapshot: Any, **kwargs: Any) -> bool:
                # The condition uses an RLock. Capture the actual slot displaced by
                # this submission before the worker can acquire the new request.
                with worker._condition:
                    previous = worker._pending
                    submitted_ns = monotonic_ns()
                    accepted = original_grasp_submit(worker, snapshot, **kwargs)
                if accepted:
                    self._emit("grasp_submitted", snapshot.capture_timestamp_ns, {
                        "result_to_submit": (submitted_ns - snapshot.result_timestamp_ns) / 1e6,
                    }, frame_sequence=snapshot.frame_sequence, session_id=kwargs["session_id"],
                        result_timestamp_ns=snapshot.result_timestamp_ns, submitted_timestamp_ns=submitted_ns,
                        stationary_since_ns=kwargs["stationary_since_ns"])
                    if previous is not None:
                        displaced = previous[0]
                        self._emit("grasp_request_replaced", displaced.capture_timestamp_ns, {
                            "capture_to_replacement": (submitted_ns - displaced.capture_timestamp_ns) / 1e6,
                        }, frame_sequence=displaced.frame_sequence, session_id=previous[3],
                            replaced_by_frame_sequence=snapshot.frame_sequence)
                return accepted

            replace(GraspPreparationWorker, "submit", submit)
            original_grasp_prepare = GraspPreparationSession.update

            @wraps(original_grasp_prepare)
            def prepare(session: Any, snapshot: Any, **kwargs: Any) -> Any:
                start_ns = monotonic_ns()
                prepared = original_grasp_prepare(session, snapshot, **kwargs)
                end_ns = monotonic_ns()
                with self._lock:
                    self._grasp_frames[prepared.session_id, snapshot.capture_timestamp_ns] = snapshot.frame_sequence
                    while len(self._grasp_frames) > 256:
                        self._grasp_frames.popitem(last=False)
                self._emit("grasp_computed", snapshot.capture_timestamp_ns, {
                    "result_to_compute_start": (start_ns - snapshot.result_timestamp_ns) / 1e6,
                    "compute": (end_ns - start_ns) / 1e6,
                }, frame_sequence=snapshot.frame_sequence, session_id=prepared.session_id,
                    compute_start_ns=start_ns, compute_end_ns=end_ns, action=prepared.action.value)
                return prepared

            replace(GraspPreparationSession, "update", prepare)
            original_step = match.MatchSequence.step

            def step(sequence: Any, timestamp_ns: int, **kwargs: Any) -> Any:
                self.record_control_input(timestamp_ns, snapshot=kwargs["perception"],
                                          near_observation=kwargs.get("near_observation"),
                                          state=sequence.state.value)
                prepared = kwargs.get("near_field_preparation")
                if prepared is not None and prepared.prepared_timestamp_ns is not None:
                    key = (prepared.session_id, prepared.capture_timestamp_ns)
                    if key != self._last_grasp_seen:
                        self._last_grasp_seen = key
                        with self._lock:
                            frame_sequence = self._grasp_frames.get(key)
                        published_ns = prepared.prepared_timestamp_ns
                        self._emit("grasp_first_seen", prepared.capture_timestamp_ns, {
                            "capture_age": (timestamp_ns - prepared.capture_timestamp_ns) / 1e6,
                            "publication_to_control": (timestamp_ns - published_ns) / 1e6,
                        }, frame_sequence=frame_sequence, session_id=prepared.session_id,
                            action=prepared.action.value, published_timestamp_ns=published_ns,
                            control_timestamp_ns=timestamp_ns)
                stationary_ns = (sequence.grasp_stationary_since_ns(timestamp_ns)
                                 if prepared is not None else None)
                decision = original_step(sequence, timestamp_ns, **kwargs)
                self._local.opening = None
                if prepared is not None and decision.reason == "near_field_opening:open_group_width_and_advance":
                    plan = sequence.near_field_active_plan
                    if plan is not None:
                        self._local.opening = (plan, sequence.near_field_session_id,
                                               stationary_ns)
                return decision

            replace(match.MatchSequence, "step", step)
            original_gripper = MotionController.set_gripper_angles

            @wraps(original_gripper)
            def gripper(controller: Any, *args: Any, **kwargs: Any) -> Any:
                opening = getattr(self._local, "opening", None)
                self._local.opening = None
                result = original_gripper(controller, *args, **kwargs)
                if opening is not None:
                    plan, session_id, stationary_ns = opening
                    now_ns = monotonic_ns()
                    durations = {"capture_to_command": (now_ns - plan.capture_timestamp_ns) / 1e6}
                    if stationary_ns is not None:
                        durations["stationary_to_command"] = (now_ns - stationary_ns) / 1e6
                    self._emit("grasp_open_command", plan.capture_timestamp_ns, durations,
                               frame_sequence=plan.frame_sequence, session_id=session_id,
                               command_timestamp_ns=now_ns)
                return result

            replace(MotionController, "set_gripper_angles", gripper)
            yield
