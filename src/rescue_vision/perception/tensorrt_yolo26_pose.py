"""Native TensorRT 10 pose inference with reusable CUDA buffers."""
from __future__ import annotations

import ctypes as c
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from threading import RLock

import numpy as np

from .cuda_runtime import CudaRuntime as _CudaRuntime
from .pose_postprocess import letterbox_bgr_to_rgb, parse_yolo26_pose_output
from .types import ModelDetection, POSE_MODEL_CLASSES, PoseModelClass


def validate_manifest(
    engine_path: Path,
    manifest_path: Path,
    *,
    class_map: Mapping[str, PoseModelClass] | None = None,
) -> tuple[dict, tuple[int, ...]]:
    """Validate the deployment package and resolve its IDs to program class IDs."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = manifest.get("classes")
    if class_map:
        if (
            not isinstance(labels, list)
            or not all(isinstance(label, str) and label for label in labels)
            or len(set(labels)) != len(labels)
        ):
            raise ValueError(f"{manifest_path}: classes must contain unique names, got {labels!r}")
        unused_labels = sorted(class_map.keys() - set(labels))
        if unused_labels:
            raise ValueError(f"{manifest_path}: tensorrt.class_map labels absent from classes: {unused_labels!r}")
        resolved: list[PoseModelClass] = []
        for label in labels:
            try:
                resolved.append(class_map[label] if label in class_map else PoseModelClass(label))
            except ValueError as exc:
                raise ValueError(
                    f"{manifest_path}: model label {label!r} has no tensorrt.class_map entry"
                ) from exc
        missing = sorted(kind.value for kind in set(POSE_MODEL_CLASSES) - set(resolved))
        if missing:
            raise ValueError(f"{manifest_path}: classes after mapping are missing {missing!r}")
        model_classes = tuple(resolved)
    else:
        expected_labels = [kind.value for kind in POSE_MODEL_CLASSES]
        if labels != expected_labels:
            raise ValueError(f"{manifest_path}: classes must be {expected_labels!r}, got {labels!r}")
        model_classes = POSE_MODEL_CLASSES

    expected = {
        "keypoints": ["ground_anchor", "image_left_landmark", "image_right_landmark"],
        "keypoint_shape": [3, 3],
        "active_keypoints_by_class": [
            [0, 1, 2] if kind is PoseModelClass.SAFE_ZONE else [0]
            for kind in model_classes
        ],
        "preprocess": {"size": [640, 640], "color": "RGB", "layout": "NCHW",
                       "scale": "1/255", "resize": "centered letterbox", "padding_value": 114},
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"{manifest_path}: {key} must be {value!r}, got {manifest.get(key)!r}")
    columns = ["x1", "y1", "x2", "y2", "confidence", "class_id"]
    for keypoint in expected["keypoints"]:
        columns.extend(f"{keypoint}_{suffix}" for suffix in ("x", "y", "confidence"))
    if manifest.get("output_columns") != columns:
        raise ValueError(f"{manifest_path}: output_columns do not match YOLO26 Pose")
    digest = hashlib.sha256(engine_path.read_bytes()).hexdigest()
    if digest != manifest.get("engine_sha256"):
        raise ValueError(f"{engine_path}: SHA256 {digest} does not match manifest")
    return manifest, tuple(POSE_MODEL_CLASSES.index(kind) for kind in model_classes)


class TensorRTYolo26PoseBackend:
    """One locked execution context, fixed FP32 bindings, reusable pinned buffers."""

    def __init__(self, *, engine_path: Path, manifest_path: Path,
                 score_threshold: float = 0.01, max_detections: int = 100,
                 use_cuda_graph: bool = True,
                 class_map: Mapping[str, PoseModelClass] | None = None) -> None:
        self._lock = RLock()
        self._closed = False
        self._resources: list[tuple[str, c.c_void_p]] = []
        self._context = self._engine = self._runtime = None
        self._stream = self._graph = self._graph_exec = c.c_void_p()
        self._score_threshold, self._max_detections = score_threshold, max_detections
        if not 0 <= score_threshold <= 1 or not np.isfinite(score_threshold):
            raise ValueError(f"score_threshold must be in [0,1], got {score_threshold}")
        if max_detections <= 0:
            raise ValueError(f"max_detections must be positive, got {max_detections}")
        manifest, self._class_ids_by_model_id = validate_manifest(
            engine_path, manifest_path, class_map=class_map,
        )
        import tensorrt as trt

        if trt.__version__ != manifest.get("tensorrt_version"):
            raise ValueError(f"TensorRT {trt.__version__} != engine version {manifest.get('tensorrt_version')}")
        try:
            self._cuda = _CudaRuntime()
            self._cuda.call("cudaSetDevice", 0)
            self._logger = trt.Logger(trt.Logger.ERROR)
            self._runtime = trt.Runtime(self._logger)
            self._engine = self._runtime.deserialize_cuda_engine(engine_path.read_bytes())
            if self._engine is None:
                raise RuntimeError(f"Cannot deserialize TensorRT engine {engine_path}")
            if self._engine.num_io_tensors != 2:
                raise ValueError("TensorRT engine must have exactly images and output0 bindings")
            for name, shape, mode in (("images", (1, 3, 640, 640), trt.TensorIOMode.INPUT),
                                      ("output0", (1, 300, 15), trt.TensorIOMode.OUTPUT)):
                if (tuple(self._engine.get_tensor_shape(name)) != shape
                        or self._engine.get_tensor_dtype(name) != trt.float32
                        or self._engine.get_tensor_mode(name) != mode):
                    raise ValueError(f"TensorRT binding {name} must be FP32 {shape}, {mode}")
            self._context = self._engine.create_execution_context()
            if self._context is None:
                raise RuntimeError("Cannot create TensorRT execution context")
            self._stream = self._allocate("cudaStreamCreate", "cudaStreamDestroy")
            self._host_in, self._pin_in, self._dev_in = self._binding("images", (1, 3, 640, 640))
            self._host_out, self._pin_out, self._dev_out = self._binding("output0", (1, 300, 15))
            self._host_in.fill(0)
            for _ in range(3):
                self._execute()
            if use_cuda_graph:
                self._cuda.call("cudaStreamBeginCapture", self._stream, 0)
                try:
                    self._enqueue()
                finally:
                    graph = c.c_void_p()
                    self._cuda.call("cudaStreamEndCapture", self._stream, c.byref(graph))
                    if graph:
                        self._resources.append(("cudaGraphDestroy", graph))
                        self._graph = graph
                self._graph_exec = self._allocate("cudaGraphInstantiateWithFlags", "cudaGraphExecDestroy", self._graph, 0)
                self._execute()
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                from rescue_vision.exception_notes import add_exception_note
                add_exception_note(error, f"TensorRT cleanup also failed: {cleanup_error!r}")
            raise

    def _allocate(self, create: str, destroy: str, *args: object) -> c.c_void_p:
        pointer = c.c_void_p()
        self._cuda.call(create, c.byref(pointer), *args)
        self._resources.append((destroy, pointer))
        return pointer

    def _binding(self, name: str, shape: tuple[int, ...]) -> tuple[np.ndarray, c.c_void_p, c.c_void_p]:
        length = int(np.prod(shape))
        device = self._allocate("cudaMalloc", "cudaFree", length * 4)
        pinned = self._allocate("cudaMallocHost", "cudaFreeHost", length * 4)
        host = np.ctypeslib.as_array((c.c_float * length).from_address(pinned.value)).reshape(shape)
        if not self._context.set_tensor_address(name, device.value):
            raise RuntimeError(f"TensorRT cannot bind {name}")
        return host, pinned, device

    def _enqueue(self) -> None:
        if not self._context.execute_async_v3(stream_handle=self._stream.value):
            raise RuntimeError("TensorRT execute_async_v3 failed")

    def _execute(self) -> None:
        self._cuda.call("cudaMemcpyAsync", self._dev_in, self._pin_in, self._host_in.nbytes, 1, self._stream)
        if self._graph_exec:
            self._cuda.call("cudaGraphLaunch", self._graph_exec, self._stream)
        else:
            self._enqueue()
        self._cuda.call("cudaMemcpyAsync", self._pin_out, self._dev_out, self._host_out.nbytes, 2, self._stream)
        self._cuda.call("cudaStreamSynchronize", self._stream)

    def infer(self, image_bgr: np.ndarray) -> list[ModelDetection]:
        with self._lock:
            if self._closed:
                raise RuntimeError("TensorRTYolo26PoseBackend is closed")
            rgb, transform = letterbox_bgr_to_rgb(image_bgr, (640, 640))
            np.multiply(rgb.transpose(2, 0, 1), np.float32(1 / 255), out=self._host_in[0])
            self._execute()
            return parse_yolo26_pose_output(self._host_out, kpt_shape=(3, 3), transform=transform,
                score_threshold=self._score_threshold, max_detections=self._max_detections,
                class_ids_by_model_id=self._class_ids_by_model_id)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            errors: list[Exception] = []
            if self._stream:
                try:
                    self._cuda.call("cudaStreamSynchronize", self._stream)
                except Exception as error:
                    errors.append(error)
            # Graph objects must be released before the context and its allocations.
            while self._resources and self._resources[-1][0] in {"cudaGraphExecDestroy", "cudaGraphDestroy"}:
                name, pointer = self._resources.pop()
                try:
                    self._cuda.call(name, pointer)
                except Exception as error:
                    errors.append(error)
            self._context = None
            for name, pointer in reversed(self._resources):
                try:
                    self._cuda.call(name, pointer)
                except Exception as error:
                    errors.append(error)
            self._resources.clear()
            self._host_in = self._host_out = None
            self._engine = self._runtime = None
            if errors:
                raise RuntimeError(f"TensorRT shutdown failed: {errors!r}") from errors[0]

    def __enter__(self) -> TensorRTYolo26PoseBackend:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
