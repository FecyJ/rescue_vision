"""TensorRT near-camera segmentation and instance decoding in raw pixels."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
import ctypes as c
import hashlib
import json
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from rescue_vision.perception.cuda_runtime import CudaRuntime
from rescue_vision.perception.types import TargetClass

RAW_SIZE = (820, 616)
_MODEL_SIZE = (384, 288)
_CLASSES = (
    TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE, TargetClass.ORANGE_INJURED, TargetClass.BLUE_DANGER,
)
_REFERENCE_SHAPES = {
    "ref_shallow": (1, 16, 72, 96),
    "ref_middle": (1, 24, 36, 48),
    "ref_deep": (1, 48, 18, 24),
}
_IMAGE_SHAPE = (1, 3, *_MODEL_SIZE[::-1])
_OUTPUT_SHAPE = (1, *_MODEL_SIZE[::-1])
_SEAM_THRESHOLD = 0.45
_SEAM_KERNEL = np.ones((7, 7), np.uint8)


def decode_near_seam(
    labels: np.ndarray, seam: np.ndarray,
) -> Iterator[tuple[TargetClass, int, np.ndarray, np.ndarray]]:
    """Yield contours and exact cropped masks, sharing IDs across a split."""
    component_id = 0
    for label, kind in enumerate(_CLASSES, 1):
        count, components, stats, _ = cv2.connectedComponentsWithStats(cv2.compare(labels, label, cv2.CMP_EQ))
        is_black = kind is TargetClass.BLACK_CORE
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < (380 if is_black else 420):
                continue
            component_id += 1
            bounds = (slice(y, y + h), slice(x, x + w))
            region = components[bounds] == index
            assignments = [region]
            if area >= 1400:
                cut = (seam[bounds] >= _SEAM_THRESHOLD) & region
                if cut.any():
                    cut = cv2.dilate(cut.astype(np.uint8), _SEAM_KERNEL) != 0
                    n_seeds, seeds, seed_stats, _ = cv2.connectedComponentsWithStats((region & ~cut).astype(np.uint8))
                    minimum = max(425 if is_black else 500, 0.09 * area)
                    keep = [seed for seed in range(1, n_seeds) if seed_stats[seed, cv2.CC_STAT_AREA] >= minimum]
                    if len(keep) >= 2:
                        distances = np.stack([cv2.distanceTransform(
                            (seeds != seed).astype(np.uint8), cv2.DIST_L2, 5,
                        ) for seed in keep])
                        nearest = distances.argmin(axis=0)
                        assignments = [(nearest == i) & region for i in range(len(keep))]
            for assignment in assignments:
                mask = assignment.astype(np.uint8)
                contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                contour = max(contours, key=cv2.contourArea)
                u, v, width, height = cv2.boundingRect(contour)
                yield (kind, component_id, contour + np.array((x, y), dtype=np.int32),
                       mask[v:v + height, u:u + width])


def _read_verified_asset(manifest_path: Path, manifest: dict, filename: str) -> bytes:
    path = manifest_path.parent / filename
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != manifest["sha256"].get(filename):
        raise ValueError(f"{path}: SHA256 {digest} does not match {manifest_path}")
    return data


class TensorRTNearSeamBackend:
    """Run the v1 export with its pre-encoded empty-claw features on a dedicated stream."""

    def __init__(self, manifest_path: Path, image_size: tuple[int, int]) -> None:
        if image_size != RAW_SIZE:
            raise ValueError(f"Near seam v1 requires {RAW_SIZE} raw images, got {image_size}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {
            "name": "near_seam_v1",
            "classes": ["background", *(kind.value for kind in _CLASSES)],
            "evaluated_seam_decoding": {
                "probability_threshold": _SEAM_THRESHOLD, "dilation_kernel_px_raw": list(_SEAM_KERNEL.shape),
            },
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"{manifest_path}: {key} must be {value!r}, got {manifest.get(key)!r}")
        engine_bytes = _read_verified_asset(manifest_path, manifest, manifest["engine_file"])
        features = {}
        for name, shape in _REFERENCE_SHAPES.items():
            filename = manifest["inputs"][name]["file"]
            data = _read_verified_asset(manifest_path, manifest, filename)
            features[name] = np.frombuffer(data, dtype=np.float32).reshape(shape)

        import tensorrt as trt

        engine_version = manifest["engine_build"]["tensorrt"]
        if trt.__version__ != engine_version:
            raise ValueError(f"TensorRT {trt.__version__} != near engine version {engine_version}")
        self._lock = Lock()
        self._closed = False
        self._resources = ExitStack()
        self._cuda = CudaRuntime()
        try:
            self._cuda.call("cudaSetDevice", 0)
            self._logger = trt.Logger(trt.Logger.ERROR)
            self._runtime = trt.Runtime(self._logger)
            self._engine = self._runtime.deserialize_cuda_engine(engine_bytes)
            if self._engine is None:
                raise RuntimeError(f"Cannot deserialize near TensorRT engine from {manifest_path}")
            inputs = {"image": _IMAGE_SHAPE, **_REFERENCE_SHAPES}
            outputs = {"class_id": trt.int32, "seam_probability": trt.float32}
            bindings = {name: (shape, trt.float32, trt.TensorIOMode.INPUT) for name, shape in inputs.items()}
            bindings.update({name: (_OUTPUT_SHAPE, dtype, trt.TensorIOMode.OUTPUT)
                             for name, dtype in outputs.items()})
            names = {self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)}
            if names != bindings.keys():
                raise ValueError(f"Near TensorRT engine bindings {sorted(names)} != {sorted(bindings)}")
            for name, (shape, dtype, mode) in bindings.items():
                actual = (tuple(self._engine.get_tensor_shape(name)), self._engine.get_tensor_dtype(name),
                          self._engine.get_tensor_mode(name))
                if actual != (shape, dtype, mode):
                    raise ValueError(f"Near TensorRT binding {name} is {actual}, expected {(shape, dtype, mode)}")
            self._stream = self._allocate("cudaStreamCreate", "cudaStreamDestroy")
            self._io = {}
            for name, (shape, dtype, _) in bindings.items():
                np_dtype = np.dtype(np.int32 if dtype == trt.int32 else np.float32)
                size = int(np.prod(shape)) * np_dtype.itemsize
                device = self._allocate("cudaMalloc", "cudaFree", size)
                pinned = self._allocate("cudaMallocHost", "cudaFreeHost", size)
                host = np.ndarray(shape, dtype=np_dtype, buffer=(c.c_char * size).from_address(pinned.value))
                self._io[name] = host, pinned, device
            self._context = self._engine.create_execution_context()
            if self._context is None:
                raise RuntimeError("Cannot create near TensorRT execution context")
            # Run synchronization before releasing the context or its buffers, including on startup failure.
            self._resources.callback(self._release_context)
            for name, (_, _, device) in self._io.items():
                if not self._context.set_tensor_address(name, device.value):
                    raise RuntimeError(f"Near TensorRT cannot bind {name}")
            for name, feature in features.items():
                np.copyto(self._io[name][0], feature)
                self._copy(name, to_device=True)
            self._io["image"][0].fill(0)
            self._execute()
        except BaseException:
            self._resources.close()
            raise

    def _allocate(self, allocate: str, release: str, *args: object) -> c.c_void_p:
        pointer = c.c_void_p()
        self._cuda.call(allocate, c.byref(pointer), *args)
        self._resources.callback(self._cuda.call, release, pointer)
        return pointer

    def _copy(self, name: str, *, to_device: bool) -> None:
        host, pinned, device = self._io[name]
        dst, src, direction = (device, pinned, 1) if to_device else (pinned, device, 2)
        self._cuda.call("cudaMemcpyAsync", dst, src, host.nbytes, direction, self._stream)

    def _execute(self) -> None:
        self._copy("image", to_device=True)
        if not self._context.execute_async_v3(stream_handle=self._stream.value):
            raise RuntimeError("Near TensorRT execute_async_v3 failed")
        self._copy("class_id", to_device=False)
        self._copy("seam_probability", to_device=False)
        self._cuda.call("cudaStreamSynchronize", self._stream)

    def infer(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            if self._closed:
                raise RuntimeError("Near TensorRT backend is closed")
            small = cv2.resize(image_bgr, _MODEL_SIZE, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            np.multiply(rgb.transpose(2, 0, 1), np.float32(1 / 255), out=self._io["image"][0][0])
            self._execute()
            return (
                cv2.resize(self._io["class_id"][0][0].astype(np.uint8), RAW_SIZE, interpolation=cv2.INTER_NEAREST),
                cv2.resize(self._io["seam_probability"][0][0], RAW_SIZE, interpolation=cv2.INTER_LINEAR),
            )

    def _release_context(self) -> None:
        try:
            self._cuda.call("cudaStreamSynchronize", self._stream)
        finally:
            self._context = None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._resources.close()
            finally:
                self._context = self._engine = self._runtime = None
                self._io.clear()
