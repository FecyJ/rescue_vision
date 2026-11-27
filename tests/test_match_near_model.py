"""Device-free checks from match YAML through near segmentation and cargo evidence."""
from __future__ import annotations

import ctypes as c
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from rescue_vision.app.near_gripper import near_cargo_violation, observe_near_cargo
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.perception import near_seam
from rescue_vision.perception.types import TargetClass
from test_jetson_migration import FakeCuda

PROFILE = Path("configs/near_camera.white_board.yaml")
RUNTIME = Path("configs/runtime.match.yaml")
RAW_SIZE = (820, 616)


def test_match_near_detection_defaults_to_hsv_and_validates_model_config(tmp_path) -> None:
    config_path = tmp_path / "runtime.yaml"
    data = yaml.safe_load(RUNTIME.read_text())
    del data["near_detection"]
    config_path.write_text(yaml.safe_dump(data))
    defaults = load_runtime_config(config_path).near_detection
    assert defaults.mode == "hsv"
    assert defaults.startup_gripper_calibration

    data["near_detection"] = {"startup_gripper_calibration": False}
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert not load_runtime_config(config_path).near_detection.startup_gripper_calibration

    data["near_detection"] = {"mode": "invalid"}
    config_path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="near_detection.mode must be hsv or model"):
        load_runtime_config(config_path)

    data["near_detection"] = {"mode": "model"}
    config_path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="requires near_camera and near_detection.model_manifest_path"):
        load_runtime_config(config_path)


@pytest.mark.parametrize("enabled", [None, False, True, "false"])
def test_right_tip_switch_from_runtime_reaches_detector(tmp_path, enabled):
    data = yaml.safe_load(RUNTIME.read_text(encoding="utf-8"))
    del data["pre_match_features"]
    data["near_detection"] = {"mode": "hsv"}
    if enabled is not None:
        data["pre_match_features"] = {"right_tip_inner_edge_enabled": enabled}
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    if enabled == "false":
        with pytest.raises(ValueError, match=r"pre_match_features[.]right_tip_inner_edge_enabled"):
            load_runtime_config(path)
        return
    with load_runtime_config(path).near_detection.detector(PROFILE, RAW_SIZE) as detector:
        assert detector.config.right_tip_inner_edge_enabled is (enabled is True)


def test_match_model_yaml_binds_reference_and_feeds_seam_instances_to_cargo(tmp_path, monkeypatch) -> None:
    asset_dir = tmp_path / "near_v1"
    asset_dir.mkdir()
    inputs = {
        "image": (1, 3, 288, 384),
        "ref_shallow": (1, 16, 72, 96),
        "ref_middle": (1, 24, 36, 48),
        "ref_deep": (1, 48, 18, 24),
    }
    outputs = {"class_id": (1, 288, 384), "seam_probability": (1, 288, 384)}
    names = [*inputs, *outputs]
    engine_path = asset_dir / "near.engine"
    engine_path.write_bytes(b"test engine")
    manifest = {
        "name": "near_seam_v1",
        "classes": ["background", "green_supply", "black_core", "orange_injured", "blue_danger"],
        "engine_file": engine_path.name,
        "engine_build": {"tensorrt": "10.3.0"},
        "evaluated_seam_decoding": {"probability_threshold": .45, "dilation_kernel_px_raw": [7, 7]},
        "inputs": {},
        "sha256": {engine_path.name: hashlib.sha256(engine_path.read_bytes()).hexdigest()},
    }
    for value, name in enumerate(tuple(inputs)[1:], 1):
        feature = asset_dir / f"{name}.bin"
        np.full(inputs[name], value, np.float32).tofile(feature)
        manifest["inputs"][name] = {"file": feature.name}
        manifest["sha256"][feature.name] = hashlib.sha256(feature.read_bytes()).hexdigest()
    manifest_path = asset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    class Context:
        def __init__(self) -> None:
            self.addresses = {}
            self.image_channel_values = []
            self.reference_values = []

        def set_tensor_address(self, name, address):
            self.addresses[name] = address
            return True

        def execute_async_v3(self, *, stream_handle):
            assert stream_handle == 123

            def tensor(name, shape, dtype):
                return np.ctypeslib.as_array(
                    (dtype * int(np.prod(shape))).from_address(self.addresses[name])
                ).reshape(shape)

            self.image_channel_values.append(tensor("image", inputs["image"], c.c_float)[0, :, 0, 0].copy())
            self.reference_values.append([
                tensor(name, inputs[name], c.c_float).flat[0] for name in tuple(inputs)[1:]
            ])
            labels = tensor("class_id", outputs["class_id"], c.c_int32)
            seam = tensor("seam_probability", outputs["seam_probability"], c.c_float)
            labels.fill(0)
            seam.fill(0)
            labels[0, 165:200, 140:210] = 1
            seam[0, 165:200, 174:176] = .9
            labels[0, 210:235, 180:204] = 4
            return True

    class Logger:
        ERROR = 0

        def __init__(self, *args):
            pass

    context, cuda = Context(), FakeCuda()
    engine = SimpleNamespace(
        num_io_tensors=len(names), get_tensor_name=names.__getitem__,
        get_tensor_shape={**inputs, **outputs}.__getitem__,
        get_tensor_dtype=lambda name: "int32" if name == "class_id" else "float32",
        get_tensor_mode=lambda name: "input" if name in inputs else "output",
        create_execution_context=lambda: context,
    )
    trt = SimpleNamespace(
        __version__="10.3.0", int32="int32", float32="float32",
        TensorIOMode=SimpleNamespace(INPUT="input", OUTPUT="output"), Logger=Logger,
        Runtime=lambda logger: SimpleNamespace(deserialize_cuda_engine=lambda data: engine),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setattr(near_seam, "CudaRuntime", lambda: cuda)

    frame = CameraFrame(27, 456_000_000, np.full((616, 820, 3), (96, 110, 125), np.uint8))
    data = yaml.safe_load(RUNTIME.read_text())
    data["near_detection"] = {"mode": "model", "model_manifest_path": "near_v1/manifest.json"}
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(yaml.safe_dump(data))
    config = load_runtime_config(config_path)
    assert config.near_detection.model_manifest_path == manifest_path
    with config.near_detection.detector(PROFILE, config.near_camera.image_size) as detector:
        result = detector.detect(frame)
    assert context.image_channel_values[-1] == pytest.approx(np.array([125, 110, 96]) / 255)
    assert context.reference_values == [[1, 2, 3], [1, 2, 3]]
    assert cuda.calls.count("cudaMalloc") == len(names)
    assert not cuda.buffers

    assert result.image_size == RAW_SIZE
    assert result.coordinate_system == "raw_pixel"
    assert (result.frame_sequence, result.captured_timestamp_ns) == (27, 456_000_000)
    assert result.published_timestamp_ns >= result.captured_timestamp_ns
    green = [item for item in result.targets if item.appearance_class is TargetClass.GREEN_SUPPLY]
    assert len(green) == 2 and green[0].component_id == green[1].component_id
    assert all(item.inside_closure for item in green)
    assert green[0].center.u < 375 < green[1].center.u
    cargo = observe_near_cargo(result)
    assert cargo.classes.count(TargetClass.GREEN_SUPPLY) == 2
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) == "near_cargo_blue_danger"

    (asset_dir / "ref_deep.bin").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="ref_deep.bin: SHA256"):
        with config.near_detection.detector(PROFILE, RAW_SIZE):
            pytest.fail("The model must reject a mismatched reference")
    data["near_detection"]["mode"] = "hsv"
    config_path.write_text(yaml.safe_dump(data))
    config = load_runtime_config(config_path)
    with config.near_detection.detector(PROFILE, RAW_SIZE) as detector:
        assert not detector.detect(frame).danger_present
