"""Platform selection, fixed pose contract and device-free Jetson regressions."""
from __future__ import annotations

import ctypes as c
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from rescue_vision.camera.build import build_camera_source
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.camera.jetson_source import JetsonSource
from rescue_vision.config import load_runtime_config
from rescue_vision.perception import tensorrt_yolo26_pose as module
from rescue_vision.perception.pose_postprocess import letterbox_bgr_to_rgb, parse_yolo26_pose_output
from rescue_vision.perception.types import TargetClass


@pytest.fixture
def assets(tmp_path):
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"test engine")
    keys = ["ground_anchor", "image_left_landmark", "image_right_landmark"]
    columns = ["x1", "y1", "x2", "y2", "confidence", "class_id"]
    for key in keys:
        columns.extend(f"{key}_{suffix}" for suffix in ("x", "y", "confidence"))
    manifest = dict(classes=[item.value for item in module.POSE_MODEL_CLASSES],
        keypoints=keys, keypoint_shape=[3, 3], active_keypoints_by_class=[[0]]*5+[[0, 1, 2]],
        preprocess=dict(size=[640, 640], color="RGB", layout="NCHW", scale="1/255",
            resize="centered letterbox", padding_value=114), output_columns=columns,
        engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(), tensorrt_version="10.7.0")
    path = tmp_path / "model.json"
    path.write_text(json.dumps(manifest))
    return engine, path, manifest


@pytest.mark.parametrize("key,value", [("classes", []), ("keypoint_shape", [1,3]),
    ("classes", ["green", "black_core", "orange_injured", "blue_danger", "center_cross", "safe_zone"]),
    ("engine_sha256", "bad"), ("output_columns", []), ("preprocess", {})])
def test_manifest_rejects_wrong_contract_or_engine(assets, key, value):
    engine, path, manifest = assets
    manifest[key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        module.validate_manifest(engine, path)


class FakeCuda:
    def __init__(self):
        self.buffers = {}
        self.freed = []
        self.calls = []
        self.fail = None
        self.context = None

    def call(self, name, *args):
        self.calls.append(name)
        if self.fail == name:
            raise RuntimeError(f"injected {name} failure")
        if name in {"cudaMalloc", "cudaMallocHost"}:
            buffer = c.create_string_buffer(args[1])
            address = c.addressof(buffer)
            self.buffers[address] = buffer
            args[0]._obj.value = address
        elif name in {"cudaStreamCreate", "cudaStreamEndCapture", "cudaGraphInstantiateWithFlags"}:
            args[0 if name != "cudaStreamEndCapture" else 1]._obj.value = 123
        elif name == "cudaMemcpyAsync":
            c.memmove(args[0], args[1], args[2])
        elif name == "cudaGraphLaunch":
            self.context.execute_async_v3(stream_handle=123)
        elif name in {"cudaFree", "cudaFreeHost"}:
            self.freed.append(args[0].value)
            del self.buffers[args[0].value]


@pytest.fixture
def runtime(monkeypatch):
    cuda = FakeCuda()
    class Context:
        def __init__(self):
            self.bindings = {}
            self.detections = [
                [100, 100, 500, 500, .9, 5, 300, 450, .8, 450, 400, .7, 150, 400, .6],
            ]
        def set_tensor_address(self, name, address):
            self.bindings[name] = address
            return True
        def execute_async_v3(self, **kwargs):
            output = np.ctypeslib.as_array((c.c_float*4500).from_address(self.bindings["output0"])).reshape(300,15)
            output.fill(0)
            output[:len(self.detections)] = self.detections
            return True
    context = Context()
    cuda.context = context
    engine = SimpleNamespace(num_io_tensors=2, get_tensor_shape=lambda name: (1,3,640,640) if name=="images" else (1,300,15),
        get_tensor_dtype=lambda name: "float32", get_tensor_mode=lambda name: "input" if name=="images" else "output",
        create_execution_context=lambda: context)
    class Logger:
        ERROR = 0
        def __init__(self, *args): pass
    trt = SimpleNamespace(__version__="10.7.0", float32="float32", TensorIOMode=SimpleNamespace(INPUT="input",OUTPUT="output"),
        Logger=Logger, Runtime=lambda logger: SimpleNamespace(deserialize_cuda_engine=lambda blob: engine))
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setattr(module, "_CudaRuntime", lambda: cuda)
    return cuda, context


@pytest.mark.parametrize("graph", [False, True])
def test_tensorrt_bindings_pixels_graph_and_idempotent_close(assets, runtime, graph):
    engine, manifest, _ = assets
    cuda, _ = runtime
    backend = module.TensorRTYolo26PoseBackend(engine_path=engine, manifest_path=manifest, use_cuda_graph=graph)
    result = backend.infer(np.zeros((640,640,3),dtype=np.uint8))
    assert len(result)==1 and result[0].model_class_id==5
    assert result[0].keypoints[1].point.u == 150
    assert result[0].keypoints[1].confidence == pytest.approx(.6)
    assert ("cudaGraphLaunch" in cuda.calls) == graph
    backend.close()
    assert not cuda.buffers
    count = len(cuda.calls)
    backend.close()
    assert len(cuda.calls) == count
    with pytest.raises(RuntimeError, match="closed"):
        backend.infer(np.zeros((8,8,3),dtype=np.uint8))


def test_tensorrt_partial_initialization_releases_allocated_device_memory(assets, runtime):
    engine, manifest, _ = assets
    cuda, _ = runtime
    cuda.fail = "cudaMallocHost"
    with pytest.raises(RuntimeError, match="injected"):
        module.TensorRTYolo26PoseBackend(engine_path=engine, manifest_path=manifest)
    assert not cuda.buffers and len(cuda.freed)==1
    assert "cudaStreamDestroy" in cuda.calls


def test_shared_decode_rejects_nonfinite_class_and_masks_unused_keypoints():
    _, transform = letterbox_bgr_to_rgb(np.zeros((7,10,3),dtype=np.uint8), (640,640))
    output=np.array([[0,100,640,500,.5,np.nan,1,2,.7,3,4,.8,5,6,.9]],dtype=np.float32)
    with pytest.raises(ValueError, match="class ID"):
        parse_yolo26_pose_output(output,kpt_shape=(3,3),transform=transform,score_threshold=.01,max_detections=100)
    output[0,5]=3
    result=parse_yolo26_pose_output(output,kpt_shape=(3,3),transform=transform,score_threshold=.01,max_detections=100)
    assert result[0].keypoints[1].point is None
    assert result[0].keypoints[2].point is None


def jetson_raw():
    raw=yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["tensorrt"]={"enabled":True,"engine_path":"../../rescue_model/simreal_v2.engine",
        "manifest_path":"../../rescue_model/simreal_v2.json"}
    for index,key in enumerate(("camera","near_camera")):
        raw[key].update(backend="jetson",sensor_id=index,lens_position=None)
    return raw


def test_match_class_map_maps_two_model_ids_to_green_observations(assets, runtime, tmp_path):
    engine_path, manifest_path, manifest = assets
    manifest["classes"] = [
        "safe_zone", "green", "black_core", "orange_injured", "center_cross", "blue_danger", "green_dark",
    ]
    manifest["active_keypoints_by_class"] = [[0, 1, 2]] + [[0]] * 6
    manifest_path.write_text(json.dumps(manifest))

    raw = jetson_raw()
    raw["tensorrt"].update(
        engine_path=str(engine_path),
        manifest_path=str(manifest_path),
        class_map={"green": "green_supply", "green_dark": "green_supply"},
    )
    config_path = tmp_path / "match.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(config_path)

    _, context = runtime
    context.detections = [
        [40, 80, 100, 160, .95, 1, 70, 150, .9, 80, 150, .9, 60, 150, .9],
        [130, 80, 190, 160, .9, 6, 160, 150, .9, 170, 150, .9, 150, 150, .9],
        [40, 180, 100, 250, .85, 5, 70, 240, .9, 80, 240, .9, 60, 240, .9],
        [220, 80, 440, 300, .8, 0, 330, 290, .9, 420, 280, .9, 240, 280, .9],
    ]
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    frame = CameraFrame(1, time.monotonic_ns(), image, {})
    with config.build_target_pose_detector() as detector:
        result = detector.detect(frame, image, result_timestamp_ns=frame.timestamp_ns)

    assert [item.target_class for item in result.observations] == [
        TargetClass.GREEN_SUPPLY, TargetClass.GREEN_SUPPLY, TargetClass.BLUE_DANGER,
    ]
    assert all(item.keypoints[1].point is None and item.keypoints[2].point is None
               for item in result.model_detections[:3])
    zone, = result.field_features.safe_zones
    assert zone.image_left_landmark.undistorted.u == 240
    assert zone.image_right_landmark.undistorted.u == 420


@pytest.mark.parametrize(("label_for_first_id", "class_map", "error"), [
    ("green", {"green_dark": module.PoseModelClass.GREEN_SUPPLY}, "absent from classes"),
    ("green", {"black_core": module.PoseModelClass.BLACK_CORE}, "label 'green' has no"),
    ("green", {"green": module.PoseModelClass.BLACK_CORE}, "missing.*green_supply"),
    ("black_core", {"black_core": module.PoseModelClass.BLACK_CORE}, "unique names"),
    ("green", {"green": module.PoseModelClass.SAFE_ZONE, "safe_zone": module.PoseModelClass.GREEN_SUPPLY},
     "active_keypoints_by_class"),
])
def test_manifest_rejects_inconsistent_class_mapping(assets, label_for_first_id, class_map, error):
    engine, path, manifest = assets
    manifest["classes"][0] = label_for_first_id
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=error):
        module.validate_manifest(engine, path, class_map=class_map)


def test_match_config_rejects_unknown_program_class(tmp_path):
    raw = jetson_raw()
    raw["tensorrt"]["class_map"] = {"green": "green_suplpy"}
    config_path = tmp_path / "match.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="tensorrt.class_map.*green_suplpy"):
        load_runtime_config(config_path)


def test_jetson_config_selects_platform_without_hardware_import(tmp_path, monkeypatch):
    path=tmp_path/"jetson.yaml"
    path.write_text(yaml.safe_dump(jetson_raw()))
    config=load_runtime_config(path)
    assert config.inference_enabled
    assert config.tensorrt.engine_path == (tmp_path/"../../rescue_model/simreal_v2.engine").resolve()
    source=build_camera_source(config.camera)
    assert isinstance(source,JetsonSource) and source.sensor_id==0
    monkeypatch.setattr(module,"TensorRTYolo26PoseBackend",lambda **kwargs:kwargs)
    assert config.build_inference_backend()["max_detections"]==100
    assert config.build_match_sequence() is not None


@pytest.mark.parametrize("profile", ["match", "jetson.match"])
def test_jetson_profiles_restore_pi_orientation_before_publishing_frames(profile):
    config = load_runtime_config(f"configs/runtime.{profile}.yaml")
    for settings in (config.camera, config.near_camera):
        source = build_camera_source(settings)
        assert source.image_size == settings.image_size
        command = source.command()
        assert command[command.index("nvvidconv") + 1] == "flip-method=rotate-180"


def test_jetson_rotation_defaults_to_native_and_rejects_unsupported_angle(tmp_path):
    raw = jetson_raw()
    raw["camera"].pop("rotation_deg")
    path = tmp_path / "native.yaml"
    path.write_text(yaml.safe_dump(raw))
    source = build_camera_source(load_runtime_config(path).camera)
    assert "flip-method=none" in source.command()

    raw["camera"]["rotation_deg"] = 90
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=r"camera\.rotation_deg must be 0 or 180, got 90"):
        load_runtime_config(path)


@pytest.mark.parametrize("profile", ["match", "jetson.match"])
def test_match_far_camera_collects_more_light_without_extra_ev(profile):
    config = load_runtime_config(f"configs/runtime.{profile}.yaml")
    far = build_camera_source(config.camera).command()
    near = build_camera_source(config.near_camera).command()
    assert "exposuretimerange=4000000 4000000" in far
    assert config.camera.exposure_compensation_ev == 0.0
    assert all(not arg.startswith("exposurecompensation=") for arg in far)
    assert all(not arg.startswith(("gainrange=", "ispdigitalgainrange=")) for arg in far)
    assert "exposuretimerange=3500000 3500000" in near
    assert all(not arg.startswith("exposurecompensation=") for arg in near)


def test_jetson_exposure_compensation_is_only_applied_to_configured_camera():
    config = load_runtime_config("configs/runtime.match.yaml")
    far = build_camera_source(replace(config.camera, exposure_compensation_ev=1.0)).command()
    near = build_camera_source(config.near_camera).command()
    assert "exposurecompensation=1.0" in far
    assert all(not arg.startswith("exposurecompensation=") for arg in near)


def test_argus_metadata_and_gain_controls_use_camera_factory(tmp_path):
    raw = jetson_raw()
    raw["camera"].update(argus_metadata_plugin="libgstrescuenvarguscamerasrc.so",
                         analogue_gain_range=[4, 4], isp_digital_gain_range=[1, 2.5])
    path = tmp_path / "camera.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    source = build_camera_source(config.camera)
    command = source._capture_command(42)
    assert command[:3] == [sys.executable, "-m", "rescue_vision.camera.jetson_argus"]
    assert command[3:5] == [str(tmp_path / raw["camera"]["argus_metadata_plugin"]), "42"]
    assert command[5:8] == ["rescuenvarguscamerasrc", "name=camera", f"sensor-id={source.sensor_id}"]
    assert "gainrange=4.0 4.0" in command
    assert "ispdigitalgainrange=1.0 2.5" in command
    assert "appsink" in command and "fdsink" not in command
    assert "appsink" not in build_camera_source(config.near_camera)._capture_command(43)


@pytest.mark.parametrize("colorimetry", [None, "bt601", "bt709"])
def test_jetson_nv12_colorimetry_is_applied_before_conversion(tmp_path, colorimetry):
    raw = jetson_raw()
    raw["camera"]["nv12_colorimetry"] = colorimetry
    path = tmp_path / "camera.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    command = build_camera_source(config.camera).command()
    nv12_caps = command[command.index("nvvidconv") - 2]
    assert nv12_caps.startswith("video/x-raw(memory:NVMM)")
    assert nv12_caps.endswith(f",colorimetry={colorimetry}") if colorimetry else "colorimetry" not in nv12_caps


@pytest.mark.parametrize("limits", [[4, 2], [True, 2], [1, float("inf")], [2], [0, 1]])
def test_jetson_rejects_invalid_analogue_gain_range(tmp_path, limits):
    raw = jetson_raw()
    raw["camera"]["analogue_gain_range"] = limits
    path = tmp_path / "camera.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="camera.analogue_gain_range"):
        load_runtime_config(path)


@pytest.mark.parametrize("value", [-2.1, 2.1, float("nan"), True])
def test_jetson_rejects_invalid_exposure_compensation(tmp_path, value):
    raw = jetson_raw()
    raw["camera"]["exposure_compensation_ev"] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=r"camera\.exposure_compensation_ev"):
        load_runtime_config(path)


@pytest.mark.parametrize("mutation", ["same_sensor", "pi_port", "pi_focus", "missing_manifest", "score"])
def test_jetson_config_rejects_invalid_combinations(tmp_path,mutation):
    raw=jetson_raw()
    if mutation=="same_sensor":raw["near_camera"]["sensor_id"]=0
    elif mutation=="pi_port":raw["camera"]["csi_port"]=0
    elif mutation=="pi_focus":raw["camera"]["lens_position"]=.9
    elif mutation=="missing_manifest":raw["tensorrt"].pop("manifest_path")
    else:raw["tensorrt"]["backend_score_threshold"]=1.1
    path=tmp_path/"invalid.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):load_runtime_config(path)


def test_jetson_source_binary_pipe_stride_latest_frame_and_stalled_stop(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":2")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("GST_DEBUG", "2")
    original=subprocess.Popen
    children=[]
    def synthetic(command,**kwargs):
        assert "--no-position" in command[:command.index("nvarguscamerasrc")]
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert "DISPLAY" not in kwargs["env"]
        assert "WAYLAND_DISPLAY" not in kwargs["env"]
        assert kwargs["env"]["GST_DEBUG"] == "2"
        assert os.environ["DISPLAY"] == ":2"
        assert os.environ["WAYLAND_DISPLAY"] == "wayland-0"
        fd=int(next(x[3:] for x in command if x.startswith("fd=")))
        # BGR rows for width 6 require 2 bytes of row padding. Diagnostics use stdout.
        code="import os,sys,time; print('ARGUS diagnostic',flush=True); fd=int(sys.argv[1]); os.write(fd, bytes([7])*80); time.sleep(.15); os.write(fd,bytes([8])*80); time.sleep(30)"
        process=original([sys.executable,"-c",code,str(fd)],pass_fds=(fd,),stdout=subprocess.DEVNULL,
                         env=kwargs["env"])
        children.append(process)
        return process
    monkeypatch.setattr(subprocess,"Popen",synthetic)
    source=JetsonSource((6,4),20,sensor_id=0,exposure_time_us=2000)
    for _ in range(2):
        source.start()
        first=source.read()
        assert first.image_bgr.shape==(4,6,3) and np.all(first.image_bgr==7)
        assert not first.image_bgr.flags.writeable
        assert first.metadata["stride_bytes"]==20 and first.metadata["exposure_time_us"] is None
        second=source.read(timeout=1)
        assert second.sequence>first.sequence and np.all(second.image_bgr==8)
        assert second.timestamp_ns>first.timestamp_ns
        with pytest.raises(TimeoutError):source.read(timeout=.01)
        start=time.monotonic()
        source.stop()
        assert time.monotonic()-start<2.5
        source.stop()
    assert all(process.poll() is not None for process in children)


def test_jetson_source_exposure_units():
    source=JetsonSource((820,616),20,sensor_id=1,sensor_mode=2,exposure_time_us=3500)
    command=source.command()
    assert "exposuretimerange=3500000 3500000" in command
    assert "max-size-buffers=1" in command and "sensor-mode=2" in command
    assert "-e" in command


def test_jetson_framed_pipe_keeps_feedback_with_the_corresponding_bgr(monkeypatch, tmp_path):
    original = subprocess.Popen
    code = """
import json, signal, struct, sys, time
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
with open(int(sys.argv[1]), 'wb') as pipe:
    for value in (7, 8):
        metadata = json.dumps({'argus_capture_id': value + 40, 'sensor_exposure_ns': value * 1000,
                               'analogue_gain': float(value), 'sensor_timestamp_ns': value + 30}).encode()
        pipe.write(struct.pack('<I', len(metadata)) + metadata + bytes([value]) * 80)
        pipe.flush()
        time.sleep(.15)
    time.sleep(10)
"""

    def synthetic(command, **kwargs):
        return original([sys.executable, "-c", code, command[4]], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", synthetic)
    source = JetsonSource((6, 4), 20, sensor_id=0, exposure_time_us=2000,
                          argus_metadata_plugin=tmp_path / "metadata.so")
    with source:
        for value in (7, 8):
            frame = source.read(timeout=1)
            assert np.all(frame.image_bgr == value)
            assert frame.metadata["argus_capture_id"] == value + 40
            assert frame.metadata["exposure_time_us"] == value
            assert frame.metadata["requested_exposure_time_us"] == 2000
            assert frame.metadata["sensor_timestamp_ns"] == value + 30
            assert frame.timestamp_ns == frame.metadata["frame_received_timestamp_ns"]


@pytest.mark.parametrize("ignore_interrupt", [False, True])
def test_jetson_stop_drains_eos_and_bounds_unresponsive_child(monkeypatch, tmp_path, ignore_interrupt):
    original = subprocess.Popen
    children = []
    marker = tmp_path / "eos-complete"
    def synthetic(command, **kwargs):
        fd = int(next(x[3:] for x in command if x.startswith("fd=")))
        # The shutdown payload exceeds pipe capacity: stopping the reader early
        # prevents graceful EOS and forces a kill instead of completing cleanup.
        code = '''import os, signal, sys, time
fd = int(sys.argv[1])
def finish(*args):
    for _ in range(1000):
        os.write(fd, bytes(80))
    open(sys.argv[2], 'w').write('released')
    sys.exit(0)
signal.signal(signal.SIGINT, signal.SIG_IGN if sys.argv[3] == 'True' else finish)
os.write(fd, bytes(80))
time.sleep(30)
'''
        child = original([sys.executable, "-c", code, str(fd), str(marker), str(ignore_interrupt)], pass_fds=(fd,))
        children.append(child)
        return child
    monkeypatch.setattr(subprocess, "Popen", synthetic)
    source = JetsonSource((6, 4), 20, sensor_id=0)
    source.start()
    started = time.monotonic()
    source.stop()
    assert time.monotonic() - started < 3
    assert children[0].poll() is not None
    assert marker.exists() is not ignore_interrupt
    assert source._thread is None and source._output is None
