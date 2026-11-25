"""Driver arithmetic, firmware staging and lens controls without real hardware."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess

import pytest
import yaml

from rescue_vision.camera import jetson_focus as focus_module
from rescue_vision.camera.jetson_focus import JetsonFocus
from rescue_vision.config import load_runtime_config

DEPLOYMENT = Path(__file__).resolve().parents[1] / "deployment/jetson"


def test_kernel_timing_math_and_real_mode_register_geometry(tmp_path):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("C compiler is required for kernel arithmetic software tests")
    subprocess.run([compiler, "-std=c11", "-Wall", "-Wextra", "-Werror",
        "-I" + str(DEPLOYMENT / "imx708"), str(DEPLOYMENT / "imx708/timing_test.c"),
        "-o", str(tmp_path / "timing-test")], check=True)
    subprocess.run([str(tmp_path / "timing-test")], check=True)
    source = (DEPLOYMENT / "imx708/imx708_mode_tbls.h").read_text()
    for mode, expected in (("4608x2592_14fps", (4608, 2592, 15648, 2650)),
                            ("2304x1296_56fps", (2304, 1296, 7824, 1336))):
        body = re.search(r"imx708_mode_" + mode + r"\[\] = \{(.*?)\n\};", source, re.S)[1]
        registers = {int(a, 16): int(b, 16) for a, b in re.findall(r"\{(0[xX][0-9a-fA-F]+),\s*(0[xX][0-9a-fA-F]+)\}", body)}
        word = lambda address: registers[address] * 256 + registers[address + 1]
        assert (word(0x034C), word(0x034E), word(0x0342), word(0x0340)) == expected


def test_focus_ioctl_holds_runtime_pm_fd_and_closes_idempotently(monkeypatch):
    calls = []
    monkeypatch.setattr(focus_module.os, "open", lambda path, flags: calls.append((path, flags)) or 41)
    monkeypatch.setattr(focus_module.os, "close", lambda fd: calls.append(("close", fd)))
    def ioctl(fd, command, payload, *args):
        assert fd == 41
        identifier, value = struct.unpack("=Ii", payload)
        assert identifier == focus_module.V4L2_CID_FOCUS_ABSOLUTE
        calls.append((command, value))
        if command == focus_module.VIDIOC_G_CTRL:
            payload[:] = struct.pack("=Ii", identifier, 480)
    monkeypatch.setattr(focus_module.fcntl, "ioctl", ioctl)
    lens = JetsonFocus(Path("/dev/v4l-subdev-focus"), 480)
    lens.start()
    assert not any(item[0] == "close" for item in calls)
    lens.stop()
    lens.stop()
    assert calls[-1] == ("close", 41)
    assert sum(item[0] == "close" for item in calls) == 1


@pytest.mark.parametrize("failure", ["write", "readback"])
def test_focus_initialization_failure_releases_fd(monkeypatch, failure):
    closed = []
    monkeypatch.setattr(focus_module.os, "open", lambda *args: 42)
    monkeypatch.setattr(focus_module.os, "close", closed.append)
    def ioctl(fd, command, payload, *args):
        if failure == "write":
            raise OSError("simulated lens I2C failure")
        if command == focus_module.VIDIOC_G_CTRL:
            payload[:] = struct.pack("=Ii", focus_module.V4L2_CID_FOCUS_ABSOLUTE, 200)
    monkeypatch.setattr(focus_module.fcntl, "ioctl", ioctl)
    with pytest.raises((OSError, RuntimeError)):
        JetsonFocus(Path("/dev/test-focus"), 480).start()
    assert closed == [42]


@pytest.mark.parametrize("device,position,accepted", [(None, None, True),
    ("/dev/focus", 480, True), (None, 480, False), ("/dev/focus", None, False),
    ("relative", 480, False), ("/dev/focus", 1024, False), ("/dev/focus", True, False)])
def test_focus_fields_are_jetson_only_and_do_not_reuse_pi_units(tmp_path, device, position, accepted):
    raw = yaml.safe_load(Path("configs/runtime.jetson.match.yaml").read_text())
    raw["camera"].update(focus_device=device, focus_position=position)
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(raw))
    if accepted:
        config = load_runtime_config(path)
        assert config.camera.focus_position == position
        assert config.camera.lens_position is None
    else:
        with pytest.raises(ValueError):
            load_runtime_config(path)


def test_pi_camera_rejects_jetson_focus_fields(tmp_path):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw["camera"].update(backend="picamera2", csi_port=0,
                         focus_device="/dev/focus", focus_position=480)
    path = tmp_path / "pi.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="only apply to Jetson"):
        load_runtime_config(path)


@pytest.mark.parametrize("focus_fails", [False, True])
def test_camera_focus_opens_after_first_frame_and_parks_before_power_off(monkeypatch, focus_fails):
    from rescue_vision.camera import jetson_source as camera_module
    events = []
    class Process:
        def poll(self): return None
        def send_signal(self, value): events.append("interrupt")
        def wait(self, timeout): events.append("wait")
    class Lens:
        def __init__(self, device, position): pass
        def start(self):
            events.append("lens_start")
            if focus_fails:
                raise OSError("simulated control failure")
        def stop(self): events.append("lens_stop")
    def first_frame(source):
        with source._condition:
            events.append("frame")
            source._latest = object()
            source._condition.notify_all()
    monkeypatch.setattr(camera_module.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(camera_module.JetsonSource, "_reader", first_frame)
    monkeypatch.setattr(focus_module, "JetsonFocus", Lens)
    source = camera_module.JetsonSource((6, 4), 20, sensor_id=0,
                                      focus_device=Path("/dev/focus"), focus_position=480)
    if focus_fails:
        with pytest.raises(OSError, match="simulated control failure"):
            source.start()
    else:
        source.start()
        assert source._latest is None  # Never deliver the frame from before focus.
        source.stop()
    assert events == ["frame", "lens_start", "lens_stop", "interrupt", "wait"]
    assert source._output is None and source._process is None


def test_software_sources_are_pinned_and_uart_rule_targets_the_controller():
    source = json.loads((DEPLOYMENT / "sources.json").read_text())
    assert source["target"]["l4t"] == "36.4.3"
    assert all(re.fullmatch("[a-f0-9]{40}", item["commit"]) for item in source["sources"])
    rule = (DEPLOYMENT / "99-rescue-stm32.rules").read_text()
    assert 'KERNELS=="3100000.serial"' in rule
    assert 'DRIVERS=="serial-tegra"' in rule
    assert "ttyTCU0" not in rule
    assert (DEPLOYMENT / "imx708/COPYING").is_file()


def test_firmware_bus_lookup_uses_device_tree_identity_not_i2c_enumeration(tmp_path):
    spec = importlib.util.spec_from_file_location("prepare_jetson", DEPLOYMENT / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    devices = tmp_path / "devices"
    for number, port in ((10, 0), (9, 1)):
        parent = devices / f"i2c-{number}"
        parent.mkdir(parents=True)
        dt = tmp_path / "base/bus@0/cam_i2cmux" / f"i2c@{port}"
        dt.mkdir(parents=True)
        (parent / "of_node").symlink_to(dt)
    assert module.i2c_bus_for_node(module.CAM0, devices) == 10
    assert module.i2c_bus_for_node(module.CAM1, devices) == 9


@pytest.mark.parametrize("l4t", ["R36.4.3", "R36.4.4"])
def test_mixed_camera_overlay_preserves_cam0_and_routes_imx708_to_cam1(tmp_path, l4t):
    if not all(shutil.which(tool) for tool in ("dtc", "fdtoverlay", "fdtget", "fdtput")):
        pytest.skip("Device-tree compiler tools are required")
    spec = importlib.util.spec_from_file_location("prepare_jetson", DEPLOYMENT / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # A minimal reference graph: compile the actual production overlay against it.
    source = tmp_path / "reference.dts"
    source.write_text('''/dts-v1/;
/ {
    gpio: gpio { gpio-controller; #gpio-cells = <2>; };
    bus@0 {
        cam_i2cmux {
            i2c@0 { rbpcv2_imx219_a@10 {
                status = "okay";
                ports { port@0 { near_out: endpoint { remote-endpoint = <&rbpcv2_imx219_csi_in0>; }; }; };
            }; };
            i2c@1 { rbpcv2_imx219_c@10 { status = "okay"; }; };
        };
        csi {
            rbpcv2_imx219_csi_in0: endpoint0 { remote-endpoint = <&near_out>; };
            rbpcv2_imx219_csi_in1: endpoint1 { };
        };
    };
    tegra-camera-platform { modules { module1 { drivernode0 { }; }; }; };
};
''')
    base, overlay, merged = (tmp_path / name for name in ("base.dtb", "overlay.dtbo", "merged.dtb"))
    for src, dest in ((source, base), (DEPLOYMENT / "imx219-cam0-imx708-cam1.dts", overlay)):
        subprocess.run(["dtc", "-q", "-@", "-I", "dts", "-O", "dtb", "-o", str(dest), str(src)], check=True)
    module.configure_sensor_lookup(overlay, base, l4t, cam1_bus=11)
    subprocess.run(["fdtoverlay", "-i", str(base), "-o", str(merged), str(overlay)], check=True)
    graph = module.verify_graph(merged)
    assert graph["camera0"] == module.NEAR
    assert graph["camera1"] == module.SENSOR
    assert graph["cam1_graph_reciprocal"]
    assert module.property_value(merged, module.SENSOR, "reset-gpios", "x").split()[1:] == ["a0", "0"]
    assert module.property_value(merged, module.DRIVER_NODE, "sysfs-device-tree").endswith(module.SENSOR)
    if l4t == "R36.4.3":
        assert module.property_value(merged, module.DRIVER_NODE, "devname") == "imx708 11-001a"
    else:
        assert "devname" not in module.run("fdtget", "-p", str(merged), module.DRIVER_NODE).splitlines()
    subprocess.run(["fdtput", "-t", "s", str(merged), module.SENSOR + "/mode1", "tegra_sinterface", "serial_b"], check=True)
    with pytest.raises(ValueError, match="serial_b != serial_c"):
        module.verify_graph(merged)


def test_jetson_camera_roles_follow_near_cam0_far_cam1_wiring():
    config = load_runtime_config(Path("configs/runtime.jetson.match.yaml"))
    assert (config.camera.sensor_id, config.camera.sensor_mode) == (1, 1)
    assert (config.near_camera.sensor_id, config.near_camera.sensor_mode) == (0, 3)
