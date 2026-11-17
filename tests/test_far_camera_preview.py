"""Argus stage selection, reversible ISP installation and device-free preview."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import importlib
from itertools import chain, repeat
import json
from pathlib import Path
import shutil
from time import monotonic_ns
from unittest.mock import Mock

import numpy as np
import pytest

from rescue_vision.camera.build import build_camera_source
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.camera import jetson_tuning as tuning
from rescue_vision.camera.tuning_preview import frame_statistics, run_tuning_preview
from rescue_vision.config import load_runtime_config

TEMPLATE = Path("deployment/jetson/rescue_imx708_cam1.isp").read_text()


def test_argus_controls_reach_both_capture_paths_without_changing_defaults(tmp_path):
    camera = load_runtime_config("configs/runtime.match.yaml").camera
    assert not any(item.startswith(("wbmode=", "tnr-", "ee-")) for item in build_camera_source(camera).command())
    controls = tuning.ArgusControls("daylight", "off", 0.25, "high-quality", 0.5)
    expected = {"wbmode=5", "tnr-mode=0", "tnr-strength=0.25", "ee-mode=2", "ee-strength=0.5"}
    source = build_camera_source(camera, argus_controls=controls)
    assert expected <= set(source.command())
    feedback = build_camera_source(replace(camera, argus_metadata_plugin=tmp_path / "metadata.so"), argus_controls=controls)
    assert expected <= set(feedback._capture_command(42))
    assert "exposuretimerange=4000000 4000000" in source.command()


@pytest.mark.parametrize("kwargs", [
    {"denoise": "bad"}, {"white_balance": "manual"}, {"edge_enhancement": "bad"},
    {"denoise_strength": float("nan")}, {"denoise_strength": -0.5}, {"edge_enhancement_strength": 1.01},
])
def test_invalid_argus_controls_are_rejected(kwargs):
    with pytest.raises(ValueError):
        tuning.ArgusControls(**kwargs)


@pytest.mark.parametrize("module", tuning.ISP_MODULES)
def test_isp_modules_are_independent_and_preserve_unknown_assignments(module):
    text = tuning.render_isp(TEMPLATE, frozenset({module}), previous="custom.setting = 3;\n")
    assert "custom.setting = 3;" in text
    assert ("opticalBlack.manualBiasR = 64;" in text) == (module == "black-level")
    assert ("awb.GrayLineSlope" in text) == (module == "awb")
    assert ("1.53743000" in text) == (module == "ccm")
    assert ("controlPointR[0][0]" in text) == (module == "lsc")
    if module != "black-level":
        assert "opticalBlack.manualBiasR = 0;" in text
    if module != "ccm":
        assert "colorCorrection.srgbMatrix[0] = {1.0, 0.0, 0.0};" in text
    state = "TRUE" if module == "lsc" else "FALSE"
    assert f"ap15Function.lensShading = {state};" in text
    assert f"lensShading.correction_type.enableLSC = {state};" in text


def test_all_stages_reuse_authority_and_lsc_can_be_scaled():
    modules = frozenset(tuning.ISP_MODULES)
    selected = tuning.render_isp(TEMPLATE, modules)
    template_assignments = {line for line in TEMPLATE.splitlines() if tuning._isp_group(line)}
    disabled_switches = {"ap15Function.lensShading = FALSE;", "lensShading.correction_type.enableLSC = FALSE;"}
    enabled_switches = {line.replace("FALSE", "TRUE") for line in disabled_switches}
    assert disabled_switches <= template_assignments
    assert set(selected.splitlines()[1:]) == (template_assignments - disabled_switches) | enabled_switches
    assert tuning.render_isp(TEMPLATE, modules, lsc_strength=1.35) == selected
    unity = tuning.render_isp(TEMPLATE, modules, lsc_strength=0)
    assert "controlPointR[0][0] = 1.0000;" in unity
    assert "controlPointR[4][4] = 1.0000;" in unity
    half = tuning.render_isp(TEMPLATE, modules, lsc_strength=0.675, black_level_dn=32)
    assert "controlPointR[0][0] = 3.3362;" in half
    assert "opticalBlack.manualBiasR = 32;" in half
    assert "opticalBlack.float.manualBiasR = 0.03128055;" in half


@pytest.mark.parametrize("kwargs", [{"lsc_strength": 1}, {"black_level_dn": 64}])
def test_stage_values_require_their_stage(kwargs):
    with pytest.raises(ValueError):
        tuning.render_isp(TEMPLATE, frozenset(), **kwargs)


@pytest.mark.parametrize("failure", [None, "capture", "restart"])
def test_isp_restores_bytes_after_capture_or_restart_failure(tmp_path, monkeypatch, failure):
    path = tmp_path / "camera.isp"
    path.write_bytes(b"original tuning\n")
    calls = []
    failed_restart = False
    def run(command):
        nonlocal failed_restart
        calls.append(command)
        if command[0] == "install":
            shutil.copyfile(command[-2], command[-1])
        elif failure == "restart" and not failed_restart:
            failed_restart = True
            raise RuntimeError("restart failed")
    monkeypatch.setattr(tuning, "_run_privileged", run)
    def capture():
        with tuning.temporary_isp(path, "selected tuning\n", tmp_path):
            assert path.read_text() == "selected tuning\n"
            if failure == "capture":
                raise RuntimeError("capture failed")
    if failure:
        with pytest.raises(RuntimeError, match="failed"):
            capture()
    else:
        capture()
    assert path.read_bytes() == b"original tuning\n"
    assert (tmp_path / "isp.original").read_bytes() == b"original tuning\n"
    assert sum(command[0] == "systemctl" for command in calls) == 2
    assert json.loads((tmp_path / "isp.restore.json").read_text())["original_exists"] is True


def test_temporary_isp_is_removed_if_no_original_existed(tmp_path, monkeypatch):
    path = tmp_path / "new.isp"
    def run(command):
        if command[0] == "install":
            shutil.copyfile(command[-2], command[-1])
        elif command[0] == "rm":
            Path(command[-1]).unlink()
    monkeypatch.setattr(tuning, "_run_privileged", run)
    with tuning.temporary_isp(path, "new", tmp_path):
        assert path.read_text() == "new"
    assert not path.exists()


def sample():
    pixels = np.zeros((4, 6, 3), dtype=np.uint8)
    pixels[0, 0, 0] = 255
    return CameraFrame(7, monotonic_ns(), pixels, {"requested_exposure_time_us": 4000})


def test_statistics_distinguish_requested_from_actual():
    frame = sample()
    report = frame_statistics(frame)
    assert report["requested_exposure_time_us"] == 4000
    assert report["exposure_time_us"] is None and report["digital_gain"] is None
    assert report["any_channel_clipped_pct"] == pytest.approx(100 / 24)
    assert report["median_gray"] == 0 and frame.image_bgr[0, 0, 0] == 255


def test_preview_closes_partially_started_camera(tmp_path):
    source = Mock()
    source.start.side_effect = RuntimeError("start failed")
    with pytest.raises(RuntimeError, match="start failed"):
        run_tuning_preview(source, tmp_path, headless=True, duration_s=0.01)
    source.stop.assert_called_once_with()


def test_headless_preview_saves_native_frame_and_closes_camera(tmp_path):
    source = Mock(image_size=(6, 4))
    frame = sample()
    source.read.side_effect = chain([frame], repeat(TimeoutError()))
    run_tuning_preview(source, tmp_path, headless=True, duration_s=0.01, record_interval_s=0)
    source.stop.assert_called_once_with()
    report = json.loads((tmp_path / "statistics.jsonl").read_text())
    assert report["sequence"] == 7 and report["frame_timestamp_ns"] == frame.timestamp_ns
    assert len(list((tmp_path / "recording/frames").glob("*.png"))) == 1


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "manual_tests"))
    return importlib.import_module("far_camera_preview")


def test_cli_dry_run_composes_stages_without_hardware_or_writes(cli, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "temporary_isp", Mock(side_effect=AssertionError("ISP opened")))
    monkeypatch.setattr(cli, "run_tuning_preview", Mock(side_effect=AssertionError("camera opened")))
    target = tmp_path / "not-created"
    cli.main(["--dry-run", "--isp-modules", "black-level", "awb", "ccm", "lsc",
              "--exposure-us", "2000", "--ev", "1", "--sensor-id", "0",
              "--white-balance", "auto", "--analogue-gain", "4", "4",
              "--digital-gain", "1", "1", "--tnr", "off", "--ee", "off",
              "--colorimetry", "bt601", "--output-dir", str(target)])
    plan = json.loads(capsys.readouterr().out)
    assert {"exposuretimerange=2000000 2000000", "exposurecompensation=1.0", "sensor-id=0",
            "gainrange=4.0 4.0", "ispdigitalgainrange=1.0 1.0", "wbmode=1", "tnr-mode=0", "ee-mode=0"} <= set(plan["command"])
    assert any("colorimetry=bt601" in arg for arg in plan["command"])
    assert plan["restart_argus"] is True and not target.exists()


def test_cli_unchanged_isp_and_auto_exposure_are_independent(cli, capsys):
    cli.main(["--dry-run", "--exposure-us", "auto", "--ev", "0"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["restart_argus"] is False
    assert not any(arg.startswith("exposuretimerange=") for arg in plan["command"])
    assert plan["camera"]["exposure_time_us"] is None


@pytest.mark.parametrize("args", [
    ["--isp-modules", "none", "awb"], ["--lsc-strength", "1"],
    ["--isp-modules", "none", "--black-level-dn", "64"],
    ["--analogue-gain", "4", "2"], ["--tnr-strength", "nan"], ["--ev", "3"],
])
def test_cli_rejects_invalid_combinations_before_capture(cli, args):
    with pytest.raises(SystemExit) as error:
        cli.main(["--dry-run", *args])
    assert error.value.code == 2


def test_cli_closes_preview_before_restoring_isp(cli, tmp_path, monkeypatch):
    events = []
    @contextmanager
    def isp(*_):
        events.append("install")
        try:
            yield
        finally:
            events.append("restore")
    def preview(*_, **__):
        events.append("capture closed")
        raise RuntimeError("capture failed")
    monkeypatch.setattr(cli, "temporary_isp", isp)
    monkeypatch.setattr(cli, "run_tuning_preview", preview)
    with pytest.raises(RuntimeError, match="capture failed"):
        cli.main(["--isp-modules", "none", "--headless", "--duration-seconds", "1",
                  "--output-dir", str(tmp_path / "session")])
    assert events == ["install", "capture closed", "restore"]
