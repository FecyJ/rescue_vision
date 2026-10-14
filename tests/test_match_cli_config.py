from __future__ import annotations

import importlib
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from rescue_vision.app import match_runtime
from rescue_vision.config import load_runtime_config


ROOT = Path(__file__).resolve().parents[1]


def test_formal_cli_defaults_and_explicit_profiles(monkeypatch):
    from rescue_vision.app import match

    run = Mock()
    monkeypatch.setattr(match_runtime, "_run_hardware", run)
    monkeypatch.setattr(sys, "argv", ["match", "--team-color", "red", "--start-area", "2"])
    match.main()
    assert run.call_args.args == (Path("configs/runtime.match.yaml"),)
    assert run.call_args.kwargs["near_preview_profile"] == Path("configs/near_camera.white_board.yaml")
    assert not {"supervised_stop_ready", "jpeg_quality", "observer_image_interval_s"} & run.call_args.kwargs.keys()
    monkeypatch.setattr(sys, "argv", ["match", "--config", "custom.yaml", "--near-preview-profile", "near.yaml"])
    match.main()
    assert run.call_args.args == (Path("custom.yaml"),)
    assert run.call_args.kwargs["near_preview_profile"] == Path("near.yaml")


@pytest.mark.parametrize("entry", ["match", "match_run", "match_nb", "match_cc", "match_strategy", "grab_transport"])
@pytest.mark.parametrize("option", [
    ["--supervised-physical-stop-ready"],
    ["--jpeg-quality", "80"],
    ["--observer-image-interval-seconds", "1.0"],
])
def test_removed_cli_options_are_not_silently_accepted(monkeypatch, entry, option):
    module = importlib.import_module(f"rescue_vision.app.{entry}")
    run = Mock()
    monkeypatch.setattr(match_runtime, "_run_hardware", run)
    if hasattr(module, "_run_hardware"):
        monkeypatch.setattr(module, "_run_hardware", run)
    monkeypatch.setattr(sys, "argv", [entry, "--config", "configs/runtime.match.yaml", *option])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    run.assert_not_called()


@pytest.mark.parametrize("quality, interval_s", [(1, .001), (73, .35), (100, 2.0)])
def test_observer_settings_load_from_yaml(tmp_path, quality, interval_s):
    data = yaml.safe_load((ROOT / "configs/runtime.match.yaml").read_text())
    data["remote"].update(jpeg_quality=quality, observer_image_interval_s=interval_s)
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(data))
    remote = load_runtime_config(path).remote
    assert remote.jpeg_quality == quality
    assert remote.observer_image_interval_s == interval_s


@pytest.mark.parametrize("key, value", [
    ("jpeg_quality", 0), ("jpeg_quality", 101), ("jpeg_quality", True), ("jpeg_quality", 80.5),
    ("observer_image_interval_s", 0), ("observer_image_interval_s", -1),
    ("observer_image_interval_s", float("nan")), ("observer_image_interval_s", float("inf")),
    ("observer_image_interval_s", True),
])
def test_observer_yaml_rejects_invalid_encoder_and_interval_values(tmp_path, key, value):
    data = yaml.safe_load((ROOT / "configs/runtime.match.yaml").read_text())
    data["remote"][key] = value
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=f"remote.{key}"):
        load_runtime_config(path)


def test_runtime_passes_yaml_observer_settings_to_transport_and_closes_it(monkeypatch, tmp_path):
    from test_match_actions import test_hardware_entry_reaches_control_without_building_fusion

    test_hardware_entry_reaches_control_without_building_fusion(
        monkeypatch, tmp_path, failure_phase=None,
        capture_enabled=False, near_capture_enabled=False, raw_capture_enabled=False,
        raw_before_start=False, near_preview_mode=None, raw_inference_enabled=False,
        remote_observer_settings=(73, .35),
    )
