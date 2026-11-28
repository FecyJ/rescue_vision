from __future__ import annotations

import importlib
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from rescue_vision.app import match_runtime
from rescue_vision.app.match import MatchSequence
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


@pytest.mark.parametrize("entry", ["match", "match_run"])
@pytest.mark.parametrize(
    "yaml_flags, cli_flags, expected, finals",
    [
        ((True, False, True), (), (True, False, True), False),
        ((False, False, False),
         ("--right-tip-inner-edge", "--d2-heading-hold", "--d2-retry"),
         (True, True, True), False),
        ((True, True, True),
         ("--no-right-tip-inner-edge", "--no-d2-heading-hold", "--no-d2-retry"),
         (False, False, False), False),
        ((False, True, True), ("--right-tip-inner-edge", "--no-d2-retry"), (True, True, False), False),
        ((False, True, False), (), (False, True, True), True),
        ((False, True, False), ("--no-d2-retry",), (False, True, False), True),
        ((False, True, False), ("--finals-single-pickup",), (False, True, True), False),
    ],
)
def test_match_feature_flags_override_only_explicit_yaml_values(
    monkeypatch, tmp_path, entry, yaml_flags, cli_flags, expected, finals,
):
    data = yaml.safe_load((ROOT / "configs/runtime.match.yaml").read_text(encoding="utf-8"))
    features = data["pre_match_features"]
    features["finals_single_pickup_enabled"] = finals
    yaml_right_tip, yaml_heading_hold, yaml_retry = yaml_flags
    features["right_tip_inner_edge_enabled"] = yaml_right_tip
    features["safe_zone_d2_final_heading_hold_enabled"] = yaml_heading_hold
    features["safe_zone_d2_retry"]["enabled"] = yaml_retry
    config_path = tmp_path / "match.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    config = load_runtime_config(config_path)

    right_tip, heading_hold, retry = expected
    expected_finals = finals or "--finals-single-pickup" in cli_flags

    def build_near_detector(self, *_args, d2_delivery_check):
        assert self.right_tip_inner_edge_enabled is right_tip
        assert d2_delivery_check is retry
        return nullcontext()

    class AssemblyChecked(Exception):
        pass

    def build_sequence(actual_config):
        assert actual_config.match.finals_single_pickup is expected_finals
        assert actual_config.near_field_grasp.collect_black_core is not expected_finals
        assert actual_config.match.safe_zone_d2_final_heading_hold_enabled is heading_hold
        assert actual_config.match.safe_zone_d2_retry == replace(
            config.match.safe_zone_d2_retry, enabled=retry,
        )
        raise AssemblyChecked

    monkeypatch.setattr(type(config.near_detection), "detector", build_near_detector)
    monkeypatch.setattr(type(config.uart), "build_channel", Mock(return_value=object()))
    monkeypatch.setattr(type(config.motion), "build_controller", Mock(return_value=object()))
    monkeypatch.setattr(MatchSequence, "from_app_config", build_sequence)
    monkeypatch.setattr(match_runtime, "_begin_time_named_log",
                        lambda *_args, **_kwargs: (None, sys.stdout, sys.stderr))
    module = importlib.import_module(f"rescue_vision.app.{entry}")
    monkeypatch.setattr(sys, "argv", [entry, "--config", str(config_path), *cli_flags])
    with pytest.raises(AssemblyChecked):
        module.main()

    assert yaml.safe_load(config_path.read_text(encoding="utf-8")) == data


@pytest.mark.parametrize("entry", ["match", "match_run", "grab_transport"])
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
        raw_before_start=False, near_preview_mode=None,
        remote_observer_settings=(73, .35),
    )
