from __future__ import annotations

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rescue_vision.app import match_runtime
from rescue_vision.app.match import MatchSequence, configure_match_team_color
from rescue_vision.config import load_runtime_config
from rescue_vision.world import RegionKind, TeamColor


@pytest.mark.parametrize(
    "entry", ["match", "match_nb", "match_cc", "match_strategy", "grab_transport"]
)
@pytest.mark.parametrize("color", [None, "red", "blue", "unknown"])
def test_cli_team_color(entry, color, monkeypatch) -> None:
    module = importlib.import_module(f"rescue_vision.app.{entry}")
    run = MagicMock()
    monkeypatch.setattr(match_runtime, "_run_hardware", run)
    if hasattr(module, "_run_hardware"):
        monkeypatch.setattr(module, "_run_hardware", run)
    argv = [entry, "--config", "configs/runtime.match.yaml"]
    if color is not None:
        argv.extend(["--team-color", color])
    monkeypatch.setattr(sys, "argv", argv)

    if color == "unknown":
        with pytest.raises(SystemExit) as error:
            module.main()
        assert error.value.code == 2
        run.assert_not_called()
    else:
        module.main()
        assert run.call_args.kwargs["team_color"] == color


@pytest.mark.parametrize(
    "yaml_color, override, expected",
    [
        (TeamColor.RED, None, TeamColor.RED),
        (TeamColor.BLUE, None, TeamColor.BLUE),
        (TeamColor.RED, "red", TeamColor.RED),
        (TeamColor.BLUE, "blue", TeamColor.BLUE),
        (TeamColor.RED, "blue", TeamColor.BLUE),
        (TeamColor.BLUE, "red", TeamColor.RED),
    ],
)
def test_runtime_applies_team_color_before_sequence_assembly(
    yaml_color, override, expected, monkeypatch,
) -> None:
    import rescue_vision.config as config_module

    loaded = load_runtime_config("configs/runtime.match.yaml")
    config = configure_match_team_color(loaded, yaml_color)
    monkeypatch.setattr(config_module, "load_runtime_config", lambda path: config)
    channel = MagicMock()
    controller = MagicMock()
    monkeypatch.setattr(type(config.uart), "build_channel", lambda self: channel)
    monkeypatch.setattr(type(config.motion), "build_controller", lambda self, ch: controller)

    class AssemblyComplete(Exception):
        pass

    def inspect_config(effective):
        assert effective.world.team_color is expected
        assert effective.world.static_map is config.world.static_map
        assert effective.localization.fusion.initial_pose == config.match.start_pose(4).pose
        own_material = next(
            region for region in effective.world.mission_regions()
            if region.kind is RegionKind.OWN_MATERIAL
        )
        assert own_material.region_id == f"{expected.value}-material"
        sequence = MatchSequence.from_app_config(effective)
        assert sequence._team_color is expected
        assert sequence._safe_zone_d2_target().y * (
            1 if expected is TeamColor.RED else -1
        ) > 0
        raise AssemblyComplete

    with pytest.raises(AssemblyComplete):
        match_runtime._run_hardware(
            Path("configs/runtime.match.yaml"),
            supervised_stop_ready=True,
            team_color=override,
            start_area=4,
            sequence_factory=inspect_config,
            log_dir=None,
        )

    assert config.world.team_color is yaml_color
    channel.start.assert_not_called()
    controller.synchronize.assert_not_called()


def test_team_color_round_trip_preserves_routes_and_start_pose() -> None:
    original = load_runtime_config("configs/runtime.match.yaml")
    blue = configure_match_team_color(original, TeamColor.BLUE)
    for attribute in ("safe_zone_fallback_target_field", "safe_zone_injured_target_field"):
        red_point = getattr(original.match, attribute)
        blue_point = getattr(blue.match, attribute)
        assert (blue_point.x, blue_point.y) == (-red_point.x, -red_point.y)
    assert blue.localization is original.localization
    assert blue.match.start_poses == original.match.start_poses
    assert configure_match_team_color(blue, TeamColor.RED) == original
    assert configure_match_team_color(blue, TeamColor.BLUE) == blue
