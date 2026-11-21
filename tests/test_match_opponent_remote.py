"""正式控制装配使用同一主相机；远程失联/输入失败仍有实际运动。"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from rescue_vision.app import MatchSequence, MatchState, cluster_breakup, manual_capture, match_runtime
from rescue_vision.config.opponent_remote import OpponentRemoteConfig
from rescue_vision.perception import opponent_remote
from test_match_control_recovery import hardware
from test_opponent_remote import frame


@pytest.mark.parametrize("raw_inference", [False, True])
@pytest.mark.parametrize("input_failure", [False, True])
@pytest.mark.parametrize("observers", [False, True])
def test_remote_failure_is_isolated_and_camera_and_worker_close(
    hardware, monkeypatch, raw_inference, input_failure, observers,
):
    import rescue_vision.config as config_module

    config = config_module.load_runtime_config("configs/runtime.match.yaml")
    config = replace(config, opponent_remote=OpponentRemoteConfig(enabled=True, url="ws://localhost:8765/opponent"),
                     match=replace(config.match, raw_inference_enabled=raw_inference))
    monkeypatch.setattr(config_module, "load_runtime_config", lambda path: config)
    pipeline = manual_capture.build_camera_pipeline(config)
    pipeline.camera_model = object()
    remote = Mock()
    remote.poll.return_value = opponent_remote.RemoteOpponentState(False, "disconnected: offline")
    remote.join.return_value = True
    if input_failure:
        remote.submit.side_effect = RuntimeError("bad camera frame")
    factory = Mock(return_value=remote)
    monkeypatch.setattr(opponent_remote, "RemoteOpponent", factory)
    submitted = frame()
    prepared = []

    def pump(source, prepare, renderer, **kwargs):
        assert source is pipeline.source
        prepared.append(prepare(submitted))
        return hardware.camera

    monkeypatch.setattr(cluster_breakup, "CameraPerceptionPump", pump)
    steps = []

    def step(self, now_ns, **kwargs):
        steps.append(now_ns)
        self.state = MatchState.SEARCH_CLUSTER if len(steps) < 3 else MatchState.FINISH_STOP
        return self._decision(now_ns, .1, 0., "test_progress")

    monkeypatch.setattr(MatchSequence, "step", step)
    match_runtime._run_hardware(Path("configs/runtime.match.yaml"), log_dir=None, observers_enabled=observers)
    factory.assert_called_once_with(config.opponent_remote,
        calibration_path=config.geometry.intrinsics_path, camera_model=pipeline.camera_model)
    remote.start.assert_called_once()
    remote.submit.assert_called_once_with(submitted, rectified=not raw_inference)
    assert prepared == [submitted]
    assert steps[-1] - steps[0] <= 50_000_000
    assert any(call.args[:2] == (.1, 0.) for call in hardware.controller.drive_wheel_limited.call_args_list)
    assert remote.request_stop.call_count >= 1
    remote.join.assert_called_once_with(timeout=config.opponent_remote.timeout_s + 1)
    hardware.camera.stop.assert_called_once()


def test_remote_worker_is_reclaimed_after_assembly_failure(hardware, monkeypatch):
    import rescue_vision.config as config_module
    config = config_module.load_runtime_config("configs/runtime.match.yaml")
    config = replace(config, opponent_remote=OpponentRemoteConfig(enabled=True, url="ws://localhost:8765/opponent"))
    monkeypatch.setattr(config_module, "load_runtime_config", lambda path: config)
    manual_capture.build_camera_pipeline(config).camera_model = object()
    remote = Mock()
    monkeypatch.setattr(opponent_remote, "RemoteOpponent", Mock(return_value=remote))
    monkeypatch.setattr(cluster_breakup, "CameraPerceptionPump", Mock(side_effect=RuntimeError("assembly failed")))
    with pytest.raises(RuntimeError, match="assembly failed"):
        match_runtime._run_hardware(Path("configs/runtime.match.yaml"), log_dir=None)
    remote.request_stop.assert_called_once()
    remote.join.assert_called_once()


def test_remote_success_feeds_formal_decision_without_observers(hardware, monkeypatch):
    import rescue_vision.config as config_module

    config = config_module.load_runtime_config("configs/runtime.match.yaml")
    config = replace(config, opponent_remote=replace(config.opponent_remote, enabled=True, detour_to_d1=True))
    monkeypatch.setattr(config_module, "load_runtime_config", lambda path: config)
    pipeline = manual_capture.build_camera_pipeline(config)
    pipeline.camera_model = object()
    remote = Mock()
    obs = opponent_remote.OpponentObservation("pc", 0, 1, 5, 10, (1280, 720), (), {})
    remote.poll.return_value = opponent_remote.RemoteOpponentState(True, "available", obs)
    monkeypatch.setattr(opponent_remote, "RemoteOpponent", Mock(return_value=remote))
    observe = Mock()
    monkeypatch.setattr(MatchSequence, "observe_opponent", observe)

    def step(self, now_ns, **kwargs):
        observe.assert_called_once_with(obs, pipeline.ground_projector, config.camera.image_size)
        self.state = MatchState.FINISH_STOP
        return self._decision(now_ns, 0., 0., "test_complete")

    monkeypatch.setattr(MatchSequence, "step", step)
    match_runtime._run_hardware(Path("configs/runtime.match.yaml"), log_dir=None, observers_enabled=False)
    observe.assert_called_once()
