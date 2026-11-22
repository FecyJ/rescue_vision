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
    remote.poll.return_value = opponent_remote.RemoteOpponentState(False, "disconnected: offline", disabled=True)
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
        calibration_path=config.geometry.intrinsics_path, camera_model=pipeline.camera_model, reconnect=False)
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


@pytest.mark.parametrize("failure", ["constructor", "start", "disconnected"])
@pytest.mark.parametrize("observers", [True, False])
def test_unavailable_opponent_allows_normal_motion(hardware, monkeypatch, capsys, failure, observers):
    import rescue_vision.config as config_module
    from rescue_vision.app.opponent_avoidance import OpponentTrack
    from rescue_vision.geometry.types import FieldPoint

    config = config_module.load_runtime_config("configs/runtime.match.yaml")
    config = replace(config, opponent_remote=replace(config.opponent_remote, enabled=True, detour_to_d1=True))
    monkeypatch.setattr(config_module, "load_runtime_config", lambda path: config)
    manual_capture.build_camera_pipeline(config).camera_model = object()
    remote = Mock()
    remote.poll.return_value = opponent_remote.RemoteOpponentState(False, "disconnected: offline", disabled=True)
    factory = Mock(return_value=remote)
    if failure == "constructor":
        factory.side_effect = OSError("opponent unavailable")
    elif failure == "start":
        remote.start.side_effect = RuntimeError("worker unavailable")
    monkeypatch.setattr(opponent_remote, "RemoteOpponent", factory)

    def sequence_factory(cfg):
        sequence = MatchSequence.from_app_config(cfg)
        start = sequence.start
        def start_with_old_track(now_ns):
            decision = start(now_ns)
            if failure == "disconnected":
                sequence._opponent = OpponentTrack(now_ns, FieldPoint(0., 0.))
            return decision
        sequence.start = start_with_old_track
        return sequence

    steps = []
    def step(self, now_ns, **kwargs):
        assert self._opponent is None
        steps.append(now_ns)
        self.state = MatchState.FINISH_STOP if len(steps) == 3 else MatchState.SEARCH_CLUSTER
        return self._decision(now_ns, .1, 0., "local_motion")
    monkeypatch.setattr(MatchSequence, "step", step)
    match_runtime._run_hardware(Path("configs/runtime.match.yaml"), log_dir=None, observers_enabled=observers,
                                sequence_factory=sequence_factory)
    assert len(steps) == 3
    assert any(c.args[:2] == (.1, 0.) for c in hardware.controller.drive_wheel_limited.call_args_list)
    if failure == "disconnected":
        remote.poll.assert_called_once()
    if observers:
        assert capsys.readouterr().out.count("opponent=disabled reason=") == 1
