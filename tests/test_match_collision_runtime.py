from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from rescue_vision.app import MatchSequence, MatchState
from rescue_vision.app import manual_capture, match_runtime
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.opponent_remote import OpponentRemoteConfig
from rescue_vision.geometry.types import FieldPoint, GroundPoint
from rescue_vision.motion.protocol import SensorFlags
from rescue_vision.perception import opponent_remote
from rescue_vision.perception.types import UndistortedBoundingBox
from test_match_control_recovery import hardware, run


@pytest.mark.parametrize(("poll_ms", "opponent_available"), [(5, False), (10, True)])
def test_contact_writes_log_and_updates_preview_without_movement_action(
    hardware, monkeypatch, capsys, poll_ms, opponent_available,
):
    hardware.set_poll_interval_ms(poll_ms)
    hardware.set_poll_limit(480)
    preview = MagicMock(user_requested_stop=False)
    monkeypatch.setattr(match_runtime, "_LocalPreview", lambda **kwargs: preview)
    # The preview keeps the same frame while independent device samples arrive.
    hardware.renderer.latest.return_value = CameraFrame(1, hardware.clock(), np.zeros((240, 640, 3), np.uint8))
    start_ns = None
    original_start = MatchSequence.start

    if opponent_available:
        import rescue_vision.config as config_module

        config = replace(config_module.load_runtime_config("configs/runtime.match.yaml"),
                         opponent_remote=OpponentRemoteConfig(enabled=True, url="ws://localhost:8765/opponent"))
        monkeypatch.setattr(config_module, "load_runtime_config", lambda path: config)
        pipeline = manual_capture.build_camera_pipeline(config)
        pipeline.camera_model = object()
        pipeline.ground_projector.pixel_to_horizontal_plane = lambda *args, **kwargs: GroundPoint(110, 40)
        remote = MagicMock()

        def poll():
            if start_ns is None or hardware.clock() < start_ns + 760_000_000:
                return opponent_remote.WAITING
            capture_ns = start_ns + 160_000_000
            candidate = opponent_remote.OpponentCandidate(UndistortedBoundingBox(200, 200, 400, 450), .9, {})
            observation = opponent_remote.OpponentObservation(
                "test", 1, 1, capture_ns, capture_ns + 600_000_000, (1280, 720), (candidate,), {},
            )
            return opponent_remote.RemoteOpponentState(True, "available", observation)

        remote.poll.side_effect = poll
        monkeypatch.setattr(opponent_remote, "RemoteOpponent", lambda *args, **kwargs: remote)

    def start(self, now_ns):
        nonlocal start_ns
        original_start(self, now_ns)
        start_ns = now_ns

    def drain():
        msg = hardware.fresh_motion()
        if start_ns is not None and hardware.clock() - start_ns < 250_000_000:
            msg = replace(msg, gyro_z_urad_s=-2_500_000)
            if hardware.clock() - start_ns == 40_000_000:
                msg = replace(msg, sensor_flags=msg.sensor_flags & ~SensorFlags.IMU_VALID)
        return [msg]

    def step(self, now_ns, **kwargs):
        assert self._collision_pending is None
        if now_ns - start_ns > 2_150_000_000:
            self.state = MatchState.FINISH_STOP
        return self._decision(now_ns, 0., 0., "test_contact_observer")

    hardware.controller.drain_messages.side_effect = drain
    monkeypatch.setattr(MatchSequence, "start", start)
    monkeypatch.setattr(MatchSequence, "step", step)
    match_runtime._run_hardware(Path("configs/runtime.match.yaml"), log_dir=None, local_preview=True)

    output = capsys.readouterr().out.splitlines()
    lines = [line for line in output if line.startswith("match_contact ")]
    assert len(lines) == 1 + opponent_available
    assert "level=suspected" in lines[0] and "window_ms=120" in lines[0]
    panels = [call.kwargs["contact_lines"] for call in preview.submit.call_args_list]
    assert any(panel and panel[0] == "CONTACT SUSPECTED" for panel in panels)
    assert any(panel and panel[0] == "CONTACT LIKELY" for panel in panels) == opponent_available
    if opponent_available:
        assert "level=opponent_near" in lines[1] and f"opponent_capture_ns={start_ns + 160_000_000}" in lines[1]
    assert panels[-1] == ()
    assert len([line for line in output if line.startswith("match_wheel_travel uncertain_since_ns=")]) == 1
    assert "wheel_odom=uncertain" in preview.submit.call_args_list[-1].kwargs["localization_lines"]
    assert all(call.args[:2] == (0., 0.) for call in hardware.controller.drive_wheel_limited.call_args_list)


def test_match_run_observes_wheel_travel_with_observers_disabled(hardware, monkeypatch):
    hardware.set_poll_limit(90)
    uncertain_at = []

    def drain():
        sample = hardware.fresh_motion()
        return [replace(sample, gyro_z_urad_s=-2_500_000)] if hardware.started() else [sample]

    def step(self, now_ns, **kwargs):
        if self.wheel_travel_uncertain_since_ns is not None:
            uncertain_at.append(now_ns)
            self.state = MatchState.FINISH_STOP
        return self._decision(now_ns, .25, 0., "test_wheel_travel")

    hardware.controller.drain_messages.side_effect = drain
    monkeypatch.setattr(MatchSequence, "step", step)
    match_runtime._run_hardware(Path("configs/runtime.match.yaml"), log_dir=None, observers_enabled=False)
    assert len(uncertain_at) == 1
    assert hardware.controller.drive_wheel_limited.called


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_production_uart_collision_immediately_submits_reverse(hardware, monkeypatch, poll_ms):
    hardware.set_poll_interval_ms(poll_ms)
    hardware.set_poll_limit(120)
    original_start = MatchSequence.start
    commands = []
    seqs = []
    last_sample_us = 0

    def start(self, now_ns):
        original_start(self, now_ns)
        self.state = MatchState.SEARCH_CLUSTER
        self._fallback_field_position = FieldPoint(0, 0)
        seqs.append(self)

    def drive(linear, angular, **kwargs):
        commands.append((hardware.clock(), linear))
        half_track = hardware.controller.limits.wheel_track_m / 2
        hardware.controller.commanded_wheel_speeds_m_s = (linear - angular * half_track,
                                                        linear + angular * half_track)
        hardware.controller.target_wheel_speeds_m_s = hardware.controller.commanded_wheel_speeds_m_s
        if linear < 0:
            # The real recovery decision is applied to the controller before
            # ending the mocked run; no observer or new image drives recovery.
            seqs[0].state = MatchState.FINISH_STOP

    def drain():
        nonlocal last_sample_us
        last_sample_us = max(last_sample_us + 1000, hardware.clock() // 1000)
        return [replace(hardware.fresh_motion(), sample_timestamp_us=last_sample_us)]

    monkeypatch.setattr(MatchSequence, "start", start)
    # Search itself supplies a nonzero turn. Keep both actual command values
    # explicitly so encoder disagreement is detected in the real UART consumer.
    hardware.controller.drain_messages.side_effect = drain
    hardware.controller.drive_wheel_limited.side_effect = drive
    run()
    assert any(linear < 0 for _, linear in commands)
    event = seqs[0]._collision_evidence
    assert event is not None
    reverse_ns = next(stamp for stamp, linear in commands if linear < 0)
    assert reverse_ns - event.timestamp_ns <= poll_ms * 1_000_000


def test_production_d2_phase_suspends_both_detectors(hardware, monkeypatch):
    hardware.set_poll_limit(180)
    original_start = MatchSequence.start
    seen_suspension = []

    def start(self, now_ns):
        original_start(self, now_ns)
        self.state = MatchState.TRANSPORT_FORWARD
        self._safe_zone_phase = "forward_final_open"

    def step(self, timestamp_ns, **kwargs):
        seen_suspension.append(hardware.controller.encoder_stall_guard_suspended)
        assert self._collision_pending is None
        if len(seen_suspension) > 100:
            self.state = MatchState.FINISH_STOP
        return self._decision(timestamp_ns, .4, 0., "test_ramp")

    hardware.controller.commanded_wheel_speeds_m_s = (.4, .4)
    monkeypatch.setattr(MatchSequence, "start", start)
    monkeypatch.setattr(MatchSequence, "step", step)
    run()
    assert len(seen_suspension) > 100 and all(seen_suspension)


@pytest.mark.parametrize("speeds,enabled,expected", [
    ((.4, .4), True, True), ((.05, .05), True, False),
    ((.05, .4), True, False), ((.4, .4), False, False),
])
def test_new_detector_owns_high_speed_stalls_without_preemption(hardware, monkeypatch, speeds, enabled, expected):
    original_start = MatchSequence.start
    observed = []

    def start(self, now_ns):
        original_start(self, now_ns)
        self.state = MatchState.SEARCH_CLUSTER
        self.config = replace(self.config,
            collision_recovery=replace(self.config.collision_recovery, enabled=enabled))

    def step(self, timestamp_ns, **kwargs):
        observed.append(hardware.controller.encoder_stall_guard_suspended)
        self.state = MatchState.FINISH_STOP
        return self._decision(timestamp_ns, 0., 0., "test_monitor_owner")

    hardware.controller.commanded_wheel_speeds_m_s = speeds
    monkeypatch.setattr(MatchSequence, "start", start)
    monkeypatch.setattr(MatchSequence, "step", step)
    run()
    assert observed == [expected]
