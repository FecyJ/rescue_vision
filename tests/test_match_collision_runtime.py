from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app import MatchSequence, MatchState
from rescue_vision.geometry.types import FieldPoint
from test_match_control_recovery import hardware, run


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
