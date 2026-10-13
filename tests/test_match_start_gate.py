from __future__ import annotations

import os
import pty
from io import StringIO
from unittest.mock import Mock

import pytest

from rescue_vision.app import match_runtime


@pytest.mark.parametrize("line,expected", [("\n", True), ("\r\n", True), ("start\n", False), (" \n", False), ("", False)])
def test_terminal_start_requires_blank_enter(monkeypatch, line, expected) -> None:
    stream = StringIO(line)
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(match_runtime.sys, "stdin", stream)
    poll = Mock(return_value=((stream,), (), ()))
    monkeypatch.setattr(match_runtime.select, "select", poll)
    assert match_runtime._stdin_enter_pressed() is expected
    assert poll.call_args.args[-1] == 0.0


def test_no_terminal_does_not_read_stdin(monkeypatch) -> None:
    stream = StringIO("\n")
    monkeypatch.setattr(match_runtime.sys, "stdin", stream)
    poll = Mock(side_effect=AssertionError("No terminal to poll"))
    monkeypatch.setattr(match_runtime.select, "select", poll)
    assert not match_runtime._stdin_enter_pressed()
    assert stream.tell() == 0


def test_enter_from_real_terminal_releases_gate_without_button(monkeypatch, capsys) -> None:
    # Exercise the actual select/readline path without cameras or a serial port.
    master_fd, slave_fd = pty.openpty()
    try:
        with os.fdopen(slave_fd, "r") as terminal:
            monkeypatch.setattr(match_runtime.sys, "stdin", terminal)
            assert not match_runtime._stdin_enter_pressed()
            os.write(master_fd, b"\n")
            service = Mock()
            released = match_runtime._wait_for_start_request(
                service=service, should_stop=lambda: False, start_request=lambda: None,
            )
            assert released is not None
            service.assert_called_once()
    finally:
        os.close(master_fd)
    output = capsys.readouterr().out
    assert "source=enter" in output
    assert "source=pa11" not in output


def test_gate_services_hardware_until_enter_arrives(monkeypatch, capsys) -> None:
    presses = iter((False, False, True))
    monkeypatch.setattr(match_runtime, "_stdin_enter_pressed", lambda: next(presses))
    monkeypatch.setattr(match_runtime.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(match_runtime.time, "monotonic_ns", lambda: 123)
    service = Mock()
    assert match_runtime._wait_for_start_request(
        service=service, should_stop=lambda: False, start_request=lambda: None,
    ) == 123
    assert service.call_count == 3
    assert "source=enter" in capsys.readouterr().out


def test_simultaneous_enter_and_button_release_only_once(monkeypatch, capsys) -> None:
    monkeypatch.setattr(match_runtime, "_stdin_enter_pressed", lambda: True)
    service = Mock()
    request = Mock(return_value=0)
    assert match_runtime._wait_for_start_request(
        service=service, should_stop=lambda: False, start_request=request,
    ) is not None
    service.assert_called_once()
    request.assert_called_once()
    output = capsys.readouterr().out
    assert output.count("start_gate=released") == 1
    assert "source=pa11 sequence=0" in output


def test_cancel_wins_over_enter(monkeypatch) -> None:
    stopped = False
    poll = Mock(return_value=True)
    monkeypatch.setattr(match_runtime, "_stdin_enter_pressed", poll)

    def service():
        nonlocal stopped
        stopped = True

    assert match_runtime._wait_for_start_request(
        service=service, should_stop=lambda: stopped, start_request=lambda: None,
    ) is None
    poll.assert_not_called()


def test_hardware_failure_wins_over_enter(monkeypatch) -> None:
    monkeypatch.setattr(match_runtime, "_stdin_enter_pressed", lambda: True)
    with pytest.raises(RuntimeError, match="emergency"):
        match_runtime._wait_for_start_request(
            service=Mock(side_effect=RuntimeError("emergency stop")),
            should_stop=lambda: False, start_request=lambda: None,
        )
