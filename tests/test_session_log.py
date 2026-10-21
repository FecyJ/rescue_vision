"""阻塞/失效输出不能占用比赛控制线程。"""
from __future__ import annotations

import io
import sys
import threading
import time
import traceback

import pytest

from rescue_vision.app.session_log import (
    _LogRecord, _LogWriter, _QueuedStream, _SessionLog,
    _begin_time_named_log, _end_time_named_log,
)


class BlockedStream(io.StringIO):
    name = "blocked.log"

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.write_threads: list[int] = []

    def write(self, text: str) -> int:
        self.write_threads.append(threading.get_ident())
        self.entered.set()
        if not self.release.wait(3):
            raise TimeoutError("test output remained blocked")
        return super().write(text)


class FailedStream(io.StringIO):
    name = "failed.log"

    def write(self, text: str) -> int:
        raise OSError("test output unavailable")


@pytest.mark.parametrize("sink", ["console", "file"])
@pytest.mark.parametrize("poll_ms,latency_ms,frame_ms", [(5, 300, 250), (10, 600, 400)])
def test_match_advances_while_log_sink_is_blocked(sink, poll_ms, latency_ms, frame_ms):
    from noncontact_support import MotionPlant
    from test_match import make_sequence, runtime_config, snapshot
    from rescue_vision.app.match import MatchPreflight, MatchState
    from rescue_vision.config import MatchOpeningTurn

    blocked = BlockedStream()
    healthy = io.StringIO()
    session = _SessionLog(
        blocked if sink == "console" else healthy, healthy,
        blocked if sink == "file" else None,
    )
    flow = make_sequence(config=runtime_config(
        opening_actions=(MatchOpeningTurn(-0.3, 0.5, 0.05),),
    ))
    flow.preflight(0, MatchPreflight(True, True, True, True, True, True))
    flow.start(1_000_000_000)
    plant = MotionPlant(
        flow, dt=poll_ms / 1000, latency_s=latency_ms / 1000,
        frame_interval_s=frame_ms / 1000,
        perception=lambda frame, capture, pose: snapshot(frame, capture),
    )
    try:
        print("sink-blocked", file=session.stdout, flush=True)
        assert blocked.entered.wait(1)
        started_s = time.monotonic()
        for _ in range(5000 // poll_ms):
            decision = plant.tick()
            print(f"state={decision.state.value} reason={decision.reason}",
                  file=session.stdout, flush=True)
            if decision.state is MatchState.SEARCH_CLUSTER:
                break
        else:
            pytest.fail(f"blocked logging prevented action completion: {decision.reason}")
        assert time.monotonic() - started_s < 1
        assert any(d.angular_velocity_rad_s != 0 for d in plant.records)
        assert not blocked.release.is_set()
        assert threading.get_ident() not in blocked.write_threads
        writer = session.console_writer if sink == "console" else session.file_writer
        assert writer is not None and writer.worker_error is None
    finally:
        blocked.release.set()
        session.close()
    assert not session.console_writer.thread.is_alive()
    if session.file_writer is not None:
        assert not session.file_writer.thread.is_alive()
        assert blocked.closed


def test_terminal_backpressure_does_not_delay_file_and_keeps_latest_records(tmp_path, monkeypatch):
    import rescue_vision.app.session_log as logs

    monkeypatch.setattr(logs, "_QUEUE_CAPACITY", 4)
    blocked = BlockedStream()
    file_stream = open(tmp_path / "session.log", "w", encoding="utf-8")
    session = _SessionLog(blocked, blocked, file_stream)
    try:
        print("first", file=session.stdout, flush=True)
        assert blocked.entered.wait(1)
        for i in range(10):
            print(f"motion-tick-{i}", file=session.stdout, flush=True)
            # Let the healthy file sink drain each tick, independently of terminal.
            deadline_s = time.monotonic() + 1
            while f"motion-tick-{i}\n" not in (tmp_path / "session.log").read_text():
                assert time.monotonic() < deadline_s
                time.sleep(0.001)
        assert session.console_writer.dropped_records == 6
        assert session.file_writer.dropped_records == 0
        assert "motion-tick-9" in (tmp_path / "session.log").read_text()
        blocked.release.set()
    finally:
        blocked.release.set()
        session.close()
    output = blocked.getvalue()
    assert "motion-tick-0\n" not in output
    assert "motion-tick-9\n" in output
    assert "session_log_dropped sink=console" in output
    assert "session_log_status sink=console dropped_records=6" in (tmp_path / "session.log").read_text()
    assert file_stream.closed


@pytest.mark.parametrize("sink", ["console", "file"])
def test_output_error_is_isolated_and_reported_to_other_sink(sink, tmp_path):
    healthy = io.StringIO()
    file_stream = (FailedStream() if sink == "file" else
                   open(tmp_path / "session.log", "w", encoding="utf-8"))
    session = _SessionLog(FailedStream() if sink == "console" else healthy, healthy, file_stream)
    try:
        print("motion-continues", file=session.stdout, flush=True)
        writer = session.console_writer if sink == "console" else session.file_writer
        writer.thread.join(timeout=1)
        assert not writer.thread.is_alive()
        assert writer.worker_error == "OSError:test output unavailable"
        print("next-motion-tick", file=session.stdout, flush=True)
    finally:
        session.close()
    output = healthy.getvalue() if sink == "file" else (tmp_path / "session.log").read_text()
    assert f"session_log_error sink={sink}" in output
    assert "next-motion-tick" in output
    assert file_stream.closed


@pytest.mark.parametrize("sink", ["console", "file"])
def test_close_restores_streams_without_waiting_forever_for_output(sink, monkeypatch):
    import rescue_vision.app.session_log as logs

    monkeypatch.setattr(logs, "_CLOSE_TIMEOUT_S", 0.03)
    blocked = BlockedStream()
    healthy = io.StringIO()
    session = _SessionLog(blocked if sink == "console" else healthy, healthy,
                          blocked if sink == "file" else None)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = session.stdout, session.stderr
    try:
        print("blocked-at-exit", flush=True)
        assert blocked.entered.wait(1)
        started_s = time.monotonic()
        _end_time_named_log(session, original_stdout, original_stderr)
        assert time.monotonic() - started_s < 0.2
        assert sys.stdout is original_stdout and sys.stderr is original_stderr
    finally:
        sys.stdout, sys.stderr = original_stdout, original_stderr
        blocked.release.set()
        session.console_writer.thread.join(timeout=1)
        if session.file_writer is not None:
            session.file_writer.thread.join(timeout=1)
            assert blocked.closed


def test_concurrent_print_fragments_stay_on_separate_prefixed_lines(tmp_path):
    stream, stdout_before, stderr_before = _begin_time_named_log(tmp_path, line_prefix="log: ")
    barrier = threading.Barrier(2)

    def write_parts(label, output):
        output.write(label)
        barrier.wait(timeout=1)
        output.write("-complete\n")
        output.flush()

    threads = [threading.Thread(target=write_parts, args=("stdout", sys.stdout)),
               threading.Thread(target=write_parts, args=("stderr", sys.stderr))]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=1)
            assert not thread.is_alive()
        stream.write("runtime_phase=test\n")
        traceback.print_exception(ValueError("recorded failure"), file=stream)
        stream.flush()
        print("partial", end="", flush=True)
    finally:
        _end_time_named_log(stream, stdout_before, stderr_before)
    content = next(tmp_path.glob("*.log")).read_text()
    assert "log: stdout-complete\n" in content
    assert "log: stderr-complete\n" in content
    assert "runtime_phase=test\n" in content
    assert "ValueError: recorded failure\n" in content
    assert content.endswith("log: partial")


def test_oversized_partial_line_remains_bounded_and_flush_does_not_wait(monkeypatch):
    import rescue_vision.app.session_log as logs

    monkeypatch.setattr(logs, "_QUEUE_CAPACITY", 3)
    monkeypatch.setattr(logs, "_MAX_CHUNK_CHARS", 10)
    blocked = BlockedStream()
    writer = _LogWriter("test", lambda error: pytest.fail(error))
    output = _QueuedStream(blocked, lambda text: writer.submit(_LogRecord(text, blocked)))
    try:
        output.write("first\n")
        assert blocked.entered.wait(1)
        output.write("x" * 105)
        output.flush()
        assert len(writer._records) == 3
        assert all(len(record.text) <= 10 for record in writer._records)
        assert output._local.pending == ""
        assert writer.dropped_records == 8
    finally:
        blocked.release.set()
        writer.stop()
        writer.thread.join(timeout=1)
    assert not writer.thread.is_alive()
