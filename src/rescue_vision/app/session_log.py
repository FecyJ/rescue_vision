"""有界后台终端/文件日志；调用线程不执行输出 I/O。"""
from __future__ import annotations

import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

_QUEUE_CAPACITY = 256
_MAX_CHUNK_CHARS = 16_384
_CLOSE_TIMEOUT_S = 0.5


@dataclass(frozen=True, slots=True)
class _LogRecord:
    text: str
    stream: TextIO


class _LogWriter:
    """仅后台线程访问输出流；拥塞时丢弃最旧记录。"""

    def __init__(
        self, name: str, report_error: Callable[[str], None],
        *, owned_stream: TextIO | None = None,
    ) -> None:
        self.dropped_records = 0
        self.worker_error: str | None = None
        self._name = name
        self._report_error = report_error
        self._owned_stream = owned_stream
        self._records: deque[_LogRecord] = deque()
        self._condition = threading.Condition()
        self._stopping = False
        self.thread = threading.Thread(
            target=self._run, name=f"session-log-{name}", daemon=True,
        )
        self.thread.start()

    def submit(self, record: _LogRecord) -> None:
        with self._condition:
            if self._stopping or self.worker_error is not None:
                return
            if len(self._records) == _QUEUE_CAPACITY:
                self._records.popleft()
                self.dropped_records += 1
            self._records.append(record)
            self._condition.notify()

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify()

    def _run(self) -> None:
        reported_drops = 0
        last_stream: TextIO | None = None
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._records or self._stopping)
                    if not self._records:
                        break
                    record = self._records.popleft()
                    dropped = self.dropped_records
                last_stream = record.stream
                if dropped != reported_drops:
                    record.stream.write(
                        f"session_log_dropped sink={self._name} records={dropped}\n"
                    )
                    reported_drops = dropped
                record.stream.write(record.text)
                record.stream.flush()
            if last_stream is not None and self.dropped_records:
                last_stream.write(
                    f"session_log_status sink={self._name} dropped_records={self.dropped_records}\n"
                )
                last_stream.flush()
        except Exception as exc:
            self.worker_error = f"{type(exc).__name__}:{exc}"
            with self._condition:
                self._records.clear()
            self._report_error(
                f"session_log_error sink={self._name} error={self.worker_error}\n"
            )
        finally:
            if self._owned_stream is not None:
                try:
                    self._owned_stream.close()
                except Exception as exc:
                    self.worker_error = f"{type(exc).__name__}:{exc}"
                    self._report_error(
                        f"session_log_error sink={self._name} error={self.worker_error}\n"
                    )


class _QueuedStream:
    """按生产线程收集完整行，避免多个 print 的文本/换行互相穿插。"""

    def __init__(
        self, primary: TextIO, submit: Callable[[str], None], *, line_prefix: str = "",
    ) -> None:
        self._primary = primary
        self._submit = submit
        self._line_prefix = line_prefix
        self._local = threading.local()

    def write(self, text: str) -> int:
        pending = getattr(self._local, "pending", "")
        at_line_start = getattr(self._local, "at_line_start", True)
        for part in text.splitlines(keepends=True):
            if at_line_start:
                pending += self._line_prefix
            pending += part
            at_line_start = part.endswith(("\n", "\r"))
            while len(pending) >= _MAX_CHUNK_CHARS:
                self._submit(pending[:_MAX_CHUNK_CHARS])
                pending = pending[_MAX_CHUNK_CHARS:]
            if at_line_start and pending:
                self._submit(pending)
                pending = ""
        self._local.pending = pending
        self._local.at_line_start = at_line_start
        return len(text)

    def flush(self) -> None:
        """只提交当前线程的半行；不等待终端或磁盘刷新。"""
        pending = getattr(self._local, "pending", "")
        if pending:
            self._submit(pending)
            self._local.pending = ""

    def isatty(self) -> bool:
        return self._primary.isatty()

    def fileno(self) -> int:
        return self._primary.fileno()


class _SessionLog:
    """会话拥有文件和后台线程；name=None 表示仅终端输出。"""

    def __init__(
        self, stdout: TextIO, stderr: TextIO, file_stream: TextIO | None,
        *, line_prefix: str = "",
    ) -> None:
        self.name = None if file_stream is None else file_stream.name
        self._file_stream = file_stream
        self._stderr = stderr
        self.console_writer = _LogWriter("console", self._report_console_error)
        self.file_writer = (
            None if file_stream is None else
            _LogWriter("file", self._report_file_error, owned_stream=file_stream)
        )
        self.stdout = _QueuedStream(
            stdout, lambda text: self._submit(text, stdout), line_prefix=line_prefix,
        )
        self.stderr = _QueuedStream(
            stderr, lambda text: self._submit(text, stderr), line_prefix=line_prefix,
        )
        # 异常链直接写入会话文件，不重复输出到终端。
        self._file_output = _QueuedStream(stderr, self._submit_file)

    def _submit_file(self, text: str) -> None:
        if self.file_writer is not None and self._file_stream is not None:
            self.file_writer.submit(_LogRecord(text, self._file_stream))

    def _submit(self, text: str, console: TextIO) -> None:
        self._submit_file(text)
        self.console_writer.submit(_LogRecord(text, console))

    def _report_console_error(self, text: str) -> None:
        self._submit_file(text)

    def _report_file_error(self, text: str) -> None:
        self.console_writer.submit(_LogRecord(text, self._stderr))

    def write(self, text: str) -> int:
        return self._file_output.write(text)

    def flush(self) -> None:
        self._file_output.flush()

    def close(self) -> None:
        self.stdout.flush()
        self.stderr.flush()
        self.flush()
        writers = [self.console_writer]
        if self.file_writer is not None:
            writers.append(self.file_writer)
        self.console_writer.stop()
        if self.console_writer.dropped_records:
            # 终端停止接收后计数不再变化；汇总不占用终端队列，避免自身再挤掉一条。
            self._submit_file(
                f"session_log_status sink=console dropped_records={self.console_writer.dropped_records}\n"
            )
        if self.file_writer is not None:
            self.file_writer.stop()
        deadline_s = time.monotonic() + _CLOSE_TIMEOUT_S
        for writer in writers:
            writer.thread.join(timeout=max(0.0, deadline_s - time.monotonic()))
        # Python 无法取消任意阻塞的 TextIO.write；超时线程为 daemon，
        # 输出恢复后自行排空并关闭文件，不让退出等待无限延长。


def _begin_time_named_log(
    log_dir: Path | None,
    *, file_prefix: str = "", line_prefix: str = "",
) -> tuple[_SessionLog, TextIO, TextIO]:
    """后台输出 stdout/stderr；目录为空时仅后台终端，不创建文件。

    返回会话和原标准流。文件按分钟命名、追加；flush 仅提交，不承诺落盘。
    调用方必须在 finally 中调用 _end_time_named_log 恢复标准流并收尾。
    """
    file_stream = None
    if log_dir is not None:
        if not isinstance(log_dir, Path):
            raise TypeError("log_dir must be a Path or None.")
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / f"{file_prefix}{time.strftime('%Y%m%d_%H%M')}.log"
        file_stream = open(path, "a", encoding="utf-8", buffering=1)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    session = _SessionLog(
        original_stdout, original_stderr, file_stream, line_prefix=line_prefix,
    )
    sys.stdout, sys.stderr = session.stdout, session.stderr
    if session.name is not None:
        print(f"logging to {session.name}", flush=True)
    return session, original_stdout, original_stderr


def _end_time_named_log(
    log_stream: _SessionLog, original_stdout: TextIO, original_stderr: TextIO,
) -> None:
    """先恢复标准流，再给后台最多 0.5 s 排空；文件由后台关闭。"""
    sys.stdout, sys.stderr = original_stdout, original_stderr
    log_stream.close()
