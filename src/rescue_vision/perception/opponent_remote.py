"""SAM3 B3 WebSocket v1 client with a latest-frame slot and expiring observations.

No camera, motion command, file output or GUI is owned here. submit/poll/stop
never encode, connect or wait for network I/O. CameraModel owns rectification.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from threading import Event, Lock, Thread
import time
from types import MappingProxyType
from typing import Any

import cv2
import numpy as np
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.opponent_remote import OpponentRemoteConfig
from rescue_vision.geometry.camera_model import CameraModel
from rescue_vision.perception.types import UndistortedBoundingBox


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class OpponentCandidate:
    """A single-frame candidate; score is uncalibrated, bbox is in upload pixels."""

    bbox: UndistortedBoundingBox
    score: float
    details: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class OpponentObservation:
    session_id: str
    frame_id: int
    frame_sequence: int
    captured_timestamp_ns: int
    published_timestamp_ns: int
    image_size: tuple[int, int]
    candidates: tuple[OpponentCandidate, ...]
    result: Mapping[str, Any]
    coordinate_system: str = "undistorted_pixel"


@dataclass(frozen=True, slots=True)
class RemoteOpponentState:
    available: bool
    reason: str
    observation: OpponentObservation | None = None
    valid_until_ns: int = 0
    disabled: bool = False


WAITING = RemoteOpponentState(False, "waiting")
EXPIRED = RemoteOpponentState(False, "expired")
STOPPED = RemoteOpponentState(False, "stopped")


@dataclass(frozen=True, slots=True)
class _PendingFrame:
    frame_sequence: int
    captured_ns: int
    payload: np.ndarray | bytes
    image_size: tuple[int, int]
    rectified: bool


class RemoteOpponent:
    """One worker; at most one pending image and one in-flight request.

    BGR arrays are borrowed immutable snapshots (CameraFrame's contract).
    Construct before starting control, start once, request_stop before shutdown,
    then join outside the control loop. All timestamps use this host's monotonic
    clock. The raw calibration bytes must also be installed on the server.
    """

    def __init__(self, config: OpponentRemoteConfig, *, calibration_path: Path,
                 camera_model: CameraModel, reconnect: bool = True) -> None:
        self._reconnect = reconnect
        self.config = config
        self.camera_model = camera_model
        self.calibration_hash = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
        self._token = os.environ.get(config.token_env)
        self._max_age_ns = int(config.max_age_ms * 1e6)
        self._pending: _PendingFrame | None = None
        self._lock = Lock()
        self._wake = Event()
        self._stop = Event()
        self._state = WAITING
        self._thread = Thread(target=self._run, name="opponent-remote", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, frame: CameraFrame, *, rectified: bool = True) -> bool:
        """Replace the pending reference without copying/encoding or blocking."""
        if frame.image_bgr.dtype != np.uint8:
            raise ValueError(f"opponent image must be uint8, got {frame.image_bgr.dtype}")
        size = (frame.image_bgr.shape[1], frame.image_bgr.shape[0])
        if size != self.camera_model.image_size:
            raise ValueError(f"opponent input size {size} != calibration {self.camera_model.image_size}")
        return self._submit(_PendingFrame(frame.sequence, frame.timestamp_ns, frame.image_bgr, size, rectified))

    def submit_jpeg(self, jpeg: bytes, width: int, height: int, captured_ns: int,
                    *, frame_sequence: int) -> bool:
        """Borrow an already rectified, optionally scaled JPEG without re-encoding."""
        if not isinstance(jpeg, bytes) or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            raise ValueError("opponent JPEG must be complete immutable bytes")
        if len(jpeg) > 4194304:
            raise ValueError(f"opponent JPEG exceeds 4 MiB: {len(jpeg)} bytes")
        cw, ch = self.camera_model.image_size
        if (type(width) is not int or type(height) is not int or width < 1 or height < 1
                or width * height > 8294400 or abs(width / height - cw / ch) > .002):
            raise ValueError(f"opponent JPEG size {(width, height)} must match calibration aspect {(cw, ch)}")
        return self._submit(_PendingFrame(frame_sequence, captured_ns, jpeg, (width, height), True))

    def _submit(self, frame: _PendingFrame) -> bool:
        if (type(frame.captured_ns) is not int or not 0 <= frame.captured_ns <= time.monotonic_ns()
                or type(frame.frame_sequence) is not int or frame.frame_sequence < 0):
            raise ValueError(f"invalid opponent frame sequence/time: {frame.frame_sequence}/{frame.captured_ns}")
        if self._stop.is_set() or not self._thread.is_alive() or not self._lock.acquire(blocking=False):
            return False
        try:
            self._pending = frame
            self._wake.set()
            return True
        finally:
            self._lock.release()

    def poll(self) -> RemoteOpponentState:
        if self._stop.is_set():
            return STOPPED
        state = self._state
        if state.available and time.monotonic_ns() >= state.valid_until_ns:
            return EXPIRED
        return state

    def request_stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def join(self, timeout: float = 1.0) -> bool:
        if self._thread.ident is not None:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def _take(self, timeout: float) -> _PendingFrame | None:
        if not self._wake.wait(timeout) or self._stop.is_set():
            return None
        with self._lock:
            frame, self._pending = self._pending, None
            self._wake.clear()
        return frame

    def _encode(self, frame: _PendingFrame) -> tuple[bytes, tuple[int, int]]:
        if isinstance(frame.payload, bytes):
            return frame.payload, frame.image_size
        image = frame.payload
        if not frame.rectified:
            image = self.camera_model.undistort_image(image)
        width, height = frame.image_size
        if width > self.config.upload_width:
            # Only scale the full rectified canvas; no crop/stretch/rotation.
            height = max(1, round(height * self.config.upload_width / width))
            width = self.config.upload_width
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality])
        if not ok:
            raise RuntimeError("opponent JPEG encoding failed")
        return encoded.tobytes(), (width, height)

    def _receive(self, ws: Any) -> dict[str, Any]:
        deadline = time.monotonic() + self.config.timeout_s
        while not self._stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("opponent response timed out")
            try:
                message = ws.recv(timeout=min(.1, remaining))
            except TimeoutError:
                continue
            if not isinstance(message, str):
                raise ValueError("opponent response must be JSON text")
            data = json.loads(message)
            if not isinstance(data, dict):
                raise ValueError(f"opponent response must be an object, got {data!r}")
            if data.get("type") == "error":
                code = data.get("code")
                if code in {"invalid_frame", "pipelining_forbidden"}:
                    raise ValueError(f"server rejected opponent protocol: {code}: {data.get('message')}")
                raise RuntimeError(f"opponent server error: {code}: {data.get('message')}")
            return data
        return {}

    def _observation(self, result: dict[str, Any], frame: _PendingFrame,
                     size: tuple[int, int], session: str, frame_id: int) -> OpponentObservation | None:
        expected = ("result", 1, session, frame_id, frame.captured_ns)
        actual = tuple(result.get(key) for key in ("type", "protocol", "session_id", "frame_id", "captured_monotonic_ns"))
        if actual != expected:
            raise ValueError(f"opponent response identity {actual!r} != {expected!r}")
        if result.get("status") == "failed":
            self._state = RemoteOpponentState(False, f"inference_failed: {result.get('reasons', [])}")
            return None
        if (result.get("status") != "processed" or result.get("image_size") != list(size)
                or result.get("coordinate_space") != "rectified_input_pixels"
                or not isinstance(result.get("candidates"), list)):
            raise ValueError(f"invalid opponent result status/coordinates: {result!r}")
        candidates = []
        for item in result["candidates"]:
            bbox = UndistortedBoundingBox(*item["bbox_xyxy"])
            bbox.validate_image_size(size)
            score = float(item["score"])
            if not math.isfinite(score):
                raise ValueError(f"opponent score must be finite, got {score!r}")
            candidates.append(OpponentCandidate(bbox, score, _freeze(item)))
        if result.get("empty_result") is not (not candidates):
            raise ValueError(f"opponent empty_result disagrees with candidates: {result.get('empty_result')!r}")
        return OpponentObservation(session, frame_id, frame.frame_sequence, frame.captured_ns,
                                   time.monotonic_ns(), size, tuple(candidates), _freeze(result))

    def _run(self) -> None:
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else None
        backoff = .5
        try:
            while not self._stop.is_set():
                self._wake.wait()
                if self._stop.is_set():
                    return
                try:
                    with connect(self.config.url, additional_headers=headers, proxy=None, compression=None,
                                 open_timeout=self.config.timeout_s, close_timeout=.5,
                                 ping_interval=5, ping_timeout=5, max_size=1024 * 1024, max_queue=1) as ws:
                        ready = self._receive(ws)
                        if self._stop.is_set():
                            return
                        if (ready.get("type") != "ready" or ready.get("protocol") != 1
                                or ready.get("calibration_sha256") != self.calibration_hash
                                or ready.get("input_space") != "rectified"
                                or ready.get("coordinate_space") != "rectified_input_pixels"
                                or ready.get("max_in_flight") != 1):
                            raise ValueError(f"opponent ready protocol/calibration mismatch: {ready!r}")
                        session = ready["session_id"]
                        frame_id, next_allowed = 0, 0.0
                        while not self._stop.is_set():
                            if self._stop.wait(max(0, next_allowed - time.monotonic())):
                                return
                            frame = self._take(min(5, ready["idle_timeout_s"] / 2))
                            if frame is None:
                                break
                            if time.monotonic_ns() >= frame.captured_ns + self._max_age_ns:
                                continue
                            jpeg, size = self._encode(frame)
                            if self._stop.is_set():
                                return
                            if time.monotonic_ns() >= frame.captured_ns + self._max_age_ns:
                                continue
                            header = {"type": "frame", "protocol": 1, "session_id": session,
                                      "frame_id": frame_id, "captured_monotonic_ns": frame.captured_ns,
                                      "input_space": "rectified", "calibration_sha256": self.calibration_hash,
                                      "width": size[0], "height": size[1]}
                            metadata = json.dumps(header, separators=(",", ":")).encode("utf-8")
                            packet = struct.pack("!I", len(metadata)) + metadata + jpeg
                            if (len(packet) > min(4194304, ready["max_message_bytes"])
                                    or size[0] * size[1] > min(8294400, ready["max_image_pixels"])):
                                raise ValueError(f"opponent image exceeds server limits: {len(packet)} bytes, size={size}")
                            ws.send(packet)
                            next_allowed = time.monotonic() + 1 / self.config.max_fps
                            result = self._receive(ws)
                            if self._stop.is_set():
                                return
                            observation = self._observation(result, frame, size, session, frame_id)
                            if observation is not None:
                                deadline = frame.captured_ns + self._max_age_ns
                                self._state = (EXPIRED if time.monotonic_ns() >= deadline else
                                               RemoteOpponentState(True, "processed", observation, deadline))
                            frame_id += 1
                            backoff = .5
                    self._state = WAITING
                except ValueError as exc:
                    self._state = RemoteOpponentState(False, f"configuration_error: {exc}", disabled=True)
                    return
                except (OSError, TimeoutError, WebSocketException, RuntimeError) as exc:
                    self._state = RemoteOpponentState(False, f"disconnected: {exc}", disabled=not self._reconnect)
                    if not self._reconnect:
                        return
                    if self._stop.wait(backoff):
                        return
                    backoff = min(backoff * 2, 5)
        except Exception as exc:
            self._state = RemoteOpponentState(False, f"worker_failed: {type(exc).__name__}: {exc}", disabled=True)
        finally:
            with self._lock:
                self._pending = None


def opponent_status_line(state: RemoteOpponentState, now_ns: int) -> str:
    observation = state.observation
    if not state.available or observation is None:
        return f"opponent=unknown reason={state.reason}"
    age_ms = (now_ns - observation.captured_timestamp_ns) / 1e6
    ready_ms = (now_ns - observation.published_timestamp_ns) / 1e6
    return (f"opponent={len(observation.candidates)} frame={observation.frame_sequence} "
            f"capture_age_ms={age_ms:.1f} ready_age_ms={ready_ms:.1f}")
