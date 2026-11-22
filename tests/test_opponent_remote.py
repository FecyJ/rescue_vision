from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import struct
from threading import Event, Thread
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from websockets.sync.server import serve

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.config.opponent_remote import OpponentRemoteConfig
from rescue_vision.geometry.camera_model import CameraCalibration, CameraModel
from rescue_vision.perception import opponent_remote as module
from rescue_vision.perception.opponent_remote import RemoteOpponent


@pytest.fixture
def calibration(tmp_path):
    data = {"calibration_id": "test", "model_type": "pinhole", "image_size": [64, 36],
            "camera_matrix": [[50, 0, 32], [0, 50, 18], [0, 0, 1]],
            "new_camera_matrix": [[50, 0, 32], [0, 50, 18], [0, 0, 1]],
            "distortion": [0, 0, 0, 0, 0], "quality": {"usable": True}}
    path = tmp_path / "selected_calibration.json"
    path.write_text(json.dumps(data))
    return path, CameraModel(CameraCalibration.from_json(path))


def frame(sequence=0, *, age_ms=0):
    return CameraFrame(sequence, time.monotonic_ns() - int(age_ms * 1e6),
                       np.full((36, 64, 3), sequence % 255, dtype=np.uint8))


def wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.005)
    raise AssertionError("condition did not become true within deadline")


class Server:
    def __init__(self, calibration):
        self.hash = hashlib.sha256(calibration[0].read_bytes()).hexdigest()
        self.frames = []
        self.headers = []
        self.sessions = 0
        self.errors = []
        self.reply = lambda header, result: result
        self.before_result = lambda: None
        self.ready_changes = {}

    def handler(self, ws):
        try:
            self.sessions += 1
            session = f"{self.sessions:032x}"
            self.headers.append(ws.request.headers)
            ws.send(json.dumps({"type": "ready", "protocol": 1, "session_id": session,
                "calibration_sha256": self.hash, "input_space": "rectified",
                "coordinate_space": "rectified_input_pixels", "max_in_flight": 1,
                "max_message_bytes": 4194304, "max_image_pixels": 8294400,
                "idle_timeout_s": 15, "inference_timeout_s": 10, **self.ready_changes}))
            while True:
                try:
                    packet = ws.recv(timeout=3)
                except module.WebSocketException:
                    return
                length = struct.unpack("!I", packet[:4])[0]
                header = json.loads(packet[4:4 + length])
                jpeg = packet[4 + length:]
                assert set(header) == {"type", "protocol", "session_id", "frame_id", "captured_monotonic_ns",
                                       "input_space", "calibration_sha256", "width", "height"}
                assert header["session_id"] == session
                assert header["calibration_sha256"] == self.hash
                image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                assert image.shape[:2] == (header["height"], header["width"])
                self.frames.append((header, jpeg, time.monotonic()))
                self.before_result()
                result = {"type": "result", "protocol": 1, "session_id": session,
                    "frame_id": header["frame_id"], "captured_monotonic_ns": header["captured_monotonic_ns"],
                    "status": "processed", "empty_result": False, "reasons": [],
                    "image_size": [header["width"], header["height"]],
                    "coordinate_space": "rectified_input_pixels", "jpeg_bytes": len(jpeg),
                    "timings": {"server_processing_s": .001},
                    "candidates": [{"candidate_id": "c0", "bbox_xyxy": [1, 2, 10, 12], "score": .75,
                                    "evidence": {"raw_score": .6, "iou": .9}}]}
                result = self.reply(header, result)
                if result is None:
                    ws.close()
                    return
                ws.send(json.dumps(result))
        except module.WebSocketException:
            pass
        except Exception as exc:
            self.errors.append(exc)


@contextmanager
def connected(calibration, *, setup=lambda server: None, reconnect=True, **options):
    peer = Server(calibration)
    setup(peer)
    with serve(peer.handler, "127.0.0.1", 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        config = OpponentRemoteConfig(enabled=True,
            url=f"ws://127.0.0.1:{server.socket.getsockname()[1]}/opponent", **options)
        client = RemoteOpponent(config, calibration_path=calibration[0], camera_model=calibration[1], reconnect=reconnect)
        client.start()
        try:
            yield client, peer
        finally:
            client.request_stop()
            assert client.join(4)
            server.shutdown()
            thread.join(1)
            assert not peer.errors, peer.errors


def test_real_protocol_coordinates_auth_and_immutable_evidence(calibration, monkeypatch):
    monkeypatch.setenv("RESCUE_OPPONENT_TOKEN", "test-token")
    with connected(calibration, upload_width=32) as (client, peer):
        source = frame(9)
        assert client.submit(source)
        state = wait_for(lambda: client.poll() if client.poll().available else None)
        obs = state.observation
        assert obs.frame_sequence == 9 and obs.captured_timestamp_ns == source.timestamp_ns
        assert obs.image_size == (32, 18) and obs.coordinate_system == "undistorted_pixel"
        assert obs.published_timestamp_ns >= obs.captured_timestamp_ns
        assert obs.candidates[0].bbox.x_min == 1
        assert obs.candidates[0].details["evidence"]["raw_score"] == .6
        with pytest.raises(TypeError):
            obs.candidates[0].details["evidence"]["raw_score"] = 0
        assert peer.headers[0]["Authorization"] == "Bearer test-token"
        assert "Sec-WebSocket-Extensions" not in peer.headers[0]


@pytest.mark.parametrize("poll_ms,delay_ms,frame_ms", [(5, 300, 250), (10, 600, 400)])
def test_slow_inference_does_not_block_poll_or_need_another_camera_frame(calibration, poll_ms, delay_ms, frame_ms):
    release = Event()
    with connected(calibration, setup=lambda peer: setattr(peer, "before_result", lambda: release.wait(2)),
                   max_age_ms=1500) as (client, peer):
        source = frame(1)
        client.submit(source)
        wait_for(lambda: peer.frames)
        started = time.monotonic()
        ticks, submitted = 0, False
        while time.monotonic() - started < delay_ms / 1000:
            client.poll()
            ticks += 1
            if not submitted and time.monotonic() - started >= frame_ms / 1000:
                for index in range(2, 12):
                    client.submit(frame(index))
                submitted = True
            time.sleep(poll_ms / 1000)
        assert ticks >= delay_ms / poll_ms * .7
        assert len(peer.frames) == 1  # Never pipeline during inference.
        release.set()
        wait_for(lambda: client.poll().available)
        if submitted:
            wait_for(lambda: len(peer.frames) == 2)
            assert peer.frames[1][0]["captured_monotonic_ns"] > source.timestamp_ns
            wait_for(lambda: client.poll().observation and client.poll().observation.frame_sequence == 11)


def test_blocked_connection_keeps_submit_poll_and_stop_nonblocking(calibration, monkeypatch):
    entered, release = Event(), Event()

    def blocked(*args, **kwargs):
        entered.set()
        release.wait(3)
        raise OSError("offline")

    monkeypatch.setattr(module, "connect", blocked)
    config = OpponentRemoteConfig(enabled=True, url="ws://localhost:8765/opponent")
    client = RemoteOpponent(config, calibration_path=calibration[0], camera_model=calibration[1])
    client.start()
    try:
        source = frame()
        client.submit(source)
        assert entered.wait(1)
        started = time.monotonic()
        for _ in range(1000):
            assert client.submit(source)
            assert not client.poll().available
        client.request_stop()
        assert time.monotonic() - started < .2
        assert client._pending.payload is source.image_bgr
        assert client.poll().reason == "stopped"
    finally:
        release.set()
        assert client.join(1)


def test_old_result_expires_even_while_next_receive_is_blocked(calibration):
    release = Event()
    calls = 0

    def delay():
        nonlocal calls
        calls += 1
        if calls > 1:
            release.wait(2)

    with connected(calibration, max_age_ms=300, max_fps=50,
                   setup=lambda peer: setattr(peer, "before_result", delay)) as (client, peer):
        client.submit(frame())
        wait_for(lambda: client.poll().available)
        client.submit(frame(1))
        wait_for(lambda: len(peer.frames) == 2)
        state = wait_for(lambda: client.poll() if client.poll().reason == "expired" else None)
        assert not state.available and state.observation is None
        release.set()


@pytest.mark.parametrize("mode", ["empty", "failed", "wrong_identity", "wrong_size", "wrong_space"])
def test_empty_failure_and_bad_responses_are_distinct(calibration, mode):
    def reply(header, result):
        if mode == "empty":
            result.update(candidates=[], empty_result=True)
        elif mode == "failed":
            result.update(status="failed", candidates=[], empty_result=False, reasons=["cuda_failed"])
        elif mode == "wrong_identity":
            result["frame_id"] += 1
        elif mode == "wrong_size":
            result["image_size"] = [640, 360]
        else:
            result["coordinate_space"] = "raw_pixels"
        return result

    with connected(calibration, setup=lambda peer: setattr(peer, "reply", reply)) as (client, peer):
        client.submit(frame())
        state = wait_for(lambda: client.poll() if client.poll().reason != "waiting" else None)
        assert state.available is (mode == "empty")
        if mode == "empty":
            assert state.observation.candidates == ()
        else:
            assert state.observation is None
            assert state.reason.startswith("inference_failed:" if mode == "failed" else "configuration_error:")


def test_disconnect_clears_result_and_reconnect_uses_latest_frame(calibration):
    calls = 0

    def reply(header, result):
        nonlocal calls
        calls += 1
        return None if calls == 2 else result

    with connected(calibration, setup=lambda peer: setattr(peer, "reply", reply)) as (client, peer):
        client.submit(frame())
        wait_for(lambda: client.poll().available)
        client.submit(frame(1))
        state = wait_for(lambda: client.poll() if client.poll().reason.startswith("disconnected:") else None)
        assert state.observation is None
        for index in range(2, 8):
            client.submit(frame(index))
        state = wait_for(lambda: client.poll() if client.poll().available else None)
        assert state.observation.frame_sequence == 7
        assert state.observation.frame_id == 0
        assert peer.sessions == 2


def test_match_disables_client_after_disconnect(calibration):
    with connected(calibration, reconnect=False) as (client, peer):
        client.submit(frame())
        wait_for(lambda: client.poll().available)
        peer.reply = lambda header, result: None
        client.submit(frame(1))
        assert client.join(3)
        assert client.poll().disabled and client.poll().reason.startswith("disconnected:")
        assert not client.submit(frame(2))
        assert peer.sessions == 1


def test_match_disables_client_if_no_service_is_listening(calibration):
    import socket

    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        config = OpponentRemoteConfig(enabled=True, url=f"ws://127.0.0.1:{unused.getsockname()[1]}/opponent")
        client = RemoteOpponent(config, calibration_path=calibration[0], camera_model=calibration[1], reconnect=False)
        client.start()
        try:
            client.submit(frame())
            assert client.join(3)
            state = client.poll()
            assert state.disabled and state.reason.startswith("disconnected:")
            assert not client.submit(frame(1))
        finally:
            client.request_stop()
            assert client.join(3)


def test_stale_inputs_skip_encoding_and_jpeg_is_reused(calibration, monkeypatch):
    with connected(calibration, max_age_ms=1000, max_fps=20) as (client, peer):
        encode = Mock(wraps=client._encode)
        monkeypatch.setattr(client, "_encode", encode)
        client.submit(frame(age_ms=2000))
        wait_for(lambda: peer.sessions == 1)
        time.sleep(.02)
        encode.assert_not_called()
        _, jpeg = cv2.imencode(".jpg", frame().image_bgr)
        payload = jpeg.tobytes()
        assert client.submit_jpeg(payload, 64, 36, time.monotonic_ns(), frame_sequence=5)
        wait_for(lambda: client.poll().available)
        assert peer.frames[0][1] == payload
        assert encode.call_args.args[0].payload is payload
        assert client.poll().observation.frame_sequence == 5


def test_raw_uses_shared_camera_model_and_send_rate_is_bounded(calibration, monkeypatch):
    model = calibration[1]
    undistort = Mock(wraps=model.undistort_image)
    monkeypatch.setattr(model, "undistort_image", undistort)
    with connected(calibration, max_fps=5) as (client, peer):
        for index in range(3):
            client.submit(frame(index), rectified=False)
            wait_for(lambda: len(peer.frames) > index)
            wait_for(lambda: client.poll().observation and client.poll().observation.frame_sequence == index)
        assert undistort.call_count == 3
        assert all(peer.frames[i][2] - peer.frames[i - 1][2] >= .19 for i in (1, 2))


def test_calibration_mismatch_stops_without_encoding(calibration, monkeypatch):
    with connected(calibration, setup=lambda peer: peer.ready_changes.update(calibration_sha256="wrong")) as (client, peer):
        encode = Mock(side_effect=AssertionError("must not encode"))
        monkeypatch.setattr(client, "_encode", encode)
        client.submit(frame())
        wait_for(lambda: client.poll().reason.startswith("configuration_error:"))
        assert client.join(1)
        assert not client.submit(frame(1))
        encode.assert_not_called()
        assert peer.sessions == 1


def test_runtime_config_defaults_and_enabled_geometry_requirement(tmp_path):
    import yaml
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    raw.pop("opponent_remote", None)
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert not load_runtime_config(path).opponent_remote.enabled
    raw["opponent_remote"] = {"enabled": True, "url": "ws://192.168.1.2:8765/opponent"}
    path.write_text(yaml.safe_dump(raw))
    assert load_runtime_config(path).opponent_remote.max_fps == 5
    raw["geometry"].update(intrinsics_enabled=False, ground_mapping_enabled=False)
    raw["match"]["enabled"] = False
    raw["motion"]["cluster_breakup"]["enabled"] = False
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="opponent_remote.enabled requires"):
        load_runtime_config(path)


@pytest.mark.parametrize("options", [{"enabled": True}, {"url": "http://host/opponent"},
    {"url": "ws://host/wrong"}, {"max_fps": 0}, {"jpeg_quality": True},
    {"max_age_ms": float("nan")}, {"upload_width": 0}, {"timeout_s": -1}])
def test_invalid_config(options):
    with pytest.raises(ValueError, match="opponent_remote"):
        OpponentRemoteConfig(**options)
