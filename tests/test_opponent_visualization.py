from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.opponent_remote import OpponentRemoteConfig
from rescue_vision.perception.opponent_remote import (
    OpponentCandidate, OpponentObservation, RemoteOpponentState,
)
from rescue_vision.perception.opponent_visualization import OpponentPreviewFrames
from rescue_vision.perception.types import UndistortedBoundingBox


def frame(sequence=1, timestamp_ns=1_000_000_000, value=40):
    return CameraFrame(sequence, timestamp_ns, np.full((540, 960, 3), value, dtype=np.uint8))


def state(source, *, candidates=True):
    observation = OpponentObservation("session", 0, source.sequence, source.timestamp_ns,
        source.timestamp_ns + 300_000_000, (480, 270),
        (OpponentCandidate(UndistortedBoundingBox(100, 100, 200, 200), .7, {"candidate_id": "c0"}),)
        if candidates else (), {})
    return RemoteOpponentState(True, "processed", observation, source.timestamp_ns + 800_000_000)


def test_delayed_result_uses_its_own_scaled_frame_without_mutating_input():
    cache = OpponentPreviewFrames(upload_width=480, max_age_ms=800)
    original = frame()
    cache.submit(original)
    cache.submit(frame(2, original.timestamp_ns + 250_000_000, value=80))
    preview = cache.render(state(original), original.timestamp_ns + 600_000_000)
    assert preview.shape == (270, 480, 3)
    assert tuple(preview[100, 150]) == (0, 220, 255)  # bbox belongs to frame 1.
    assert tuple(preview[250, 450]) == (40, 40, 40)  # Not the newer frame 2.
    assert np.all(original.image_bgr == 40)


@pytest.mark.parametrize("condition", ["expired", "disconnected", "missing", "wrong_size", "empty"])
def test_unavailable_or_unmatched_result_never_draws_old_boxes(condition):
    source = frame()
    cache = OpponentPreviewFrames(upload_width=480, max_age_ms=800)
    cache.submit(source)
    result = state(source, candidates=condition != "empty")
    now = source.timestamp_ns + 600_000_000
    if condition == "expired":
        now = result.valid_until_ns
    elif condition == "disconnected":
        result = RemoteOpponentState(False, "disconnected: offline")
    elif condition == "missing":
        result = replace(result, observation=replace(result.observation, frame_sequence=999))
    elif condition == "wrong_size":
        result = replace(result, observation=replace(result.observation, image_size=(960, 540)))
    preview = cache.render(result, now)
    assert tuple(preview[100, 150]) == (40, 40, 40)


def test_preview_storage_is_bounded_and_prunes_old_capture_times():
    cache = OpponentPreviewFrames(upload_width=480, max_age_ms=800)
    for index in range(40):
        cache.submit(frame(index, 1_000_000_000 + index * 1_000_000))
    assert len(cache._frames) == 16
    cache.render(RemoteOpponentState(False, "waiting"), 2_000_000_000)
    assert not cache._frames


@pytest.mark.parametrize("camera_timeout,show_failure", [(False, False), (True, False), (False, True)])
def test_manual_preview_polls_without_new_frames_and_always_releases_resources(
    monkeypatch, camera_timeout, show_failure,
):
    import sys
    from manual_tests import opponent_remote as script

    remote_config = OpponentRemoteConfig(url="ws://localhost:8765/opponent", upload_width=480)
    config = SimpleNamespace(opponent_remote=remote_config, geometry=SimpleNamespace(intrinsics_path="test"))
    monkeypatch.setattr(script, "load_runtime_config", lambda _: config)
    source = Mock()
    source.read.side_effect = TimeoutError if camera_timeout else [frame()]
    pipeline = SimpleNamespace(source=source, camera_model=object(), prepare=lambda value: value)
    monkeypatch.setattr(script, "build_camera_pipeline", lambda _: pipeline)
    remote = Mock()
    remote.poll.return_value = RemoteOpponentState(False, "disconnected: offline")
    remote.submit.return_value = True
    remote.join.return_value = True
    monkeypatch.setattr(script, "RemoteOpponent", Mock(return_value=remote))
    viewer = Mock()
    viewer.show.side_effect = RuntimeError("window failed") if show_failure else [False]
    monkeypatch.setattr(script, "OpenCvFrameViewer", Mock(return_value=viewer))
    monkeypatch.setattr(sys, "argv", ["opponent_remote.py", "--preview"])
    if show_failure:
        with pytest.raises(RuntimeError, match="window failed"):
            script.main()
    else:
        script.main()
    remote.poll.assert_called_once()
    source.stop.assert_called_once()
    remote.request_stop.assert_called_once()
    remote.join.assert_called_once_with(4)
    viewer.show.assert_called_once()
    viewer.close.assert_called_once()
