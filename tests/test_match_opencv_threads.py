from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, call

import cv2
import pytest

from rescue_vision.app import match_runtime
from rescue_vision.perception import near_camera


@pytest.mark.parametrize("previous,limited", [(4, 2), (2, 2), (1, 1)])
def test_match_limits_shared_opencv_pool_before_perception_and_restores_on_error(
    monkeypatch, previous, limited,
):
    class AssemblyComplete(Exception):
        pass

    set_threads = Mock()
    monkeypatch.setattr(cv2, "getNumThreads", lambda: previous)
    monkeypatch.setattr(cv2, "setNumThreads", set_threads)

    def detector(*args, **kwargs):
        set_threads.assert_called_once_with(limited)
        raise AssemblyComplete

    monkeypatch.setattr(near_camera, "NearCameraDetector", detector)
    with pytest.raises(AssemblyComplete):
        match_runtime._run_hardware(Path("configs/runtime.match.yaml"), observers_enabled=False)
    assert set_threads.call_args_list == [call(limited), call(previous)]
