"""无观察旁路的正式比赛入口，不打开设备或窗口。"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from rescue_vision.app import match_run, match_runtime
from rescue_vision.app.match import MatchStartArea
from test_match_actions import test_hardware_entry_reaches_control_without_building_fusion as run_mock_hardware


def test_cli_dispatches_flow_only_and_preserves_start_options(monkeypatch) -> None:
    run = Mock()
    monkeypatch.setattr(match_run, "_run_hardware", run)
    monkeypatch.setattr(sys, "argv", [
        "match-run", "--start-area", "2", "--team-color", "red",
        "--supervised-physical-stop-ready",
    ])
    match_run.main()
    run.assert_called_once_with(
        Path("configs/runtime.match.yaml"), supervised_stop_ready=True,
        start_area=MatchStartArea.parse("2"), team_color="red", observers_enabled=False,
    )


@pytest.mark.parametrize("raw_inference", [False, True])
def test_flow_only_runtime_ignores_all_requested_observers_and_still_closes_hardware(
    monkeypatch, tmp_path, raw_inference,
) -> None:
    run_mock_hardware(
        monkeypatch, tmp_path, failure_phase=None,
        capture_enabled=True, raw_capture_enabled=True, near_capture_enabled=True,
        raw_before_start=False, near_preview_mode="enabled",
        raw_inference_enabled=raw_inference, flow_only=True,
    )


@pytest.mark.parametrize("source", ["enter", "pa11"])
def test_silent_start_gate_services_hardware_and_accepts_both_sources(monkeypatch, source) -> None:
    monkeypatch.setattr(match_runtime, "_stdin_enter_pressed", lambda **_: source == "enter")
    monkeypatch.setattr("builtins.print", Mock(side_effect=AssertionError("silent gate printed")))
    service = Mock()
    released = match_runtime._wait_for_start_request(
        service=service, should_stop=lambda: False,
        start_request=lambda: 0 if source == "pa11" else None, report=False,
    )
    assert released is not None
    service.assert_called_once()


def test_flow_only_perception_publishes_without_rendering_or_metric_collection(monkeypatch) -> None:
    import time
    from rescue_vision.camera.frame import CameraFrame
    from rescue_vision.perception import visualization
    from test_perception import detector, detection, image_with_regions

    forbidden = Mock(side_effect=AssertionError("observer metric or drawing executed"))
    monkeypatch.setattr(visualization, "detection_set_metrics", forbidden)
    monkeypatch.setattr(visualization, "render_target_observations", forbidden)
    renderer = visualization.PerceptionFrameRenderer(
        lambda: detector([[detection()]]), render_enabled=False, report_timing=False,
    )
    renderer.start()
    try:
        assert renderer._metrics_thread is None
        assert renderer._render_thread is None
        frame = CameraFrame(7, time.monotonic_ns(), image_with_regions())
        renderer.submit(frame)
        deadline_s = time.monotonic() + 1.0
        while renderer.latest_snapshot() is None and time.monotonic() < deadline_s:
            time.sleep(0.001)
        result = renderer.latest_snapshot()
        assert result is not None and result.frame_sequence == 7
        assert result.observations
        assert result.timing.capture_timestamp_ns == frame.timestamp_ns
        assert renderer._metrics == {}
        assert renderer.latest_detection_sample() is None
        forbidden.assert_not_called()
    finally:
        renderer.stop()


def test_preparation_without_callback_does_not_start_diagnostic_thread() -> None:
    from threading import Event
    from rescue_vision.app.gripper_width_sequence import GraspPreparationWorker
    from test_gripper_width_sequence import session, snapshot, target

    planner = session()
    prepared = Event()
    original_update = planner.update

    def update(*args, **kwargs):
        result = original_update(*args, **kwargs)
        prepared.set()
        return result

    planner.update = update
    with GraspPreparationWorker(planner, planner.selector) as worker:
        assert worker._diagnostic_thread is None
        worker.submit(snapshot(0, (target(),)), session_id=0,
                      policy=planner.selector.default_policy, locked_ids=None)
        assert prepared.wait(1.0)
    result = worker.latest(0)
    assert result is not None and result.selection.plan is not None
