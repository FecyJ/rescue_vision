from __future__ import annotations

from dataclasses import replace
import math
import sys

import numpy as np
import pytest

from rescue_vision.app import (
    GripperPosture,
    MatchSequence,
    MatchState,
    MatchPreflight,
)
from rescue_vision.config import MatchRuntimeConfig, load_runtime_config
from rescue_vision.geometry.types import FieldPoint, GroundPoint, UndistortedPixel
from rescue_vision.world import TeamColor
from rescue_vision.perception import (
    ClassProbabilities,
    ColorSegmentationStatus,
    FieldFeatureDetectionResult,
    FieldPoseKeypoint,
    PerceptionSnapshot,
    RoiColorSegmentation,
    SafeZoneColor,
    SafeZoneObservation,
    TargetClass,
    TargetObservation,
    UndistortedBoundingBox,
)
from rescue_vision.tracking import MultiTargetTracker, TrackingConfig
from rescue_vision.mission import SafetySignals
from rescue_vision.app.session_log import (
    _begin_time_named_log,
    _end_time_named_log,
)


def runtime_config(**overrides: object) -> MatchRuntimeConfig:
    values: dict[str, object] = {"enabled": True}
    values.update(overrides)
    return MatchRuntimeConfig(**values)  # type: ignore[arg-type]


def heading(heading: float = -math.pi / 2.0, **_: object) -> float:
    return heading


def observation(
    frame_sequence: int,
    timestamp_ns: int,
    ground: GroundPoint,
    *,
    target_class: TargetClass = TargetClass.GREEN_SUPPLY,
    box_x: float = 10.0,
) -> TargetObservation:
    box = UndistortedBoundingBox(box_x, 10.0, box_x + 10.0, 20.0)
    segmentation = RoiColorSegmentation(
        candidate_class=target_class,
        status=ColorSegmentationStatus.ACCEPTED,
        roi_box=box,
        mask=np.full((10, 10), 255, dtype=np.uint8),
        color_fraction=1.0,
    )
    return TargetObservation(
        frame_sequence=frame_sequence,
        capture_timestamp_ns=timestamp_ns,
        result_timestamp_ns=timestamp_ns,
        image_size=(100, 100),
        model_target_class=target_class,
        target_class=target_class,
        class_probabilities=ClassProbabilities.from_top_class(target_class, 1.0),
        detection_confidence=0.95,
        box=box,
        color_segmentation=segmentation,
        k0=UndistortedPixel(box_x + 5.0, 15.0),
        k0_confidence=0.95,
        ground_point=ground,
        quality=frozenset(),
    )


def snapshot(
    frame_sequence: int,
    timestamp_ns: int,
    *observations: TargetObservation,
) -> PerceptionSnapshot:
    return PerceptionSnapshot(
        frame_sequence=frame_sequence,
        capture_timestamp_ns=timestamp_ns,
        result_timestamp_ns=timestamp_ns,
        observations=tuple(observations),
        field_features=None,
    )


def safe_zone_snapshot(
    frame_sequence: int,
    timestamp_ns: int,
    k0: GroundPoint,
    k1: GroundPoint,
) -> PerceptionSnapshot:
    box = UndistortedBoundingBox(10.0, 10.0, 90.0, 90.0)

    def keypoint(ground: GroundPoint) -> FieldPoseKeypoint:
        return FieldPoseKeypoint(UndistortedPixel(50.0, 50.0), ground, 0.9)

    zone = SafeZoneObservation(
        box,
        keypoint(k0),
        keypoint(k1),
        keypoint(GroundPoint(0.0, 0.0)),
        SafeZoneColor.RED,
        0.9,
        frozenset(),
    )
    features = FieldFeatureDetectionResult(
        frame_sequence,
        timestamp_ns,
        timestamp_ns,
        (100, 100),
        (zone,),
        None,
    )
    return PerceptionSnapshot(
        frame_sequence,
        timestamp_ns,
        timestamp_ns,
        (),
        features,
    )


def make_sequence(
    *,
    config: MatchRuntimeConfig | None = None,
    safe_zone_fallback_target_field: FieldPoint | None = None,
    initial_field_position: FieldPoint | None = None,
) -> MatchSequence:
    return MatchSequence(
        config or runtime_config(),
        tracker=MultiTargetTracker(
            TrackingConfig(
                confirmation_hits=2,
                max_association_ground_mm=250.0,
                min_association_iou=0.1,
                max_coast_ms=600.0,
                confidence_decay_per_second=0.8,
                min_confidence=0.15,
            )
        ),
        gripper_full_travel_time_s=1.0,
        team_color=TeamColor.RED,
        initial_field_position=initial_field_position,
    )


def start_sequence(sequence: MatchSequence) -> None:
    ready = sequence.preflight(
        0,
        MatchPreflight(True, True, True, True, True, True),
    )
    assert ready.state is MatchState.PREFLIGHT
    sequence.start(1)




def test_match_state_banner_is_prominent_and_includes_reason(capsys) -> None:
    from rescue_vision.app.match import _print_state_banner

    _print_state_banner(MatchState.SEARCH_CLUSTER, "waiting_for_cluster")

    output = capsys.readouterr().out
    assert "state=search_cluster" in output
    assert "reason=waiting_for_cluster" in output
    assert output.count("=") >= 40


def test_match_log_file_uses_prefix_but_lines_do_not(tmp_path) -> None:
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    try:
        stream, stdout_before, stderr_before = _begin_time_named_log(
            tmp_path,
            file_prefix="match_",
            line_prefix="",
        )
        assert stream is not None
        print("state=search_cluster", flush=True)
        log_files = list(tmp_path.glob("match_*.log"))
        assert len(log_files) == 1
        _end_time_named_log(stream, stdout_before, stderr_before)
        lines = log_files[0].read_text(encoding="utf-8").splitlines()
        assert lines
        assert all(not line.startswith("match_") for line in lines)
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr


def test_startup_turn_and_forward_have_independent_half_second_settles() -> None:
    sequence = make_sequence()
    start_sequence(sequence)

    turning = sequence.step(
        2,
        perception=None,
        heading_rad=heading(),
        cumulative_distance_m=0.0,
    )
    assert turning.state is MatchState.STARTUP_TURN_RIGHT
    assert turning.angular_velocity_rad_s < 0.0

    turned = sequence.step(
        3,
        perception=None,
        heading_rad=heading(heading=-math.pi / 2.0 - math.pi / 4.0),
        cumulative_distance_m=0.0,
    )
    assert turned.state is MatchState.STARTUP_TURN_SETTLE
    assert turned.linear_velocity_m_s == 0.0
    waiting = sequence.step(
        400_000_003,
        perception=None,
        heading_rad=heading(heading=-math.pi / 2.0 - math.pi / 4.0),
        cumulative_distance_m=0.0,
    )
    assert waiting.reason == "waiting_settle"
    forward = sequence.step(
        500_000_004,
        perception=None,
        heading_rad=heading(heading=-math.pi / 2.0 - math.pi / 4.0),
        cumulative_distance_m=0.0,
    )
    assert forward.state is MatchState.STARTUP_FORWARD
    moving = sequence.step(
        500_000_005,
        perception=None,
        heading_rad=heading(heading=-math.pi / 2.0 - math.pi / 4.0),
        cumulative_distance_m=0.0,
    )
    assert moving.linear_velocity_m_s == pytest.approx(0.12)
    complete = sequence.step(
        600_000_005,
        perception=None,
        heading_rad=heading(heading=-math.pi / 2.0 - math.pi / 4.0),
        cumulative_distance_m=1.2,
    )
    assert complete.state is MatchState.STARTUP_FORWARD_SETTLE
    search = sequence.step(
        1_100_000_006,
        perception=None,
        heading_rad=heading(heading=-math.pi / 2.0 - math.pi / 4.0),
        cumulative_distance_m=1.2,
    )
    assert search.state is MatchState.SEARCH_CLUSTER
    assert search.angular_velocity_rad_s < 0.0


def test_startup_straight_pid_outputs_right_correction_for_right_wheel_excess() -> None:
    sequence = make_sequence(
        config=runtime_config(
            startup_straight_pid_kp_rad_s_per_m_s=1.5,
            startup_straight_pid_max_angular_velocity_rad_s=0.08,
        )
    )
    start_sequence(sequence)
    sequence._started = True
    sequence.state = MatchState.STARTUP_FORWARD

    result = sequence.step(
        10,
        perception=None,
        heading_rad=heading(),
        cumulative_distance_m=0.0,
        left_speed_feedback_m_s=0.10,
        right_speed_feedback_m_s=0.12,
    )

    assert result.state is MatchState.STARTUP_FORWARD
    assert result.angular_velocity_rad_s == pytest.approx(-0.03)


















def test_fixed_breakup_moves_forward_then_closes_without_retreat() -> None:
    sequence = make_sequence()
    sequence.config = replace(sequence.config, breakup_forward_distance_m=1.0)
    # This fixture exercises the legacy fixed-action helper directly; formal
    # match execution supplies a BreakupPlan before entering the state.
    sequence._dynamic_breakup_enabled = False
    start_sequence(sequence)
    sequence._started = True
    sequence.state = MatchState.BREAKUP_FORWARD
    sequence._breakup_static_map = load_runtime_config("configs/runtime.match.yaml").world.static_map
    sequence._fallback_field_position = FieldPoint(800.0, 0.0)

    moving_forward = sequence.step(
        10,
        perception=None,
        heading_rad=heading(),
        cumulative_distance_m=0.0,
    )
    assert moving_forward.linear_velocity_m_s == pytest.approx(0.40)

    open_start = sequence.step(
        20, perception=None, heading_rad=heading(), cumulative_distance_m=1.0,
    )
    assert open_start.state is MatchState.OPEN_GRIPPER_SETTLE
    assert open_start.linear_velocity_m_s == 0.0
    assert open_start.gripper_posture is GripperPosture.OPEN
    close_start = sequence.step(
        30, perception=None, heading_rad=heading(), cumulative_distance_m=1.0,
    )
    assert close_start.state is MatchState.CLOSE_GRIPPER_SETTLE
    assert close_start.linear_velocity_m_s == 0.0
    assert close_start.gripper_posture is GripperPosture.CLOSED
    close_spin = sequence.step(
        40, perception=None, heading_rad=heading(), cumulative_distance_m=1.0,
    )
    assert close_spin.state is MatchState.CLOSE_GRIPPER_SPIN
    assert close_spin.linear_velocity_m_s == 0.0
    assert close_spin.gripper_posture is GripperPosture.CLOSED




def test_no_isolated_green_keeps_attempt_budget_and_loops_to_search() -> None:
    sequence = make_sequence()
    start_sequence(sequence)
    sequence._started = True
    sequence.state = MatchState.CHECK_ISOLATED_GREEN
    result = sequence.step(
        10,
        perception=snapshot(
            1,
            10,
            observation(1, 10, GroundPoint(500.0, 0.0)),
            observation(
                1,
                10,
                GroundPoint(300.0, 120.0),
                target_class=TargetClass.BLACK_CORE,
                box_x=30.0,
            ),
        ),
        heading_rad=heading(),
        cumulative_distance_m=0.0,
        safety=SafetySignals.nominal(10),
    )
    assert result.state is MatchState.SEARCH_CLUSTER
    assert sequence._breakup_attempts == []
























@pytest.mark.parametrize(
    "failure_phase",
    [None, "uart_open", "uart_synchronize", "uart_write_timeout"],
)
@pytest.mark.parametrize("capture_enabled", [False, True])
@pytest.mark.parametrize("near_capture_enabled", [False, True])
@pytest.mark.parametrize("raw_inference_enabled", [False, True])
@pytest.mark.parametrize("raw_capture_enabled, raw_before_start", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("near_preview_mode", [None, "enabled", "failure"])
def test_hardware_entry_reaches_control_without_building_fusion(
    monkeypatch, tmp_path, failure_phase, capture_enabled, near_capture_enabled, raw_capture_enabled, raw_before_start, near_preview_mode, raw_inference_enabled,
    physical_start=False,
    terminal_start=False,
    flow_only=False,
    remote_observer_settings=None,
    startup_delay_s: float = 0.0,
    gyro_calibration=None,
) -> None:
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from rescue_vision.app import cluster_breakup, manual_capture, match_runtime
    from rescue_vision.config import AppConfig
    from rescue_vision.motion import CarSystemStatus, OdometryImu, SensorFlags, StartRequest
    from rescue_vision import perception as perception_module
    from rescue_vision.communication import UartError
    import sys

    config = load_runtime_config("configs/runtime.match.yaml")
    if gyro_calibration is not None:
        config = replace(config, motion=replace(config.motion,
            odometry=replace(config.motion.odometry, gyro_calibration=gyro_calibration)))
    config = replace(config, match=replace(config.match, raw_inference_enabled=raw_inference_enabled),
                     opponent_remote=replace(config.opponent_remote, enabled=False))
    if remote_observer_settings is not None:
        quality, interval_s = remote_observer_settings
        config = replace(config, remote=replace(
            config.remote, enabled=True, jpeg_quality=quality, observer_image_interval_s=interval_s,
        ))
        server = MagicMock()
        transport = MagicMock()
        transport_factory = MagicMock(return_value=transport)
        monkeypatch.setattr(type(config.remote), "build_server", lambda self: server)
        monkeypatch.setattr(cluster_breakup, "RemotePerceptionTransport", transport_factory)
    requested_capture = capture_enabled, raw_capture_enabled, near_capture_enabled
    requested_preview = near_preview_mode is not None
    if flow_only:
        config = replace(config, remote=replace(config.remote, enabled=True))
        capture_enabled = raw_capture_enabled = near_capture_enabled = False
        near_preview_mode = None
        monkeypatch.setattr(match_runtime, "_begin_time_named_log", MagicMock(
            side_effect=AssertionError("flow-only must not create logging threads")))
        for name in ("_overlay_near_field_corridor", "_overlay_match_selected_targets",
                     "_overlay_breakup_plan", "_print_state_banner", "_update_match_render_demand"):
            monkeypatch.setattr(match_runtime, name, MagicMock(
                side_effect=AssertionError(f"flow-only must not call {name}")))
        monkeypatch.setattr(cluster_breakup, "RemotePerceptionTransport", MagicMock(
            side_effect=AssertionError("flow-only must not create remote transport")))
        monkeypatch.setattr("builtins.print", MagicMock(
            side_effect=AssertionError("flow-only must not print")))
    from rescue_vision.data import match_capture
    import rescue_vision.config as config_module
    monkeypatch.setattr(config_module, "load_runtime_config", lambda path: config)
    capture = MagicMock()
    capture.worker_error = "injected disk failure"
    near_dataset = MagicMock(worker_error=None)
    raw_dataset = MagicMock(worker_error="injected raw disk failure")
    capture_factory = MagicMock(side_effect=lambda cfg, *args, **kwargs:
        (near_dataset if cfg.output_dir.name.endswith("_near") else raw_dataset)
        if cfg.output_dir is not None else capture)
    from rescue_vision.data import near_camera_capture as near_module
    from rescue_vision.camera import jetson_source
    near_source_factory = MagicMock()
    monkeypatch.setattr(jetson_source, "JetsonSource", near_source_factory)
    near_capture = MagicMock(dataset=near_dataset if near_capture_enabled else None,
                             worker_error="injected near camera failure")
    near_factory = MagicMock(return_value=near_capture)
    monkeypatch.setattr(near_module, "NearCameraCapture", near_factory)
    from rescue_vision.perception import near_camera_worker
    detection = MagicMock(worker_error=None)
    detection.latest.return_value = None
    detection_factory = MagicMock(return_value=detection)
    monkeypatch.setattr(near_camera_worker, "NearCameraWorker", detection_factory)
    preview = MagicMock(user_requested_stop=False)
    if near_preview_mode == "failure":
        preview.check_health.side_effect = RuntimeError("injected preview failure")
        preview.stop.side_effect = RuntimeError("injected preview close failure")
    preview_factory = MagicMock(return_value=preview)
    monkeypatch.setattr(match_runtime, "_LocalPreview", preview_factory)
    monkeypatch.setattr(match_capture, "MatchDatasetCapture", capture_factory)
    channel = MagicMock()
    controller = MagicMock()
    controller.motion_synchronized = True
    controller.emergency_stop_latched = False
    controller.link_degraded = False
    controller.drain_messages.return_value = []
    status = MagicMock(spec=CarSystemStatus)
    status.watchdog_armed = False
    status.watchdog_timeout_ms = 0
    status.last_motion_command_age_ms = None
    status.emergency_stop_latched = False

    synchronize_count = 0
    device_sample_us = 0
    device_encoder_count = 0

    def synchronize(**kwargs):
        nonlocal synchronize_count, device_sample_us, device_encoder_count
        synchronize_count += 1
        consume = kwargs["on_message"]
        consume(status)
        if physical_start:
            # Retain a press while cameras/preflight are still preparing.
            consume(StartRequest(0, match_runtime.time.monotonic_ns(), 0))
        base_timestamp_us = synchronize_count * 100_000
        for sample_us, count in (
            (base_timestamp_us, synchronize_count * 100),
            (base_timestamp_us + 20_000, synchronize_count * 100 + 8),
        ):
            consume(OdometryImu(
                uart_sequence=count, telemetry_sequence=count,
                received_timestamp_ns=match_runtime.time.monotonic_ns(),
                sample_timestamp_us=sample_us,
                left_encoder_count=count, right_encoder_count=count,
                gyro_x_urad_s=0, gyro_y_urad_s=0, gyro_z_urad_s=500_000,
                accel_x_mm_s2=0, accel_y_mm_s2=0, accel_z_mm_s2=9800,
                imu_temperature_cdeg=2500,
                sensor_flags=SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID,
            ))
            device_sample_us, device_encoder_count = sample_us, count

    def drain_messages():
        nonlocal device_sample_us
        # The real STM32 keeps sending telemetry after synchronization. Do not
        # let this lifecycle fixture expire when a whole suite runs slowly.
        queued = controller.drain_messages.return_value
        controller.drain_messages.return_value = []
        # Buffered UART data must include a pair after a long startup gap so
        # wheel speed can be measured again before this single-tick fixture ends.
        samples = []
        for _ in range(2):
            device_sample_us += 20_000
            samples.append(OdometryImu(
                uart_sequence=device_sample_us // 20_000, telemetry_sequence=(device_sample_us // 20_000) % 65536,
                received_timestamp_ns=match_runtime.time.monotonic_ns(),
                sample_timestamp_us=device_sample_us,
                left_encoder_count=device_encoder_count,
                right_encoder_count=device_encoder_count,
                gyro_x_urad_s=0, gyro_y_urad_s=0,
                gyro_z_urad_s=0 if gyro_calibration is None else round(gyro_calibration.bias_rad_s * 1e6),
                accel_x_mm_s2=0, accel_y_mm_s2=0, accel_z_mm_s2=9800,
                imu_temperature_cdeg=2500,
                sensor_flags=SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID,
            ))
        return [*queued, *samples]

    controller.drain_messages.side_effect = drain_messages
    controller.synchronize.side_effect = synchronize
    monkeypatch.setattr(type(config.uart), "build_channel", lambda self: channel)
    monkeypatch.setattr(type(config.motion), "build_controller", lambda self, ch: controller)
    fusion_factory = MagicMock(side_effect=AssertionError("Fusion must not be constructed"))
    monkeypatch.setattr(AppConfig, "build_odometry_imu_fusion", fusion_factory)
    monkeypatch.setattr(AppConfig, "build_visual_localization_pipeline", fusion_factory)
    pipeline = SimpleNamespace(source=object(), prepare=MagicMock(side_effect=lambda frame: frame),
                               camera_model=object(), calibration_id="test",
                               ground_projector=SimpleNamespace(supports_robot_projection=True,
                                                                camera_position_robot_mm=(12.0, 34.0, 56.0)))
    monkeypatch.setattr(manual_capture, "build_camera_pipeline", lambda cfg: pipeline)
    camera = MagicMock()
    if startup_delay_s:
        def wait_until_started(_thread, *, on_wait):
            # A real camera wait services UART; exercise that same contract
            # after a delay longer than the ordinary telemetry age window.
            match_runtime.time.sleep(startup_delay_s)
            on_wait()
        camera.wait_until_started.side_effect = wait_until_started
    from rescue_vision.camera.frame import CameraFrame
    camera.latest_raw_frame.side_effect = lambda: CameraFrame(
        10, match_runtime.time.monotonic_ns() - (1_000_000_000 if raw_before_start else 0),
        np.zeros((24, 32, 3), dtype=np.uint8),
        {"image_coordinate_system": "raw_pixel"},
    )
    camera_factory = MagicMock(return_value=camera)
    monkeypatch.setattr(cluster_breakup, "CameraPerceptionPump", camera_factory)
    renderer = MagicMock()
    renderer.latest_snapshot.return_value = None if raw_capture_enabled else snapshot(1, 10)
    renderer.latest_fresh_snapshot.return_value = snapshot(1, 10)
    renderer.latest.return_value = None
    renderer.latest_detection_sample.return_value = (object(), object())
    monkeypatch.setattr(perception_module, "PerceptionFrameRenderer", lambda factory, **kwargs: renderer)
    def release_start_gate(**kwargs):
        kwargs["service"]()
        if physical_start:
            assert kwargs["start_request"]() == 0
            assert kwargs["start_request"]() is None
            controller.drain_messages.return_value = [
                StartRequest(1, match_runtime.time.monotonic_ns(), 1),
            ]
        return match_runtime.time.monotonic_ns()

    if terminal_start:
        monkeypatch.setattr(match_runtime, "_stdin_enter_pressed", lambda: True)
    start_gate = MagicMock(side_effect=(
        match_runtime._wait_for_start_request if terminal_start else release_start_gate
    ))
    monkeypatch.setattr(match_runtime, "_wait_for_start_request", start_gate)
    received = []

    def finish(self, timestamp_ns, **kwargs):
        if gyro_calibration is not None:
            assert self._stationary_motion.gyro_calibration is gyro_calibration
            assert self._noncontact_feedback(timestamp_ns, 0.).angular_velocity_rad_s == 0
        received.append(kwargs)
        if flow_only and len(received) == 1:
            self.state = MatchState.OPENING_SEQUENCE
            return self._decision(timestamp_ns, 0.2, 0.0, "test_forward")
        self.state = MatchState.FINISH_STOP
        return self._decision(timestamp_ns, 0.0, 0.0, "test_complete")

    monkeypatch.setattr(MatchSequence, "step", finish)
    if failure_phase is not None:
        original_stdout, original_stderr = sys.stdout, sys.stderr
        original_error = UartError("injected startup UART failure")
        original_error.__cause__ = OSError("injected device failure")
        if failure_phase == "uart_open":
            channel.start.side_effect = original_error
        elif failure_phase == "uart_synchronize":
            controller.synchronize.side_effect = original_error
            controller.soft_brake.side_effect = OSError("injected brake failure")
            channel.stop.side_effect = OSError("injected close failure")
        else:
            class SerialTimeoutException(Exception):
                pass

            timeout_error = UartError("UART write failed")
            timeout_error.__cause__ = SerialTimeoutException("Write timeout")
            update_calls = 0

            def update(**kwargs):
                nonlocal update_calls
                del kwargs
                update_calls += 1
                if update_calls == 1:
                    raise timeout_error

            controller.update.side_effect = update
            match_runtime._run_hardware(
                Path("configs/runtime.match.yaml"),
                log_dir=None, capture_dataset=capture_enabled,
                capture_near_dataset=near_capture_enabled,
                capture_raw_dataset=raw_capture_enabled,
                near_preview=near_preview_mode is not None,
            )
            assert channel.start.call_count == 2
            assert channel.stop.call_count == 2
            assert start_gate.call_count == 1
            return
        with pytest.raises(UartError) as raised:
            match_runtime._run_hardware(
                Path("configs/runtime.match.yaml"),
                log_dir=tmp_path, capture_dataset=capture_enabled,
                capture_near_dataset=near_capture_enabled,
                capture_raw_dataset=raw_capture_enabled,
                near_preview=near_preview_mode is not None,
            )
        assert raised.value is original_error
        text = next(tmp_path.glob("match_*.log")).read_text()
        assert "Traceback" in text
        assert "injected startup UART failure" in text
        assert "injected device failure" in text
        assert f"runtime_phase={failure_phase}" in text
        # Exception notes are displayed by traceback on Python 3.11+.
        assert f"match runtime_phase={failure_phase}" in original_error.__notes__
        assert sys.stdout is original_stdout
        assert sys.stderr is original_stderr
        assert received == []
        if failure_phase == "uart_synchronize":
            notes = "\n".join(original_error.__notes__)
            assert "injected brake failure" in notes
            assert "injected close failure" in notes
            camera.stop.assert_called_once()
            channel.stop.assert_called_once()
        else:
            camera.start_in_background.assert_not_called()
        return
    match_runtime._run_hardware(
        Path("configs/runtime.match.yaml"),
        log_dir=tmp_path if flow_only else None,
        capture_dataset=requested_capture[0],
        capture_raw_dataset=requested_capture[1],
        capture_near_dataset=requested_capture[2],
        local_preview=flow_only,
        record_misgrasp=flow_only,
        near_preview=requested_preview,
        observers_enabled=not flow_only,
    )
    fusion_factory.assert_not_called()
    start_gate.assert_called_once()
    assert len(received) == (2 if flow_only else 1)
    assert camera_factory.call_args.kwargs["retain_raw_frame"] is raw_capture_enabled
    assert camera_factory.call_args.kwargs["report_timing"] is not flow_only
    if remote_observer_settings is not None:
        assert transport_factory.call_args.kwargs["jpeg_quality"] == quality
        assert transport_factory.call_args.kwargs["min_publish_interval_s"] == interval_s
        transport.start.assert_called_once()
        transport.stop.assert_called_once()
    assert start_gate.call_args.kwargs["report"] is not flow_only
    if flow_only:
        renderer.latest.assert_not_called()
        assert list(tmp_path.iterdir()) == []
        assert any(call.args[:2] == (0.2, 0.0)
                   for call in controller.drive_wheel_limited.call_args_list)
    prepared = object()
    assert camera_factory.call_args.args[1](prepared) is prepared
    assert pipeline.prepare.call_count == int(not raw_inference_enabled)
    if capture_enabled:
        assert capture_factory.call_args_list[0].kwargs["raw_camera_model"] is (pipeline.camera_model if raw_inference_enabled else None)
    if raw_capture_enabled:
        raw_dataset.start.assert_called_once()
        raw_dataset.stop.assert_called_once()
        assert raw_dataset.observe_motion.call_count >= 2
        camera.latest_raw_frame.assert_called_once()
        if raw_before_start:
            raw_dataset.submit.assert_not_called()
        else:
            raw_dataset.submit.assert_called_once()
            raw_frame = raw_dataset.submit.call_args.args[0]
            assert raw_frame.metadata["image_coordinate_system"] == "raw_pixel"
    else:
        raw_dataset.start.assert_not_called()
        camera.latest_raw_frame.assert_not_called()
    if capture_enabled:
        capture.start.assert_called_once()
        capture.stop.assert_called_once()
        assert capture.observe_motion.call_count >= 2
        capture.submit.assert_called_once()
    else:
        capture.start.assert_not_called()
        renderer.latest_detection_sample.assert_not_called()
    assert capture_factory.call_count == int(capture_enabled) + int(near_capture_enabled) + int(raw_capture_enabled)
    if config.near_camera is not None:
        near_camera = config.near_camera
        near_source_factory.assert_called_once_with(
            image_size=near_camera.image_size, fps=near_camera.fps,
            exposure_time_us=near_camera.exposure_time_us,
            sensor_id=near_camera.sensor_id, sensor_mode=near_camera.sensor_mode,
            focus_device=near_camera.focus_device, focus_position=near_camera.focus_position,
            rotation_deg=near_camera.rotation_deg,
            exposure_compensation_ev=near_camera.exposure_compensation_ev,
            argus_metadata_plugin=near_camera.argus_metadata_plugin,
            analogue_gain_range=near_camera.analogue_gain_range,
            isp_digital_gain_range=near_camera.isp_digital_gain_range,
            nv12_colorimetry=near_camera.nv12_colorimetry,
            argus_controls=None,
        )
        near_factory.assert_called_once_with(near_source_factory.return_value,
                                             near_dataset if near_capture_enabled else None)
        near_capture.start.assert_called_once()
        near_capture.stop.assert_called_once()
        detection.start.assert_called_once()
        detection.stop.assert_called_once()
        if near_capture_enabled:
            near_call = next(call for call in capture_factory.call_args_list
                             if call.args[0].output_dir is not None
                             and call.args[0].output_dir.name.endswith("_near"))
            assert near_call.args[0].frequency_hz == 0.5
            assert near_call.kwargs["filter_motion"] is False
            assert near_dataset.observe_motion.call_count >= 2
            near_capture.poll.assert_called_once()
            assert near_capture.poll.call_args.kwargs["started_timestamp_ns"] > 0
        else:
            near_capture.poll.assert_not_called()
            near_dataset.observe_motion.assert_not_called()
    else:
        near_factory.assert_not_called()
        near_source_factory.assert_not_called()
    if near_preview_mode is not None:
        preview_factory.assert_called_once()
        assert preview_factory.call_args.kwargs["near_preview"]
        preview.start.assert_called_once()
        preview.stop.assert_called_once()
        assert not received[0]["safety"].external_stop_requested
        if near_preview_mode == "enabled":
            assert preview.submit.call_count >= 2  # Enter gate and actual control.
            assert preview.submit.call_args.args == (None,)
            assert preview.submit.call_args.kwargs["near_frame"] is None
            assert received[0]["near_observation"] is None
    else:
        preview_factory.assert_not_called()
    # The known start pose is authoritative when the operator releases the gate;
    # gyro integration accumulated while waiting must not move the field heading.
    assert received[0]["heading_rad"] == pytest.approx(
        config.match.start_pose(config.match.start_area).pose.heading_rad
    )
    assert received[0]["cumulative_distance_m"] > 0
    camera.stop.assert_called_once()
    channel.stop.assert_called_once()


def test_hardware_fixture_keeps_telemetry_live_through_slow_camera_start(monkeypatch, tmp_path):
    from rescue_vision.motion.wheel_feedback import WheelFeedbackWindow

    original = WheelFeedbackWindow.usable
    checked_control = []

    def require_live_feedback(window, timestamp_ns):
        if window.latest is not None and timestamp_ns != window.latest.received_timestamp_ns:
            checked_control.append(timestamp_ns)
            if not original(window, timestamp_ns):
                pytest.fail("mock UART stopped sending telemetry during camera startup")
        return original(window, timestamp_ns)

    monkeypatch.setattr(WheelFeedbackWindow, "usable", require_live_feedback)
    test_hardware_entry_reaches_control_without_building_fusion(
        monkeypatch, tmp_path, failure_phase=None, capture_enabled=True,
        near_capture_enabled=False, raw_capture_enabled=True, raw_before_start=False,
        near_preview_mode="failure", raw_inference_enabled=True, startup_delay_s=0.8,
    )
    assert checked_control


def test_hardware_pa11_starts_once_and_ignores_running_requests(monkeypatch, tmp_path, capsys) -> None:
    from unittest.mock import Mock

    original_start = MatchSequence.start
    calls = Mock()

    def start(self, timestamp_ns):
        calls(timestamp_ns)
        return original_start(self, timestamp_ns)

    monkeypatch.setattr(MatchSequence, "start", start)
    test_hardware_entry_reaches_control_without_building_fusion(
        monkeypatch, tmp_path, failure_phase=None, capture_enabled=False,
        near_capture_enabled=False, raw_capture_enabled=False,
        raw_before_start=False, near_preview_mode=None, raw_inference_enabled=False,
        physical_start=True,
    )
    calls.assert_called_once()
    output = capsys.readouterr().out
    assert "START_REQUEST sequence=0 action=pending" in output
    assert "START_REQUEST sequence=1 action=ignored_already_started" in output
    assert "ground_mapping=path=" in output
    assert "calibration_id=test camera_position_robot_mm=(12.000000,34.000000,56.000000)" in output


def test_hardware_enter_starts_once_without_pa11(monkeypatch, tmp_path, capsys) -> None:
    from unittest.mock import Mock

    original_start = MatchSequence.start
    calls = Mock()

    def start(self, timestamp_ns):
        calls(timestamp_ns)
        return original_start(self, timestamp_ns)

    monkeypatch.setattr(MatchSequence, "start", start)
    test_hardware_entry_reaches_control_without_building_fusion(
        monkeypatch, tmp_path, failure_phase=None, capture_enabled=False,
        near_capture_enabled=False, raw_capture_enabled=False,
        raw_before_start=False, near_preview_mode=None, raw_inference_enabled=False,
        terminal_start=True,
    )
    calls.assert_called_once()
    assert "source=enter" in capsys.readouterr().out


def test_start_gate_services_hardware_until_button_request(monkeypatch) -> None:
    from unittest.mock import Mock
    from rescue_vision.app import match_runtime

    requests = iter((None, None, 0))
    monkeypatch.setattr(match_runtime.time, "monotonic_ns", lambda: 123_456_789)
    monkeypatch.setattr(match_runtime.time, "sleep", lambda seconds: None)
    service = Mock()
    released_ns = match_runtime._wait_for_start_request(
        service=service, should_stop=lambda: False,
        start_request=lambda: next(requests),
    )
    assert released_ns == 123_456_789
    assert service.call_count == 3


def test_start_gate_ignores_text_and_accepts_blank_enter(monkeypatch, capsys) -> None:
    from io import StringIO
    import sys
    from rescue_vision.app import match_runtime

    terminal_input = StringIO("start\n\n")
    monkeypatch.setattr(terminal_input, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdin", terminal_input)
    monkeypatch.setattr(match_runtime.select, "select", lambda *args: ((terminal_input,), (), ()))
    monkeypatch.setattr(match_runtime.time, "sleep", lambda seconds: None)
    polls = 0

    def service():
        nonlocal polls
        polls += 1

    assert match_runtime._wait_for_start_request(
        service=service, should_stop=lambda: polls == 3,
        start_request=lambda: None,
    ) is not None
    assert polls == 2
    assert "启动未放行" in capsys.readouterr().out
