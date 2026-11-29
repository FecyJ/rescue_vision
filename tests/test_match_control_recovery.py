"""Production match loop keeps its task after faults and propagates real stalls."""
from __future__ import annotations

from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import cv2
import numpy as np

from rescue_vision.app import GripperPosture, MatchSequence, MatchState
from rescue_vision.app import match_runtime
from rescue_vision.app import launch_gripper_calibration
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config import load_runtime_config
from rescue_vision.motion import (
    CarSystemStatus,
    MotionStallError,
    OdometryImu,
    SensorFlags,
    StartRequest,
)
from rescue_vision.perception import PerceptionSnapshot, TargetClass
from test_near_gripper_control import B, near


@pytest.fixture
def hardware(monkeypatch):
    from rescue_vision.app import cluster_breakup, manual_capture
    from rescue_vision.camera import jetson_source
    from rescue_vision.data import near_camera_capture
    from rescue_vision.perception import near_camera_worker
    import rescue_vision.config as config_module
    import rescue_vision.perception as perception_module

    config = load_runtime_config("configs/runtime.match.yaml")
    config = replace(
        config,
        opponent_remote=replace(config.opponent_remote, enabled=False),
        near_detection=replace(config.near_detection, mode="hsv", startup_gripper_calibration=False),
    )
    monkeypatch.setattr(config_module, "load_runtime_config", lambda path: config)
    controller = MagicMock(
        motion_synchronized=True, emergency_stop_latched=False, link_degraded=False,
    )
    controller.limits.wheel_track_m = config.motion.wheel_track_m
    controller.commanded_wheel_speeds_m_s = (0.0, 0.0)
    controller.target_wheel_speeds_m_s = (0.0, 0.0)
    channel = MagicMock()
    monkeypatch.setattr(type(config.uart), "build_channel", lambda self: channel)
    monkeypatch.setattr(type(config.motion), "build_controller", lambda self, ch: controller)
    pipeline = SimpleNamespace(
        source=object(), prepare=lambda frame: frame,
        calibration_id="test", camera_model=None,
        ground_projector=SimpleNamespace(supports_robot_projection=True,
                                        camera_position_robot_mm=(0.0, 0.0, 300.0)),
    )
    monkeypatch.setattr(manual_capture, "build_camera_pipeline", lambda cfg: pipeline)
    camera = MagicMock()
    monkeypatch.setattr(cluster_breakup, "CameraPerceptionPump", lambda *args, **kwargs: camera)
    renderer = MagicMock()
    snapshot = PerceptionSnapshot(1, 1, 1, (), None)
    renderer.latest_fresh_snapshot.return_value = snapshot
    renderer.latest_snapshot.return_value = snapshot
    renderer.latest.return_value = None
    monkeypatch.setattr(perception_module, "PerceptionFrameRenderer", lambda *args, **kwargs: renderer)
    monkeypatch.setattr(jetson_source, "JetsonSource", MagicMock())
    near_capture = MagicMock(worker_error=None, dataset=None)
    near_capture.latest_frame.return_value = None
    monkeypatch.setattr(near_camera_capture, "NearCameraCapture", lambda *args: near_capture)
    detection = MagicMock(worker_error=None)
    detection.latest.return_value = None
    monkeypatch.setattr(near_camera_worker, "NearCameraWorker", lambda *args: detection)

    status = MagicMock(spec=CarSystemStatus)
    status.watchdog_armed = True
    status.emergency_stop_latched = False

    sample_index = 0

    def fresh_motion():
        nonlocal sample_index
        sample_index += 1
        return OdometryImu(
            uart_sequence=sample_index, telemetry_sequence=sample_index,
            received_timestamp_ns=timestamp_ns, sample_timestamp_us=sample_index * 10000,
            left_encoder_count=0, right_encoder_count=0,
            gyro_x_urad_s=0, gyro_y_urad_s=0, gyro_z_urad_s=0,
            accel_x_mm_s2=0, accel_y_mm_s2=0, accel_z_mm_s2=9800,
            imu_temperature_cdeg=2500,
            sensor_flags=SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID | SensorFlags.IMU_VALID,
        )

    def synchronize(**kwargs):
        kwargs["on_message"](status)
        kwargs["on_message"](fresh_motion())
        kwargs["on_message"](fresh_motion())

    controller.drain_messages.side_effect = lambda: [fresh_motion()]
    controller.synchronize.side_effect = synchronize
    started = False
    polls = 0
    timestamp_ns = 1_000_000_000
    max_polls = 20
    poll_ms = 5

    def set_poll_interval_ms(interval_ms):
        nonlocal poll_ms
        poll_ms = interval_ms

    def set_poll_limit(limit):
        nonlocal max_polls
        max_polls = limit

    def enable_launch_calibration():
        nonlocal config
        config = replace(config, near_detection=replace(config.near_detection, startup_gripper_calibration=True))

    def clock():
        return timestamp_ns

    def sleep(seconds):
        nonlocal timestamp_ns, polls
        timestamp_ns += round((poll_ms / 1000 if seconds == 0.005 else seconds) * 1e9)
        if started:
            polls += 1
            if polls > max_polls:
                raise KeyboardInterrupt("regression: no bounded control progress")

    def start_gate(**kwargs):
        kwargs["service"]()
        return timestamp_ns

    original_start = MatchSequence.start
    original_gate = match_runtime._wait_for_start_request

    def start_sequence(self, now_ns):
        nonlocal started
        original_start(self, now_ns)
        started = True

    monkeypatch.setattr(MatchSequence, "start", start_sequence)

    monkeypatch.setattr(match_runtime.time, "monotonic_ns", clock)
    monkeypatch.setattr(match_runtime.time, "sleep", sleep)
    monkeypatch.setattr(match_runtime, "_wait_for_start_request", start_gate)
    return SimpleNamespace(
        controller=controller, channel=channel, camera=camera,
        renderer=renderer, started=lambda: started, clock=clock,
        advance=lambda seconds: sleep(seconds), fresh_motion=fresh_motion,
        set_poll_limit=set_poll_limit, set_poll_interval_ms=set_poll_interval_ms,
        original_gate=original_gate, status=status,
        near_capture=near_capture, near_detection=detection,
        enable_launch_calibration=enable_launch_calibration,
    )


def run():
    match_runtime._run_hardware(
        Path("configs/runtime.match.yaml"), log_dir=None,
    )


def purple_launch_image(hue):
    image = np.full((616, 820, 3), (0, 0, 140), np.uint8)
    inner_edge = np.asarray([(382, 143), (397, 143), (550, 310), (720, 615), (80, 615), (180, 310)])
    cv2.fillPoly(image, [inner_edge], (hue, 190, 140))
    return cv2.cvtColor(image, cv2.COLOR_HSV2BGR)


def delay_gripper_calibration(monkeypatch, clock, delay_ms=90):
    batches = []

    class Executor:
        def __init__(self, **kwargs):
            pass

        def submit(self, prepare, frames):
            ready_ns = clock() + delay_ms * 1_000_000
            batches.append((frames, ready_ns))
            return SimpleNamespace(done=lambda: clock() >= ready_ns, result=lambda: prepare(frames))

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(launch_gripper_calibration, "ThreadPoolExecutor", Executor)
    return batches


@pytest.mark.parametrize("poll_ms, delay_ms, frame_ms, press_ms, scene", [
    (5, 300, 250, 1300, "purple"),
    (10, 600, 400, 20, "purple"),
    (10, 600, 400, 20, "outside_blue"),
    (10, 600, 400, 20, "fence"),
    (10, 600, 400, 20, "blue_cargo"),
    (10, 600, 400, 20, "stale"),
    (10, 600, 400, 20, "missing"),
    (10, 600, 400, 20, "moving"),
    (10, 600, 400, 20, "imu_invalid"),
])
def test_start_request_waits_for_launch_envelope_only_within_budget(
    hardware, monkeypatch, capsys, poll_ms, delay_ms, frame_ms, press_ms, scene,
):
    hardware.enable_launch_calibration()
    hardware.set_poll_interval_ms(poll_ms)
    origin = hardware.clock()
    use_enter = press_ms == 1300
    image = purple_launch_image(128 if scene == "fence" else 150)
    batches = delay_gripper_calibration(monkeypatch, hardware.clock)
    settings = load_runtime_config("configs/runtime.match.yaml")
    profile_path = Path("configs/near_camera.white_board.yaml")
    profile_before = profile_path.read_bytes()

    def latest_frame():
        if scene == "missing":
            return None
        if scene == "stale":
            return CameraFrame(1, origin, image)
        capture_ms = (hardware.clock() - origin) // 1_000_000 - delay_ms
        if capture_ms < 0:
            return None
        seq = capture_ms // frame_ms
        return CameraFrame(seq, origin + seq * frame_ms * 1_000_000, image)

    def drain():
        elapsed = (hardware.clock() - origin) // 1_000_000
        assert elapsed < press_ms + 2200
        sample = hardware.fresh_motion()
        if 1820 <= elapsed and scene == "moving":
            sample = replace(sample, gyro_z_urad_s=500_000)
        if 1820 <= elapsed and scene == "imu_invalid":
            sample = replace(sample, sensor_flags=sample.sensor_flags & ~SensorFlags.IMU_VALID)
        if elapsed == press_ms and not use_enter:
            return [StartRequest(0, hardware.clock(), 3), sample]
        return [sample]

    start_times = []
    drives = []
    applied = []
    original_start = MatchSequence.start
    original_step = MatchSequence.step

    def start(self, now_ns):
        start_times.append(now_ns)
        return original_start(self, now_ns)

    def step(self, now_ns, **kwargs):
        if not drives:
            return original_step(self, now_ns, **kwargs)
        self.state = MatchState.FINISH_STOP
        return self._decision(now_ns, 0.0, 0.0, "test_complete")

    hardware.near_capture.latest_frame.side_effect = latest_frame
    if scene in {"blue_cargo", "outside_blue"}:
        inside = scene == "blue_cargo"
        blue = near(origin // 1_000_000 + 1850, (B,), enclosed=inside, inside=inside,
                    capture_ms=origin // 1_000_000 + 1200)

        def latest_detection():
            if hardware.clock() < blue.published_timestamp_ns:
                return None
            # Keep an outside target visible at commit, with flicker on other polls.
            if not inside and ((hardware.clock() - origin) // 1_000_000) % 20 == 0:
                return None
            return latest_frame(), blue

        hardware.near_detection.latest.side_effect = latest_detection
    hardware.near_detection.replace_detector.side_effect = lambda detector: applied.append((hardware.clock(), detector))
    hardware.controller.drain_messages.side_effect = drain
    hardware.controller.drive_wheel_limited.side_effect = lambda linear, angular, **kwargs: (
        drives.append(hardware.clock()) if linear or angular else None
    )
    monkeypatch.setattr(match_runtime, "_wait_for_start_request", hardware.original_gate)
    monkeypatch.setattr(match_runtime, "_stdin_enter_pressed",
                        lambda: use_enter and hardware.clock() == origin + press_ms * 1_000_000)
    monkeypatch.setattr(MatchSequence, "start", start)
    monkeypatch.setattr(MatchSequence, "step", step)
    run()

    start_ns, = start_times
    drive_ns, = drives
    assert origin + press_ms * 1_000_000 <= start_ns <= origin + (press_ms + 2000 + poll_ms) * 1_000_000
    assert start_ns <= drive_ns <= start_ns + poll_ms * 2 * 1_000_000
    closed = settings.motion.gripper.build_calibration()
    hardware.controller.set_gripper_angles.assert_called_once_with(closed.closed_left_angle_deg,
                                                                    closed.closed_right_angle_deg)
    assert profile_path.read_bytes() == profile_before
    output = capsys.readouterr().out
    assert ("source=enter" if use_enter else "source=pa11 sequence=3") in output
    if scene in {"purple", "outside_blue"}:
        (applied_ns, detector), = applied
        frames, ready_ns = batches[0]
        assert len({frame.sequence for frame in frames}) == 3
        assert ready_ns <= applied_ns <= start_ns
        assert len(detector.config.left_inner_edge_normalized) == 24
        assert "match_gripper_calibration=applied" in output
        if press_ms == 20:
            # The result becomes ready between camera frames.
            assert start_ns < frames[-1].timestamp_ns + (delay_ms + frame_ms) * 1_000_000
        else:
            assert start_ns == origin + press_ms * 1_000_000
    else:
        assert not applied
        assert "match_gripper_calibration=fallback" in output
        if scene == "blue_cargo":
            assert "occupied_gripper=blue_danger" in output
        if scene not in {"fence", "blue_cargo"}:
            assert "cause=deadline_reached" in output
        if scene in {"stale", "missing"}:
            assert not batches


@pytest.mark.parametrize("offsets,closed,parallel", [
    ((0, 0), (86, 82), (46, 122)),
    ((3, -2), (89, 80), (49, 120)),
])
def test_match_sends_parallel_gripper_posture(hardware, monkeypatch, capsys, offsets, closed, parallel):
    import rescue_vision.config as config_module

    config = config_module.load_runtime_config(Path("configs/runtime.match.yaml"))
    gripper = replace(config.motion.gripper, left_offset_deg=offsets[0], right_offset_deg=offsets[1])
    config = replace(config, motion=replace(config.motion, gripper=gripper))
    monkeypatch.setattr(config_module, "load_runtime_config", lambda _: config)
    postures = iter((GripperPosture.PARALLEL, GripperPosture.PARALLEL, GripperPosture.CLOSED))

    def step(self, now_ns, **kwargs):
        posture = next(postures)
        if posture is GripperPosture.CLOSED:
            self.state = MatchState.FINISH_STOP
        return self._decision(now_ns, 0.0, 0.0, "test_gripper", posture=posture)

    monkeypatch.setattr(MatchSequence, "step", step)
    run()

    angles = [call.args for call in hardware.controller.set_gripper_angles.call_args_list]
    assert angles == [closed, parallel, closed]
    assert "posture=parallel" in capsys.readouterr().out


@pytest.mark.parametrize("poll_ms,observers_enabled", [(5, True), (10, False)])
def test_match_closes_before_an_early_start_without_envelope_calibration(
    hardware, monkeypatch, poll_ms, observers_enabled,
):
    hardware.set_poll_interval_ms(poll_ms)
    origin_ns = hardware.clock()
    request_ns = origin_ns + 20_000_000
    config_path = Path("configs/runtime.match.yaml")
    gripper = load_runtime_config(config_path).motion.gripper.build_calibration()
    assert gripper is not None
    closed_at = []
    moves_at = []
    original_step = MatchSequence.step

    def drain():
        now_ns = hardware.clock()
        assert now_ns <= origin_ns + round(gripper.full_travel_time_s * 1e9) + 50_000_000
        sample = hardware.fresh_motion()
        if now_ns == request_ns:
            return [StartRequest(0, now_ns, 3), sample]
        return [sample]

    def send_gripper(left, right):
        hardware.controller.synchronize.assert_called_once()
        assert (left, right) == (gripper.closed_left_angle_deg, gripper.closed_right_angle_deg)
        closed_at.append(hardware.clock())

    def step(self, now_ns, **kwargs):
        if not moves_at:
            return original_step(self, now_ns, **kwargs)
        self.state = MatchState.FINISH_STOP
        return self._decision(now_ns, 0.0, 0.0, "test_complete")

    def drive(linear_speed, angular_speed, **kwargs):
        if linear_speed or angular_speed:
            moves_at.append(hardware.clock())

    hardware.controller.drain_messages.side_effect = drain
    hardware.controller.set_gripper_angles.side_effect = send_gripper
    hardware.controller.drive_wheel_limited.side_effect = drive
    monkeypatch.setattr(match_runtime, "_wait_for_start_request", hardware.original_gate)
    monkeypatch.setattr(match_runtime, "_stdin_enter_pressed", lambda **_: False)
    monkeypatch.setattr(MatchSequence, "step", step)

    match_runtime._run_hardware(config_path, log_dir=None, observers_enabled=observers_enabled)

    closed_ns, = closed_at
    move_ns, = moves_at
    ready_ns = closed_ns + round(gripper.full_travel_time_s * 1e9)
    assert closed_ns < request_ns < ready_ns
    assert ready_ns <= move_ns <= ready_ns + 2 * poll_ms * 1_000_000
    hardware.near_detection.replace_detector.assert_not_called()


def test_match_does_not_close_if_emergency_stop_is_latched_at_sync(hardware):
    hardware.controller.emergency_stop_latched = True

    with pytest.raises(RuntimeError, match="emergency stop is latched during startup"):
        run()

    hardware.controller.set_gripper_angles.assert_not_called()
    hardware.controller.drive_wheel_limited.assert_not_called()
    hardware.channel.stop.assert_called_once()


@pytest.mark.parametrize("poll_ms,latency_ms,frame_period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("trigger", ["warmup", "pa11", "enter"])
def test_start_request_survives_repeated_sample_timestamp(
    hardware, monkeypatch, capsys, poll_ms, latency_ms, frame_period_ms, trigger,
):
    hardware.set_poll_interval_ms(poll_ms)
    origin_ns = hardware.clock()
    request_ms = 20 if trigger == "warmup" else latency_ms + 20
    recovery_ms = request_ms + 40
    release_ms = max(latency_ms, recovery_ms)
    next_sample_ms = 10
    last_sample_us = 20_000  # Two samples consumed during synchronization.
    start_times = []
    motion_times = []
    close_times = []
    steps = 0

    def drain():
        nonlocal next_sample_ms, last_sample_us
        elapsed_ms = (hardware.clock() - origin_ns) // 1_000_000
        assert elapsed_ms < release_ms + 100
        if elapsed_ms < next_sample_ms:
            return []
        next_sample_ms += 10
        sample = hardware.fresh_motion()
        request = [StartRequest(0, hardware.clock(), 3)] if (
            elapsed_ms == request_ms and trigger != "enter"
        ) else []
        if request_ms <= elapsed_ms < recovery_ms:
            sample = replace(sample, sample_timestamp_us=last_sample_us,
                             sensor_flags=SensorFlags.SAMPLE_OVERRUN
                             | SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID)
        last_sample_us = sample.sample_timestamp_us
        return [*request, sample]

    def latest_snapshot(now_ns, max_age_ms):
        capture_ms = (now_ns - origin_ns) // 1_000_000 - latency_ms
        if capture_ms < 0:
            return None
        frame, _ = divmod(capture_ms, frame_period_ms)
        frame_capture_ms = frame * frame_period_ms
        return PerceptionSnapshot(
            frame + 1, origin_ns + frame_capture_ms * 1_000_000,
            origin_ns + (frame_capture_ms + latency_ms) * 1_000_000, (), None,
        )

    original_start = MatchSequence.start
    original_step = MatchSequence.step

    def start(self, now_ns):
        start_times.append(now_ns)
        return original_start(self, now_ns)

    def step(self, now_ns, **kwargs):
        nonlocal steps
        steps += 1
        if steps == 1:
            return original_step(self, now_ns, **kwargs)
        self.state = MatchState.FINISH_STOP
        return self._decision(now_ns, 0.0, 0.0, "test_complete")

    def drive(linear_speed, angular_speed, **kwargs):
        if linear_speed or angular_speed:
            motion_times.append(hardware.clock())

    hardware.renderer.latest_fresh_snapshot.side_effect = latest_snapshot
    hardware.controller.drain_messages.side_effect = drain
    hardware.controller.drive_wheel_limited.side_effect = drive
    hardware.controller.set_gripper_angles.side_effect = lambda *_: close_times.append(hardware.clock())
    monkeypatch.setattr(match_runtime, "_wait_for_start_request", hardware.original_gate)
    monkeypatch.setattr(match_runtime, "_stdin_enter_pressed", lambda: (
        trigger == "enter" and hardware.clock() == origin_ns + request_ms * 1_000_000
    ))
    monkeypatch.setattr(MatchSequence, "start", start)
    monkeypatch.setattr(MatchSequence, "step", step)
    run()

    assert len(start_times) == 1
    closed_ns, = close_times
    assert closed_ns < origin_ns + latency_ms * 1_000_000 <= start_times[0]
    assert release_ms <= (start_times[0] - origin_ns) / 1e6 <= release_ms + 2 * poll_ms
    assert motion_times and start_times[0] <= motion_times[0] < (
        origin_ns + (latency_ms + frame_period_ms) * 1_000_000
    )
    output = capsys.readouterr().out
    assert output.count("start_gate=released") == 1
    assert ("source=enter" if trigger == "enter" else "source=pa11 sequence=3") in output
    if trigger != "warmup":
        assert "start_gate=waiting_for_motion_feedback" in output


@pytest.mark.parametrize("fault", ["no_feedback", "stale_feedback", "emergency_stop", "clock_reset"])
def test_pending_pa11_does_not_release_with_startup_feedback_fault(hardware, monkeypatch, fault):
    origin_ns = hardware.clock()
    request_ns = origin_ns + 20_000_000
    sent = False

    def drain():
        nonlocal sent
        now_ns = hardware.clock()
        assert now_ns <= origin_ns + 5_100_000_000
        if now_ns < request_ns:
            return [hardware.fresh_motion()]
        if sent:
            if fault == "emergency_stop":
                hardware.status.emergency_stop_latched = True
                return [hardware.status]
            if fault == "stale_feedback":
                return [replace(hardware.fresh_motion(), received_timestamp_ns=now_ns - 400_000_000)]
            return []
        sent = True
        sample = hardware.fresh_motion()
        sample = replace(sample, sample_timestamp_us=1 if fault == "clock_reset" else sample.sample_timestamp_us,
                         sensor_flags=SensorFlags.SAMPLE_OVERRUN)
        return [StartRequest(0, now_ns, 3), sample]

    hardware.controller.drain_messages.side_effect = drain
    monkeypatch.setattr(match_runtime, "_wait_for_start_request", hardware.original_gate)
    monkeypatch.setattr(match_runtime, "_stdin_enter_pressed", lambda: False)
    error = {
        "no_feedback": "motion feedback did not recover",
        "stale_feedback": "motion feedback did not recover",
        "emergency_stop": "emergency stop was latched",
        "clock_reset": "timestamp moved backwards",
    }[fault]
    with pytest.raises(RuntimeError, match=error):
        run()
    assert sent
    assert not hardware.started()
    hardware.controller.drive_wheel_limited.assert_not_called()
    hardware.controller.soft_brake.assert_called()
    hardware.channel.stop.assert_called_once()


@pytest.mark.parametrize("phase", ["update", "motion", "decision", "observer"])
def test_runtime_fault_retries_same_task_and_applies_nonzero_motion(hardware, monkeypatch, capsys, phase):
    fault = RuntimeError(f"injected {phase} fault")
    injected = False
    steps = []
    drives = 0

    def update(**kwargs):
        nonlocal injected
        if hardware.started() and phase == "update" and not injected:
            injected = True
            raise fault

    def drive(*args, **kwargs):
        nonlocal injected, drives
        if phase == "motion" and not injected:
            injected = True
            raise fault
        if args[0] != 0:
            drives += 1

    def step(self, timestamp_ns, **kwargs):
        nonlocal injected
        steps.append((id(self), timestamp_ns))
        if phase == "decision" and not injected:
            injected = True
            raise fault
        self.state = MatchState.SEARCH_CLUSTER if drives < 2 else MatchState.FINISH_STOP
        return self._decision(timestamp_ns, 0.1 if drives < 2 else 0.0, 0.0, "test_progress")

    def diagnostic(self, timestamp_ns):
        nonlocal injected
        if phase == "observer" and not injected:
            injected = True
            raise fault
        return "test_diagnostic"

    hardware.controller.update.side_effect = update
    hardware.controller.drive_wheel_limited.side_effect = drive
    monkeypatch.setattr(MatchSequence, "step", step)
    monkeypatch.setattr(MatchSequence, "near_cargo_diagnostic", diagnostic)
    run()
    output = capsys.readouterr().out
    assert injected
    assert "match_control_retry" in output
    assert "match_control_recovered" in output
    assert drives >= 2
    assert len({identity for identity, _ in steps}) == 1
    assert steps[-1][1] - steps[0][1] < 500_000_000
    hardware.controller.synchronize.assert_called_once()
    hardware.camera.stop.assert_called_once()
    hardware.channel.stop.assert_called_once()


@pytest.mark.parametrize("gap_ms", [247.440, 400, 600])
@pytest.mark.parametrize("phase", ["update", "motion"])
@pytest.mark.parametrize("synchronized", [False, True])
@pytest.mark.parametrize("poll_ms", [5, 10])
def test_timing_gap_keeps_match_running_and_does_not_repeat_brake(hardware, monkeypatch, capsys, gap_ms, phase, synchronized, poll_ms):
    hardware.set_poll_interval_ms(poll_ms)
    import struct
    from rescue_vision.communication import ReceivedUartFrame
    from rescue_vision.motion import MotionController, MotionLimits, MessageType, CommandResult, pack_protocol_frame

    class Channel:
        def __init__(self):
            self.sent = []
            self.received = []

        def send_frame(self, payload):
            self.sent.append(payload)
            sequence = struct.unpack_from("<H", payload, 1)[0]
            self.received.append(ReceivedUartFrame(
                len(self.sent), hardware.clock(),
                pack_protocol_frame(MessageType.COMMAND_REPLY, struct.pack(
                    "<HBB", sequence, payload[0], int(CommandResult.ACCEPTED),
                )),
            ))

        def receive_frame(self, timeout=None):
            if not self.received:
                raise TimeoutError
            return self.received.pop(0)

    wire = Channel()
    real = MotionController(
        wire, MotionLimits(
            wheel_track_m=0.235, max_linear_velocity_m_s=1.0,
            max_angular_velocity_rad_s=3.0, max_wheel_velocity_m_s=1.0,
            max_linear_acceleration_m_s2=0.5, max_linear_deceleration_m_s2=0.5,
            max_angular_acceleration_rad_s2=2.0, max_angular_deceleration_rad_s2=2.0,
            max_remote_command_valid_for_ms=1000,
        ), monotonic_ns=hardware.clock,
    )
    if synchronized:
        real.synchronize()
        hardware.controller.drain_messages.side_effect = lambda: [*real.drain_messages(), hardware.fresh_motion()]
    fault_pending = True
    active_polls = 0
    resumed = []

    def update(**kwargs):
        nonlocal fault_pending
        if not hardware.started():
            return
        if phase == "update" and fault_pending:
            fault_pending = False
            real.forward(0.2)
            hardware.advance(0.04)
            real.update()
            if synchronized:
                real.drain_messages()
            hardware.advance(gap_ms / 1000)
            real.update()  # The actual controller sends SOFT_BRAKE then raises.
        else:
            real.update()

    def drive(*args, **kwargs):
        nonlocal fault_pending
        if phase == "motion" and fault_pending:
            fault_pending = False
            real.forward(0.2)
            hardware.advance(0.04)
            real.update()
            if synchronized:
                real.drain_messages()
            hardware.advance(gap_ms / 1000)
        real.drive_wheel_limited(*args, **kwargs)
        resumed.append(real.commanded_wheel_speeds_m_s)

    def step(self, timestamp_ns, **kwargs):
        nonlocal active_polls
        active_polls += 1
        self.state = MatchState.SEARCH_CLUSTER if active_polls < 12 else MatchState.FINISH_STOP
        return self._decision(timestamp_ns, 0.2, 0.0, "test_progress")

    hardware.controller.update.side_effect = update
    hardware.controller.drive_wheel_limited.side_effect = drive
    monkeypatch.setattr(MatchSequence, "step", step)
    run()
    output = capsys.readouterr().out
    assert "MotionControlTimingError" in output
    assert "match_control_retry" in output
    assert "match_control_recovered" in output
    assert any(left > 0 and right > 0 for left, right in resumed)
    # One controller brake at the fault, then nonzero wheel commands resume.
    assert sum(payload[0] == int(MessageType.SOFT_BRAKE) for payload in wire.sent) == 1 + int(synchronized)
    assert real.motion_synchronized
    hardware.controller.synchronize.assert_called_once()


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_stall_from_uart_brakes_and_retries_at_one_second_intervals(hardware, monkeypatch, capsys, poll_ms):
    hardware.set_poll_limit(600)
    hardware.set_poll_interval_ms(poll_ms)
    stall_times = []
    drive_times = []
    sequence_ids = []

    def drain():
        if hardware.started() and len(drive_times) > len(stall_times) and len(stall_times) < 2:
            stall_times.append(hardware.clock())
            hardware.controller.soft_brake()  # The detector brakes before raising.
            raise MotionStallError("left wheel encoder stalled")
        return [hardware.fresh_motion()]

    def drive(*args, **kwargs):
        drive_times.append(hardware.clock())

    def step(self, timestamp_ns, **kwargs):
        sequence_ids.append(id(self))
        self.state = MatchState.FINISH_STOP if len(drive_times) >= 3 else MatchState.SEARCH_CLUSTER
        return self._decision(timestamp_ns, 0.1, 0.0, "test_progress")

    hardware.controller.drain_messages.side_effect = drain
    hardware.controller.drive_wheel_limited.side_effect = drive
    monkeypatch.setattr(MatchSequence, "step", step)
    run()
    assert len(stall_times) == 2
    assert len(drive_times) == 3
    for stopped_ns, resumed_ns in zip(stall_times, drive_times[1:]):
        assert 1_000_000_000 <= resumed_ns - stopped_ns <= 1_010_000_000
    assert len(set(sequence_ids)) == 1
    output = capsys.readouterr().out
    assert sum(line.startswith("match_motion_hold ") and "reason=encoder_stall_retry_delay" in line
               for line in output.splitlines()) == 2
    assert "match_motion_resumed" in output
    hardware.controller.synchronize.assert_called_once()
    hardware.camera.stop.assert_called_once()
    hardware.channel.stop.assert_called_once()


def test_terminal_stop_holds_session_until_explicit_interrupt(hardware, monkeypatch):
    def terminal(self, timestamp_ns, **kwargs):
        self.state = MatchState.TERMINAL_STOP
        return self._decision(timestamp_ns, 0.0, 0.0, "external_stop_requested")

    monkeypatch.setattr(MatchSequence, "step", terminal)
    with pytest.raises(KeyboardInterrupt, match="no bounded control progress"):
        run()
    assert hardware.controller.update.call_count > 20
    hardware.controller.drive_wheel_limited.assert_not_called()
    # One stop on entry; another two belong to final resource cleanup.
    assert hardware.controller.soft_brake.call_count == 3


def test_failed_log_sink_does_not_end_motion_loop(hardware, monkeypatch):
    import builtins

    original_print = builtins.print
    commands = 0

    def print_with_failed_sink(*args, **kwargs):
        if hardware.started() and not hardware.camera.stop.called:
            raise OSError("injected broken log sink")
        original_print(*args, **kwargs)

    def step(self, timestamp_ns, **kwargs):
        self.state = MatchState.SEARCH_CLUSTER
        return self._decision(timestamp_ns, 0.1, 0.0, "test_progress")

    def drive(*args, **kwargs):
        nonlocal commands
        commands += 1

    hardware.controller.drive_wheel_limited.side_effect = drive
    monkeypatch.setattr(MatchSequence, "step", step)
    monkeypatch.setattr(builtins, "print", print_with_failed_sink)
    # The deliberate user interruption is the only exit, even when both the
    # usual log line and the recovery report fail on every control poll.
    with pytest.raises(KeyboardInterrupt, match="no bounded control progress"):
        run()
    assert commands > 20
    # Log failure is an observer fault and must not request an extra brake.
    assert hardware.controller.soft_brake.call_count == 2


@pytest.mark.parametrize("fault", ["emergency", "synchronization", "invalid_imu", "telemetry_gap"])
@pytest.mark.parametrize("poll_ms", [5, 10])
def test_hardware_hold_preserves_task_and_resumes_when_feedback_recovers(
    hardware, monkeypatch, capsys, fault, poll_ms,
):
    hardware.set_poll_interval_ms(poll_ms)
    hardware.set_poll_limit(90)
    origin_ns = hardware.clock()
    drive_times = []
    sequence_ids = []
    recovery_ms = 410 if fault == "invalid_imu" else 60

    def update(**kwargs):
        if hardware.started():
            elapsed_ms = (hardware.clock() - origin_ns) / 1e6
            paused = 20 <= elapsed_ms < recovery_ms
            hardware.controller.emergency_stop_latched = paused and fault == "emergency"
            hardware.controller.motion_synchronized = not (paused and fault == "synchronization")

    def drain():
        sample = hardware.fresh_motion()
        elapsed_ms = (hardware.clock() - origin_ns) / 1e6
        if 20 <= elapsed_ms < recovery_ms:
            if fault == "invalid_imu":
                sample = replace(sample, sensor_flags=sample.sensor_flags & ~SensorFlags.IMU_VALID)
            elif fault == "telemetry_gap":
                sample = replace(sample, received_timestamp_ns=hardware.clock() - 400_000_000)
        return [sample]

    def drive(*args, **kwargs):
        drive_times.append(hardware.clock())

    def step(self, timestamp_ns, **kwargs):
        sequence_ids.append(id(self))
        assert not kwargs["safety"].safety_accident
        self.state = MatchState.FINISH_STOP if timestamp_ns - origin_ns >= (recovery_ms + 20) * 1_000_000 else MatchState.SEARCH_CLUSTER
        return self._decision(timestamp_ns, 0.1, 0.0, "test_progress")

    hardware.controller.update.side_effect = update
    hardware.controller.drain_messages.side_effect = drain
    hardware.controller.drive_wheel_limited.side_effect = drive
    monkeypatch.setattr(MatchSequence, "step", step)
    run()
    assert len(set(sequence_ids)) == 1
    hold_ms = 370 if fault == "invalid_imu" else 20
    if fault == "invalid_imu":
        # The last valid IMU sample arrived one control poll before the fault.
        assert origin_ns + (hold_ms - poll_ms) * 1_000_000 in drive_times
    assert not any(hold_ms * 1_000_000 <= timestamp_ns - origin_ns < recovery_ms * 1_000_000
                   for timestamp_ns in drive_times)
    assert any(timestamp_ns - origin_ns >= recovery_ms * 1_000_000 for timestamp_ns in drive_times)
    output = capsys.readouterr().out
    assert "match_motion_hold" in output
    assert "match_motion_resumed" in output
    hardware.controller.synchronize.assert_called_once()


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_short_imu_flicker_does_not_brake_or_integrate_invalid_gyro(
    hardware, monkeypatch, capsys, poll_ms,
):
    from dataclasses import replace

    hardware.set_poll_interval_ms(poll_ms)
    origin_ns = hardware.clock()
    headings = []
    step_times = []
    brake_times = []

    def drain():
        sample = hardware.fresh_motion()
        if 20_000_000 <= hardware.clock() - origin_ns < 60_000_000:
            sample = replace(sample, gyro_z_urad_s=99_000_000,
                             sensor_flags=sample.sensor_flags & ~SensorFlags.IMU_VALID)
        return [sample]

    def step(self, timestamp_ns, **kwargs):
        headings.append(kwargs["heading_rad"])
        step_times.append(timestamp_ns - origin_ns)
        self.state = MatchState.FINISH_STOP if timestamp_ns - origin_ns >= 80_000_000 else MatchState.SEARCH_CLUSTER
        return self._decision(timestamp_ns, 0.1, 0.0, "test_progress")

    hardware.controller.drain_messages.side_effect = drain
    hardware.controller.soft_brake.side_effect = lambda: brake_times.append(hardware.clock() - origin_ns)
    monkeypatch.setattr(MatchSequence, "step", step)
    run()
    assert any(20_000_000 <= stamp < 60_000_000 for stamp in step_times)
    assert headings == pytest.approx([headings[0]] * len(headings))
    assert "match_motion_hold" not in capsys.readouterr().out
    assert not any(20_000_000 <= stamp < 60_000_000 for stamp in brake_times)


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("fault", ["frozen_sample", "no_samples"])
@pytest.mark.parametrize("heading_hold", [False, True])
def test_final_push_brakes_on_feedback_gap_then_reverses(
    hardware, monkeypatch, capsys, poll_ms, delay_ms, period_ms, fault, heading_hold,
):
    from rescue_vision.geometry.types import GroundPoint
    from test_match import observation

    hardware.set_poll_interval_ms(poll_ms)
    hardware.set_poll_limit(160)
    push_start_ns = None
    last_valid = None
    brake_times = []
    decisions = []
    exit_frame = None
    latest = None
    original_step = MatchSequence.step
    fault_start_ms = 80
    recovery_ms = 460
    first_result_ms = 30 + delay_ms

    def drain():
        nonlocal last_valid
        sample = hardware.fresh_motion()
        if push_start_ns is None:
            last_valid = sample
            return [sample]
        elapsed_ms = (hardware.clock() - push_start_ns) // 1_000_000
        if fault_start_ms <= elapsed_ms < recovery_ms:
            if fault == "no_samples":
                return []
            return [replace(sample, sample_timestamp_us=last_valid.sample_timestamp_us,
                sensor_flags=SensorFlags.LEFT_ENCODER_VALID | SensorFlags.RIGHT_ENCODER_VALID
                | SensorFlags.SAMPLE_OVERRUN, gyro_z_urad_s=30_000_000)]
        if elapsed_ms >= recovery_ms:
            # Differential travel across the gap would add yaw via encoder_gap.
            # Continued equal wheel motion after it must still delay reverse.
            coast_counts = min((elapsed_ms - recovery_ms) * 40, 1600)
            return [replace(sample, left_encoder_count=500 + coast_counts,
                            right_encoder_count=4500 + coast_counts)]
        last_valid = sample
        return [sample]

    def step(self, timestamp_ns, **kwargs):
        nonlocal push_start_ns, latest, exit_frame
        if push_start_ns is None:
            self.state = MatchState.TRANSPORT_FORWARD
            self._safe_zone_phase = "forward_final_closed"
            self._transport_target_classes = (TargetClass.ORANGE_INJURED,)
            self.config = replace(self.config, safe_zone_d2_final_heading_hold_enabled=heading_hold)
            push_start_ns = timestamp_ns
        elif self.state is MatchState.RETURN_BACKUP:
            self.state = MatchState.FINISH_STOP

        elapsed_ms = (timestamp_ns - push_start_ns) // 1_000_000
        if elapsed_ms >= first_result_ms and (elapsed_ms - first_result_ms) % period_ms == 0:
            capture = timestamp_ns - delay_ms * 1_000_000
            frame = (elapsed_ms - first_result_ms) // period_ms + 1
            targets = (observation(frame, capture, GroundPoint(800, 600)),) if frame % 2 else ()
            latest = PerceptionSnapshot(frame, capture, timestamp_ns, targets, None)
        kwargs["perception"] = latest
        decision = original_step(self, timestamp_ns, **kwargs)
        decisions.append((elapsed_ms, self._safe_zone_phase, kwargs["heading_rad"], decision))
        if decision.state is MatchState.RETURN_BACKUP:
            exit_frame = latest
            assert self._transport_count == 1
        return decision

    hardware.controller.drain_messages.side_effect = drain
    hardware.controller.soft_brake.side_effect = lambda: brake_times.append(hardware.clock())
    monkeypatch.setattr(MatchSequence, "step", step)
    run()

    assert decisions[0][3].linear_velocity_m_s > 0
    brake_ms = (next(stamp for stamp in brake_times if stamp > push_start_ns) - push_start_ns) / 1e6
    assert brake_ms == fault_start_ms + 350
    assert all(phase != "aligning_to_safe_zone_nominal" for _, phase, _, _ in decisions)
    assert [yaw for _, _, yaw, _ in decisions] == pytest.approx([decisions[0][2]] * len(decisions))
    assert all(d.linear_velocity_m_s <= 0 for ms, _, _, d in decisions if ms >= brake_ms)
    exits = [(ms, d) for ms, _, _, d in decisions if d.state is MatchState.RETURN_BACKUP]
    [(exit_ms, reverse)] = exits
    assert recovery_ms + 40 < exit_ms < 630  # Coast ended and new samples confirmed the stop.
    assert reverse.linear_velocity_m_s == -1.5
    assert exit_frame is (latest if delay_ms == 300 else None)
    output = capsys.readouterr().out
    assert "match_final_push_feedback_gap" in output
    assert "discarded_for_final_push=True" in output
    assert "match_control_retry" not in output


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_final_push_keeps_moving_through_short_overrun_and_next_load_starts_d1(
    hardware, monkeypatch, capsys, poll_ms,
):
    from rescue_vision.geometry.types import FieldPoint

    hardware.set_poll_interval_ms(poll_ms)
    hardware.set_poll_limit(320)
    original_step = MatchSequence.step
    push_start_ns = None
    push_device_us = None
    last_device_us = None
    motion = []
    brake_times = []
    reverse_ms = None
    d1_command = None

    def drain():
        nonlocal last_device_us
        sample = hardware.fresh_motion()
        if push_start_ns is not None:
            ms = (hardware.clock() - push_start_ns) // 1_000_000
            if ms % 10:
                return []
            device_us = push_device_us + ms * 1000
            if 100 <= ms < 140 or 1140 <= ms < 1180:
                # The 21:52 log repeats the last clock and then advances it
                # before the overrun flag clears. Both packets carry bad data.
                repeated_clock = ms < 130 or 1140 <= ms < 1170
                return [replace(sample, sample_timestamp_us=last_device_us if repeated_clock else device_us,
                                sensor_flags=SensorFlags(76), gyro_z_urad_s=30_000_000,
                                left_encoder_count=-100_000, right_encoder_count=100_000)]
            count = min(ms, 1140) * 30
            sample = replace(sample, sample_timestamp_us=device_us,
                             left_encoder_count=count, right_encoder_count=count)
        last_device_us = sample.sample_timestamp_us
        return [sample]

    def step(self, timestamp_ns, **kwargs):
        nonlocal push_start_ns, push_device_us, reverse_ms, d1_command
        if push_start_ns is None:
            self.config = replace(self.config, safe_zone_d2_to_final_duration_s=1.1)
            self.state = MatchState.TRANSPORT_FORWARD
            self._safe_zone_phase = "forward_final_closed"
            self._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
            push_start_ns = timestamp_ns
            push_device_us = last_device_us
        elif self.state is MatchState.RETURN_BACKUP:
            self._transport_target_classes = (TargetClass.ORANGE_INJURED,)
            self._fallback_field_position = FieldPoint(0, 0)
            return self._start_safe_zone_transport(
                timestamp_ns, transport_opened=False, posture=GripperPosture.CLOSED,
                reason="loaded_orange_start_d1",
            )
        elif self._transport_target_classes == (TargetClass.ORANGE_INJURED,):
            if d1_command is not None:
                self.state = MatchState.FINISH_STOP
                return self._decision(timestamp_ns, 0.0, 0.0, "test_complete")
            d1_command = original_step(self, timestamp_ns, **kwargs)
            return d1_command
        decision = original_step(self, timestamp_ns, **kwargs)
        ms = (timestamp_ns - push_start_ns) // 1_000_000
        if decision.state is MatchState.RETURN_BACKUP:
            reverse_ms = ms
            assert decision.linear_velocity_m_s < 0.0
        return decision

    hardware.controller.drain_messages.side_effect = drain
    hardware.controller.drive_wheel_limited.side_effect = lambda linear, angular, **_: motion.append(
        ((hardware.clock() - push_start_ns) // 1_000_000, linear)
    )
    hardware.controller.soft_brake.side_effect = lambda: brake_times.append(hardware.clock())
    monkeypatch.setattr(MatchSequence, "step", step)
    run()

    assert [ms for ms, speed in motion if 100 <= ms < 140 and speed > 0.0] == list(range(100, 140, poll_ms))
    last_push_ms = max(ms for ms, speed in motion if speed > 0.0)
    assert 1000 <= last_push_ms < 1100
    assert (1100, 0.0) in motion
    assert 1180 < reverse_ms < 1300  # Coast and the overrun cannot prove a stop.
    assert not any(push_start_ns <= stamp < push_start_ns + 1_100_000_000 for stamp in brake_times)
    assert "safe_zone_d1_line_align" in d1_command.reason
    assert d1_command.angular_velocity_rad_s != 0.0
    output = capsys.readouterr().out
    assert "match_final_push_feedback_gap" not in output
    assert "safe_zone_heading_gap_start_nominal_reacquisition" not in output


def test_lost_sync_reply_retries_at_100_ms_and_resumes(hardware, monkeypatch):
    hardware.set_poll_limit(60)
    brake_times = []
    drive_times = []
    hardware.controller.motion_synchronized = False
    original_sync = hardware.controller.synchronize.side_effect

    def synchronize(**kwargs):
        original_sync(**kwargs)
        hardware.controller.motion_synchronized = True

    def update(**kwargs):
        if hardware.started() and not brake_times:
            hardware.controller.motion_synchronized = False

    def brake():
        if hardware.started():
            brake_times.append(hardware.clock())
            if len(brake_times) == 2:
                hardware.controller.motion_synchronized = True

    def drive(*args, **kwargs):
        drive_times.append(hardware.clock())

    def step(self, timestamp_ns, **kwargs):
        self.state = MatchState.FINISH_STOP if drive_times else MatchState.SEARCH_CLUSTER
        return self._decision(timestamp_ns, 0.1, 0.0, "test_progress")

    hardware.controller.synchronize.side_effect = synchronize
    hardware.controller.update.side_effect = update
    hardware.controller.soft_brake.side_effect = brake
    hardware.controller.drive_wheel_limited.side_effect = drive
    monkeypatch.setattr(MatchSequence, "step", step)
    run()
    # The first two brakes are the initial hold and retry; the rest are finish/cleanup.
    assert brake_times[1] - brake_times[0] == 100_000_000
    assert drive_times[0] - brake_times[1] == 5_000_000
    hardware.controller.synchronize.assert_called_once()
