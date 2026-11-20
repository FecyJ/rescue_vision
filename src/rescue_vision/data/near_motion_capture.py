"""Shuffle a manually loaded gripper while sampling native near-camera frames."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from random import Random
from time import monotonic_ns, sleep

from rescue_vision.communication import UartError
from rescue_vision.data.near_camera_capture import NearCameraCapture
from rescue_vision.motion import (
    GripperCalibration,
    MotionController,
    MotionControlTimingError,
    MotionStallError,
    MotionSynchronizationError,
)
from rescue_vision.motion.protocol import CarCommandReply, CommandResult, MessageType


@dataclass(frozen=True, slots=True)
class ShufflePulse:
    linear_m_s: float
    angular_rad_s: float
    duration_s: float


class _MotionUnavailable(RuntimeError):
    pass


def build_shuffle_pulses(
    random: Random, *, rounds: int, speed_m_s: float, turn_rad_s: float, max_pulse_s: float,
) -> tuple[ShufflePulse, ...]:
    """Independently sample straight drives, turns in place and arcs."""
    motions = ((speed_m_s, 0.0), (0.0, turn_rad_s), (speed_m_s, turn_rad_s))
    pulses = []
    for _ in range(4 * rounds):
        linear, angular = random.choice(motions)
        linear *= random.choice((-1, 1)) * random.uniform(0.45, 1.0)
        angular *= random.choice((-1, 1)) * random.uniform(0.45, 1.0)
        duration_s = random.uniform(0.4, 1.0) * max_pulse_s
        pulses.append(ShufflePulse(linear, angular, duration_s))
    return tuple(pulses)


def run_shuffle_capture(
    controller: MotionController,
    capture: NearCameraCapture,
    gripper: GripperCalibration,
    pulses: Sequence[ShufflePulse],
    *,
    capture_gripper_angles_deg: tuple[float, float],
    wait_for_load: Callable[[], None],
    sync_timeout_s: float,
    pause_s: float,
    now_ns: Callable[[], int] = monotonic_ns,
    wait: Callable[[float], None] = sleep,
) -> None:
    """Drive the opened UART, own the capture workers, and brake before joining them."""
    capture_since_ns: int | None = None
    gripper_reply: CarCommandReply | None = None

    def check_capture() -> None:
        if capture.worker_error is not None:
            raise RuntimeError(f"近场采集失败：{capture.worker_error}")

    def poll(*, braking: bool = False, moving: bool = False) -> int:
        nonlocal gripper_reply
        for message in controller.drain_messages():
            if isinstance(message, CarCommandReply) and message.command_type is MessageType.SET_GRIPPER:
                gripper_reply = message
        timestamp_ns = now_ns()
        if controller.emergency_stop_latched or controller.link_degraded:
            raise _MotionUnavailable("底盘急停或链路故障 " + controller.synchronization_diagnostic)
        # Keep the acknowledged brake during loading and camera startup. A zero-speed
        # update opens a wheel ACK request that the UART queue can discard during input().
        if moving:
            controller.update(now_ns=timestamp_ns)
        if not braking and controller.needs_synchronization:
            raise _MotionUnavailable("运动同步丢失 " + controller.synchronization_diagnostic)
        if capture_since_ns is not None:
            capture.poll(started_timestamp_ns=capture_since_ns)
            if not moving:
                check_capture()
        return timestamp_ns

    def pause_after_brake() -> None:
        started_ns = now_ns()
        sync_deadline_ns = started_ns + round(sync_timeout_s * 1e9)
        dwell_until_ns = started_ns + round(pause_s * 1e9)
        while True:
            current_ns = poll(braking=True)
            if not controller.needs_synchronization and current_ns >= dwell_until_ns:
                return
            if controller.needs_synchronization and current_ns >= sync_deadline_ns:
                raise _MotionUnavailable("软刹车应答超时 " + controller.synchronization_diagnostic)
            wait(0.01)

    def set_gripper(left_deg: float, right_deg: float) -> None:
        nonlocal gripper_reply
        poll()  # No outstanding gripper command from this session at this point.
        gripper_reply = None
        controller.set_gripper_angles(left_deg, right_deg)
        reply_deadline_ns = now_ns() + round(sync_timeout_s * 1e9)
        while gripper_reply is None:
            current_ns = poll()
            if gripper_reply is None and current_ns >= reply_deadline_ns:
                raise TimeoutError(f"夹爪目标 ({left_deg:g}, {right_deg:g})° 应答超时")
            wait(0.01)
        if gripper_reply.result is not CommandResult.ACCEPTED:
            raise RuntimeError(f"夹爪目标 ({left_deg:g}, {right_deg:g})° 被拒绝：{gripper_reply.result.name}")
        travel_until_ns = gripper_reply.received_timestamp_ns + round(gripper.full_travel_time_s * 1e9)
        while poll() < travel_until_ns:
            wait(0.01)

    def request_brake() -> None:
        try:
            controller.soft_brake()
        except UartError as error:
            print(f"软刹车指令发送失败，请使用物理急停。{error}", flush=True)

    try:
        controller.synchronize(timeout_s=sync_timeout_s)
        set_gripper(gripper.open_left_angle_deg, gripper.open_right_angle_deg)
        wait_for_load()  # Motion is already braked during the operator prompt.
        set_gripper(*capture_gripper_angles_deg)
        capture_since_ns = now_ns()
        capture.start()
        print("等待第一张近场图。", flush=True)
        while True:
            poll()
            frame = capture.latest_frame()
            if frame is not None and frame.timestamp_ns >= capture_since_ns:
                break
            wait(0.01)

        for pulse in pulses:
            poll()
            controller.drive(pulse.linear_m_s, pulse.angular_rad_s)
            deadline_ns = now_ns() + round(pulse.duration_s * 1e9)
            while (remaining_ns := deadline_ns - now_ns()) > 0:
                poll(moving=True)
                wait(min(0.01, remaining_ns / 1e9))
            if pause_s > 0:
                controller.soft_brake()
                pause_after_brake()
    except (_MotionUnavailable, UartError, MotionControlTimingError, MotionStallError,
            MotionSynchronizationError) as error:
        if capture_since_ns is None:
            raise
        request_brake()
        print(f"已停止随机运动，继续采图。按 Ctrl+C 结束。{error}", flush=True)
        while True:
            check_capture()
            capture.poll(started_timestamp_ns=capture_since_ns)
            wait(0.05)
    finally:
        try:
            request_brake()
        finally:
            capture.stop()
