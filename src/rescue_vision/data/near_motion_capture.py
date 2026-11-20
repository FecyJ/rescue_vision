"""Shuffle a manually loaded gripper while sampling native near-camera frames."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from random import Random
from time import monotonic_ns, sleep

from rescue_vision.data.near_camera_capture import NearCameraCapture
from rescue_vision.motion import GripperCalibration, MotionController
from rescue_vision.motion.protocol import CarCommandReply, CommandResult, MessageType, OdometryImu
from rescue_vision.motion.stationary import StationaryMotionEvidence
from rescue_vision.motion.wheel_feedback import WheelFeedbackWindow


@dataclass(frozen=True, slots=True)
class ShufflePulse:
    linear_m_s: float
    angular_rad_s: float
    duration_s: float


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
    feedback: WheelFeedbackWindow,
    stationary: StationaryMotionEvidence,
    pulses: Sequence[ShufflePulse],
    *,
    wait_for_load: Callable[[], None],
    sync_timeout_s: float,
    stationary_confirm_s: float,
    stationary_timeout_s: float,
    pause_s: float,
    camera_start_timeout_s: float,
    now_ns: Callable[[], int] = monotonic_ns,
    wait: Callable[[float], None] = sleep,
) -> None:
    """Drive the opened UART, own the capture workers, and brake before joining them."""
    capture_since_ns: int | None = None
    gripper_reply: CarCommandReply | None = None

    def poll(*, braking: bool = False, moving: bool = False) -> int:
        nonlocal gripper_reply
        for message in controller.drain_messages():
            if isinstance(message, OdometryImu):
                feedback.observe(message)
                stationary.observe(message)
            elif isinstance(message, CarCommandReply) and message.command_type is MessageType.SET_GRIPPER:
                gripper_reply = message
        timestamp_ns = now_ns()
        if controller.emergency_stop_latched or controller.link_degraded:
            raise RuntimeError("底盘急停或链路故障 " + controller.synchronization_diagnostic)
        # Keep the acknowledged brake during loading and camera startup. A zero-speed
        # update opens a wheel ACK request that the UART queue can discard during input().
        if moving:
            controller.update(now_ns=timestamp_ns)
        if not braking and controller.needs_synchronization:
            raise RuntimeError("运动同步丢失 " + controller.synchronization_diagnostic)
        if capture_since_ns is not None:
            capture.poll(started_timestamp_ns=capture_since_ns)
        return timestamp_ns

    def wait_stopped(phase: str, *, dwell_s: float = 0.0) -> None:
        started_ns = now_ns()
        sync_deadline_ns = started_ns + round(sync_timeout_s * 1e9)
        dwell_until_ns = started_ns + round(dwell_s * 1e9)
        stop_deadline_ns = started_ns + round(stationary_timeout_s * 1e9)
        while True:
            current_ns = poll(braking=True)
            since_ns = stationary.stationary_since(current_ns)
            settled = (not controller.needs_synchronization and since_ns is not None
                       and current_ns - since_ns >= stationary_confirm_s * 1e9
                       and feedback.usable(current_ns))
            if settled and current_ns >= dwell_until_ns:
                return
            if controller.needs_synchronization and current_ns >= sync_deadline_ns:
                raise TimeoutError(f"{phase}软刹车应答超时 " + controller.synchronization_diagnostic)
            if not settled and current_ns >= stop_deadline_ns:
                elapsed_s = (current_ns - started_ns) / 1e9
                raise TimeoutError(
                    f"{phase}等待底盘停稳超时，已等 {elapsed_s:.2f} s，"
                    f"时限 {stationary_timeout_s:g} s，截止单调时间 {stop_deadline_ns} ns。"
                    f"{stationary.diagnostic(current_ns)} "
                    f"wheel_speeds_m_s={feedback.speeds_m_s} {feedback.diagnostic(current_ns)}"
                )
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

    def fresh_frame(current_ns: int, *, max_age_s: float) -> bool:
        if capture.worker_error is not None:
            raise RuntimeError(f"近场采集失败：{capture.worker_error}")
        frame = capture.latest_frame()
        return (frame is not None and capture_since_ns is not None
                and frame.timestamp_ns >= capture_since_ns
                and current_ns - frame.timestamp_ns <= max_age_s * 1e9)

    try:
        controller.synchronize(timeout_s=sync_timeout_s)
        wait_stopped("装料前")
        set_gripper(gripper.open_left_angle_deg, gripper.open_right_angle_deg)
        wait_for_load()  # Motion is already braked during the operator prompt.
        wait_stopped("合爪前")
        set_gripper(gripper.closed_left_angle_deg, gripper.closed_right_angle_deg)
        capture_since_ns = now_ns()
        capture.start()
        first_frame_deadline_ns = capture_since_ns + round(camera_start_timeout_s * 1e9)
        while not fresh_frame(current_ns := poll(), max_age_s=3.0):
            if current_ns >= first_frame_deadline_ns:
                raise TimeoutError(f"闭爪后 {camera_start_timeout_s:g} s 内未收到可用的近场新帧")
            wait(0.01)

        for index, pulse in enumerate(pulses, 1):
            current_ns = poll()
            if not fresh_frame(current_ns, max_age_s=3.0):
                raise TimeoutError("近场相机超过 3 s 未提供新帧，结束本轮采集")
            if not feedback.usable(current_ns):
                raise RuntimeError("运动遥测不可用 " + feedback.diagnostic(current_ns))
            controller.drive(pulse.linear_m_s, pulse.angular_rad_s)
            deadline_ns = now_ns() + round(pulse.duration_s * 1e9)
            while (remaining_ns := deadline_ns - now_ns()) > 0:
                current_ns = poll(moving=True)
                if not feedback.usable(current_ns):
                    raise RuntimeError("运动遥测不可用 " + feedback.diagnostic(current_ns))
                wait(min(0.01, remaining_ns / 1e9))
            controller.soft_brake()
            wait_stopped(f"第 {index}/{len(pulses)} 段制动后", dwell_s=pause_s)
    finally:
        try:
            controller.soft_brake()
        finally:
            capture.stop()
