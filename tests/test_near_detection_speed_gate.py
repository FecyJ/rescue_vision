from __future__ import annotations

from dataclasses import replace
import math
from threading import Event
import time

import numpy as np
import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.perception.near_camera_worker import NearCameraWorker, NearDetectionGate
from test_gripper_width_sequence import motion_sample
from test_half_clamped_cargo import half_observation
from test_match_d2_cargo import delivery_sequence
from test_match_near_preview import wait_for
from test_near_gripper_control import G, K, O, B, near


@pytest.mark.parametrize('speeds,allowed', [
    ((.49, -.49), True), ((.5, 0.), False), ((0., -.5), False),
    ((-.6, -.6), False), ((.6, -.6), False), ((None, 0.), False),
    ((math.nan, 0.), False),
])
def test_gate_uses_absolute_measured_speed_for_forward_reverse_and_turn(speeds, allowed):
    gate = NearDetectionGate()
    gate.observe_speed(100, speeds, .5)
    assert gate.accepts_capture(100) is allowed


def test_replacing_envelope_drops_cached_and_inflight_observations():
    entered, release = Event(), Event()
    updated_entered, updated_release = Event(), Event()
    image = np.zeros((8, 8, 3), np.uint8)
    first, pending, next_frame = (CameraFrame(i, i * 100, image) for i in (1, 2, 3))
    current = [first]

    class OriginalDetector:
        def detect(self, frame):
            if frame is pending:
                entered.set()
                assert release.wait(2)
            return "original"

    class UpdatedDetector:
        def detect(self, frame):
            updated_entered.set()
            assert updated_release.wait(2)
            return "updated"

    worker = NearCameraWorker(lambda: current[0], OriginalDetector())
    worker.start()
    try:
        wait_for(lambda: worker.latest() == (first, "original"))
        current[0] = pending
        assert entered.wait(1)
        worker.replace_detector(UpdatedDetector())
        assert worker.latest() is None
        current[0] = next_frame
        release.set()
        assert updated_entered.wait(1)
        assert worker.latest() is None
        updated_release.set()
        wait_for(lambda: worker.latest() == (next_frame, "updated"))
    finally:
        release.set()
        updated_release.set()
        worker.stop()


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
def test_worker_skips_high_speed_and_discards_inflight_result_after_speed_cycle(
    poll_ms, delay_ms, period_ms,
):
    gate = NearDetectionGate()
    gate.observe_speed(0, (.6, -.6), .5)
    frames = [CameraFrame(i, i*period_ms*1_000_000, np.zeros((8,8,3),np.uint8))
              for i in range(1,5)]
    current = [frames[0]]
    entered = Event()
    detected = []

    class Detector:
        def detect(self, frame):
            detected.append(frame.sequence)
            entered.set()
            time.sleep(delay_ms/1000)
            return frame

    worker = NearCameraWorker(lambda: current[0], Detector(), gate)
    worker.start()
    try:
        # Control polling continues; no inference starts at high speed.
        for _ in range(10):
            assert worker.latest() is None
            time.sleep(poll_ms/1000)
        assert detected == []
        gate.observe_speed(frames[1].timestamp_ns, (0., 0.), .5)
        current[0] = frames[1]
        assert entered.wait(1)
        gate.observe_speed(frames[1].timestamp_ns+1, (.6, .6), .5)
        # Drop back below the limit before the first inference finishes.
        gate.observe_speed(frames[2].timestamp_ns+1, (0., 0.), .5)
        current[0] = frames[2]  # Captured before the return to low speed.
        until = time.monotonic()+delay_ms/1000+.08
        while time.monotonic() < until:
            assert worker.latest() is None
            time.sleep(poll_ms/1000)
        assert detected == [2]
        current[0] = frames[3]
        wait_for(lambda: worker.latest() is not None)
        assert worker.latest()[0] is frames[3]
        assert detected == [2,4]
        gate.observe_speed(frames[3].timestamp_ns+1, (.5, 0.), .5)
        assert worker.latest() is None  # Already-published results also vanish.
    finally:
        worker.stop()
    assert worker.worker_error is None


def moving_transport():
    seq = delivery_sequence()
    seq.state = MatchState.TRANSPORT_FORWARD
    seq._safe_zone_phase = 'forward_d2_line'
    seq._transport_forward_base_distance_m = 0.
    seq._transport_forward_distance_m = 5.
    seq._d2_line_heading_rad = math.pi/2
    seq.config = replace(seq.config, near_detection_max_wheel_speed_m_s=.5, green_max_age_ms=1200)
    return seq


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5,300,250),(10,600,400)])
@pytest.mark.parametrize('kind', ['blue','mixed','capacity','first','half','empty','load'])
@pytest.mark.parametrize('suspend_recovery', [False, True])
def test_all_near_consumers_pause_while_motion_and_async_progress_continue(
    poll_ms, delay_ms, period_ms, kind, suspend_recovery,
):
    seq = moving_transport()
    seq.config = replace(seq.config, suspend_near_cargo_recovery_en_route=suspend_recovery)
    if kind == 'first':
        seq._transport_count = 0
    colors = {'blue':(G,B), 'mixed':(G,O), 'capacity':(G,G,G,G),
              'first':(K,), 'empty':(), 'load':(K,)}
    obs = None
    progressed = False
    for ms in range(0,1801,poll_ms):
        now = ms*1_000_000
        if ms % 10 == 0:
            seq.observe_grasp_motion(motion_sample(now,count=10000+ms*4))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            obs = (half_observation(ms,(G,),K,capture_ms=ms-delay_ms) if kind == 'half'
                   else near(ms,colors[kind],capture_ms=ms-delay_ms))
            if (ms-delay_ms)//period_ms % 2:
                outside = near(ms,(B,O),inside=False,enclosed=False,capture_ms=ms-delay_ms)
                obs = replace(obs,targets=obs.targets+outside.targets)
        decision = seq.step(now,perception=None,near_observation=obs,
            heading_rad=math.pi/2,cumulative_distance_m=ms*.0004,
            left_speed_feedback_m_s=.6,right_speed_feedback_m_s=.6)
        assert decision.state is MatchState.TRANSPORT_FORWARD
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert seq._latest_near_observation is None
        assert seq._transport_target_classes == (G,)
        assert seq._empty_cargo_confirmation.frames == 0
        progressed |= decision.linear_velocity_m_s > 0
    assert progressed
    # The last result cannot become actionable merely because speed fell.
    low_ns = now+poll_ms*1_000_000
    decision = seq.step(low_ns,perception=None,near_observation=obs,
        heading_rad=math.pi/2,cumulative_distance_m=.72,
        left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.TRANSPORT_FORWARD
    assert seq._latest_near_observation is None
    # Low-speed results remain observable on the approach.
    capture_ms = low_ns//1_000_000+poll_ms
    publish_ms = capture_ms+delay_ms
    for ms in range(capture_ms,publish_ms+poll_ms,poll_ms):
        seq.observe_grasp_motion(motion_sample(ms*1_000_000))
        new = near(ms,(G,B),capture_ms=capture_ms) if ms == publish_ms else obs
        decision = seq.step(ms*1_000_000,perception=None,near_observation=new,
            heading_rad=math.pi/2,cumulative_distance_m=.72,
            left_speed_feedback_m_s=0.,right_speed_feedback_m_s=0.)
    assert seq._latest_near_observation is new
    if not suspend_recovery:
        assert decision.state is MatchState.MISGRASP_OPEN
        assert 'near_cargo_blue_danger' in decision.reason
        return
    assert decision.state is MatchState.TRANSPORT_FORWARD
    assert 'check_phase=recovery_disabled_en_route' in seq.near_cargo_diagnostic(ms*1_000_000)

    # An IMU gap exits the approach. Only a new low-speed capture can trigger recovery.
    gap_ms = ms + poll_ms
    seq.observe_heading_gap(gap_ms * 1_000_000)
    decision = seq.step(gap_ms * 1_000_000, perception=None, near_observation=new,
        heading_rad=math.pi/2, cumulative_distance_m=.72,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.TRANSPORT_RELEASE
    ms = gap_ms + poll_ms + delay_ms
    fresh = near(ms, (G, B), capture_ms=gap_ms + poll_ms)
    decision = seq.step(ms * 1_000_000, perception=None, near_observation=fresh,
        heading_rad=math.pi/2, cumulative_distance_m=.72,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert 'near_cargo_blue_danger' in decision.reason
