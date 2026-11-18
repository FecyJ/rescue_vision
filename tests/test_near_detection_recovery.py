"""1928 match: a contour error must not disable later blue cargo checks."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event
import time

import cv2
import numpy as np
import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.app.near_gripper import half_clamped_adjustment, near_cargo_violation, observe_near_cargo
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector, _has_contact_notch
from rescue_vision.perception.near_camera_worker import NearCameraWorker
from test_gripper_width_sequence import motion_sample
from test_near_detection_speed_gate import moving_transport
from test_near_gripper_control import B, G, O


PROFILE = Path(__file__).resolve().parents[1] / 'configs/near_camera.white_board.yaml'


def scene(kind: str) -> np.ndarray:
    """Synthetic 3598/4206 silhouettes adapted to the current claw geometry."""
    image = np.full((616, 820, 3), 245, np.uint8)
    if kind == 'half':
        # Extend the blue face behind the new tip line so it still has real
        # cargo overlap. The historical face only grazes the new envelope.
        cv2.fillPoly(image, [np.int32(((334, 0), (553, 0), (544, 216),
                                     (522, 243), (354, 240), (333, 203)))], (195, 30, 0))
        cv2.rectangle(image, (160, 370), (578, 605), (0, 100, 235), -1)
    else:
        cv2.rectangle(image, (227, 173), (435, 378), (0, 235, 50), -1)
        cv2.rectangle(image, (318, 379), (525, 588), (0, 235, 50), -1)
        cv2.fillPoly(image, [np.int32(((95, 379), (306, 379), (303, 588), (99, 583)))], (180, 30, 0))
    return image


@pytest.mark.parametrize('reverse', [False, True])
def test_self_crossing_contour_hull_does_not_raise_or_create_notch(reverse):
    contour = np.int32(((0, 0), (10, 10), (0, 10), (10, 0))).reshape(-1, 1, 2)
    if reverse:
        contour = contour[::-1].copy()
    # The raw hull indices are nonmonotonic and convexityDefects raises the
    # exact OpenCV error recorded at match_20261021_1928.log:74.
    assert not _has_contact_notch(contour, 10, .05)


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('depth,expected', [(1, False), (2, False), (3, True), (12, True)])
def test_notch_depth_keeps_strict_threshold_and_contour_winding(reverse, depth, expected):
    contour = np.int32(((0, 0), (20, 0), (20, 20), (10, 20-depth), (0, 20))).reshape(-1, 1, 2)
    if reverse:
        contour = contour[::-1].copy()
    assert _has_contact_notch(contour, 20, .1) is expected


@pytest.mark.parametrize('kind', ['half', 'enclosed'])
def test_blue_cargo_from_current_installation_silhouettes(kind):
    detector = NearCameraDetector(load_near_camera_detector_config(PROFILE))
    observation = detector.detect(CameraFrame(1, 0, scene(kind)))
    blue = next(t for t in observation.targets if t.appearance_class is B)
    assert observation.danger_present
    assert blue.closed_overlap_fraction >= .05
    assert near_cargo_violation(observe_near_cargo(observation), first_delivery=False, capacity=3) == 'near_cargo_blue_danger'
    if kind == 'half':
        assert observation.left_tip is None and observation.right_tip is None
        assert 'left_tip_target_occluded' in observation.quality
        assert 'right_tip_target_occluded' in observation.quality
        assert blue.half_clamped
        assert blue.half_clamp_boundary_source == 'closed_profile_occluded'
        assert half_clamped_adjustment(observation, first_delivery=False, capacity=3,
                                      illegal_retreat_distance_m=.04) == -.04
    else:
        assert not blue.half_clamped


def test_missing_tips_without_color_at_closed_endpoints_does_not_invent_half():
    image = scene('half')
    image[:200] = 245
    cv2.rectangle(image, (150, 50), (300, 220), (195, 30, 0), -1)
    observation = NearCameraDetector(load_near_camera_detector_config(PROFILE)).detect(CameraFrame(1, 0, image))
    assert observation.left_tip is None and observation.right_tip is None
    assert 'half_clamp_closed_profile_used' not in observation.quality
    assert not any(t.half_clamped for t in observation.targets)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('kind', ['half', 'enclosed'])
def test_worker_recovers_after_bad_frame_and_match_reacts_without_new_main_image(
    poll_ms, delay_ms, period_ms, kind,
):
    flow = moving_transport()
    flow._begin_safe_zone_acquisition(0)
    flow._transport_target_classes = (O,) if kind == 'half' else (G, G)
    detector = NearCameraDetector(load_near_camera_detector_config(PROFILE))
    failed = Event()
    attempts = []
    current = [CameraFrame(1, 0, scene(kind))]
    started = time.monotonic()

    class FailingOnce:
        def detect(self, frame):
            attempts.append(frame.sequence)
            time.sleep(delay_ms / 1000)
            if frame.sequence == 1:
                failed.set()
                raise cv2.error('convexityDefects: The convex hull indices are not monotonous')
            result = detector.detect(frame)
            return replace(result, published_timestamp_ns=int((time.monotonic() - started) * 1e9))

    worker = NearCameraWorker(lambda: current[0], FailingOnce(), flow.near_detection_gate)
    worker.start()
    next_frame_ms = period_ms
    recovery_state = MatchState.NEAR_CARGO_ADJUST if kind == 'half' else MatchState.MISGRASP_OPEN
    entered_recovery = False
    try:
        while (ms := int((time.monotonic() - started) * 1000)) < 5000:
            now = ms * 1_000_000
            if ms >= next_frame_ms:
                image = scene(kind)
                # Irrelevant exterior targets flicker while the core stays.
                if current[0].sequence % 2:
                    cv2.rectangle(image, (670, 0), (800, 60), (0, 235, 50), -1)
                current[0] = CameraFrame(current[0].sequence + 1, now, image)
                next_frame_ms += period_ms
            flow.observe_grasp_motion(motion_sample(now))
            sample = worker.latest()
            decision = flow.step(now, perception=None,
                near_observation=None if sample is None else sample[1],
                heading_rad=0., cumulative_distance_m=0.,
                left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
            entered_recovery |= decision.state is recovery_state
            if entered_recovery and decision.linear_velocity_m_s < 0:
                break
            time.sleep(poll_ms / 1000)
        else:
            pytest.fail(f'No retreat after recovered near inference: {decision.reason}')
        assert failed.is_set() and attempts.count(1) == 1
        assert len(attempts) >= 2
        assert 'frame_sequence=1,captured_timestamp_ns=0' in worker.worker_error
        assert entered_recovery
    finally:
        worker.stop()


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_timed_out_half_scene_keeps_retreating_when_same_region_reappears(poll_ms, delay_ms, period_ms):
    flow = moving_transport()
    flow._begin_safe_zone_acquisition(0)
    flow._transport_target_classes = (O,)
    detector = NearCameraDetector(load_near_camera_detector_config(PROFILE))
    for ms in range(0, 1001, 10):
        flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
    observation = replace(detector.detect(CameraFrame(1, (1000-delay_ms)*1_000_000, scene('half'))),
                          published_timestamp_ns=1_000_000_000)
    decision = flow.step(1_000_000_000, perception=None, near_observation=observation,
        heading_rad=0., cumulative_distance_m=0., left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.NEAR_CARGO_ADJUST
    deadline = flow._near_adjust_deadline_ns
    flow.observe_grasp_motion(motion_sample(deadline))
    decision = flow.step(deadline, perception=None, near_observation=observation,
        heading_rad=0., cumulative_distance_m=0., left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert 'deadline' in decision.reason
    for ms in range(poll_ms, 2001, poll_ms):
        now = deadline + ms * 1_000_000
        flow.observe_grasp_motion(motion_sample(now))
        if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
            observation = replace(observation, frame_sequence=ms,
                                  captured_timestamp_ns=now-delay_ms*1_000_000,
                                  published_timestamp_ns=now)
        decision = flow.step(now, perception=None, near_observation=observation,
            heading_rad=0., cumulative_distance_m=0., left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state is not MatchState.NEAR_CARGO_ADJUST
        if decision.linear_velocity_m_s < 0:
            return
    pytest.fail(f'Timed-out region did not produce an exit action: {decision.reason}')
