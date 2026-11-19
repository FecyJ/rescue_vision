"""Historical seq1875 screenshot measurements and synthetic reconstructions."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rescue_vision.app.near_gripper import observe_near_cargo
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.geometry.types import RawPixel
from rescue_vision.perception.near_camera import NearCameraDetector, _gripper_tip
from rescue_vision.perception.types import TargetClass


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / 'manual_tests/fixtures/near_camera_1875.json').read_text())


def screenshot_profile():
    profile = load_near_camera_detector_config(ROOT / 'configs/near_camera.white_board.yaml')
    width, height = profile.image_size
    return replace(profile,
        left_inner_edge_normalized=tuple((u / width, v / height)
            for u, v in FIXTURE['geometry']['left_inner_edge_raw']),
        right_inner_edge_normalized=tuple((u / width, v / height)
            for u, v in FIXTURE['geometry']['right_inner_edge_raw']))


def claw_scene():
    image = np.full((616, 820, 3), 160, np.uint8)
    gray = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[110, 25, 100]]]), cv2.COLOR_HSV2BGR)[0, 0])
    for side in ('left', 'right'):
        cv2.fillPoly(image, [np.int32(FIXTURE['geometry'][f'{side}_arm_outline_raw'])], gray)
    return image


def test_claw_boundary_and_tips_match_the_historical_screenshot():
    profile = screenshot_profile()
    observation = NearCameraDetector(profile).detect(CameraFrame(1875, 123456, claw_scene()))
    assert not observation.targets
    assert observation.left_tip is not None and observation.right_tip is not None
    for side, tip in (('left', observation.left_tip), ('right', observation.right_tip)):
        expected = FIXTURE['geometry'][f'{side}_inner_edge_raw'][0]
        assert np.linalg.norm(np.array((tip.point.u, tip.point.v)) - expected) < 10
    expected = (FIXTURE['geometry']['left_inner_edge_raw']
                + FIXTURE['geometry']['right_inner_edge_raw'][::-1])
    assert [(p.u, p.v) for p in observation.closure_polygon] == pytest.approx(np.asarray(expected), abs=.001)
    assert observation.captured_timestamp_ns == 123456


def test_cap_corner_selection_cannot_walk_twice_down_the_curved_arm(monkeypatch):
    profile = load_near_camera_detector_config(ROOT / 'configs/near_camera.white_board.yaml')
    # Both vertices neighbor the top. Only the first belongs to its 40px cap;
    # recomputing the band from that vertex incorrectly admits the v=215 wall.
    contour = np.int32(((500, 160), (506, 185), (530, 400), (700, 550),
                        (680, 540), (520, 390), (501, 215))).reshape(-1, 1, 2)
    monkeypatch.setattr(cv2, 'approxPolyDP', lambda *args: contour)
    image = np.full((616, 820, 3), 245, np.uint8)
    arm = np.zeros((616, 820), np.uint8)
    cv2.fillPoly(arm, [contour], 255)
    image[arm != 0] = 80
    hsv = np.zeros_like(image)
    hsv[arm != 0] = profile.right_arm_range.upper
    tip, reason, contact = _gripper_tip(image, hsv, np.zeros_like(arm), left=False, config=profile)
    assert tip is not None and reason is None and contact is None
    assert tip.point == RawPixel(506., 185.)


def mixed_black_scene(*, neutral_face=True):
    scene = FIXTURE['mixed_black_scene']
    hsv = cv2.cvtColor(claw_scene(), cv2.COLOR_BGR2HSV)
    cv2.fillPoly(hsv, [np.int32(scene['black_outline'])], tuple(scene['black_cast_hsv']))
    if neutral_face:
        cv2.fillPoly(hsv, [np.int32(scene['neutral_face'])], tuple(scene['neutral_face_hsv']))
    for polygon in scene['green_outlines']:
        cv2.fillPoly(hsv, [np.int32(polygon)], tuple(scene['green_hsv']))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_green_reflection_on_one_black_block_keeps_exactly_one_black_in_mixed_cargo():
    profile = screenshot_profile()
    observation = NearCameraDetector(profile).detect(CameraFrame(1875, 123456, mixed_black_scene()))
    assert Counter(observe_near_cargo(observation).classes) == {
        TargetClass.GREEN_SUPPLY: 2, TargetClass.BLACK_CORE: 1}
    black, = (t for t in observation.targets if t.appearance_class is TargetClass.BLACK_CORE)
    assert black.instances_resolved and not black.quality
    assert black.visible_area_px > 7000


def test_dark_tinted_face_without_neutral_black_support_is_not_a_black_block():
    profile = screenshot_profile()
    observation = NearCameraDetector(profile).detect(CameraFrame(1875, 123456, mixed_black_scene(neutral_face=False)))
    assert TargetClass.BLACK_CORE not in observation.present_classes


def test_occluded_small_black_face_is_counted_with_green_without_accepting_gray_rectangle():
    profile = load_near_camera_detector_config(ROOT / 'configs/near_camera.white_board.yaml')
    hsv = cv2.cvtColor(claw_scene(), cv2.COLOR_BGR2HSV)
    cv2.rectangle(hsv, (350, 420), (480, 550), (55, 230, 200), -1)
    cv2.fillPoly(hsv, [np.int32(((380,290),(310,365),(390,365)))], (65, 40, 55))
    cv2.rectangle(hsv, (480, 360), (550, 440), (65, 40, 55), -1)
    observation = NearCameraDetector(profile).detect(
        CameraFrame(1875, 123456, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)))
    black, = (t for t in observation.targets if t.appearance_class is TargetClass.BLACK_CORE)
    assert black.visible_area_px < 3500
    assert Counter(observe_near_cargo(observation).classes) == {
        TargetClass.GREEN_SUPPLY: 1, TargetClass.BLACK_CORE: 1}


@pytest.mark.parametrize('value', [-1, 256, 1.5, True, '140'])
def test_reflection_saturation_requires_an_explicit_uint8(value, tmp_path):
    data = yaml.safe_load((ROOT / 'configs/near_camera.white_board.yaml').read_text())
    data['black_reflection_max_saturation'] = value
    profile = tmp_path / 'near.yaml'
    profile.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='black_reflection_max_saturation'):
        load_near_camera_detector_config(profile)


def test_missing_reflection_setting_reports_the_current_profile_contract(tmp_path):
    data = yaml.safe_load((ROOT / 'configs/near_camera.white_board.yaml').read_text())
    del data['black_reflection_max_saturation']
    profile = tmp_path / 'old.yaml'
    profile.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='black_reflection_max_saturation'):
        load_near_camera_detector_config(profile)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_delayed_mixed_black_reconciles_existing_green_cargo_and_keeps_moving(
        poll_ms, delay_ms, period_ms):
    from rescue_vision.app.match import MatchState
    from test_actual_near_cargo import closed_transport
    from test_gripper_width_sequence import motion_sample
    from test_near_gripper_control import B, G, K, O, near

    detector = NearCameraDetector(screenshot_profile())
    template = detector.detect(CameraFrame(1875, 0, mixed_black_scene()))
    flow = closed_transport()
    flow._transport_target_classes = (G, G)
    flow._supply_cargo_peak.retain((G, G))
    old = replace(template, captured_timestamp_ns=450_000_000, published_timestamp_ns=600_000_000)
    flow.step(600_000_000, perception=None, near_observation=old,
        heading_rad=0., cumulative_distance_m=0.)
    assert flow._transport_target_classes == (G, G)
    latest = None
    for ms in range(700, 3000, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= 700 + delay_ms and (ms - 700 - delay_ms) % period_ms == 0:
            capture_ms = ms - delay_ms
            latest = replace(template, frame_sequence=capture_ms // period_ms + 1,
                captured_timestamp_ns=capture_ms * 1_000_000, published_timestamp_ns=ms * 1_000_000)
            if capture_ms // period_ms % 2:
                outside = near(ms, (O, B), inside=False, enclosed=False, capture_ms=capture_ms)
                latest = replace(latest, targets=latest.targets + outside.targets)
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=0.,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state is not MatchState.MISGRASP_OPEN
        if Counter(flow._transport_target_classes) == Counter((G, G, K)):
            # Reconciliation hands off from greedy pickup with one zero-speed
            # decision; the next control tick must progress on the same frame.
            assert ms <= 700 + delay_ms + period_ms + 500
            if decision.linear_velocity_m_s or decision.angular_velocity_rad_s:
                break
    else:
        pytest.fail('Reliable mixed black was discarded or did not advance transport')
