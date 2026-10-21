"""1019 orange mouth projection and slow first-delivery transport regressions."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rescue_vision.app.match import MatchState
from rescue_vision.app.near_gripper import (
    half_clamped_adjustment, has_usable_blue_half, legal_observed_cargo, near_cargo_violation, observe_near_cargo,
)
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, O, near


PROFILE = Path(__file__).resolve().parents[1] / 'configs/near_camera.white_board.yaml'
# Simplified RawPixel contour from saved 1019 17:01 frame 357, not a photo fixture.
ORANGE_MOUTH = ((239, 51), (280, 125), (288, 150), (320, 170), (320, 177),
    (312, 180), (312, 185), (361, 178), (420, 178), (421, 201), (406, 202),
    (404, 207), (414, 213), (424, 211), (438, 238), (467, 264), (488, 277),
    (511, 278), (547, 249), (571, 214), (595, 189), (629, 177), (687, 127),
    (777, 0), (275, 0))


@pytest.mark.parametrize('shift_v', [0, 100])
def test_frame357_projection_is_ignored_but_shifted_intrusion_still_rejects(shift_v):
    config = load_near_camera_detector_config(PROFILE)
    image = np.full((616, 820, 3), 245, np.uint8)
    cv2.fillPoly(image, [np.int32(ORANGE_MOUTH) + (0, shift_v)], (0, 120, 245))
    cv2.rectangle(image, (330, 360), (500, 490), (0, 245, 0), -1)
    observation = NearCameraDetector(config).detect(CameraFrame(1, 100, image))
    assert observation.orange_min_closed_overlap_fraction == config.orange_min_closed_overlap_fraction == .05
    assert O in observation.present_classes
    orange = next(t for t in observation.targets if t.appearance_class is O)
    assert not orange.inside_closed_gripper
    cargo = observe_near_cargo(observation)
    if shift_v:
        assert orange.closed_overlap_fraction >= .05
        assert O in cargo.present_classes
        assert near_cargo_violation(cargo, first_delivery=True, capacity=3) == (
            'near_cargo_first_delivery_requires_single_green')
    else:
        # The retraced front region overlaps more of this historical silhouette,
        # while remaining below the configured presence threshold.
        assert 0 < orange.closed_overlap_fraction < .05
        assert cargo.present_classes == {G}
        assert cargo.count_resolved
        assert legal_observed_cargo(observation, first_delivery=True, capacity=3) == (G,)
        assert half_clamped_adjustment(observation, first_delivery=True, capacity=3) is None


@pytest.mark.parametrize('overlap,present', [(0., False), (.00117826751036439, False),
    (.04999, False), (.05, True), (.1, True), (.8, True)])
def test_orange_presence_boundary_does_not_require_resolved_count(overlap, present):
    observation = near(900, (G, O))
    observation = replace(observation, targets=(observation.targets[0], replace(observation.targets[1],
        inside_closed_gripper=overlap >= .6, closed_overlap_fraction=overlap,
        instances_resolved=False, quality=('roi_clipped', 'unresolved_contact'))))
    cargo = observe_near_cargo(observation)
    assert (O in cargo.present_classes) is present
    assert near_cargo_violation(cargo, first_delivery=True, capacity=3) == (
        'near_cargo_injured_mixed_or_multiple' if overlap >= .6 else
        'near_cargo_first_delivery_requires_single_green' if present else None)
    if not present:
        assert cargo.count_resolved
        assert legal_observed_cargo(observation, first_delivery=True, capacity=3) == (G,)


def test_orange_threshold_is_independent_of_blue_and_comes_from_observation():
    observation = replace(near(900, (G, O, B)), orange_min_closed_overlap_fraction=.12)
    observation = replace(observation, targets=(observation.targets[0], *(
        replace(t, inside_closed_gripper=False, closed_overlap_fraction=.1)
        for t in observation.targets[1:])))
    assert observe_near_cargo(observation).present_classes == {G, B}
    assert observe_near_cargo(replace(observation, orange_min_closed_overlap_fraction=.05)).present_classes == {G, O, B}


@pytest.mark.parametrize('kind', [O, B])
@pytest.mark.parametrize('overlap,adjust', [(.001178, False), (.0067658392329061744, False),
                                         (.04999, False), (.05, True), (.25, True)])
def test_tip_partition_cannot_turn_outside_sliver_into_half_clamp(kind, overlap, adjust):
    observation = near(900, (G, kind))
    observation = replace(observation, targets=(observation.targets[0], replace(observation.targets[1],
        inside_closed_gripper=False, closed_overlap_fraction=overlap,
        half_clamped=True, instances_resolved=True, quality=('roi_clipped',),
        tip_front_fraction=.5, tip_rear_fraction=.5)))
    assert has_usable_blue_half(observation) is (kind is B and adjust)
    assert half_clamped_adjustment(observation, first_delivery=True, capacity=3) == (-.06 if adjust else None)


@pytest.mark.parametrize('value', [0, 1, True, -.1])
def test_profile_rejects_invalid_orange_overlap(value, tmp_path):
    data = yaml.safe_load(PROFILE.read_text())
    data['orange_min_closed_overlap_fraction'] = value
    path = tmp_path / 'near.yaml'
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='orange_min_closed_overlap_fraction'):
        load_near_camera_detector_config(path)


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize('outside_kind', [O, B])
def test_first_delivery_keeps_moving_past_flickering_slivers_until_actual_intrusion(
    poll_ms, delay_ms, period_ms, outside_kind,
):
    flow = closed_transport()
    flow._transport_count = 0
    flow._greedy_active = False
    # A pre-close illegal observation must not interrupt this closure.
    old = near(600, (G, outside_kind), capture_ms=450)
    flow.step(600_000_000, perception=None, near_observation=old,
        heading_rad=0., cumulative_distance_m=0.)
    assert flow.state is not MatchState.MISGRASP_OPEN
    latest = None
    next_frame_ms = 700 + delay_ms
    frames = 0
    moved = False
    for ms in range(700, 2600, poll_ms):
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000))
        if ms >= next_frame_ms:
            latest = near(ms, (G, outside_kind), capture_ms=ms-delay_ms)
            latest = replace(latest, targets=(latest.targets[0], replace(latest.targets[1],
                inside_closed_gripper=False, closed_overlap_fraction=.001178 if frames % 2 else .008478,
                half_clamped=True, instances_resolved=True, quality=('roi_clipped',))))
            if frames % 2:
                outside = near(ms, (O, B), inside=False, enclosed=False, capture_ms=ms-delay_ms)
                latest = replace(latest, targets=latest.targets + outside.targets)
            frames += 1
            next_frame_ms += period_ms
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=0.,
            left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
        assert decision.state not in {MatchState.MISGRASP_OPEN, MatchState.NEAR_CARGO_ADJUST}
        if latest is not None:
            moved |= bool(decision.linear_velocity_m_s or decision.angular_velocity_rad_s)
    assert moved and frames >= 3
    intrusion = near(2600, (G, outside_kind), capture_ms=2600-delay_ms)
    decision = flow.step(2_600_000_000, perception=None, near_observation=intrusion,
        heading_rad=0., cumulative_distance_m=0.,
        left_speed_feedback_m_s=0., right_speed_feedback_m_s=0.)
    assert decision.state is MatchState.MISGRASP_OPEN
    assert ('near_cargo_blue_danger' if outside_kind is B else 'near_cargo_injured_mixed_or_multiple') in decision.reason
