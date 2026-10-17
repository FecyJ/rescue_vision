"""Category evidence and physical component counts survive face processing."""
from __future__ import annotations

from dataclasses import replace

import cv2
import pytest

from rescue_vision.app.near_gripper import closure_ready, near_cargo_violation, observe_near_cargo
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from test_near_camera_detection import blank, color
from test_near_gripper_control import B, G, O


def detect(image):
    profile = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    return NearCameraDetector(profile).detect(CameraFrame(1, 100, image))


@pytest.mark.parametrize('kind,hue', [(G, 55), (B, 105)])
def test_long_contact_group_keeps_kind_when_count_cannot_be_split(kind, hue):
    image = blank()
    for x in (250, 350, 450):
        cv2.rectangle(image, (x, 330), (x+100, 430), color(hue), -1)
    obs = detect(image)
    assert obs.present_classes == {kind}
    assert len(obs.targets) == 1 and not obs.targets[0].instances_resolved
    assert 'partial_shape' in obs.targets[0].quality
    cargo = observe_near_cargo(obs)
    assert kind in cargo.present_classes
    if kind is B:
        assert obs.danger_present
        assert near_cargo_violation(cargo, first_delivery=False, capacity=3) == 'near_cargo_blue_danger'


def test_outside_blue_is_visible_danger_without_becoming_clamped_cargo():
    image = blank()
    cv2.rectangle(image, (300, 40), (600, 140), color(105), -1)
    obs = detect(image)
    assert obs.danger_present and B in obs.present_classes
    assert B not in observe_near_cargo(obs).present_classes


def test_convex_double_orange_with_seam_does_not_confirm_single_injured():
    image = blank()
    cv2.rectangle(image, (300, 320), (400, 420), color(15), -1)
    cv2.rectangle(image, (400, 320), (500, 420), color(15, 230, 180), -1)
    obs = detect(image)
    assert obs.present_classes == {O}
    assert len(obs.targets) == 1 and not obs.targets[0].instances_resolved
    assert not observe_near_cargo(obs).count_resolved
    assert not closure_ready(obs, (O,))
    assert near_cargo_violation(observe_near_cargo(obs), first_delivery=False, capacity=3) is None


def test_notched_double_orange_with_real_seam_still_splits():
    image = blank()
    cv2.rectangle(image, (300, 300), (400, 400), color(15), -1)
    cv2.rectangle(image, (400, 330), (500, 430), color(15, 230, 180), -1)
    obs = detect(image)
    assert len(obs.targets) == 2
    assert all(t.instances_resolved for t in obs.targets)
    assert len({t.component_id for t in obs.targets}) == 1
    assert 'injured' in near_cargo_violation(observe_near_cargo(obs), first_delivery=False, capacity=3)


def test_narrow_orange_side_does_not_invent_second_injured():
    image = blank()
    cv2.rectangle(image, (325, 325), (475, 475), color(15), -1)
    cv2.rectangle(image, (475, 325), (490, 475), color(15, 230, 180), -1)
    obs = detect(image)
    assert len(obs.targets) == 1 and obs.targets[0].instances_resolved
    assert closure_ready(obs, (O,))


def test_two_separate_green_components_cannot_be_reduced_to_one_by_area():
    image = blank()
    cv2.rectangle(image, (250, 355), (390, 495), color(55), -1)
    cv2.rectangle(image, (410, 355), (550, 495), color(55), -1)
    obs = detect(image)
    assert len(obs.targets) == 2 and all(t.inside_closed_gripper for t in obs.targets)
    assert len({t.component_id for t in obs.targets}) == 2
    cargo = observe_near_cargo(obs)
    assert cargo.supply_area_ratios[0] < 1.2  # Area alone estimates one.
    assert cargo.classes == (G, G) and cargo.count_resolved
    assert not closure_ready(obs, (G, G, G))


def test_convex_green_surface_seam_does_not_claim_two_instances():
    image = blank()
    cv2.rectangle(image, (300, 320), (400, 420), color(55), -1)
    cv2.rectangle(image, (400, 320), (500, 420), color(55, 230, 180), -1)
    obs = detect(image)
    assert len(obs.targets) == 1 and not obs.targets[0].instances_resolved
    cargo = observe_near_cargo(obs)
    assert cargo.classes == ()  # Too small for the unresolved-group area estimate.
    assert cargo.present_classes == {G}
    assert sum(t.visible_area_px for t in obs.targets) == pytest.approx(20000., rel=.02)


def test_uncertain_green_fragments_do_not_raise_instance_count():
    image = blank()
    cv2.rectangle(image, (250, 355), (390, 495), color(55), -1)
    cv2.rectangle(image, (410, 355), (550, 495), color(55), -1)
    obs = detect(image)
    obs = replace(obs, targets=tuple(replace(t, instances_resolved=False, quality=('occluded_or_irregular',)) for t in obs.targets))
    assert observe_near_cargo(obs).classes == (G,)


def test_small_split_parts_keep_original_class_evidence():
    image = blank()
    cv2.rectangle(image, (380, 380), (400, 405), color(55), -1)
    cv2.rectangle(image, (400, 380), (420, 405), color(55, 230, 180), -1)
    obs = detect(image)
    assert obs.present_classes == {G}
    assert len(obs.targets) == 1 and not obs.targets[0].instances_resolved


@pytest.mark.parametrize('hue', [55, 15, 105])
def test_black_filter_changes_do_not_change_chromatic_evidence(hue):
    profile = load_near_camera_detector_config('configs/near_camera.white_board.yaml')
    image = blank()
    cv2.rectangle(image, (325, 325), (475, 475), color(hue), -1)
    frame = CameraFrame(1, 100, image)
    before = NearCameraDetector(profile).detect(frame)
    changed = replace(profile, black_strong_max_value=5, black_min_triangle_fill=.95,
                      black_weak_min_triangle_fill=.99)
    after = NearCameraDetector(changed, empty_reference=CameraFrame(0, 0, blank())).detect(frame)
    assert before.targets == after.targets
    assert before.present_classes == after.present_classes
    assert before.danger_present == after.danger_present
