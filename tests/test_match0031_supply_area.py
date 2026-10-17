"""Green/black cargo uses occupied area, including merged/irregular silhouettes."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.app.near_gripper import (
    closure_ready, half_clamped_adjustment, legal_observed_cargo,
    near_cargo_violation, observe_near_cargo,
)
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from test_closed_supply_recovery import confirmed_supplies
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, K, O, near


def area_observation(now_ms, kind, ratio, capture_ms=None):
    observation = near(now_ms, (kind,), capture_ms=capture_ms)
    single = observation.single_supply_area_px[0 if kind is G else 1]
    return replace(observation, targets=(replace(observation.targets[0],
        visible_area_px=single * ratio, instances_resolved=False,
        quality=("roi_clipped", "unresolved_contact", "occluded_or_irregular")),))


def configured_profile(tmp_path, **values):
    raw = yaml.safe_load(Path("configs/near_camera.white_board.yaml").read_text())
    raw.update(values)
    profile = tmp_path / "near.yaml"
    profile.write_text(yaml.safe_dump(raw))
    return load_near_camera_detector_config(profile)


@pytest.mark.parametrize("kind", [G, K])
@pytest.mark.parametrize("ratio,count", [
    (0., 0), (.60, 0), (.79999, 0), (.80, 1), (1., 1),
    (1.20, 1), (1.79999, 1), (1.80, 2), (2., 2),
    (2.79999, 2), (2.80, 3), (3.79999, 3), (3.80, 4), (4.80, 5),
])
def test_reference_area_remainders_round_up_at_eighty_percent(kind, ratio, count):
    observation = area_observation(700, kind, ratio)
    cargo = observe_near_cargo(observation)
    assert cargo.classes == (kind,) * count
    assert cargo.count_resolved is bool(count)
    assert legal_observed_cargo(observation, first_delivery=False, capacity=3) == (
        (kind,) * count if count <= 3 else ())
    violation = near_cargo_violation(cargo, first_delivery=False, capacity=3)
    assert violation == (f"near_cargo_capacity_exceeded:{count}>3" if count > 3 else None)
    assert closure_ready(observation, (kind,) * max(count, 1)) is (count > 0)
    assert not closure_ready(observation, (kind,) * (count + 1))


@pytest.mark.parametrize("kind", [G, K])
def test_count_uses_enclosed_area_even_when_most_of_contour_is_outside(kind):
    observation = area_observation(700, kind, 4.)
    observation = replace(observation, targets=(replace(observation.targets[0],
        inside_closed_gripper=False, closed_overlap_fraction=.4),))
    cargo = observe_near_cargo(observation)
    assert cargo.supply_area_ratios[0 if kind is G else 1] == pytest.approx(1.6)
    assert cargo.classes == (kind,)
    assert cargo.count_resolved
    assert not closure_ready(observation, (kind, kind))  # Entry retains its 80% geometric condition.


def test_yaml_round_up_fraction_is_published_and_drives_count(tmp_path):
    config = configured_profile(tmp_path, supply_count_round_up_fraction=.7,
                                green_single_area_px=25000.)
    image = np.full((616, 820, 3), 245, np.uint8)
    image[310:460, 350:500] = (0, 245, 0)
    observation = NearCameraDetector(config).detect(CameraFrame(1, 100, image))
    assert observation.supply_count_round_up_fraction == .7
    assert observation.single_supply_area_px == (25000., config.black_single_area_px)
    cargo = observe_near_cargo(observation)
    assert cargo.classes == (G,)
    assert cargo.supply_area_ratios[0] == pytest.approx(sum(
        t.visible_area_px * t.closed_overlap_fraction for t in observation.targets) / 25000.)
    evidence = replace(area_observation(700, G, 1.75), supply_count_round_up_fraction=.8)
    assert observe_near_cargo(evidence).classes == (G,)
    assert observe_near_cargo(replace(evidence, supply_count_round_up_fraction=.7)).classes == (G, G)


@pytest.mark.parametrize("value", [0., -1., 1., float("nan"), float("inf"), True, "0.6"])
def test_yaml_step_rejects_invalid_values(tmp_path, value):
    with pytest.raises(ValueError, match="supply_count_round_up_fraction"):
        configured_profile(tmp_path, supply_count_round_up_fraction=value)


def test_custom_profiles_require_round_up_fraction_and_reject_old_step(tmp_path):
    raw = yaml.safe_load(Path("configs/near_camera.white_board.yaml").read_text())
    assert raw["supply_count_round_up_fraction"] == .8
    del raw["supply_count_round_up_fraction"]
    profile = tmp_path / "near.yaml"
    profile.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="supply_count_round_up_fraction"):
        load_near_camera_detector_config(profile)
    with pytest.raises(ValueError, match="green_two_to_three_area_ratio_threshold"):
        configured_profile(tmp_path, green_two_to_three_area_ratio_threshold=2.5)
    with pytest.raises(ValueError, match="supply_count_area_step_ratio"):
        configured_profile(tmp_path, supply_count_area_step_ratio=.6)


@pytest.mark.parametrize("kind", [G, K])
@pytest.mark.parametrize("ratio,count", [(.60001, 1), (1.20001, 2), (1.80001, 3), (2.40001, 4)])
def test_resolved_half_clamp_counts_one_regardless_visible_area(kind, ratio, count):
    observation = area_observation(900, kind, ratio)
    observation = replace(observation, targets=(replace(observation.targets[0],
        half_clamped=True, inside_closed_gripper=False, closed_overlap_fraction=.1,
        instances_resolved=True, quality=()),))
    assert observe_near_cargo(observation).classes == ()
    assert half_clamped_adjustment(observation, first_delivery=False, capacity=3) == (
        .03)


def test_half_prediction_does_not_duplicate_a_partly_enclosed_large_contour():
    observation = area_observation(900, G, 2.8)
    observation = replace(observation, targets=(replace(observation.targets[0],
        half_clamped=True, inside_closed_gripper=False, closed_overlap_fraction=.5,
        instances_resolved=True, quality=()),))
    assert observe_near_cargo(observation).classes == (G,)
    # A resolved half-clamp is one instance; occupied area must not duplicate it.
    assert half_clamped_adjustment(observation, first_delivery=False, capacity=2) == .03
    assert half_clamped_adjustment(observation, first_delivery=False, capacity=1) == .03


@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5, 300, 250), (10, 600, 400)])
@pytest.mark.parametrize("classes,ratio", [((G,), .9), ((G, G, K), 1.5), ((G, G, G), 2.1)])
def test_delayed_merged_and_irregular_area_keeps_transport_moving(
    poll_ms, delay_ms, period_ms, classes, ratio,
):
    flow = confirmed_supplies(classes)
    flow._greedy_active = False
    if len(classes) == 1:
        flow._transport_count = 0
    latest = flow._latest_near_observation
    distance = speed = 0.
    moved = False
    frames_seen = 0
    uncertain_seen = False
    for ms in range(700, 2800, poll_ms):
        distance += speed * poll_ms / 1000
        if ms % 10 == 0:
            flow.observe_grasp_motion(motion_sample(ms * 1_000_000,
                count=10000 + round(distance * 10000)))
        if ms >= 700 + delay_ms and (ms - 700 - delay_ms) % period_ms == 0:
            latest = area_observation(ms, G, ratio, ms - delay_ms)
            if K in classes:
                latest = replace(latest, targets=latest.targets + near(ms, (K,),
                    capture_ms=ms - delay_ms).targets)
            if ms // period_ms % 2:
                latest = replace(latest, targets=latest.targets + near(ms, (O, B),
                    inside=False, enclosed=False, capture_ms=ms - delay_ms).targets)
            frames_seen += 1
        decision = flow.step(ms * 1_000_000, perception=None, near_observation=latest,
            heading_rad=0., cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed, right_speed_feedback_m_s=speed)
        assert decision.state in {MatchState.TRANSPORT_ALIGN_RED_ZONE, MatchState.TRANSPORT_FORWARD}
        assert decision.gripper_posture is GripperPosture.CLOSED
        assert flow._transport_target_classes == classes
        uncertain_seen |= flow._near_cargo_count_uncertain
        speed = decision.linear_velocity_m_s
        moved |= frames_seen > 0 and bool(speed or decision.angular_velocity_rad_s)
    assert frames_seen >= 3 and moved
    assert uncertain_seen is (len(classes) > 1)
    diagnostic = flow.near_cargo_diagnostic(2800_000_000)
    assert "supply_count_method=resolved_instances_then_unresolved_area" in diagnostic
    assert "supply_count_round_up_fraction=0.8" in diagnostic


@pytest.mark.parametrize("classes,reason", [((G, G), "first_delivery"), ((K,), "first_delivery"),
    ((O, G), "injured"), ((B, G), "blue_danger"), ((G, G, G, G), "capacity")])
def test_area_counts_retain_first_delivery_mixed_and_danger_rules(classes, reason):
    cargo = observe_near_cargo(near(700, classes))
    assert reason in near_cargo_violation(cargo, first_delivery=True, capacity=3)


@pytest.mark.parametrize('area,count', [
    (0.,0), (7999.,0), (8000.,1), (10000.,1), (17999.,1), (18000.,2),
    (20000.,2), (27999.,2), (28000.,3), (30000.,3), (37999.,3), (38000.,4),
])
def test_black_ten_thousand_pixel_reference_uses_requested_boundaries(area,count):
    evidence=replace(area_observation(700,K,0.),single_supply_area_px=(52500.,10000.))
    evidence=replace(evidence,targets=(replace(evidence.targets[0],visible_area_px=area),))
    assert observe_near_cargo(evidence).classes==(K,)*count


@pytest.mark.parametrize('kind',[G,K])
@pytest.mark.parametrize('n',[0,1,2,3])
def test_immediately_below_exact_round_up_boundary_stays_in_lower_count(kind,n):
    observation=area_observation(700,kind,0.)
    single=observation.single_supply_area_px[0 if kind is G else 1]
    threshold=(n+.8)*single
    for area,expected in [(np.nextafter(threshold,-np.inf),n),(threshold,n+1),
                          (np.nextafter(threshold,np.inf),n+1)]:
        evidence=replace(observation,targets=(replace(observation.targets[0],visible_area_px=area),))
        assert observe_near_cargo(evidence).classes==(kind,)*expected
