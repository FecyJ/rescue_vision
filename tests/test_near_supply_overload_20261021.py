"""Real 1941/1324 cargo evidence: count known supplies separately from entry."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from rescue_vision.app.match import MatchState
from rescue_vision.app.near_gripper import closure_ready, observe_near_cargo, near_cargo_violation
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.config.near_camera_detection import load_near_camera_detector_config
from rescue_vision.perception.near_camera import NearCameraDetector
from test_actual_near_cargo import closed_transport
from test_gripper_width_sequence import motion_sample
from test_near_gripper_control import B, G, K, near


SCENES = {
    "four_green": (  # data/20261021_191822_002314_near/00001941_4391062125510.jpg
        (G, 55954.5, 0.8234607837938166, True, (), False),
        (G, 48934.0, 0.7956832493065258, True, ('roi_clipped',), False),
        (G, 50898.5, 1.0, True, ('roi_clipped',), True),
        (G, 53388.5, 0.8052977427977428, True, ('roi_clipped',), False),
    ),
    "three_green_black": (  # data/20261021_192802_955360_near/00001324_311780142849.jpg
        (G, 50987.0, 0.8942104549066734, True, (), False),
        (G, 54109.5, 0.9450453243839714, True, (), True),
        (G, 53036.0, 0.8340653795114292, True, ('roi_clipped',), False),
        (K, 1745.5, 0.5400219298245614, True, (), False),
        (K, 2317.5, 0.0, False, ('occluded_or_irregular',), False),
    ),
}


def measured_cargo(name, now_ms, capture_ms=None):
    config = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    base = near(now_ms, (G,), capture_ms=capture_ms)
    sample = base.targets[0]
    targets = tuple(replace(sample, appearance_class=kind, visible_area_px=area,
        closed_overlap_fraction=overlap, instances_resolved=resolved, quality=quality,
        inside_closed_gripper=entered,
        inside_supply_count_region=overlap >= config.supply_min_count_overlap_fraction)
        for kind, area, overlap, resolved, quality, entered in SCENES[name])
    return replace(base, targets=targets,
        single_supply_area_px=(config.green_single_area_px, config.black_single_area_px),
        supply_count_round_up_fraction=config.supply_count_round_up_fraction)


@pytest.mark.parametrize("name,expected", [("four_green", (G,G,G,G)), ("three_green_black", (G,G,G,K))])
def test_reviewed_four_object_loads_violate_capacity_without_full_entry(name, expected):
    obs = measured_cargo(name, 700)
    cargo = observe_near_cargo(obs)
    assert cargo.classes == expected
    assert near_cargo_violation(cargo, first_delivery=False, capacity=3) == "near_cargo_capacity_exceeded:4>3"
    assert any(not t.inside_closed_gripper and t.inside_supply_count_region for t in obs.targets)


def test_detector_publishes_count_occupancy_without_faking_ninety_percent_entry():
    config = load_near_camera_detector_config("configs/near_camera.white_board.yaml")
    image = np.full((616,820,3),245,np.uint8)
    cv2.rectangle(image,(350,180),(475,330),(0,245,0),-1)
    obs = NearCameraDetector(config).detect(CameraFrame(1,0,image))
    green = next(t for t in obs.targets if t.appearance_class is G)
    assert .80 < green.closed_overlap_fraction < .90
    assert green.inside_supply_count_region and not green.inside_closed_gripper
    assert observe_near_cargo(obs).classes == (G,)
    assert not closure_ready(obs,(G,),min_inside_fraction=.90)


@pytest.mark.parametrize("name", SCENES)
@pytest.mark.parametrize("poll_ms,delay_ms,period_ms", [(5,300,250),(10,600,400)])
def test_delayed_four_object_load_escapes_count_peak_and_starts_real_retreat(name,poll_ms,delay_ms,period_ms):
    flow = closed_transport()
    flow._transport_count = 1
    flow._greedy_active = False
    flow._transport_target_classes = (G,G,G)
    flow._supply_cargo_peak.retain((G,G,G))
    flow._near_cargo_last_reconciled_ns = 550_000_000
    flow._latest_near_observation = near(600,(G,G,G),capture_ms=550)
    latest = None
    speed = distance = 0.
    recovery_ms = None
    for ms in range(700,3500,poll_ms):
        distance += speed*poll_ms/1000
        if ms%10 == 0:
            flow.observe_grasp_motion(motion_sample(ms*1_000_000,count=10000+round(distance*10000)))
        if ms>=700+delay_ms and (ms-700-delay_ms)%period_ms == 0:
            latest = measured_cargo(name,ms,ms-delay_ms)
            if ms//period_ms%2:
                outside = near(ms,(B,),inside=False,enclosed=False,capture_ms=ms-delay_ms)
                latest = replace(latest,targets=latest.targets+outside.targets)
        decision = flow.step(ms*1_000_000,perception=None,near_observation=latest,
            heading_rad=0.,cumulative_distance_m=distance,
            left_speed_feedback_m_s=speed,right_speed_feedback_m_s=speed)
        if decision.state is MatchState.MISGRASP_OPEN:
            if recovery_ms is None:
                recovery_ms = ms
                assert "capacity_exceeded:4>3" in decision.reason
            if decision.linear_velocity_m_s < 0:
                assert ms < 700+delay_ms+1500
                return
        speed = decision.linear_velocity_m_s
    pytest.fail(f"No retreat after {name}: recovery_ms={recovery_ms},reason={decision.reason}")


@pytest.mark.parametrize("name", SCENES)
def test_old_pre_close_four_object_frame_does_not_trigger_recovery(name):
    flow = closed_transport()
    flow._greedy_active = False
    flow._latest_near_observation = measured_cargo(name,700,450)
    assert flow._near_cargo_conflict(700_000_000) is None


@pytest.mark.parametrize("name", SCENES)
def test_overload_evidence_marks_partial_counted_objects(name):
    from rescue_vision.app.misgrasp_recording import _involved_indices
    obs = measured_cargo(name,700)
    involved = _involved_indices(obs,"near_cargo_capacity_exceeded:4>3")
    assert all(i in involved for i,t in enumerate(obs.targets)
               if t.instances_resolved and t.inside_supply_count_region)
    assert any(not obs.targets[i].inside_closed_gripper for i in involved)
