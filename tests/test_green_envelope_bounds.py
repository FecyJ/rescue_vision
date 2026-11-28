"""单绿的 K0 物理窗口不得被邻块色掩码扩大。"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from rescue_vision.app.near_field_grasp import NearFieldGraspPolicy, GraspTargetTracker
from rescue_vision.app.gripper_width_sequence import GraspPreparationSession, GripperWidthPickupState
from rescue_vision.config import load_runtime_config
from rescue_vision.geometry.ground_projector import GroundProjector
from rescue_vision.geometry.types import GroundPoint, UndistortedPixel
from rescue_vision.perception.color_segmentation import segment_bgr_roi_colors
from rescue_vision.perception.gripper_width import measure_target_envelope
from rescue_vision.perception.types import UndistortedBoundingBox
from rescue_vision.tracking import TrackingConfig
from test_near_field_grasp import BLUE, GREEN, BLACK, ORANGE, target, selector, projector
from test_gripper_width_sequence import motion_sample, sequence, snapshot_at


def _logged_pair(timestamp_ns=0, frame=0):
    # 2201 日志附近保存帧 373 的 K0 和原始 HSV 包络；不依赖本地实拍资产。
    seed = target(1, x=215.4364, y=12.5394, timestamp=timestamp_ns, frame=frame)
    seed = replace(seed, envelope=replace(seed.envelope, corners=(
        GroundPoint(204.3338, -18.9728), GroundPoint(335.2884, -18.9728),
        GroundPoint(335.2884, 57.4295), GroundPoint(204.3338, 57.4295),
    )))
    return seed, target(2, x=246.8971, y=54.4094, timestamp=timestamp_ns, frame=frame)


@pytest.mark.parametrize('background', [(255,255,255), (0,128,255), (0,0,0)])
def test_green_width_cap_is_independent_of_background_color(background):
    image = np.full((100,100,3), background, dtype=np.uint8)
    image[30:75,45:76] = (0,255,0)
    image[10:70,10:31] = (0,255,0)  # 邻块混入同一 bbox 的左侧。
    box = UndistortedBoundingBox(10,10,90,90)
    classifier = load_runtime_config("configs/runtime.match.yaml").perception.color_classifier
    segmentation = segment_bgr_roi_colors(image,box,classifier,target_class=GREEN)
    proj = GroundProjector(np.array([[0,1,100],[-1,0,50],[0,0,1]],dtype=float))
    original = target()
    observation = replace(original.observation, image_size=(100,100), box=box,
                          color_segmentation=segmentation, k0=UndistortedPixel(60,65),
                          ground_point=GroundPoint(375,-10))
    envelope = measure_target_envelope(observation,proj)
    assert envelope is not None
    assert min(p.y for p in envelope.corners) == pytest.approx(-25.5)  # 明确右边界保留。
    assert max(p.y for p in envelope.corners) == pytest.approx(22)  # K0+32，而非邻块极值。
    assert envelope.center == observation.ground_point


def test_logged_front_green_has_a_legal_single_plan_and_keeps_neighbor_evidence():
    planner = selector(corridor_lateral_margin_mm=1)
    policy = NearFieldGraspPolicy(frozenset((GREEN,)),1)
    seed, neighbor = _logged_pair()
    result = planner.select((seed,neighbor),locked_ids=(seed.track_id,),policy=policy)
    assert result.plan is not None
    assert result.plan.member_ids == (seed.track_id,)
    geometry = planner.candidate_geometry(seed,policy=policy)
    assert geometry.opening_width_mm == pytest.approx(67.5122)
    assert geometry.alignment_angle_rad == 0
    assert planner.recheck(result.plan,(seed,neighbor),progress_mm=0,policy=policy) is None
    # 危险进入修正后的真实走廊仍拒绝；旁边物块并未从场景中删除。
    danger = target(3,x=170,y=20,cls=BLUE)
    blocked = planner.select((seed,neighbor,danger),locked_ids=(seed.track_id,),policy=policy)
    assert blocked.plan is None
    assert 'blocked_target:3:blue_danger' in blocked.rejections


@pytest.mark.parametrize('angle', [-.8,0,.8])
def test_reheading_caps_each_green_around_its_transformed_k0(angle):
    planner = selector()
    seed, _ = _logged_pair()
    points = planner._rotated_member_points((seed,),angle)
    from rescue_vision.app.near_field_grasp import _rotate
    center = _rotate(seed.envelope.center,-angle)
    assert all(center.y-32 <= p.y <= center.y+32 for p in points)
    assert max(p.y for p in points)-min(p.y for p in points) <= 64


def test_multi_green_group_uses_union_instead_of_capping_whole_group():
    planner = selector()
    members = (target(1,y=-40,width=100),target(2,y=40,width=100))
    geometry = planner._group_geometry(members,align=False)
    assert geometry.y0_mm == -72
    assert geometry.y1_mm == 72
    assert geometry.opening_width_mm == pytest.approx(148)


@pytest.mark.parametrize('cls',[BLACK,ORANGE])
def test_other_classes_keep_their_measured_width(cls):
    item = target(cls=cls,width=100)
    geometry = selector()._group_geometry((item,),align=False)
    assert geometry.opening_width_mm == pytest.approx(104)


@pytest.mark.parametrize('poll_ms,delay_ms,frame_interval_ms',[(5,300,250),(10,600,400)])
def test_slow_contaminated_scene_result_opens_without_another_frame(poll_ms,delay_ms,frame_interval_ms):
    planner = selector(confirmation_frames=1,corridor_lateral_margin_mm=1)
    session = GraspPreparationSession(
        GraspTargetTracker(TrackingConfig(1,80,.1,500,1,.1).build_tracker(),projector(),planner.config),
        planner,
    )
    policy = NearFieldGraspPolicy(frozenset((GREEN,)),1)
    pickup = sequence(max_observation_age_ms=1000)
    # 合成原图掩码经 tracker 进入实际准备器；另一个绿色在外侧闪烁。
    latest = None
    pending = []
    next_capture = 100
    opening = None
    for ms in range(0,1501,poll_ms):
        now = ms*1_000_000
        pickup.observe_motion(motion_sample(now))
        if ms == next_capture:
            frame = 1+(ms-100)//frame_interval_ms
            members = (target(1,x=215.4364,y=12.5394,width=100,timestamp=now,frame=frame),)
            if frame % 2:
                members += (target(2,x=246.8971,y=54.4094,timestamp=now,frame=frame),)
            prepared = session.update(snapshot_at(frame,now,members),locked_ids=None,policy=policy)
            pending.append((ms+delay_ms,replace(prepared,prepared_timestamp_ns=(ms+delay_ms)*1_000_000)))
            next_capture += frame_interval_ms
        if pending and pending[0][0] == ms:
            _,latest = pending.pop(0)
        decision = pickup.step(now,latest,cumulative_distance_m=0,heading_rad=0)
        if decision.state is GripperWidthPickupState.OPENING:
            opening = decision
            break
    assert opening is not None
    assert opening.timestamp_ns == (100+delay_ms)*1_000_000
    forward = pickup.step(opening.timestamp_ns+pickup.travel_ns,None,cumulative_distance_m=0,heading_rad=0)
    assert forward.linear_velocity_m_s > 0


def test_runtime_configuration_exposes_green_window():
    cfg = load_runtime_config('configs/runtime.match.yaml')
    assert cfg.near_field_grasp.green_max_half_width_mm == pytest.approx(math.hypot(65, 40) / 2)
    planner = selector(green_max_half_width_mm=25)
    seed,_ = _logged_pair()
    geometry = planner._group_geometry((seed,),align=False)
    assert geometry.y0_mm == pytest.approx(seed.envelope.center.y-25)
    assert geometry.y1_mm == pytest.approx(seed.envelope.center.y+25)


def test_independent_width_measurement_reprojects_capped_edge():
    from rescue_vision.perception.gripper_width import estimate_gripper_width
    from test_gripper_width import _observation
    mask = np.zeros((4,4),np.uint8)
    mask[0,0] = mask[3,3] = 255
    proj = GroundProjector(np.array([[1,0,0],[0,20,-430],[0,0,1]],dtype=float))
    measurement = estimate_gripper_width(_observation(mask=mask),proj)
    assert measurement is not None
    assert measurement.right_y_mm == -20
    assert measurement.left_y_mm == 32
    assert measurement.width_mm == 52
    assert measurement.opening_width_mm == 56
    assert proj.pixel_to_ground(measurement.left_edge_pixel).y == pytest.approx(32)


def test_opening_widens_narrow_green_and_requires_a_ground_anchor():
    item = target(width=20)
    planner = selector()
    geometry = planner._group_geometry((item,),align=False)
    assert geometry.y0_mm == pytest.approx(-math.hypot(20, 20))
    assert geometry.y1_mm == pytest.approx(math.hypot(20, 20))
    missing = replace(item.observation,ground_point=None)
    assert measure_target_envelope(missing,projector()) is None
