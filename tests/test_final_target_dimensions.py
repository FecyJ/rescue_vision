"""决赛二阶段尺寸在正式配置、实体模板、抓取与解团中的一致性。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from rescue_vision.app.breakup_planner import physical_radii
from rescue_vision.app.near_field_grasp import NearFieldGraspSelector
from rescue_vision.config import load_runtime_config
from rescue_vision.motion.gripper_kinematics import GripperKinematics
from rescue_vision.perception.target_ground_geometry import _target_model
from test_near_field_grasp import BLACK, GREEN, ORANGE, projector, target


@pytest.mark.parametrize("profile", ["runtime.match.yaml", "runtime.jetson.match.yaml"])
def test_final_profiles_use_official_contact_footprints(profile):
    config = load_runtime_config("configs/" + profile)
    shapes = config.perception.target_ground_geometry
    flow = config.build_match_sequence()
    assert flow._breakup_target_geometry is shapes
    assert flow._near_field_pickup.target_geometry is shapes

    green = _target_model(shapes.green_supply)
    assert np.ptp(green.vertices, axis=0) == pytest.approx((65, 40, 30))
    assert green.base_vertex_count == 4
    assert len(green.vertices) == 6
    assert np.all(green.vertices[4:, 0] == -32.5)
    assert physical_radii(shapes.green_supply) == pytest.approx((20, math.hypot(32.5, 20)))

    black = _target_model(shapes.black_core)
    assert np.ptp(black.vertices, axis=0) == pytest.approx((80, 80, 15))
    assert physical_radii(shapes.black_core) == (40, 40)

    orange = _target_model(shapes.orange_injured)
    assert orange.base_vertex_count == 6
    assert np.ptp(orange.vertices, axis=0) == pytest.approx((80, 65, 30))
    xy = orange.vertices[:6, :2]
    offsets = xy - xy.min(axis=0)
    assert offsets == pytest.approx(np.array([(0, 0), (80, 0), (80, 30), (30, 30), (30, 65), (0, 65)]))
    # Two rectangles, 80 × 30 and 30 × 35. K0 is their area-weighted centroid.
    cx = (80 * 30 * 40 + 30 * 35 * 15) / 3450
    cy = (80 * 30 * 15 + 30 * 35 * 47.5) / 3450
    assert xy[0] == pytest.approx((-cx, -cy))
    assert physical_radii(shapes.orange_injured) == pytest.approx((30 - cy, math.hypot(80 - cx, cy)))

    blue = _target_model(shapes.blue_danger)
    assert np.ptp(blue.vertices, axis=0) == pytest.approx((40, 40, 40))
    assert physical_radii(shapes.blue_danger) == pytest.approx((20, math.hypot(20, 20)))


def test_final_grasp_uses_disk_diameter_injured_span_and_diagonal_wedge():
    config = load_runtime_config("configs/runtime.match.yaml")
    shapes = config.perception.target_ground_geometry
    planner = NearFieldGraspSelector(
        config.near_field_grasp, projector(), GripperKinematics(),
        open_servo_angles_deg=(0, 180), closed_servo_angles_deg=(90, 90), target_geometry=shapes,
    )
    for cls, width, expected_span in (
        (BLACK, 24, 80),
        (ORANGE, 40, 2 * physical_radii(shapes.orange_injured)[1]),
        (GREEN, 80, math.hypot(65, 40)),
    ):
        points = planner._rotated_member_points((target(cls=cls, width=width),), 0.)
        assert max(p.y for p in points) - min(p.y for p in points) == pytest.approx(expected_span)
