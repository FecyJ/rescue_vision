from __future__ import annotations

from dataclasses import replace
import math

import pytest

from rescue_vision.app.match import GripperPosture, MatchState
from rescue_vision.geometry.types import GroundPoint
from rescue_vision.perception import TargetClass
from rescue_vision.world import TeamColor
from test_match import snapshot
from test_match_near_field import _sequence
from test_near_field_grasp import target
from test_near_gripper_control import near

G, K = TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE


def loaded_route(classes=(G,), *, scan_attempted=True):
    flow = _sequence(transports=1, max_observation_age_ms=1200)
    flow.config = replace(flow.config, green_max_age_ms=1200,spin_angle_rad=1.5*math.pi)
    flow._started = True
    flow._latest_heading_rad = 0.0
    flow._transport_target_classes = classes
    flow._latest_near_observation = near(0, classes)
    flow._start_safe_zone_transport(0, transport_opened=False,
        posture=GripperPosture.CLOSED,
        reason='test_loaded_route')
    flow._greedy_scan_attempted = scan_attempted
    return flow


@pytest.mark.parametrize('own_color', [TeamColor.RED, TeamColor.BLUE])
def test_both_safe_zones_and_deliveries_exhaust_stock_without_id_double_count(own_color):
    flow = loaded_route()
    flow._team_color = own_color
    own_y = 1350 if own_color is TeamColor.RED else -1350
    flow._record_pose_history(0, 0.0, 0.0)
    objects = tuple(replace(target(i+1).observation,ground_point=GroundPoint(-210+i*60,own_y))
                    for i in range(7)) + tuple(replace(target(20+i,cls=K).observation,
                        ground_point=GroundPoint(-90+i*60,-own_y)) for i in range(4))
    flow._observe_safe_supply_inventory(snapshot(1,0,*objects))
    flow._delivered_supply_counts.update((G,)*7)
    assert flow.preview_remaining_target_counts[G] == flow.preview_remaining_target_counts[K] == 0
    assert flow._can_greedy_pickup()
    # Repeated observations and tracker renumbering don't add zone stock.
    flow._observe_safe_supply_inventory(snapshot(2,0,*objects))
    assert flow._safe_supply_counts[own_color][G] == 7
    flow._observe_safe_supply_inventory(snapshot(3,0))
    assert flow.preview_remaining_target_counts[G] == flow.preview_remaining_target_counts[K] == 0
    flow._greedy_scan_attempted=False
    assert flow._begin_greedy_scan(10_000_000).state is MatchState.TRANSPORT_GREEDY_SCAN
    assert flow.preview_remaining_target_counts[G] == flow.preview_remaining_target_counts[K] == 0
