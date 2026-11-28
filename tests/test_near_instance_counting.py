"""1017 regressions: one count authority, area only for unresolved remainder."""
from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.app.near_gripper import half_clamped_adjustment, observe_near_cargo
from test_near_gripper_control import G, K, near


@pytest.mark.parametrize('kind', [G, K])
@pytest.mark.parametrize('ratio', [.05, .5, 2.5])
def test_two_resolved_objects_count_two_regardless_area_or_source_component(kind, ratio):
    obs = near(700, (kind, kind))
    ref = obs.single_supply_area_px[0 if kind is G else 1]
    obs = replace(obs, targets=tuple(replace(t, visible_area_px=ref*ratio,
        inside_closed_gripper=True, component_id=1) for t in obs.targets))
    cargo = observe_near_cargo(obs)
    assert cargo.classes == (kind, kind)
    assert cargo.count_resolved


@pytest.mark.parametrize('kind', [G, K])
def test_resolved_object_plus_unresolved_group_uses_area_only_for_group(kind):
    obs = near(700, (kind, kind))
    ref = obs.single_supply_area_px[0 if kind is G else 1]
    known, group = obs.targets
    obs = replace(obs, targets=(replace(known, visible_area_px=ref*4),
        replace(group, visible_area_px=ref*1.8, instances_resolved=False,
                quality=('unresolved_contact',))))
    assert observe_near_cargo(obs).classes == (kind, kind, kind)


@pytest.mark.parametrize('kind', [G, K])
def test_tiny_partial_overlap_preserves_kind_without_counting_whole_object(kind):
    obs = near(700, (kind,))
    obs = replace(obs, targets=(replace(obs.targets[0], inside_closed_gripper=False,
        closed_overlap_fraction=.01),))
    cargo = observe_near_cargo(obs)
    assert cargo.present_classes == {kind}
    assert cargo.classes == () and not cargo.count_resolved


def test_resolved_supply_half_does_not_trigger_a_stroke_before_or_after_first_delivery():
    obs = near(700, (G, G))
    obs = replace(obs, targets=tuple(replace(t, visible_area_px=100., half_clamped=True,
        inside_closed_gripper=False, closed_overlap_fraction=.01) for t in obs.targets))
    assert half_clamped_adjustment(obs, first_delivery=False, capacity=3) is None
    assert half_clamped_adjustment(obs, first_delivery=True, capacity=3) is None
