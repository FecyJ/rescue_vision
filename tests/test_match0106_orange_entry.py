"""A single-orange endpoint cannot close without actual stationary evidence."""
from __future__ import annotations

from rescue_vision.app.gripper_width_sequence import GripperWidthPickupState as State
from test_match0031_orange_entry import endpoint_pickup
from test_near_gripper_control import near


def test_initial_orange_entry_timeout_without_stop_evidence_rejects_closure():
    pickup, distance = endpoint_pickup()
    deadline = pickup._near_wait_deadline_ns
    decision = pickup.step(deadline, None, cumulative_distance_m=distance,
        near_observation=near(deadline // 1_000_000, (), capture_ms=100), heading_rad=0.)
    assert decision.state is State.ABORTED
    assert decision.reason == "near_cargo_failed_entry_stop_unconfirmed"
    assert pickup.result is None
