from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.motion.collision import CollisionDetector, CollisionRecoveryConfig
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample


def feed(detector, ms, *, command=(.4, .4), target=None, measured=(.4, .4), enabled=True, **changes):
    return detector.observe(replace(motion_sample(ms * 1_000_000), **changes),
        commanded_speeds_m_s=command, target_speeds_m_s=command if target is None else target,
        measured_speeds_m_s=measured, enabled=enabled)


@pytest.mark.parametrize("measured", [(0.0, 0.0), (.4, -.105), (.03, .4)])
def test_sustained_disagreement_catches_creep_reverse_and_single_wheel(measured):
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 601, 10):
        assert feed(detector, ms) is None
    events = [event for ms in range(610, 801, 10)
              if (event := feed(detector, ms, measured=measured)) is not None]
    assert events
    assert events[0].timestamp_ns <= 740_000_000
    assert events[0].deficit_m >= .015


def test_startup_braking_direction_change_and_short_impact_do_not_trigger():
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 351, 10):
        assert feed(detector, ms, measured=(0., 0.)) is None
    for ms in range(360, 701, 10):
        assert feed(detector, ms) is None
    for ms in range(710, 791, 10):
        assert feed(detector, ms, measured=(0., 0.)) is None
    assert feed(detector, 800) is None
    for ms in range(810, 1161, 10):
        assert feed(detector, ms, command=(-.4, -.4), measured=(.2, .2)) is None
    for ms in range(1170, 1501, 10):
        assert feed(detector, ms, command=(0., 0.)) is None


@pytest.mark.parametrize("fault", ["invalid", "overrun", "duplicate", "gap", "host_gap"])
def test_bad_telemetry_breaks_collision_confirmation(fault):
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 471, 10):
        assert feed(detector, ms, measured=(0., 0.)) is None
    changes = {}
    ms = 480
    if fault == "invalid":
        changes["sensor_flags"] = SensorFlags.IMU_VALID
    elif fault == "overrun":
        changes["sensor_flags"] = motion_sample(0).sensor_flags | SensorFlags.SAMPLE_OVERRUN
    elif fault == "duplicate":
        changes["sample_timestamp_us"] = 470_000
    elif fault == "gap":
        ms = 800
    else:
        changes["received_timestamp_ns"] = 800_000_000
    assert feed(detector, ms, measured=(0., 0.), **changes) is None
    assert feed(detector, ms + 10, measured=(0., 0.)) is None


def test_d2_exemption_clears_pending_evidence_and_rearms_afterward():
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 471, 10):
        assert feed(detector, ms, measured=(0., 0.)) is None
    for ms in range(480, 1501, 10):
        assert feed(detector, ms, measured=(0., 0.), enabled=False) is None
    events = [event for ms in range(1510, 2201, 10)
              if (event := feed(detector, ms, measured=(0., 0.))) is not None]
    assert events and events[0].timestamp_ns >= 2020_000_000


def test_batched_old_samples_do_not_compress_real_confirmation_time():
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 401, 10):
        assert feed(detector, ms) is None
    for ms in range(410, 601, 10):
        assert feed(detector, ms, measured=(0., 0.), received_timestamp_ns=410_000_000) is None


@pytest.mark.parametrize("lag_ms", [70, 50, 50, 90, 40, 50],
    ids=["log148", "log2294", "log4549", "log6299", "log9049", "log10840"])
@pytest.mark.parametrize("already_moving", [False, True])
def test_logged_short_response_lags_never_trigger_without_d2_exemption(lag_ms, already_moving):
    # Six short low-feedback intervals in the 21:08 D2 telemetry. Exercise
    # both startup grace and a brief slowdown after stable travel, with the
    # detector enabled throughout; phase exemption must not be the only filter.
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    begin_ms = 500 if already_moving else 0
    for ms in range(0, 1001, 10):
        measured = (0., 0.) if begin_ms <= ms <= begin_ms + lag_ms else (.4, .4)
        assert feed(detector, ms, measured=measured, enabled=True) is None


@pytest.mark.parametrize("values", [{"enabled": "false"}, {"retreat_distance_m": 0},
    {"max_feedback_ratio": 1}, {"confirmation_time_s": float("nan")},
    {"min_command_speed_m_s": True}, {"command_change_speed_m_s": 0}])
def test_collision_config_rejects_invalid_values(values):
    with pytest.raises(ValueError, match="collision_recovery"):
        CollisionRecoveryConfig(**values)


def test_collision_yaml_loads_defaults_overrides_and_rejects_unknown_keys(tmp_path):
    from pathlib import Path
    import yaml
    from rescue_vision.config import load_runtime_config

    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    assert load_runtime_config("configs/runtime.match.yaml").match.collision_recovery.enabled
    raw["match"]["collision_recovery"] = {"retreat_distance_m": .12, "enabled": False,
                                          "command_change_speed_m_s": .1}
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    assert config.build_match_sequence().config.collision_recovery.retreat_distance_m == .12
    assert not config.match.collision_recovery.enabled
    assert config.match.collision_recovery.command_change_speed_m_s == .1
    raw["match"]["collision_recovery"]["typo"] = .2
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="Unknown keys in match.collision_recovery"):
        load_runtime_config(path)


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_brake_then_same_direction_restart_waits_for_motor_response(poll_ms):
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 601, poll_ms):
        assert feed(detector, ms) is None
    # An intentional stop can coexist with a still-positive sent ramp.
    for ms in range(600 + poll_ms, 801, poll_ms):
        assert feed(detector, ms, command=(.2, .2), target=(0., 0.), measured=(.4, .4)) is None
    # Reacceleration is requested before the old brake's encoder tail ends.
    for ms in range(800 + poll_ms, 1151, poll_ms):
        assert feed(detector, ms, measured=(0., 0.)) is None
    for ms in range(1150 + poll_ms, 1501, poll_ms):
        assert feed(detector, ms) is None


@pytest.mark.parametrize("poll_ms", [5, 10])
def test_steady_drive_collision_is_still_detected_despite_small_steering_changes(poll_ms):
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 601, poll_ms):
        assert feed(detector, ms) is None
    event = None
    for ms in range(600 + poll_ms, 761, poll_ms):
        speed = .42 if (ms // 40) % 2 else .38
        event = feed(detector, ms, command=(speed, .4), measured=(0., .4))
        if event is not None:
            break
    assert event is not None and event.wheel == "left"
    assert event.timestamp_ns <= 740_000_000


def test_persistent_block_after_a_changed_target_still_triggers_in_bounded_time():
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 601, 10):
        assert feed(detector, ms) is None
    events = [event for ms in range(610, 1181, 10)
              if (event := feed(detector, ms, command=(.6, .6), measured=(0., 0.))) is not None]
    assert events
    assert 1120_000_000 <= events[0].timestamp_ns <= 1160_000_000
