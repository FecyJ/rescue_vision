from __future__ import annotations

from dataclasses import replace

import pytest

from rescue_vision.motion.collision import CollisionDetector, CollisionRecoveryConfig
from rescue_vision.motion.protocol import SensorFlags
from test_gripper_width_sequence import motion_sample


def feed(detector, ms, *, command=(.4, .4), measured=(.4, .4), enabled=True, **changes):
    return detector.observe(replace(motion_sample(ms * 1_000_000), **changes),
        commanded_speeds_m_s=command, measured_speeds_m_s=measured, enabled=enabled)


@pytest.mark.parametrize("measured", [(0.0, 0.0), (.4, -.105), (.03, .4)])
def test_sustained_disagreement_catches_creep_reverse_and_single_wheel(measured):
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 401, 10):
        assert feed(detector, ms) is None
    events = [event for ms in range(410, 601, 10)
              if (event := feed(detector, ms, measured=measured)) is not None]
    assert events
    assert events[0].timestamp_ns <= 530_000_000
    assert events[0].deficit_m >= .015


def test_startup_braking_direction_change_and_short_impact_do_not_trigger():
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 151, 10):
        assert feed(detector, ms, measured=(0., 0.)) is None
    for ms in range(160, 501, 10):
        assert feed(detector, ms) is None
    for ms in range(510, 591, 10):
        assert feed(detector, ms, measured=(0., 0.)) is None
    assert feed(detector, 600) is None
    for ms in range(610, 711, 10):
        assert feed(detector, ms, command=(-.4, -.4), measured=(.2, .2)) is None
    for ms in range(720, 1001, 10):
        assert feed(detector, ms, command=(0., 0.)) is None


@pytest.mark.parametrize("fault", ["invalid", "overrun", "duplicate", "gap", "host_gap"])
def test_bad_telemetry_breaks_collision_confirmation(fault):
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 221, 10):
        assert feed(detector, ms, measured=(0., 0.)) is None
    changes = {}
    ms = 230
    if fault == "invalid":
        changes["sensor_flags"] = SensorFlags.IMU_VALID
    elif fault == "overrun":
        changes["sensor_flags"] = motion_sample(0).sensor_flags | SensorFlags.SAMPLE_OVERRUN
    elif fault == "duplicate":
        changes["sample_timestamp_us"] = 220_000
    elif fault == "gap":
        ms = 500
    else:
        changes["received_timestamp_ns"] = 500_000_000
    assert feed(detector, ms, measured=(0., 0.), **changes) is None
    assert feed(detector, ms + 10, measured=(0., 0.)) is None


def test_d2_exemption_clears_pending_evidence_and_rearms_afterward():
    detector = CollisionDetector(CollisionRecoveryConfig(), max_sample_gap_s=.16)
    for ms in range(0, 221, 10):
        assert feed(detector, ms, measured=(0., 0.)) is None
    for ms in range(230, 1501, 10):
        assert feed(detector, ms, measured=(0., 0.), enabled=False) is None
    events = [event for ms in range(1510, 1901, 10)
              if (event := feed(detector, ms, measured=(0., 0.))) is not None]
    assert events and events[0].timestamp_ns >= 1770_000_000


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
    {"min_command_speed_m_s": True}])
def test_collision_config_rejects_invalid_values(values):
    with pytest.raises(ValueError, match="collision_recovery"):
        CollisionRecoveryConfig(**values)


def test_collision_yaml_loads_defaults_overrides_and_rejects_unknown_keys(tmp_path):
    from pathlib import Path
    import yaml
    from rescue_vision.config import load_runtime_config

    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text())
    assert load_runtime_config("configs/runtime.match.yaml").match.collision_recovery.enabled
    raw["match"]["collision_recovery"] = {"retreat_distance_m": .12, "enabled": False}
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_runtime_config(path)
    assert config.build_match_sequence().config.collision_recovery.retreat_distance_m == .12
    assert not config.match.collision_recovery.enabled
    raw["match"]["collision_recovery"]["typo"] = .2
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="Unknown keys in match.collision_recovery"):
        load_runtime_config(path)
