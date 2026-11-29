from __future__ import annotations

from pathlib import Path

import yaml

from manual_tests import gripper_offsets


def test_calculator_prints_active_closed_angles_and_replaces_existing_offsets(tmp_path, monkeypatch, capsys):
    raw = yaml.safe_load(Path("configs/runtime.match.yaml").read_text(encoding="utf-8"))
    raw["motion"]["gripper"].update(left_offset_deg=2, right_offset_deg=-3)
    config_path = tmp_path / "match.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    before = config_path.read_bytes()
    inputs = iter(("90 80", "84.5，85", "bad", "181 82", "86,82", "q"))
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    assert gripper_offsets.main(["--config", str(config_path)]) == 0

    output = capsys.readouterr().out
    assert "当前闭爪目标角 左 88°，右 79°" in output
    assert "left_offset_deg: 4\n    right_offset_deg: -2" in output
    assert "left_offset_deg: -1.5\n    right_offset_deg: 3" in output
    assert "请输入两个数字" in output
    assert "收到 181°、82°" in output
    assert "left_offset_deg: 0\n    right_offset_deg: 0" in output
    assert config_path.read_bytes() == before
