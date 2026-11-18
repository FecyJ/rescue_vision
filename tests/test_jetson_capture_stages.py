from __future__ import annotations

import json

import pytest

from manual_tests.jetson_capture_stages import STAGES, capture_stages, read_pads


@pytest.fixture
def trace():
    sample = {
        "sequence": 7,
        "pts_ns": 102,
        "capture_key": [21, 31],
        "sof_ns": 0,
        "eof_ns": 17_000_000,
        "host_ns": 89_000_000,
    }
    stamps_ms = (47, 48, 56, 57, 65, 66, 74)
    pads = {stage: {102: [ms * 1_000_000, [21, 31]]} for stage, ms in zip(STAGES, stamps_ms)}
    return sample, pads


def test_capture_stages_join_and_partition_end_to_end_time(trace):
    sample, pads = trace
    assert capture_stages(sample, pads) == {
        "sof_to_eof": 17,
        "eof_to_argus_out": 30,
        "argus_out_to_vic_in": 1,
        "vic_in_to_vic_out": 8,
        "vic_out_to_color_in": 1,
        "color_in_to_color_out": 8,
        "color_out_to_appsink_in": 1,
        "appsink_in_to_bgr_write": 8,
        "bgr_write_to_host": 15,
        "sof_to_host": 89,
        "eof_to_host": 72,
        "appsink_in_to_host": 23,
    }
    assert capture_stages(sample, None) == {
        "sof_to_eof": 17, "eof_to_host": 72, "sof_to_host": 89,
    }


@pytest.mark.parametrize("fault", ["missing PTS", "other capture", "early write"])
def test_capture_stages_reject_invalid_frame_matches(trace, fault):
    sample, pads = trace
    if fault == "missing PTS":
        pads["vic_out"].clear()
        expected = "missing probes"
    elif fault == "other capture":
        pads["argus_out"][102][1] = [22, 31]
        expected = "capture key mismatch"
    else:
        pads["bgr_write"][102][0] = sample["host_ns"] + 1
        expected = "Out-of-order timestamps"
    with pytest.raises(ValueError, match=expected):
        capture_stages(sample, pads)


def test_read_pads_reject_duplicate_pts(tmp_path):
    path = tmp_path / "pads.json"
    path.write_text(json.dumps({
        "pads": {"vic_in": [[102, 123, None], [102, 456, None]]},
        "dropped": {"vic_in": 0},
    }))
    with pytest.raises(ValueError, match="PTS not strictly increasing"):
        read_pads(path)
