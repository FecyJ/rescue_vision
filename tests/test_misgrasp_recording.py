from __future__ import annotations

from dataclasses import replace
import importlib
import json
from threading import Event
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from rescue_vision.app.match import MatchDecision, MatchState, GripperPosture
from rescue_vision.app.misgrasp_recording import MisgraspRecorder
from rescue_vision.camera.frame import CameraFrame
from rescue_vision.geometry.types import RawPixel
from rescue_vision.perception.near_camera import NearCameraObservation, NearTargetEvidence
from rescue_vision.perception.types import TargetClass


def sample(sequence=7, captured_ns=1_000_000_000, delay_ms=300):
    targets = []
    for i, (kind, inside) in enumerate(((TargetClass.GREEN_SUPPLY, True),
                                       (TargetClass.BLUE_DANGER, True),
                                       (TargetClass.BLUE_DANGER, False))):
        u = 30 + i * 180
        contour = tuple(RawPixel(x, y) for x, y in ((u, 190), (u+90, 190), (u+90, 290), (u, 290)))
        targets.append(NearTargetEvidence(kind, RawPixel(u+45, 240), contour, contour,
                       9000, .9, True, (), inside_closed_gripper=inside,
                       closed_overlap_fraction=.8 if inside else .1))
    observation = NearCameraObservation('near', sequence, captured_ns,
        captured_ns + delay_ms * 1_000_000, (640, 360), tuple(targets), None, None, (), delay_ms, (9000., 3000.))
    frame = CameraFrame(sequence, captured_ns, np.full((360, 640, 3), 200, dtype=np.uint8))
    return frame, observation


def decision(timestamp_ns=1_300_000_000, reason='misgrasp_open:near_cargo_blue_danger;diagnostic'):
    return MatchDecision(timestamp_ns, MatchState.MISGRASP_OPEN, 0, 0, GripperPosture.OPEN, reason)


def test_save_consumed_frame_mark_only_involved_blue_and_log(tmp_path, capsys):
    consumed = sample()
    original = consumed[0].image_bgr.copy()
    recorder = MisgraspRecorder(tmp_path)
    recorder.start()
    try:
        recorder.observe(decision(), consumed)
        recorder.observe(decision(), consumed)
        recorder.observe(decision(reason='misgrasp_wait_open_stop'), sample(sequence=8))
    finally:
        recorder.stop()
    records = list(tmp_path.glob('*.json'))
    assert len(records) == 1
    evidence = json.loads(records[0].read_text())
    assert evidence['frame_sequence'] == 7
    assert evidence['captured_timestamp_ns'] == 1_000_000_000
    assert [t['index'] for t in evidence['targets'] if t['involved']] == [1]
    raw = cv2.imread(str(tmp_path / evidence['raw_image']))
    marked = cv2.imread(str(tmp_path / evidence['marked_image']))
    assert np.array_equal(raw, original)
    assert marked[240, 210, 2] > 200 and marked[240, 210, 0] < 100
    assert np.array_equal(consumed[0].image_bgr, original)
    logs = capsys.readouterr().out
    assert logs.count('status=queued') == 1
    assert 'status=saved' in logs and 'capture_age_ms=300.0' in logs
    assert 'reason=near_cargo_blue_danger' in logs and 'frame=7' in logs
    assert str(tmp_path / evidence['marked_image']) in logs


def test_slow_disk_does_not_block_submission_and_queue_is_bounded(tmp_path, capsys, monkeypatch):
    recorder = MisgraspRecorder(tmp_path)
    entered, release = Event(), Event()
    real_write = recorder._write

    def slow_write(record):
        entered.set()
        assert release.wait(1)
        real_write(record)

    monkeypatch.setattr(recorder, '_write', slow_write)
    recorder.start()
    try:
        recorder.observe(decision(), sample())
        assert entered.wait(1)
        # All submissions return while the writer is blocked on the first image.
        for i in range(1, 6):
            recorder.observe(decision(timestamp_ns=1_300_000_000+i), sample())
        assert not release.is_set()
    finally:
        release.set()
        recorder.stop()
    assert len(list(tmp_path.glob('*.json'))) == 5
    assert 'status=queue_full' in capsys.readouterr().out


def test_write_failure_and_missing_or_mismatched_frame_are_reported(tmp_path, capsys, monkeypatch):
    recorder = MisgraspRecorder(tmp_path)
    monkeypatch.setattr(cv2, 'imwrite', lambda *args: False)
    recorder.start()
    try:
        recorder.observe(decision(), None)
        frame, observation = sample()
        recorder.observe(decision(timestamp_ns=1_300_000_001),
                         (frame, replace(observation, frame_sequence=8)))
        recorder.observe(decision(timestamp_ns=1_300_000_002), (frame, observation))
    finally:
        recorder.stop()
    assert not list(tmp_path.glob('*.jpg'))
    logs = capsys.readouterr().out
    assert 'status=missing_near_frame' in logs
    assert 'status=frame_mismatch' in logs
    assert 'status=write_failed' in logs
    assert 'status=saved' not in logs


@pytest.mark.parametrize('poll_ms,delay_ms,period_ms', [(5, 300, 250), (10, 600, 400)])
def test_slow_near_detection_records_first_recovery_once(tmp_path, poll_ms, delay_ms, period_ms):
    from test_match_near_field import _sequence

    seq = _sequence(transports=1)
    seq._started = True
    seq.config = replace(seq.config, green_max_age_ms=1200)
    seq._transport_target_classes = (TargetClass.GREEN_SUPPLY,)
    seq._cargo_capture_floor_ns = 0
    seq._near_gripper_closed_floor_ns = 0
    seq.state = MatchState.TRANSPORT_GREEDY_SCAN
    seq._greedy_started_ns = 0
    recorder = MisgraspRecorder(tmp_path)
    recorder.start()
    near_sample = None
    recovery_at = None
    try:
        for ms in range(poll_ms, delay_ms+period_ms+1, poll_ms):
            if ms >= delay_ms and (ms-delay_ms) % period_ms == 0:
                near_sample = sample(sequence=ms//period_ms+1,
                                     captured_ns=(ms-delay_ms)*1_000_000, delay_ms=delay_ms)
            result = seq.step(ms*1_000_000, perception=None, heading_rad=0, cumulative_distance_m=0,
                             near_observation=None if near_sample is None else near_sample[1])
            recorder.observe(result, near_sample)
            if result.reason.startswith('misgrasp_open:'):
                recovery_at = ms
                assert result.gripper_posture is GripperPosture.OPEN
    finally:
        recorder.stop()
    assert recovery_at == delay_ms
    records = list(tmp_path.glob('*.json'))
    assert len(records) == 1
    assert json.loads(records[0].read_text())['captured_timestamp_ns'] == 0


@pytest.mark.parametrize('entry', ['match', 'match_nb', 'match_cc', 'match_strategy', 'grab_transport'])
@pytest.mark.parametrize('enabled', [False, True])
def test_record_misgrasp_cli_is_opt_in(monkeypatch, entry, enabled):
    import sys
    from rescue_vision.app import match_runtime

    module = importlib.import_module(f'rescue_vision.app.{entry}')
    run = Mock()
    monkeypatch.setattr(match_runtime, '_run_hardware', run)
    if hasattr(module, '_run_hardware'):
        monkeypatch.setattr(module, '_run_hardware', run)
    argv = [entry, '--config', 'configs/runtime.match.yaml', '--supervised-physical-stop-ready']
    if enabled:
        argv.append('--record-misgrasp')
    monkeypatch.setattr(sys, 'argv', argv)
    module.main()
    run.assert_called_once()
    assert run.call_args.kwargs['record_misgrasp'] is enabled
