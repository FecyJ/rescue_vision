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
from rescue_vision.app.misgrasp_recording import MisgraspRecorder, _involved_indices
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
        captured_ns + delay_ms * 1_000_000, (820, 616), tuple(targets), None, None, (), delay_ms, (9000., 3000.))
    frame = CameraFrame(sequence, captured_ns, np.full((616, 820, 3), 200, dtype=np.uint8))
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
    assert [t['index'] for t in evidence['targets'] if t['involved']] == [1, 2]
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


@pytest.mark.parametrize('overlap,indices', [(.001178, (0,)), (.05, (0, 1))])
def test_first_delivery_marks_orange_only_when_it_participates_in_cargo_presence(overlap, indices):
    _, observation = sample()
    observation = replace(observation, targets=(observation.targets[0], replace(observation.targets[1],
        appearance_class=TargetClass.ORANGE_INJURED, inside_closed_gripper=False,
        closed_overlap_fraction=overlap)))
    assert _involved_indices(observation, 'near_cargo_first_delivery_requires_single_green') == indices


@pytest.mark.parametrize('reason', [
    'near_cargo_blue_danger',
    'near_cargo_injured_mixed_or_multiple',
    'near_cargo_capacity_exceeded:4>3',
    'near_cargo_first_delivery_requires_single_green',
    'invalid_cargo_count_or_classes',
    'near_half_adjustment_path_blocked:blue_danger/(20,30)',
    'near_half_adjustment_deadline:verify',
])
def test_all_misgrasp_reasons_save_named_raw_marked_and_evidence(tmp_path, reason):
    recorder = MisgraspRecorder(tmp_path)
    recorder.start()
    try:
        # Initial retaining recheck and subsequent release are distinct events,
        # both within the periodic camera capture's two-second interval.
        recorder.observe(decision(reason=f'misgrasp_open:{reason};retaining_recheck=True'), sample())
        recorder.observe(decision(timestamp_ns=1_700_000_000,
                                  reason=f'misgrasp_open:{reason};recheck_failed={reason}'),
                         sample(sequence=8, captured_ns=1_400_000_000))
    finally:
        recorder.stop()
    records = sorted(tmp_path.glob('*.json'))
    assert len(records) == 2
    for path in records:
        assert path.name.startswith(f'misgrasp_{reason.split(":", 1)[0]}_')
        assert ':' not in path.name and '>' not in path.name and '/' not in path.name
        evidence = json.loads(path.read_text())
        assert evidence['reason'] == reason
        for key in ('raw_image', 'marked_image'):
            assert (tmp_path / evidence[key]).is_file()
            assert cv2.imread(str(tmp_path / evidence[key])).shape == (616, 820, 3)
    assert {json.loads(path.read_text())['frame_sequence'] for path in records} == {7, 8}


@pytest.mark.parametrize('capture_near,record_explicit,observers', [
    (False, False, True), (True, False, True),
    (False, True, True), (True, True, True), (True, True, False),
])
def test_runtime_enables_one_recorder_for_near_capture_and_releases_it(
    monkeypatch, capture_near, record_explicit, observers,
):
    from pathlib import Path
    from rescue_vision import config as config_module
    from rescue_vision.app import manual_capture, match_runtime, misgrasp_recording

    config = config_module.load_runtime_config('configs/runtime.match.yaml')
    monkeypatch.setattr(config_module, 'load_runtime_config', lambda _: config)
    monkeypatch.setattr(type(config.uart), 'build_channel', lambda _: Mock())
    monkeypatch.setattr(type(config.motion), 'build_controller', lambda *_: Mock())
    recorder = Mock()
    factory = Mock(return_value=recorder)
    monkeypatch.setattr(misgrasp_recording, 'MisgraspRecorder', factory)
    # Stop assembly before creating any camera or inference hardware. The
    # recorder is already started and must be released on this exception path.
    monkeypatch.setattr(manual_capture, 'build_camera_pipeline',
                        Mock(side_effect=RuntimeError('end of mocked assembly')))
    with pytest.raises(RuntimeError, match='end of mocked assembly'):
        match_runtime._run_hardware(
            Path('configs/runtime.match.yaml'), log_dir=None,
            capture_near_dataset=capture_near, record_misgrasp=record_explicit,
            observers_enabled=observers,
        )
    if observers and (capture_near or record_explicit):
        factory.assert_called_once()
        assert factory.call_args.args[0].name == 'misgrasp'
        recorder.start.assert_called_once()
        recorder.stop.assert_called_once()
    else:
        factory.assert_not_called()


def test_near_capture_alone_records_control_decisions_without_opening_hardware(monkeypatch, tmp_path):
    from rescue_vision.app import misgrasp_recording
    from test_match_actions import test_hardware_entry_reaches_control_without_building_fusion

    recorder = Mock()
    factory = Mock(return_value=recorder)
    monkeypatch.setattr(misgrasp_recording, 'MisgraspRecorder', factory)
    test_hardware_entry_reaches_control_without_building_fusion(
        monkeypatch, tmp_path, failure_phase=None, capture_enabled=False,
        near_capture_enabled=True, raw_capture_enabled=False, raw_before_start=False,
        near_preview_mode=None, raw_inference_enabled=False,
    )
    factory.assert_called_once()
    recorder.start.assert_called_once()
    recorder.observe.assert_called_once()
    recorder.stop.assert_called_once()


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


@pytest.mark.parametrize('entry', ['match', 'match_nb', 'match_strategy', 'grab_transport'])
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
