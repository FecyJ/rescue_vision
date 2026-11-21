from __future__ import annotations

from rescue_vision.app.opponent_avoidance import OpponentTrack
from rescue_vision.geometry.types import FieldPoint


def test_d1_crossing_depends_on_time():
    start, end = FieldPoint(0., 0.), FieldPoint(1000., 0.)
    crossing = OpponentTrack(0, FieldPoint(500., -500.), 0., 1000.)
    assert not crossing.segment_clear(start, end, 0., 1., 100.)
    assert crossing.segment_clear(start, end, .9, 1., 100.)

def test_distant_candidate_does_not_pull_existing_track_across_field():
    track = OpponentTrack(0, FieldPoint(0., 0.), 500., 0.)
    candidates = [(FieldPoint(1400., -1200.), .9), (FieldPoint(180., 5.), .7)]
    matched = OpponentTrack.observe(track, 350_000_000, candidates)
    assert matched.center == candidates[1][0]
    assert 500 < matched.vx_mm_s < 520
    replaced = OpponentTrack.observe(matched, 700_000_000, candidates[:1])
    assert replaced.center == candidates[0][0]
    assert replaced.vx_mm_s == replaced.vy_mm_s == 0.


def test_detour_rejects_blocked_return_leg():
    track = OpponentTrack(0, FieldPoint(800., 0.))
    origin, goal = FieldPoint(0., 0.), FieldPoint(1600., 0.)
    def clear(start, end):
        return start == origin or start.y < 0.
    waypoint = track.detour(origin, goal, 0., .5, 1000., 3., 350., clear)
    assert waypoint is not None and waypoint.y < 0.
