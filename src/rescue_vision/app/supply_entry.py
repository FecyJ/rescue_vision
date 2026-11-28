"""Supply crossings of the open mouth and evidence of overload."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING

from rescue_vision.geometry.types import GroundPoint, RawPixel
from rescue_vision.perception.near_camera import NearCameraObservation, NearTargetEvidence
from rescue_vision.perception.types import TargetClass

if TYPE_CHECKING:
    from rescue_vision.app.near_gripper import NearCargo

SUPPLIES = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)


@dataclass(slots=True)
class _Region:
    target: NearTargetEvidence
    bounds: tuple[float, float, float, float]
    approaches: tuple[RawPixel, ...] = ()
    departures: tuple[RawPixel, ...] = ()


def _side(point: RawPixel, left: RawPixel, right: RawPixel) -> float:
    return (right.u-left.u)*(point.v-left.v) - (right.v-left.v)*(point.u-left.u)


def _crosses(start: RawPixel, end: RawPixel, left: RawPixel, right: RawPixel) -> bool:
    # Test the target's own motion against one finite segment. Opening jaws
    # sweeping across a stationary centre cannot generate an entry.
    return (_side(start, left, right) < 0 < _side(end, left, right)
            and _side(left, start, end) * _side(right, start, end) <= 0)


@dataclass(slots=True)
class SupplyEntryWindow:
    opened_ns: int
    carried: tuple[TargetClass, ...]
    close_command_ns: int | None = None
    last_capture_ns: int | None = None
    last_sequence: int = -1
    regions: list[_Region] = field(default_factory=list)
    counts: tuple[int, int] = (0, 0)
    frozen: bool = False
    crossed: bool = False
    closed_candidate: tuple[int, int] = (0, 0)
    closed_hits: int = 0
    retain_entries: bool = False
    exit_motion_ns: int | None = None
    exits: Counter[TargetClass] = field(default_factory=Counter)

    def __post_init__(self) -> None:
        self.counts = self.carried.count(SUPPLIES[0]), self.carried.count(SUPPLIES[1])

    def observe(self, obs: NearCameraObservation, max_gap_ns: int) -> None:
        capture = obs.captured_timestamp_ns
        if (capture < self.opened_ns or obs.frame_sequence <= self.last_sequence
                or (self.last_capture_ns is not None and capture <= self.last_capture_ns)
                or (self.close_command_ns is not None and capture >= self.close_command_ns)):
            return
        if self.last_capture_ns is not None and capture - self.last_capture_ns > max_gap_ns:
            self._break_open_track()
        self.last_capture_ns = capture
        self.last_sequence = obs.frame_sequence
        current = []
        for target in obs.targets:
            if target.appearance_class in SUPPLIES and target.rotated_box:
                u, v = zip(*((p.u, p.v) for p in target.rotated_box))
                current.append(_Region(target, (min(u), min(v), max(u), max(v))))

        # A predecessor may transfer its objects to at most one region. A
        # split with overlapping candidate successors cannot duplicate credit.
        predecessors: list[list[_Region]] = [[] for _ in current]
        counts = Counter(dict(zip(SUPPLIES, self.counts)))
        for old in self.regions:
            x0, y0, x1, y1 = old.bounds
            matches = [i for i, new in enumerate(current)
                       if old.target.appearance_class is new.target.appearance_class
                       and x0 < new.bounds[2] and new.bounds[0] < x1
                       and y0 < new.bounds[3] and new.bounds[1] < y1]
            if len(matches) == 1:
                predecessors[matches[0]].append(old)
            elif not matches and old.departures and not self.retain_entries:
                # During an open window a lost inside trajectory can exit
                # unseen. Do not count it twice if it approaches again.
                kind = old.target.appearance_class
                counts[kind] = max(0, counts[kind] - len(old.departures))
        mouth = obs.half_clamp_boundary
        if "half_clamp_closed_profile_used" in obs.quality:
            mouth = None
        for new, parents in zip(current, predecessors):
            target = new.target
            kind = target.appearance_class
            single = target.instances_resolved and not (set(target.quality) - {"roi_clipped"})
            if len(parents) > 1 and target.visible_area_px < sum(p.target.visible_area_px for p in parents):
                parents = []
            new.approaches = tuple(p for old in parents for p in old.approaches)
            new.departures = tuple(p for old in parents for p in old.departures)
            if mouth is not None and mouth[1].u > mouth[0].u:
                left, right = mouth
                sides = [_side(p, left, right) for p in target.rotated_box]
                if max(sides) < 0:
                    # Wholly in front again. A return crossing can now count once.
                    if (self.retain_entries and new.departures
                            and (self.exit_motion_ns is None or capture < self.exit_motion_ns)):
                        new.approaches = ()
                        continue
                    exits = sum(_crosses(target.center, p, left, right) for p in new.departures)
                    self.crossed |= exits > 0
                    if self.retain_entries:
                        self.exits[kind] += exits
                    else:
                        counts[kind] = max(0, counts[kind] - exits)
                    units = max(len(new.approaches), exits, int(single))
                    new.approaches = (target.center,) * units
                    new.departures = ()
                elif min(sides) > 0:
                    entries = sum(_crosses(p, target.center, left, right) for p in new.approaches)
                    self.crossed |= entries > 0
                    counts[kind] += entries
                    units = max(len(new.departures), entries, int(single))
                    new.departures = (target.center,) * units
                    new.approaches = ()
        self.regions = current
        self.counts = counts[SUPPLIES[0]], counts[SUPPLIES[1]]

    def interrupt(self) -> None:
        if self.close_command_ns is None:
            self._break_open_track()
        self.closed_hits = 0

    def _break_open_track(self) -> None:
        self.regions.clear()
        if not self.retain_entries:
            self.counts = (0, 0)
        self.crossed = False

    def reconcile(self, obs: NearCameraObservation, cargo: NearCargo,
                  closed_floor_ns: int, max_gap_ns: int, capacity: int | None,
                  *, confirmed: bool = False) -> None:
        capture = obs.captured_timestamp_ns
        if (obs.frame_sequence <= self.last_sequence
                or (self.last_capture_ns is not None and capture <= self.last_capture_ns)):
            return
        counts = self.closed_counts(capture, closed_floor_ns, max_gap_ns) if self.crossed else (0, 0)
        if self.last_capture_ns is None or capture - self.last_capture_ns > max_gap_ns:
            self.closed_hits = 0
        self.last_sequence = obs.frame_sequence
        self.last_capture_ns = capture
        if not self.frozen:
            self.counts = counts
            self.frozen = any(counts)
        # Start from repeated individually enclosed bodies when the crossings
        # were unavailable. Keep established counts unless that evidence
        # contradicts the capacity check.
        min_black_area = obs.black_recovery_min_closed_area_px
        enclosed = Counter(
            t.appearance_class for t in cargo.targets if t.inside_closure
            and (t.appearance_class is not TargetClass.BLACK_CORE
                 or (min_black_area is not None and t.closed_visible_area_px >= min_black_area))
        )
        candidate = enclosed[SUPPLIES[0]], enclosed[SUPPLIES[1]]
        if (sum(candidate) <= sum(self.counts)
                or (self.frozen and (capacity is None or sum(candidate) <= capacity))):
            self.closed_hits = 0
            return
        if not confirmed:
            self.closed_hits = self.closed_hits + 1 if candidate == self.closed_candidate else 1
            self.closed_candidate = candidate
        if confirmed or self.closed_hits >= 3:
            self.counts = candidate
            self.frozen = True

    def closed_counts(self, capture_ns: int, closed_floor_ns: int | None,
                      max_gap_ns: int) -> tuple[int, int]:
        if (closed_floor_ns is None or capture_ns < closed_floor_ns or self.close_command_ns is None):
            return (0, 0)
        if not self.frozen and (self.last_capture_ns is None
                                or self.close_command_ns - self.last_capture_ns > max_gap_ns):
            return (0, 0)
        return self.counts


def enclosed_supply_counts(observation: NearCameraObservation) -> tuple[int, int]:
    """Count independent enclosed instances to establish an observed lower bound."""
    min_black_area = observation.black_recovery_min_closed_area_px
    counts = Counter(
        target.appearance_class for target in observation.targets
        if target.appearance_class in SUPPLIES
        and target.instances_resolved
        and not (set(target.quality) - {"roi_clipped"})
        and not target.half_clamped
        and (target.inside_supply_count_region or target.inside_closed_gripper)
        and (target.appearance_class is not TargetClass.BLACK_CORE
             or (min_black_area is not None and target.closed_visible_area_px >= min_black_area))
    )
    return counts[SUPPLIES[0]], counts[SUPPLIES[1]]


@dataclass(slots=True)
class SupplyOverloadCount:
    """Per-trip lower bound, shared by the two cameras within each pickup stroke."""

    near: SupplyEntryWindow
    carried_count: int
    prior_closed_counts: tuple[int, int] = (0, 0)
    closed_counts: tuple[int, int] = (0, 0)
    last_closed_capture_ns: int = -1
    forward_ns: int | None = None
    mouth: tuple[GroundPoint, GroundPoint] | None = None
    pivot_x_mm: float = 0.0
    far_capture_ns: int = -1
    far_approaches: dict[int, tuple[int, float, GroundPoint]] = field(default_factory=dict)
    far_entries: set[int] = field(default_factory=set)

    @property
    def confirmed_closed_counts(self) -> tuple[int, int]:
        green, black = (max(prior - self.near.exits[kind], current)
                        for kind, prior, current in zip(SUPPLIES, self.prior_closed_counts, self.closed_counts))
        return green, black

    @property
    def count(self) -> int:
        # Both cameras can prove the same pickups. Their per-stroke totals
        # provide alternative lower bounds, and a closed view includes the whole load.
        added = max(sum(self.near.counts), len(self.far_entries))
        return max(sum(self.confirmed_closed_counts), self.carried_count + added - sum(self.near.exits.values()))

    def observe_closed(self, observation: NearCameraObservation) -> None:
        green, black = enclosed_supply_counts(observation)
        self.closed_counts = max(green, self.closed_counts[0]), max(black, self.closed_counts[1])

    def observe_far(
        self,
        capture_ns: int,
        distance_m: float,
        points: tuple[tuple[int, GroundPoint, float], ...],
        max_gap_ns: int,
    ) -> None:
        if (self.forward_ns is None or self.mouth is None or capture_ns < self.forward_ns
                or capture_ns <= self.far_capture_ns
                or (self.near.close_command_ns is not None and capture_ns >= self.near.close_command_ns)):
            return
        self.far_capture_ns = capture_ns
        self.far_approaches = {key: value for key, value in self.far_approaches.items()
                               if capture_ns - value[0] <= max_gap_ns}
        left, right = self.mouth
        width = left.y - right.y
        if width <= 0:
            return
        dx = left.x - right.x
        span = math.hypot(dx, width)
        for track_id, point, radius_mm in points:
            if track_id in self.far_entries:
                continue
            # Signed normal distance to the actual asymmetric mouth.
            side_mm = (width * (point.x - right.x) - dx * (point.y - right.y)) / span
            if side_mm > radius_mm:
                self.far_approaches[track_id] = capture_ns, distance_m, point
            elif side_mm < -radius_mm and point.x > self.pivot_x_mm:
                approach = self.far_approaches.get(track_id)
                if approach is None or distance_m <= approach[1]:
                    continue
                start = approach[2]
                start_side = (width * (start.x - right.x) - dx * (start.y - right.y)) / span
                crossing_y = start.y + (point.y - start.y) * start_side / (start_side - side_mm)
                if right.y + radius_mm < crossing_y < left.y - radius_mm:
                    self.far_entries.add(track_id)
                    self.far_approaches.pop(track_id)
