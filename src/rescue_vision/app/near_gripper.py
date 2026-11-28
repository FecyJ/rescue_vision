"""近场夹爪占据与本趟规则检查；只消费原图观测，不修改模型任务标签。"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field, replace
import math
from typing import Literal

from rescue_vision.app.supply_entry import SUPPLIES
from rescue_vision.perception.near_camera import NearCameraObservation, NearTargetEvidence
from rescue_vision.perception.types import TargetClass


@dataclass(frozen=True, slots=True)
class NearCargo:
    targets: tuple[NearTargetEvidence, ...]
    count_resolved: bool
    supply_area_ratios: tuple[float, float]
    supply_count_round_up_fraction: float
    present_classes: frozenset[TargetClass]  # Includes partial overlap evidence excluded from exact cargo counts.
    supply_counts: dict[TargetClass, int]
    black_count_for_recovery: int

    def for_recovery(self, *, known_black: int = 0) -> NearCargo:
        # Keep measured inventory and require sufficient area for new black evidence.
        black = TargetClass.BLACK_CORE
        observed = self.supply_counts[black]
        confirmed = min(observed, max(known_black, self.black_count_for_recovery))
        present = self.present_classes if confirmed else self.present_classes - {black}
        if confirmed == observed == self.black_count_for_recovery and present == self.present_classes:
            return self
        return replace(self, supply_counts={**self.supply_counts, black: confirmed},
                       black_count_for_recovery=confirmed, present_classes=present)

    @property
    def classes(self) -> tuple[TargetClass, ...]:
        supply_counts = self.supply_counts
        classes = []
        seen = set()
        for target in self.targets:
            kind = target.appearance_class
            if kind in supply_counts:
                if kind not in seen:
                    classes.extend([kind] * supply_counts[kind])
                    seen.add(kind)
            else:
                classes.append(kind)
        for kind in SUPPLIES:
            if kind not in seen:
                classes.extend([kind] * supply_counts.get(kind, 0))
        return tuple(classes)

    def with_entry_counts(self, entries: tuple[int, int]) -> NearCargo:
        """Use the physical closed load through supply segmentation flicker."""
        if not any(entries) or not self.present_classes.issubset(SUPPLIES):
            return self
        return replace(self, supply_counts=dict(zip(SUPPLIES, entries)), count_resolved=True,
                       black_count_for_recovery=entries[1])


@dataclass(slots=True)
class SupplyCargoPeak:
    """Highest observed whole-load supply count; never sum different frames."""

    classes: tuple[TargetClass, ...] = ()
    black_pickup_completed: bool = False

    def reset(self) -> None:
        self.classes = ()
        self.black_pickup_completed = False

    def note_completed_pickup(self, classes: tuple[TargetClass, ...]) -> None:
        """A completed acquisition changes which new appearances are expected."""
        self.black_pickup_completed |= TargetClass.BLACK_CORE in classes

    def retain(self, classes: tuple[TargetClass, ...]) -> tuple[TargetClass, ...]:
        if not classes:
            return classes
        if any(c not in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE} for c in classes):
            self.reset()
            return classes
        self.note_completed_pickup(classes)
        if len(classes) >= len(self.classes):
            self.classes = classes
        return self.classes

    def observe(self, cargo: NearCargo) -> tuple[TargetClass, ...]:
        # Fragmented supply silhouettes contribute area, not separate objects.
        return self.retain(_cargo_rule_classes(cargo))

    def reconcile_closed(self, cargo: NearCargo) -> NearCargo:
        """Do not acquire more known supplies from area growth in closed jaws."""
        established = Counter(self.classes)
        counts = dict(cargo.supply_counts)
        for kind, estimate in counts.items():
            if not established[kind]:
                continue
            resolved = sum(t.appearance_class is kind and _supply_instance_enclosed(t)
                           and _instance_usable(t) for t in cargo.targets)
            counts[kind] = min(estimate, max(established[kind], resolved))
        return replace(cargo, supply_counts=counts)

    def filter_unexpected_black(self, observation: NearCameraObservation,
                                *, carried_classes: tuple[TargetClass, ...] = ()) -> NearCameraObservation:
        """Keep reliable occupied black instances; filter unresolved supply shadows."""
        if carried_classes == (TargetClass.ORANGE_INJURED,):
            return observation
        established = self.classes
        if (self.black_pickup_completed or not established
                or any(c not in {TargetClass.GREEN_SUPPLY, TargetClass.ORANGE_INJURED} for c in established)
                or not any(t.appearance_class is TargetClass.BLACK_CORE for t in observation.targets)):
            return observation
        return replace(observation, targets=tuple(t for t in observation.targets
            if (t.appearance_class is not TargetClass.BLACK_CORE
                or ((_supply_instance_enclosed(t) or t.half_clamped) and _instance_usable(t)))))


@dataclass(slots=True)
class ExcessBlackConfirmation:
    """Vote on extra black cargo across distinct frames of the same closed load."""

    REQUIRED_VOTES = 3
    WINDOW_FRAMES = 5
    frames: deque[tuple[int, int, bool]] = field(
        default_factory=lambda: deque(maxlen=ExcessBlackConfirmation.WINDOW_FRAMES))
    scope: tuple[int, int] | None = None

    def reset(self) -> None:
        self.frames.clear()
        self.scope = None

    @property
    def votes(self) -> int:
        return sum(excess for _, _, excess in self.frames)

    def observe(self, observation: NearCameraObservation, excess_black: bool, *,
                floor_ns: int, expected_black: int, max_gap_ns: int) -> bool:
        scope = floor_ns, expected_black
        if scope != self.scope:
            self.frames.clear()
            self.scope = scope
        sequence = observation.frame_sequence
        capture_ns = observation.captured_timestamp_ns
        if self.frames:
            last_sequence, last_capture_ns, _ = self.frames[-1]
            if sequence <= last_sequence or capture_ns <= last_capture_ns:
                return False
            if capture_ns - last_capture_ns > max_gap_ns:
                self.frames.clear()
        self.frames.append((sequence, capture_ns, excess_black))
        return self.votes >= self.REQUIRED_VOTES


@dataclass(frozen=True, slots=True)
class _SupplyVoteFrame:
    observation: NearCameraObservation
    load: tuple[int, int, int, frozenset[TargetClass], bool] | None
    enclosed: tuple[int, int]


class SupplyConfirmationWindow:
    """Use the same recent raw frames for green and black cargo decisions."""

    def __init__(self, required: int, window: int) -> None:
        self.required = required
        self.frames: deque[_SupplyVoteFrame] = deque(maxlen=window)

    def observe(self, observation: NearCameraObservation) -> None:
        if self.frames:
            last = self.frames[-1].observation
            if (observation.frame_sequence <= last.frame_sequence
                    or observation.captured_timestamp_ns <= last.captured_timestamp_ns):
                return
        cargo = observe_near_cargo(observation)
        green, black = (cargo.supply_counts[kind] for kind in SUPPLIES)
        load = ((green, black, cargo.black_count_for_recovery, cargo.present_classes, cargo.count_resolved)
                if cargo.present_classes.issubset(SUPPLIES) else None)
        full = Counter(target.appearance_class for target in cargo.targets if target.inside_closure)
        self.frames.append(_SupplyVoteFrame(
            observation, load, (full[SUPPLIES[0]], full[SUPPLIES[1]])))

    def progress(self, observation: NearCameraObservation, now_ns: int, *, floor_ns: int,
                 max_age_ns: int, enclosed: bool = False) -> tuple[int, int]:
        if not self.frames:
            return 0, 0
        current = self.frames[-1]
        if (current.observation.frame_sequence != observation.frame_sequence
                or current.observation.captured_timestamp_ns != observation.captured_timestamp_ns):
            return 0, 0
        if current.load is None or not near_observation_current(
                observation, now_ns, floor_ns=floor_ns, max_age_ns=max_age_ns):
            return 0, 0
        votes = frames = 0
        for candidate in self.frames:
            if not near_observation_current(candidate.observation, now_ns,
                                            floor_ns=floor_ns, max_age_ns=max_age_ns):
                continue
            frames += 1
            if candidate.load != current.load or (enclosed and candidate.enclosed != current.enclosed):
                continue
            votes += 1
        return votes, frames


@dataclass(slots=True)
class EmptyCargoConfirmation:
    """Confirm loss of cargo from three consecutive post-close near frames."""

    frames: int = 0
    last_frame: tuple[int, int] | None = None
    capture_floor_ns: int | None = None

    def reset(self) -> None:
        self.frames = 0

    def observe(self, observation: NearCameraObservation | None, now_ns: int,
                *, floor_ns: int, max_age_ns: int) -> bool:
        if self.capture_floor_ns != floor_ns:
            self.reset()
            self.capture_floor_ns = floor_ns
        if not near_observation_current(observation, now_ns, floor_ns=floor_ns,
                                        max_age_ns=max_age_ns):
            self.reset()
            return False
        assert observation is not None
        frame = (observation.frame_sequence, observation.captured_timestamp_ns)
        if self.last_frame is not None:
            if frame == self.last_frame:
                return self.frames >= 3
            if frame[0] <= self.last_frame[0] or frame[1] <= self.last_frame[1]:
                return False
        self.last_frame = frame
        if observe_near_cargo(observation).present_classes:
            self.reset()
        else:
            self.frames += 1
        return self.frames >= 3


@dataclass(slots=True)
class ForwardHalfClampConfirmation:
    """Count consecutive closed-jaw views of a half-clamped injured object."""

    REQUIRED_FRAMES = 3
    capture_floor_ns: int | None = None
    last_frame: tuple[int, int] | None = None
    candidates: tuple[tuple[NearTargetEvidence, int], ...] = ()

    def reset(self) -> None:
        self.capture_floor_ns = None
        self.last_frame = None
        self.candidates = ()

    @property
    def frames(self) -> int:
        return max((count for _, count in self.candidates), default=0)

    def observe(self, observation: NearCameraObservation, *, forward: bool,
                floor_ns: int, max_gap_ns: int) -> bool:
        if floor_ns != self.capture_floor_ns:
            self.reset()
            self.capture_floor_ns = floor_ns
        sequence, capture_ns = observation.frame_sequence, observation.captured_timestamp_ns
        if self.last_frame is not None:
            last_sequence, last_capture_ns = self.last_frame
            if sequence <= last_sequence or capture_ns <= last_capture_ns:
                return self.frames >= self.REQUIRED_FRAMES
            if capture_ns - last_capture_ns > max_gap_ns:
                self.candidates = ()
        self.last_frame = (sequence, capture_ns)
        previous = self.candidates
        self.candidates = tuple(
            (target, min(self.REQUIRED_FRAMES, 1 + max(
                (count for prior, count in previous
                 if _half_clamp_regions_overlap(prior, target)), default=0)))
            for target in usable_half_clamped_targets(observation)
            if target.appearance_class is TargetClass.ORANGE_INJURED
        ) if forward else ()
        return self.frames >= self.REQUIRED_FRAMES


def _half_clamp_regions_overlap(first: NearTargetEvidence, second: NearTargetEvidence) -> bool:
    # Component IDs belong to one frame. Compare raw image regions instead.
    a = first.rotated_box or (first.center,)
    b = second.rotated_box or (second.center,)
    return (max(p.u for p in a) >= min(p.u for p in b)
            and max(p.u for p in b) >= min(p.u for p in a)
            and max(p.v for p in a) >= min(p.v for p in b)
            and max(p.v for p in b) >= min(p.v for p in a))


def unchanged_cancelled_half(
    confirmed_targets: tuple[NearTargetEvidence, ...], previous: NearCameraObservation, min_overlap_gain: float,
) -> bool:
    """A cancelled forward stroke needs a new body, better tips or deeper entry to retry."""
    rank = {"closed_profile_occluded": 0, "occluded_arm_ends": 1, "measured_tips": 2}
    prior = usable_half_clamped_targets(previous)
    for target in confirmed_targets:
        matches = [old for old in prior if old.appearance_class is target.appearance_class
                   and _half_clamp_regions_overlap(old, target)]
        if not matches or all(
            rank.get(target.half_clamp_boundary_source, 0) > rank.get(old.half_clamp_boundary_source, 0)
            or target.closed_overlap_fraction >= old.closed_overlap_fraction + min_overlap_gain
            or (target.half_clamp_boundary_source == old.half_clamp_boundary_source
                and target.tip_rear_fraction is not None and old.tip_rear_fraction is not None
                and target.tip_rear_fraction >= old.tip_rear_fraction + min_overlap_gain)
            for old in matches
        ):
            return False
    return True


def finals_enclosed_blue(observation: NearCameraObservation) -> NearCameraObservation:
    """Select blue bodies overlapping the measured jaw interior or the calibrated closed jaws."""
    measured = bool(observation.gripper_polygon)
    targets = []
    for target in observation.targets:
        overlap = target.gripper_overlap_fraction if measured else target.closed_overlap_fraction
        if (target.appearance_class is TargetClass.BLUE_DANGER
                and overlap > 0 and overlap >= observation.blue_min_closed_overlap_fraction):
            targets.append(target)
    return replace(observation, targets=tuple(targets))


def has_usable_blue_half(observation: NearCameraObservation) -> bool:
    """Whether blue has the instance geometry required for a release stroke."""
    return any(t.appearance_class is TargetClass.BLUE_DANGER
               for t in usable_half_clamped_targets(observation))


def near_cargo_presence_targets(observation: NearCameraObservation) -> tuple[NearTargetEvidence, ...]:
    """Occupied cargo evidence shared by rule checks and event highlighting."""
    # A blue/orange block outside the mouth can project a thin sliver into the
    # closed envelope. Filter that sliver only from enclosed-cargo evidence.
    minimum_overlap = {
        TargetClass.BLUE_DANGER: observation.blue_min_closed_overlap_fraction,
        TargetClass.ORANGE_INJURED: observation.orange_min_closed_overlap_fraction,
    }
    return tuple(t for t in observation.targets
        if t.inside_closed_gripper or (
            t.closed_overlap_fraction >= minimum_overlap[t.appearance_class]
            if t.appearance_class in minimum_overlap else t.closed_overlap_fraction > 0))


def usable_half_clamped_targets(observation: NearCameraObservation) -> tuple[NearTargetEvidence, ...]:
    """Return distinct instances crossing the tip line."""
    return tuple(t for t in observation.targets if t.half_clamped and _instance_usable(t))


def recheck_half_clamp(
    observation: NearCameraObservation, reference: NearCameraObservation,
    *, classes: tuple[TargetClass, ...],
) -> tuple[NearCameraObservation, Literal["untracked", "supported", "missing_geometry", "cleared"]]:
    """Match the committed bodies and use endpoint tolerance only for their recheck."""
    committed = tuple(t for t in usable_half_clamped_targets(reference) if t.appearance_class in classes)
    if not committed:
        return observation, "untracked"
    available = {i: t for i, t in enumerate(observation.targets) if _instance_usable(t)}
    targets = list(observation.targets)
    status = "supported"
    for prior in committed:
        matches = [(i, t) for i, t in available.items() if t.appearance_class is prior.appearance_class
                   and _half_clamp_regions_overlap(prior, t)]
        crossing = [(i, t) for i, t in matches if t.half_clamped or t.near_half_clamp_endpoint
                    or t.template_half_clamp_recheck]
        if crossing:
            matches = crossing
        if len(matches) != 1:
            return observation, "cleared"
        i, target = matches[0]
        del available[i]
        if target.half_clamped:
            continue
        if ((target.near_half_clamp_endpoint or target.template_half_clamp_recheck)
                and not (target.appearance_class is TargetClass.BLUE_DANGER and target.inside_closed_gripper)):
            targets[i] = replace(target, half_clamped=True)
        elif target.tip_front_fraction is None and any(
                reason.endswith(("_tip_weak_edge", "_tip_not_visible")) for reason in observation.quality):
            status = "missing_geometry"
        else:
            return observation, "cleared"
    return replace(observation, targets=tuple(targets)), status


def observe_near_cargo(observation: NearCameraObservation, *,
                       exclude_half_clamped_blue: bool = False) -> NearCargo:
    # Closed interior is a measured installation profile, not a guessed visible
    # tip. It remains usable when cargo covers a closed jaw's distal cap.
    if exclude_half_clamped_blue:
        half = usable_half_clamped_targets(observation)
        observation = replace(observation, targets=tuple(t for t in observation.targets
            if not (t.appearance_class is TargetClass.BLUE_DANGER and t in half)))
    supplies = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)
    targets = tuple(target for target in observation.targets
                    if (target.closed_overlap_fraction > 0 if target.appearance_class in supplies
                        else target.inside_closed_gripper))
    cargo = _cargo_from_targets(targets, observation)
    presence_targets = near_cargo_presence_targets(observation)
    return replace(cargo, present_classes=frozenset(t.appearance_class for t in presence_targets),
                   count_resolved=cargo.count_resolved and len(presence_targets) == len(targets))


def _cargo_from_targets(targets: tuple[NearTargetEvidence, ...],
                        observation: NearCameraObservation, *,
                        include_half_clamped: bool = False) -> NearCargo:
    supplies = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)
    # Count only the occupied part of each visible contour inside the fixed
    # closed envelope. A half-clamp prediction additionally includes the part
    # which the proposed adjustment would bring inside.
    def occupied_area(target: NearTargetEvidence) -> float:
        return target.visible_area_px * (1.0 if include_half_clamped and target.half_clamped
                                         else target.closed_overlap_fraction)

    ratios = tuple(sum(occupied_area(t) for t in targets if t.appearance_class is kind) / single_area
                   for kind, single_area in zip(supplies, observation.single_supply_area_px))
    counts = {}
    min_black_area = observation.black_recovery_min_closed_area_px
    black_count_for_recovery = 0
    for kind, single_area in zip(supplies, observation.single_supply_area_px):
        members = [t for t in targets if t.appearance_class is kind]
        resolved = [t for t in members if t.instances_resolved
                    and (_supply_instance_enclosed(t) or (include_half_clamped and t.half_clamped))]
        uncertain_area = sum(occupied_area(t) for t in members if t not in resolved)
        # Resolved targets are individual objects. Area estimates only the
        # unresolved remainder; never compete with counts of known instances.
        whole = math.floor(uncertain_area / single_area)
        next_boundary = (whole + observation.supply_count_round_up_fraction) * single_area
        estimate = whole + int(uncertain_area >= next_boundary)
        counts[kind] = len(resolved) + estimate
        if kind is TargetClass.BLACK_CORE and min_black_area is not None:
            black_count_for_recovery = estimate + sum(
                target.closed_visible_area_px >= min_black_area for target in resolved
            )
    count_resolved = all(_count_usable(t) and (
        t.appearance_class not in supplies or counts[t.appearance_class] > 0) for t in targets)
    return NearCargo(targets, count_resolved, (ratios[0], ratios[1]),
                     observation.supply_count_round_up_fraction,
                     frozenset(t.appearance_class for t in targets), counts,
                     black_count_for_recovery)


def _supply_instance_enclosed(target: NearTargetEvidence) -> bool:
    return target.inside_closed_gripper or target.inside_supply_count_region


def _count_usable(target: NearTargetEvidence) -> bool:
    # Supplies can use area for unresolved groups. Injured/danger require
    # usable instance evidence for an exact count.
    return (target.appearance_class in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE}
            or _instance_usable(target))


def _instance_usable(target: NearTargetEvidence) -> bool:
    return target.instances_resolved and not (set(target.quality) - {"roi_clipped"})


def closed_cargo_matches(observation: NearCameraObservation,
                         expected_classes: tuple[TargetClass, ...]) -> bool:
    cargo = observe_near_cargo(observation)
    return bool(cargo.targets) and cargo.count_resolved and Counter(cargo.classes) == Counter(expected_classes)


def near_cargo_violation(cargo: NearCargo, *, first_delivery: bool,
                         capacity: int, load_violation_checks_enabled: bool = True,
                         expected_classes: tuple[TargetClass, ...] = ()) -> str | None:
    """蓝色始终检查；开关只控制已入爪的组合违规，不控制半夹判定。"""
    cargo = cargo.for_recovery(known_black=expected_classes.count(TargetClass.BLACK_CORE))
    present = cargo.present_classes
    if TargetClass.BLUE_DANGER in present:
        return "near_cargo_blue_danger"
    if not load_violation_checks_enabled:
        return None
    classes = _cargo_rule_classes(cargo)
    # A class-only overlap is not a counted object and cannot establish mixing.
    injured = (TargetClass.ORANGE_INJURED in classes
               or expected_classes == (TargetClass.ORANGE_INJURED,))
    if injured and any(kind is not TargetClass.ORANGE_INJURED for kind in classes):
        return "near_cargo_injured_mixed_or_multiple"
    if first_delivery and present - {TargetClass.GREEN_SUPPLY}:
        return "near_cargo_first_delivery_requires_single_green"
    return _cargo_classes_violation(classes, first_delivery=first_delivery, capacity=capacity)


def excess_black_causes_violation(cargo: NearCargo, *, expected_black: int,
                                  first_delivery: bool, capacity: int) -> bool:
    """Check whether limiting black to the carried load would make this frame legal."""
    cargo = cargo.for_recovery()
    black = TargetClass.BLACK_CORE
    if (black not in cargo.present_classes
            or (expected_black and cargo.supply_counts[black] <= expected_black)):
        return False
    without_excess = replace(cargo,
        present_classes=cargo.present_classes if expected_black else cargo.present_classes - {black},
        supply_counts={**cargo.supply_counts, black: min(expected_black, cargo.supply_counts[black])})
    return near_cargo_violation(without_excess, first_delivery=first_delivery, capacity=capacity) is None


def _cargo_rule_classes(cargo: NearCargo) -> tuple[TargetClass, ...]:
    supplies = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)
    counts = Counter(target.appearance_class for target in cargo.targets
                     if target.appearance_class not in supplies
                     and _instance_usable(target))
    counts.update(cargo.supply_counts)
    # Unresolved orange fragments establish presence, not separate bodies.
    # Two usable instances still establish a multiple-injured load.
    counts |= Counter(set(cargo.classes))
    return tuple(kind for kind in dict.fromkeys(cargo.classes) for _ in range(counts[kind]))


def _cargo_classes_violation(classes: tuple[TargetClass, ...], *, first_delivery: bool,
                             capacity: int) -> str | None:
    if TargetClass.BLUE_DANGER in classes:
        return "near_cargo_blue_danger"
    # Use resolved instances plus the unresolved-area estimate.
    if len(classes) > capacity:
        return f"near_cargo_capacity_exceeded:{len(classes)}>{capacity}"
    if TargetClass.ORANGE_INJURED in classes and len(classes) > 1:
        return "near_cargo_injured_mixed_or_multiple"
    # An unresolved silhouette is not evidence of a second injured object.
    # Keep the submitted load; exact-count confirmation remains unresolved.
    # Separate usable instances above still establish a rule violation.
    if first_delivery and classes and (len(classes) > 1 or classes[0] is not TargetClass.GREEN_SUPPLY):
        return "near_cargo_first_delivery_requires_single_green"
    return None


def legal_observed_cargo(observation: NearCameraObservation, *, first_delivery: bool,
                         capacity: int, load_violation_checks_enabled: bool = True,
                         expected_classes: tuple[TargetClass, ...] = (),
                         entry_counts: tuple[int, int] = (0, 0)) -> tuple[TargetClass, ...]:
    """Return resolved actual cargo accepted by the active load checks."""
    cargo = observe_near_cargo(observation).with_entry_counts(entry_counts).for_recovery(
        known_black=expected_classes.count(TargetClass.BLACK_CORE))
    if (not cargo.classes or not cargo.count_resolved
            or near_cargo_violation(cargo, first_delivery=first_delivery, capacity=capacity,
                                   load_violation_checks_enabled=load_violation_checks_enabled,
                                   expected_classes=expected_classes)):
        return ()
    return cargo.classes


def half_clamped_adjustment(observation: NearCameraObservation, *, first_delivery: bool,
                            capacity: int,
                            illegal_retreat_distance_m: float = 0.06,
                            entry_counts: tuple[int, int] = (0, 0),
                            known_black: int = 0) -> float | None:
    """Choose a stroke for jaw-straddling injured or dangerous cargo using the full predicted load."""
    if observation.black_recovery_min_closed_area_px is None and not (known_black or entry_counts[1]):
        observation = replace(observation, targets=tuple(
            target for target in observation.targets if target.appearance_class is not TargetClass.BLACK_CORE))
    candidates = usable_half_clamped_targets(observation)
    if not any(target.appearance_class in {TargetClass.ORANGE_INJURED, TargetClass.BLUE_DANGER}
               for target in candidates):
        return None
    half_cargo = _cargo_from_targets(candidates, observation, include_half_clamped=True)
    half = tuple(t for t in half_cargo.targets if t.appearance_class not in {
        TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE} or t.appearance_class in half_cargo.classes)
    cargo = observe_near_cargo(observation)
    predicted = _cargo_from_targets(cargo.targets + tuple(t for t in half if t not in cargo.targets),
                                    observation, include_half_clamped=True)
    predicted = replace(predicted, present_classes=predicted.present_classes | cargo.present_classes)
    # Only the part already inside can have contributed to recorded entries.
    # Add newly predicted straddlers once, including orange or blue.
    enclosed = cargo.with_entry_counts(entry_counts)
    if enclosed is not cargo:
        predicted = replace(predicted, supply_counts={
            k: enclosed.supply_counts[k] + max(0, n - cargo.supply_counts[k])
            for k, n in predicted.supply_counts.items()})
    predicted = predicted.for_recovery(known_black=max(known_black, entry_counts[1]))
    legal = predicted.count_resolved and near_cargo_violation(
        predicted, first_delivery=first_delivery, capacity=capacity) is None
    return .03 if legal else -illegal_retreat_distance_m


def closure_ready(observation: NearCameraObservation,
                  expected_classes: tuple[TargetClass, ...], *, min_inside_fraction: float = 0.60) -> bool:
    """Close on enclosed evidence for the planned load, including carried cargo."""
    enclosed = tuple(target for target in observation.targets
                     if target.closed_overlap_fraction >= min_inside_fraction)
    if len(expected_classes) == 1:
        return any(target.appearance_class is expected_classes[0] for target in enclosed)
    # Count distinct visible bodies, never reference-area estimates: one large
    # carried silhouette must not stand in for the next supplementary object.
    counts = Counter(target.appearance_class for target in enclosed if target.instances_resolved)
    return bool(expected_classes) and all(
        counts[kind] >= required for kind, required in Counter(expected_classes).items())


def near_observation_current(observation: NearCameraObservation | None, now_ns: int,
                             *, floor_ns: int, max_age_ns: int, allow_border: bool = False) -> bool:
    """Check whether this frame can drive a near-camera cargo decision."""
    return (observation is not None and (allow_border or not observation.safe_zone_border_visible)
            and observation.camera_id == "near" and observation.coordinate_system == "raw_pixel"
            and floor_ns <= observation.captured_timestamp_ns <= observation.published_timestamp_ns <= now_ns
            and 0 <= now_ns-observation.captured_timestamp_ns <= max_age_ns)
