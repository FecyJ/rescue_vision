"""近场夹爪占据与本趟规则检查；只消费原图观测，不修改模型任务标签。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math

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
        return tuple(classes)


@dataclass(slots=True)
class SupplyCargoPeak:
    """Highest observed whole-load supply count; never sum different frames."""

    classes: tuple[TargetClass, ...] = ()

    def reset(self) -> None:
        self.classes = ()

    def retain(self, classes: tuple[TargetClass, ...]) -> tuple[TargetClass, ...]:
        if not classes:
            return classes
        if any(c not in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE} for c in classes):
            self.reset()
            return classes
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
            resolved = sum(t.appearance_class is kind and t.inside_closed_gripper
                           and _instance_usable(t) for t in cargo.targets)
            counts[kind] = min(estimate, max(established[kind], resolved))
        return replace(cargo, supply_counts=counts)

    def filter_unexpected_black(self, observation: NearCameraObservation,
                                *, carried_classes: tuple[TargetClass, ...] = ()) -> NearCameraObservation:
        """Retain black mixing evidence throughout single-injured transport."""
        if carried_classes == (TargetClass.ORANGE_INJURED,):
            return observation
        established = self.classes
        if (not established
                or any(c not in {TargetClass.GREEN_SUPPLY, TargetClass.ORANGE_INJURED} for c in established)
                or not any(t.appearance_class is TargetClass.BLACK_CORE for t in observation.targets)):
            return observation
        return replace(observation, targets=tuple(t for t in observation.targets
            if t.appearance_class is not TargetClass.BLACK_CORE))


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


def has_usable_blue_half(observation: NearCameraObservation) -> bool:
    """Whether blue has the instance geometry required for a release stroke."""
    return any(t.appearance_class is TargetClass.BLUE_DANGER
               for t in _usable_half_clamped_targets(observation))


def near_cargo_presence_targets(observation: NearCameraObservation) -> tuple[NearTargetEvidence, ...]:
    """Occupied cargo evidence shared by rule checks and event highlighting."""
    # A blue/orange block outside the mouth can project a thin sliver into the
    # closed envelope. Keep its raw detection; cargo presence and half-clamp
    # recovery share the same occupied-area floor.
    minimum_overlap = {
        TargetClass.BLUE_DANGER: observation.blue_min_closed_overlap_fraction,
        TargetClass.ORANGE_INJURED: observation.orange_min_closed_overlap_fraction,
    }
    return tuple(t for t in observation.targets
        if t.inside_closed_gripper or (
            t.closed_overlap_fraction >= minimum_overlap[t.appearance_class]
            if t.appearance_class in minimum_overlap else t.closed_overlap_fraction > 0))


def _usable_half_clamped_targets(observation: NearCameraObservation) -> tuple[NearTargetEvidence, ...]:
    present = near_cargo_presence_targets(observation)
    return tuple(t for t in observation.targets if t.half_clamped and _instance_usable(t)
                 and (t.appearance_class in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE}
                      or t in present))


def observe_near_cargo(observation: NearCameraObservation, *,
                       exclude_half_clamped_blue: bool = False) -> NearCargo:
    # Closed interior is a measured installation profile, not a guessed visible
    # tip. It remains usable when cargo covers a closed jaw's distal cap.
    if exclude_half_clamped_blue:
        half = _usable_half_clamped_targets(observation)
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
    for kind, single_area in zip(supplies, observation.single_supply_area_px):
        members = [t for t in targets if t.appearance_class is kind]
        resolved = [t for t in members if t.instances_resolved
                    and (t.inside_closed_gripper or (include_half_clamped and t.half_clamped))]
        uncertain_area = sum(occupied_area(t) for t in members if t not in resolved)
        # Resolved targets are individual objects. Area estimates only the
        # unresolved remainder; never compete with counts of known instances.
        whole = math.floor(uncertain_area / single_area)
        next_boundary = (whole + observation.supply_count_round_up_fraction) * single_area
        estimate = whole + int(uncertain_area >= next_boundary)
        counts[kind] = len(resolved) + estimate
    count_resolved = all(_count_usable(t) and (
        t.appearance_class not in supplies or counts[t.appearance_class] > 0) for t in targets)
    return NearCargo(targets, count_resolved, (ratios[0], ratios[1]),
                     observation.supply_count_round_up_fraction,
                     frozenset(t.appearance_class for t in targets), counts)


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
                         expected_classes: tuple[TargetClass, ...] = ()) -> tuple[TargetClass, ...]:
    """Return resolved actual cargo accepted by the active load checks."""
    cargo = observe_near_cargo(observation)
    if (not cargo.targets or not cargo.count_resolved
            or near_cargo_violation(cargo, first_delivery=first_delivery, capacity=capacity,
                                   load_violation_checks_enabled=load_violation_checks_enabled,
                                   expected_classes=expected_classes)):
        return ()
    return cargo.classes


def half_clamped_adjustment(observation: NearCameraObservation, *, first_delivery: bool,
                            capacity: int,
                            illegal_retreat_distance_m: float = 0.06) -> float | None:
    """Signed metres from observed near cargo and usable jaw-straddling objects."""
    half_cargo = _cargo_from_targets(_usable_half_clamped_targets(observation),
                                    observation, include_half_clamped=True)
    half = tuple(t for t in half_cargo.targets if t.appearance_class not in {
        TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE} or t.appearance_class in half_cargo.classes)
    if not half:
        return None
    cargo = observe_near_cargo(observation)
    predicted = _cargo_from_targets(cargo.targets + tuple(t for t in half if t not in cargo.targets),
                                    observation, include_half_clamped=True)
    predicted = replace(predicted, present_classes=predicted.present_classes | cargo.present_classes)
    classes = _cargo_rule_classes(predicted)
    # Unrelated uncertain supply shapes do not make a reliable half-clamp illegal.
    count_sufficient = predicted.count_resolved or (
        not first_delivery and all(c in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE} for c in classes))
    legal = count_sufficient and near_cargo_violation(
        predicted, first_delivery=first_delivery, capacity=capacity) is None
    return .03 if legal else -illegal_retreat_distance_m


def closure_ready(observation: NearCameraObservation,
                  expected_classes: tuple[TargetClass, ...], *, min_inside_fraction: float = 0.80) -> bool:
    """Require each usable visible silhouette to reach the closed-envelope threshold."""
    targets = tuple(target for target in observation.targets
                    if target.closed_overlap_fraction >= min_inside_fraction)
    enclosed = Counter(_cargo_from_targets(tuple(t for t in targets if _count_usable(t)),
                                          observation).classes)
    if expected_classes == (TargetClass.ORANGE_INJURED,):
        targets = _cargo_from_targets(targets, observation).targets
        return (len(targets) == 1 and _count_usable(targets[0])
                and targets[0].appearance_class is TargetClass.ORANGE_INJURED)
    # The configured visible area fraction is enough even across the tips.
    # Closing still goes through real stationary telemetry and post-close rules.
    # Already carried members remain in expected_classes during supplementary
    # pickup, so their presence alone cannot finish the next action.
    # Extra objects are examined after closure, rather than preventing entry or
    # causing a release while the arms are still gathering the planned members.
    expected = Counter(expected_classes)
    return bool(expected) and not (expected - enclosed)


def near_observation_current(observation: NearCameraObservation | None, now_ns: int,
                             *, floor_ns: int, max_age_ns: int) -> bool:
    return (observation is not None and observation.camera_id == "near" and observation.coordinate_system == "raw_pixel"
            and floor_ns <= observation.captured_timestamp_ns <= observation.published_timestamp_ns <= now_ns
            and 0 <= now_ns-observation.captured_timestamp_ns <= max_age_ns)
