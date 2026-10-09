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
    supply_area_rounding_tolerance_ratio: float
    green_one_to_two_area_ratio_threshold: float
    green_two_to_three_area_ratio_threshold: float
    green_three_to_four_area_ratio_threshold: float

    @property
    def supply_counts(self) -> dict[TargetClass, int]:
        counts = []
        for kind, ratio in zip((TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE),
                               self.supply_area_ratios):
            whole = math.floor(ratio)
            # Ignore one-ULP division roundoff when a green ratio equals a boundary.
            if kind is TargetClass.GREEN_SUPPLY and whole == 1:
                counts.append(1 + int(ratio > math.nextafter(
                    self.green_one_to_two_area_ratio_threshold, math.inf)))
            elif kind is TargetClass.GREEN_SUPPLY and whole == 2:
                counts.append(2 + int(ratio > math.nextafter(
                    self.green_two_to_three_area_ratio_threshold, math.inf)))
            elif kind is TargetClass.GREEN_SUPPLY and whole == 3:
                # Three green blocks can expose extra side area in the closed jaw.
                # Include one-ULP roundoff from the raw-area division at the boundary.
                counts.append(3 + int(ratio >= math.nextafter(
                    self.green_three_to_four_area_ratio_threshold, -math.inf)))
            else:
                counts.append(0 if ratio == 0 else max(1, whole + int(
                    ratio > whole + self.supply_area_rounding_tolerance_ratio)))
        return dict(zip((TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE), counts))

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

    def filter_unexpected_black(self, observation: NearCameraObservation) -> NearCameraObservation:
        """Closed established green cargo cannot acquire a new black class by itself."""
        if (not self.classes or any(c is not TargetClass.GREEN_SUPPLY for c in self.classes)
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
        if observe_near_cargo(observation).targets:
            self.reset()
        else:
            self.frames += 1
        return self.frames >= 3


def observe_near_cargo(observation: NearCameraObservation) -> NearCargo:
    # Closed interior is a measured installation profile, not a guessed visible
    # tip. It remains usable when cargo covers a closed jaw's distal cap.
    targets = tuple(target for target in observation.targets if target.inside_closed_gripper)
    return _cargo_from_targets(targets, observation)


def _cargo_from_targets(targets: tuple[NearTargetEvidence, ...],
                        observation: NearCameraObservation) -> NearCargo:
    supplies = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)
    ratios = tuple(sum(t.visible_area_px for t in targets if t.appearance_class is kind) / single_area
                   for kind, single_area in zip(supplies, observation.single_supply_area_px))
    # Quantity comes from area; shape/instance quality still separately says
    # whether the estimate can replace the previously confirmed full load.
    return NearCargo(targets, all(_count_usable(t) for t in targets),
                     (ratios[0], ratios[1]), observation.supply_area_rounding_tolerance_ratio,
                     observation.green_one_to_two_area_ratio_threshold,
                     observation.green_two_to_three_area_ratio_threshold,
                     observation.green_three_to_four_area_ratio_threshold)


def _count_usable(target: NearTargetEvidence) -> bool:
    # A side/rear top projection may touch the ROI without merging instances.
    # Entry needs majority occupancy and resolved instances, without a tip gate.
    return target.instances_resolved and not (set(target.quality) - {"roi_clipped"})


def closed_cargo_matches(observation: NearCameraObservation,
                         expected_classes: tuple[TargetClass, ...]) -> bool:
    cargo = observe_near_cargo(observation)
    return bool(cargo.targets) and cargo.count_resolved and Counter(cargo.classes) == Counter(expected_classes)


def near_cargo_violation(cargo: NearCargo, *, first_delivery: bool,
                         capacity: int, load_violation_checks_enabled: bool = True) -> str | None:
    """蓝色始终检查；开关只控制已入爪的组合违规，不控制半夹判定。"""
    if not load_violation_checks_enabled:
        return "near_cargo_blue_danger" if TargetClass.BLUE_DANGER in cargo.classes else None
    return _cargo_classes_violation(_cargo_rule_classes(cargo), first_delivery=first_delivery, capacity=capacity)


def capacity_interrupt_allowed(wheel_speeds_m_s: tuple[float | None, float | None],
                               max_speed_m_s: float) -> bool:
    """Only measured wheel speeds strictly below the limit permit capacity interruption."""
    return all(speed is not None and abs(speed) < max_speed_m_s for speed in wheel_speeds_m_s)


def near_cargo_interrupt_reason(cargo: NearCargo, *, first_delivery: bool,
                                capacity: int, load_violation_checks_enabled: bool,
                                wheel_speeds_m_s: tuple[float | None, float | None],
                                capacity_interrupt_max_speed_m_s: float) -> str | None:
    """Phase-independent action interruption; quantity legality remains a separate check."""
    if not load_violation_checks_enabled:
        return "near_cargo_blue_danger" if TargetClass.BLUE_DANGER in cargo.classes else None
    return _cargo_classes_violation(
        _cargo_rule_classes(cargo), first_delivery=first_delivery, capacity=capacity,
        check_capacity=capacity_interrupt_allowed(wheel_speeds_m_s, capacity_interrupt_max_speed_m_s),
    )


def _cargo_rule_classes(cargo: NearCargo) -> tuple[TargetClass, ...]:
    supplies = (TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE)
    counts = Counter(target.appearance_class for target in cargo.targets
                     if target.appearance_class not in supplies
                     and not (set(target.quality) - {"roi_clipped", "unresolved_contact"}))
    counts.update(cargo.supply_counts)
    # Blue and injured class evidence is never hidden by uncertain geometry.
    counts |= Counter(set(cargo.classes))
    return tuple(kind for kind in dict.fromkeys(cargo.classes) for _ in range(counts[kind]))


def _cargo_classes_violation(classes: tuple[TargetClass, ...], *, first_delivery: bool,
                             capacity: int, check_capacity: bool = True) -> str | None:
    if TargetClass.BLUE_DANGER in classes:
        return "near_cargo_blue_danger"
    # Supply counts come from summed areas, never from separate HSV components.
    if check_capacity and len(classes) > capacity:
        return f"near_cargo_capacity_exceeded:{len(classes)}>{capacity}"
    if TargetClass.ORANGE_INJURED in classes and len(classes) > 1:
        return "near_cargo_injured_mixed_or_multiple"
    # An unresolved silhouette is not evidence of a second injured object.
    # Keep the submitted load; exact-count confirmation remains unresolved.
    # Separate extra components above still establish a rule violation.
    if first_delivery and classes and (len(classes) > 1 or classes[0] is not TargetClass.GREEN_SUPPLY):
        return "near_cargo_first_delivery_requires_single_green"
    return None


def legal_observed_cargo(observation: NearCameraObservation, *, first_delivery: bool,
                         capacity: int, load_violation_checks_enabled: bool = True) -> tuple[TargetClass, ...]:
    """Return resolved actual cargo accepted by the active load checks."""
    cargo = observe_near_cargo(observation)
    if (not cargo.targets or not cargo.count_resolved
            or near_cargo_violation(cargo, first_delivery=first_delivery, capacity=capacity,
                                   load_violation_checks_enabled=load_violation_checks_enabled)):
        return ()
    return cargo.classes


def half_clamped_adjustment(observation: NearCameraObservation, *, first_delivery: bool,
                            capacity: int,
                            illegal_retreat_distance_m: float = 0.06) -> float | None:
    """Signed metres from observed near cargo and usable jaw-straddling objects."""
    half = tuple(t for t in observation.targets if t.half_clamped and _count_usable(t))
    if not half:
        return None
    cargo = observe_near_cargo(observation)
    predicted = _cargo_from_targets(cargo.targets + tuple(t for t in half if not t.inside_closed_gripper),
                                    observation)
    classes = _cargo_rule_classes(predicted)
    # Unrelated uncertain supply shapes do not make a reliable half-clamp illegal.
    count_sufficient = predicted.count_resolved or (
        not first_delivery and all(c in {TargetClass.GREEN_SUPPLY, TargetClass.BLACK_CORE} for c in classes))
    legal = count_sufficient and _cargo_classes_violation(
        classes, first_delivery=first_delivery, capacity=capacity) is None
    return .03 if legal else -illegal_retreat_distance_m


def closure_ready(observation: NearCameraObservation,
                  expected_classes: tuple[TargetClass, ...], *, at_checked_limit: bool = False) -> bool:
    targets = tuple(target for target in observation.targets
                    if (target.inside_closed_gripper if at_checked_limit else target.inside_closure))
    enclosed = Counter(_cargo_from_targets(tuple(t for t in targets if _count_usable(t)),
                                          observation).classes)
    if expected_classes == (TargetClass.ORANGE_INJURED,):
        return (len(targets) == 1 and _count_usable(targets[0])
                and targets[0].appearance_class is TargetClass.ORANGE_INJURED)
    # Majority occupancy is enough even when the visible top crosses the tips.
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
