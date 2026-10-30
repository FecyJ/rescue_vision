"""按载荷分区的入口蓝块触发侧面投递参数。"""
from __future__ import annotations

from dataclasses import dataclass
import math

from rescue_vision.geometry.types import FieldPoint


@dataclass(frozen=True, slots=True)
class D3DeliveryConfig:
    enabled: bool = False
    red_material_point_field: FieldPoint = FieldPoint(-630.0, 1310.0)
    front_depth_mm: float = 200.0
    exit_distance_m: float = 0.3
    return_turn_deg: float = 50.0
    return_forward_distance_m: float = 0.8

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"d3_delivery.enabled must be bool, got {self.enabled!r}.")
        point = self.red_material_point_field
        if not isinstance(point, FieldPoint):
            raise ValueError(f"d3_delivery.red_material_point_field must be FieldPoint, got {point!r}.")
        for name, value in (
            ("red_material_point_field.x", point.x),
            ("red_material_point_field.y", point.y),
            ("front_depth_mm", self.front_depth_mm),
            ("exit_distance_m", self.exit_distance_m),
            ("return_turn_deg", self.return_turn_deg),
            ("return_forward_distance_m", self.return_forward_distance_m),
        ):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or (not name.startswith("red_material_point_field") and value <= 0)):
                raise ValueError(f"invalid d3_delivery.{name}={value!r}.")
