"""Data contracts for deterministic Decimal rectifier tank shard reduction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

DECIMAL_QUANT_24 = Decimal("1e-24")


@dataclass(frozen=True)
class TankCellAccumulator:
    """Associative, commutative shifted-anchor accumulator serialized as Decimal strings."""

    tank_id: str
    rule_version: int
    active_count: int
    masked_count: int
    anchor_cd: str
    sum_dx_cd: str
    sum_dx2_cd: str
    anchor_temp: str
    sum_dx_temp: str
    sum_dx2_temp: str
    min_cd: str
    max_cd: str
    weighted_amp_sum: str
    total_area_sum: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize accumulator for deterministic checkpoint persistence."""
        return {
            "tank_id": self.tank_id,
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "anchor_cd": self.anchor_cd,
            "sum_dx_cd": self.sum_dx_cd,
            "sum_dx2_cd": self.sum_dx2_cd,
            "anchor_temp": self.anchor_temp,
            "sum_dx_temp": self.sum_dx_temp,
            "sum_dx2_temp": self.sum_dx2_temp,
            "min_cd": self.min_cd,
            "max_cd": self.max_cd,
            "weighted_amp_sum": self.weighted_amp_sum,
            "total_area_sum": self.total_area_sum,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TankCellAccumulator:
        """Reconstruct accumulator from persisted checkpoint dictionary."""
        return cls(
            tank_id=str(payload["tank_id"]),
            rule_version=int(payload["rule_version"]),
            active_count=int(payload["active_count"]),
            masked_count=int(payload["masked_count"]),
            anchor_cd=str(payload["anchor_cd"]),
            sum_dx_cd=str(payload["sum_dx_cd"]),
            sum_dx2_cd=str(payload["sum_dx2_cd"]),
            anchor_temp=str(payload["anchor_temp"]),
            sum_dx_temp=str(payload["sum_dx_temp"]),
            sum_dx2_temp=str(payload["sum_dx2_temp"]),
            min_cd=str(payload["min_cd"]),
            max_cd=str(payload["max_cd"]),
            weighted_amp_sum=str(payload["weighted_amp_sum"]),
            total_area_sum=str(payload["total_area_sum"]),
        )


@dataclass(frozen=True)
class TankCellSummary:
    """Quantized numeric summary derived from a TankCellAccumulator."""

    tank_id: str
    rule_version: int
    active_count: int
    masked_count: int
    mean_cd_str: str
    std_cd_str: str
    mean_cd: float
    std_cd: float
    mean_temp_c: float
    std_temp_c: float
    min_cd: float
    max_cd: float
    area_weighted_cd: float
    digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to JSON-safe dictionary."""
        return {
            "tank_id": self.tank_id,
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "mean_cd_str": self.mean_cd_str,
            "std_cd_str": self.std_cd_str,
            "mean_cd": self.mean_cd,
            "std_cd": self.std_cd,
            "mean_temp_c": self.mean_temp_c,
            "std_temp_c": self.std_temp_c,
            "min_cd": self.min_cd,
            "max_cd": self.max_cd,
            "area_weighted_cd": self.area_weighted_cd,
            "digest": self.digest,
        }
