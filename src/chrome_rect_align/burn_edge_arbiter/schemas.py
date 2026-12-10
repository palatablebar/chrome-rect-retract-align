"""Data contracts for hard-chrome workpiece edge-burn and pinhole arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BurnArbiterPolicy:
    """Versioned burn-edge and pinhole drift thresholds."""

    rule_version: int
    burn_score_threshold: float = 3.2
    pinhole_z_threshold: float = 2.5
    temp_weight: float = 0.6
    offset_weight: float = 1.4
    logit_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.rule_version <= 0:
            raise ValueError("rule_version must be positive")
        if self.burn_score_threshold <= 0.0:
            raise ValueError("burn_score_threshold must be positive")
        if self.pinhole_z_threshold <= 0.0:
            raise ValueError("pinhole_z_threshold must be positive")
        if self.logit_scale <= 0.0:
            raise ValueError("logit_scale must be positive")


@dataclass(frozen=True)
class JigBurnDecision:
    """Risk weight and quarantine verdict for one jig measurement."""

    tank_id: str
    shard_id: str
    jig_id: str
    sample_seq: int
    raw_score: float
    risk_weight: float
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize jig burn verdict to JSON-safe dict."""
        return {
            "tank_id": self.tank_id,
            "shard_id": self.shard_id,
            "jig_id": self.jig_id,
            "sample_seq": self.sample_seq,
            "raw_score": self.raw_score,
            "risk_weight": self.risk_weight,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class TankBurnReport:
    """Aggregated burn-edge arbitration report for a plating tank."""

    tank_id: str
    rule_version: int
    active_count: int
    quarantined_count: int
    pinhole_count: int
    max_raw_score: float
    weight_sum: float
    decisions: tuple[JigBurnDecision, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize tank burn report to JSON-safe dict."""
        return {
            "tank_id": self.tank_id,
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "quarantined_count": self.quarantined_count,
            "pinhole_count": self.pinhole_count,
            "max_raw_score": self.max_raw_score,
            "weight_sum": self.weight_sum,
            "quarantined_jigs": [
                d.jig_id for d in self.decisions if d.status == "BURN_QUARANTINED"
            ],
            "pinhole_jigs": [
                d.jig_id for d in self.decisions if d.status == "PINHOLE_DRIFT"
            ],
        }
