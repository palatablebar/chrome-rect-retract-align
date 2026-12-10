"""Data contracts for rectifier output ampere gradient accumulation and scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GradSchedConfig:
    """Versioned rectifier gradient clipping and decay schedule configuration."""

    rule_version: int
    target_cd_ma: float
    max_cd_delta: float = 50.0
    max_grad_norm: float = 2.0
    learning_rate: float = 0.25
    min_lr_ratio: float = 0.1
    total_steps: int = 100

    def __post_init__(self) -> None:
        if self.rule_version <= 0:
            raise ValueError("rule_version must be positive")
        if self.max_cd_delta <= 0.0:
            raise ValueError("max_cd_delta must be positive")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if not (0.0 < self.min_lr_ratio <= 1.0):
            raise ValueError("min_lr_ratio must be in (0, 1]")
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive")


@dataclass(frozen=True)
class RectifierGradAccumulator:
    """Raw Decimal gradient numerator accumulated across micro-batches prior to clipping."""

    tank_id: str
    rule_version: int
    micro_batches: int
    active_count: int
    grad_sum_str: str
    area_weight_sum_str: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize gradient accumulator to JSON-safe dictionary."""
        return {
            "tank_id": self.tank_id,
            "rule_version": self.rule_version,
            "micro_batches": self.micro_batches,
            "active_count": self.active_count,
            "grad_sum_str": self.grad_sum_str,
            "area_weight_sum_str": self.area_weight_sum_str,
        }


@dataclass(frozen=True)
class RectifierStepUpdate:
    """Committed rectifier ampere control update after step-boundary clipping."""

    tank_id: str
    rule_version: int
    step_index: int
    active_count: int
    raw_grad: float
    clipped_grad: float
    grad_norm: float
    was_clipped: bool
    effective_lr: float
    ampere_delta: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize committed gradient step update."""
        return {
            "tank_id": self.tank_id,
            "rule_version": self.rule_version,
            "step_index": self.step_index,
            "active_count": self.active_count,
            "raw_grad": self.raw_grad,
            "clipped_grad": self.clipped_grad,
            "grad_norm": self.grad_norm,
            "was_clipped": self.was_clipped,
            "effective_lr": self.effective_lr,
            "ampere_delta": self.ampere_delta,
        }
