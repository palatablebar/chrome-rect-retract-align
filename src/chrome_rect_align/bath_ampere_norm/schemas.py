"""Data contracts for high-baseline bath current density normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BathNormRule:
    """Versioned normalization parameters propagated from bath_rule_versions."""

    rule_version: int
    target_cd_ma: float
    max_cd_delta: float = 50.0
    nominal_temp_c: float = 55.0
    temp_scale_c: float = 2.5
    zero_var_eps: float = 1e-12

    def __post_init__(self) -> None:
        if self.rule_version <= 0:
            raise ValueError("rule_version must be positive")
        if self.max_cd_delta <= 0.0:
            raise ValueError("max_cd_delta must be positive")
        if self.temp_scale_c <= 0.0:
            raise ValueError("temp_scale_c must be positive")
        if self.zero_var_eps < 0.0:
            raise ValueError("zero_var_eps must be non-negative")


@dataclass(frozen=True)
class TankBaselineStats:
    """Order-invariant shifted-anchor baseline statistics for one plating tank."""

    tank_id: str
    rule_version: int
    active_count: int
    masked_count: int
    anchor_cd_str: str
    mean_cd: float
    std_cd: float
    mean_temp_c: float
    std_temp_c: float
    zero_variance_cd: bool
    zero_variance_temp: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize tank baseline statistics to JSON-friendly dict."""
        return {
            "tank_id": self.tank_id,
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "anchor_cd_str": self.anchor_cd_str,
            "mean_cd": self.mean_cd,
            "std_cd": self.std_cd,
            "mean_temp_c": self.mean_temp_c,
            "std_temp_c": self.std_temp_c,
            "zero_variance_cd": self.zero_variance_cd,
            "zero_variance_temp": self.zero_variance_temp,
        }


@dataclass(frozen=True)
class NormalizedJigSample:
    """Centered and scaled jig measurement safe against large offsets and zero variance."""

    tank_id: str
    shard_id: str
    jig_id: str
    sample_seq: int
    sample_ts_ms: int
    raw_cd_ma: float
    z_cd: float
    target_offset_ratio: float
    z_temp: float
    cathode_area_dm2: float
    is_masked: bool
    rule_version: int

    def canonical_key(self) -> tuple[str, str, int, str, int]:
        """Deterministic key matching anode_jig_loader ordering."""
        return (
            self.tank_id,
            self.shard_id,
            self.sample_ts_ms,
            self.jig_id,
            self.sample_seq,
        )


@dataclass(frozen=True)
class NormalizedTankBatch:
    """Normalized batch bundle for a single hard-chrome plating tank."""

    tank_id: str
    rule_version: int
    stats: TankBaselineStats
    samples: tuple[NormalizedJigSample, ...]

    @property
    def active_samples(self) -> tuple[NormalizedJigSample, ...]:
        """Return only active normalized samples."""
        return tuple(item for item in self.samples if not item.is_masked)
