"""Data contracts for hard-chrome anode jig current-density ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SENTINEL_MISSING_CD = -999.0
SENTINEL_MISSING_TEMP = -999.0


@dataclass(frozen=True)
class JigCurrentSample:
    """Raw current-density and bath-temperature measurement from one anode jig."""

    tank_id: str
    shard_id: str
    jig_id: str
    sample_seq: int
    sample_ts_ms: int
    current_density_ma: float | None
    bath_temp_c: float | None
    cathode_area_dm2: float = 1.0
    is_dummy_cathode: bool = False
    active_mask: bool = True

    def canonical_key(self) -> tuple[str, str, int, str, int]:
        """Deterministic sort key independent of wire arrival order."""
        return (
            self.tank_id,
            self.shard_id,
            self.sample_ts_ms,
            self.jig_id,
            self.sample_seq,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize raw sample to JSON-safe dictionary."""
        return {
            "tank_id": self.tank_id,
            "shard_id": self.shard_id,
            "jig_id": self.jig_id,
            "sample_seq": self.sample_seq,
            "sample_ts_ms": self.sample_ts_ms,
            "current_density_ma": self.current_density_ma,
            "bath_temp_c": self.bath_temp_c,
            "cathode_area_dm2": self.cathode_area_dm2,
            "is_dummy_cathode": self.is_dummy_cathode,
            "active_mask": self.active_mask,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> JigCurrentSample:
        """Parse a sample record from JSON payload with strict type conversion."""
        cd_raw = payload.get("current_density_ma")
        temp_raw = payload.get("bath_temp_c")
        return cls(
            tank_id=str(payload["tank_id"]),
            shard_id=str(payload.get("shard_id", "SHARD-0")),
            jig_id=str(payload["jig_id"]),
            sample_seq=int(payload.get("sample_seq", 0)),
            sample_ts_ms=int(payload["sample_ts_ms"]),
            current_density_ma=None if cd_raw is None else float(cd_raw),
            bath_temp_c=None if temp_raw is None else float(temp_raw),
            cathode_area_dm2=float(payload.get("cathode_area_dm2", 1.0)),
            is_dummy_cathode=bool(payload.get("is_dummy_cathode", False)),
            active_mask=bool(payload.get("active_mask", True)),
        )


@dataclass(frozen=True)
class LoaderPolicy:
    """Causal watermark fence and mask-isolation settings for ingestion."""

    watermark_ms: int
    min_area_dm2: float = 1e-6
    max_batch_chunk: int = 256
    allow_missing_temp: bool = False

    def __post_init__(self) -> None:
        if self.watermark_ms < 0:
            raise ValueError("watermark_ms must be non-negative")
        if self.max_batch_chunk <= 0:
            raise ValueError("max_batch_chunk must be positive")
        if self.min_area_dm2 < 0.0:
            raise ValueError("min_area_dm2 must be non-negative")


@dataclass(frozen=True)
class SanitizedJigSample:
    """Validated and masked sample aligned to deterministic ordering."""

    tank_id: str
    shard_id: str
    jig_id: str
    sample_seq: int
    sample_ts_ms: int
    current_density_ma: float
    bath_temp_c: float
    cathode_area_dm2: float
    is_masked: bool
    mask_reason: str

    def canonical_key(self) -> tuple[str, str, int, str, int]:
        """Deterministic identity key across all downstream stages."""
        return (
            self.tank_id,
            self.shard_id,
            self.sample_ts_ms,
            self.jig_id,
            self.sample_seq,
        )


@dataclass(frozen=True)
class LoadedJigPartition:
    """Partitioned output after watermark fencing, masking, and sorting."""

    watermark_ms: int
    active_samples: tuple[SanitizedJigSample, ...]
    masked_samples: tuple[SanitizedJigSample, ...]
    future_quarantined: tuple[JigCurrentSample, ...]
    payload_digest: str
    tank_ids: tuple[str, ...]
    shard_counts: dict[str, int]

    @property
    def all_in_window(self) -> tuple[SanitizedJigSample, ...]:
        """Return active and masked samples in deterministic canonical order."""
        combined = list(self.active_samples) + list(self.masked_samples)
        combined.sort(key=lambda item: item.canonical_key())
        return tuple(combined)
