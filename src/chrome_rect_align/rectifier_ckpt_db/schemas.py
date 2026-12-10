"""Data contracts and errors for SQLite WAL rectifier checkpoint persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from chrome_rect_align.tank_cell_reducer.schemas import TankCellAccumulator


class CheckpointStoreError(Exception):
    """Base error for rectifier checkpoint database operations."""


class OptimisticLockError(CheckpointStoreError):
    """Raised when expected_state_version does not match the persisted checkpoint."""


class CommitConflictError(CheckpointStoreError):
    """Raised when a commit_key is replayed with a conflicting payload digest."""


class RuleVersionNotFoundError(CheckpointStoreError):
    """Raised when switching or rolling back to an unknown rule_version."""


class CommitNotFoundError(CheckpointStoreError):
    """Raised when retracting an unknown or already-retracted commit_key."""


@dataclass(frozen=True)
class BathRuleVersion:
    """Persisted chromic-acid plating bath formula version record."""

    rule_version: int
    target_cd_ma: float
    max_cd_delta: float
    burn_threshold: float
    max_grad_norm: float
    learning_rate: float
    status: str
    created_at_ms: int
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JigCommitRecord:
    """Idempotent ledger entry for one committed jig batch."""

    commit_key: str
    tank_id: str
    rule_version: int
    watermark_ms: int
    sample_count: int
    active_count: int
    payload_digest: str
    status: str
    retracted: bool
    committed_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TankCheckpointRecord:
    """Version-isolated persisted tank checkpoint including serialized Decimal accumulator."""

    tank_id: str
    rule_version: int
    state_version: int
    watermark_ms: int
    active_count: int
    masked_count: int
    mean_cd: str
    std_cd: str
    grad_norm: str
    burn_quarantined: int
    accumulator: TankCellAccumulator
    updated_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("accumulator", None)
        return data


@dataclass(frozen=True)
class CommitOutcome:
    """Result of an atomic idempotent tank checkpoint commit."""

    commit_key: str
    idempotent_replay: bool
    checkpoint: TankCheckpointRecord


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of activating or rolling back bath_rule_versions."""

    previous_version: int
    active_version: int
    active_rule: BathRuleVersion
    isolated_checkpoint_count: int
