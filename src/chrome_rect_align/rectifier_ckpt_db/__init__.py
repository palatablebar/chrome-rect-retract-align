"""Public facade for SQLite WAL rectifier rule-version and checkpoint persistence."""

from .facade import RectifierCheckpointStore
from .schemas import (
    BathRuleVersion,
    CheckpointStoreError,
    CommitConflictError,
    CommitNotFoundError,
    CommitOutcome,
    JigCommitRecord,
    OptimisticLockError,
    RollbackOutcome,
    RuleVersionNotFoundError,
    TankCheckpointRecord,
)

__all__ = [
    "CheckpointStoreError",
    "OptimisticLockError",
    "CommitConflictError",
    "RuleVersionNotFoundError",
    "CommitNotFoundError",
    "BathRuleVersion",
    "JigCommitRecord",
    "TankCheckpointRecord",
    "CommitOutcome",
    "RollbackOutcome",
    "RectifierCheckpointStore",
]
