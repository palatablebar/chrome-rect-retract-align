"""SQLite WAL checkpoint store with BEGIN IMMEDIATE optimistic locking and rollback.

Retraction contract (work-order hardening):

* Every tank commit retains a deterministic per-commit evidence bundle — the shifted
  Decimal delta accumulator (including batch-local current extremes), the rectifier
  step receipt and the compact burn-edge receipt — so a withdrawal can rebuild the
  whole tank state from the surviving ledger instead of subtracting one aggregate.
* Retraction is therefore exact for mean/std, current min/max extremes, burn counts
  and the persisted rectifier gradient headline.
* Repeating a retract is an idempotent retry: the first call performs the withdrawal
  and bumps ``state_version`` once; later calls return the same corrected checkpoint
  without any further mutation.
* Retracted payload content fingerprints are recorded in ``retraction_tombstones``;
  a late re-upload of the same bad payload (even under a new commit_key) is suppressed
  and never merges back into a checkpoint. Tombstones and retention credentials are
  durable in the SQLite file, so a process restart cannot resurrect the bad batch.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from chrome_rect_align.burn_edge_arbiter.schemas import TankBurnReport
from chrome_rect_align.plating_grad_sched.schemas import RectifierStepUpdate
from chrome_rect_align.tank_cell_reducer.facade import (
    empty_accumulator,
    merge_accumulators,
    summarize_accumulator,
)
from chrome_rect_align.tank_cell_reducer.schemas import TankCellAccumulator

from .schemas import (
    BathRuleVersion,
    CheckpointStoreError,
    CommitConflictError,
    CommitNotFoundError,
    CommitOutcome,
    JigCommitRecord,
    OptimisticLockError,
    RetractReceipt,
    RollbackOutcome,
    RuleVersionNotFoundError,
    TankCheckpointRecord,
)

# Canonical column order for tank_checkpoints (used by explicit-column INSERT/UPSERT).
_CKPT_COLUMNS: tuple[str, ...] = (
    "tank_id", "rule_version", "state_version", "watermark_ms", "active_count",
    "masked_count", "mean_cd", "std_cd", "grad_norm", "burn_quarantined",
    "accum_json", "updated_at_ms", "min_cd", "max_cd", "burn_pinhole_count",
    "burn_max_score", "grad_step_index",
)

# Columns added after the initial snapshot; migrated in place for pre-existing DB files.
_JIG_COMMIT_ADDED_COLUMNS: tuple[tuple[str, str], ...] = (
    ("grad_update_json", "TEXT"),
    ("burn_receipt_json", "TEXT"),
    ("content_fingerprint", "TEXT"),
    ("evidence_tier", "TEXT"),
    ("raw_evidence_json", "TEXT"),
)
_CKPT_ADDED_COLUMNS: tuple[tuple[str, str], ...] = (
    ("min_cd", "TEXT NOT NULL DEFAULT '0'"),
    ("max_cd", "TEXT NOT NULL DEFAULT '0'"),
    ("burn_pinhole_count", "INTEGER NOT NULL DEFAULT 0"),
    ("burn_max_score", "TEXT NOT NULL DEFAULT '0'"),
    ("grad_step_index", "INTEGER NOT NULL DEFAULT 0"),
)

_SCHEMA_STMTS = (
    """CREATE TABLE IF NOT EXISTS bath_rule_versions (
        rule_version INTEGER PRIMARY KEY, target_cd_ma REAL NOT NULL, max_cd_delta REAL NOT NULL,
        burn_threshold REAL NOT NULL, max_grad_norm REAL NOT NULL, learning_rate REAL NOT NULL,
        status TEXT NOT NULL, created_at_ms INTEGER NOT NULL, note TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS jig_commits (
        commit_key TEXT PRIMARY KEY, tank_id TEXT NOT NULL, rule_version INTEGER NOT NULL,
        watermark_ms INTEGER NOT NULL, sample_count INTEGER NOT NULL, active_count INTEGER NOT NULL,
        payload_digest TEXT NOT NULL, status TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0,
        delta_accum_json TEXT NOT NULL, committed_at_ms INTEGER NOT NULL,
        grad_update_json TEXT, burn_receipt_json TEXT, content_fingerprint TEXT,
        evidence_tier TEXT, raw_evidence_json TEXT)""",
    """CREATE TABLE IF NOT EXISTS tank_checkpoints (
        tank_id TEXT NOT NULL, rule_version INTEGER NOT NULL, state_version INTEGER NOT NULL,
        watermark_ms INTEGER NOT NULL, active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL,
        mean_cd TEXT NOT NULL, std_cd TEXT NOT NULL, grad_norm TEXT NOT NULL,
        burn_quarantined INTEGER NOT NULL, accum_json TEXT NOT NULL, updated_at_ms INTEGER NOT NULL,
        min_cd TEXT NOT NULL DEFAULT '0', max_cd TEXT NOT NULL DEFAULT '0',
        burn_pinhole_count INTEGER NOT NULL DEFAULT 0, burn_max_score TEXT NOT NULL DEFAULT '0',
        grad_step_index INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (tank_id, rule_version))""",
    """CREATE TABLE IF NOT EXISTS retraction_tombstones (
        tank_id TEXT NOT NULL, rule_version INTEGER NOT NULL, content_fingerprint TEXT NOT NULL,
        commit_key TEXT NOT NULL, retracted_at_ms INTEGER NOT NULL, sample_count INTEGER NOT NULL DEFAULT 0,
        hit_count INTEGER NOT NULL DEFAULT 0, last_hit_at_ms INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (tank_id, rule_version, content_fingerprint))""",
    """CREATE TABLE IF NOT EXISTS retention_decisions (
        credential_id TEXT PRIMARY KEY, decided_at_ms INTEGER NOT NULL, selected_tier TEXT NOT NULL,
        selection_rule TEXT NOT NULL, red_lines_json TEXT NOT NULL, workload_json TEXT NOT NULL,
        candidates_json TEXT NOT NULL, reason TEXT NOT NULL, decision_hash TEXT NOT NULL,
        tier_override TEXT)""",
    """CREATE INDEX IF NOT EXISTS idx_jig_commits_tank_version
        ON jig_commits(tank_id, rule_version, retracted)""",
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class RectifierCheckpointStore:
    """Thread-safe SQLite WAL store for rule versions, commits, tombstones, and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_path, timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._write_tx() as cur:
            for stmt in _SCHEMA_STMTS:
                cur.execute(stmt)
            row = cur.execute("SELECT COUNT(*) AS cnt FROM bath_rule_versions").fetchone()
            if row is not None and int(row["cnt"]) == 0:
                cur.execute(
                    "INSERT INTO bath_rule_versions VALUES (?,?,?,?,?,?,?,?,?)",
                    (1, 100_000_000.0, 50.0, 3.2, 2.0, 0.25, "ACTIVE", _now_ms(), "default bath recipe"),
                )
        self._migrate_added_columns()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def _migrate_added_columns(self) -> None:
        """Add evidence/headline columns to databases created by earlier snapshots."""
        with self._lock:
            for table, added in (
                ("jig_commits", _JIG_COMMIT_ADDED_COLUMNS),
                ("tank_checkpoints", _CKPT_ADDED_COLUMNS),
            ):
                existing = {str(r["name"]) for r in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
                for column, declaration in added:
                    if column not in existing:
                        self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]) if row is not None else "unknown"

    @staticmethod
    def _to_rule(r: sqlite3.Row) -> BathRuleVersion:
        return BathRuleVersion(
            int(r["rule_version"]), float(r["target_cd_ma"]), float(r["max_cd_delta"]),
            float(r["burn_threshold"]), float(r["max_grad_norm"]), float(r["learning_rate"]),
            str(r["status"]), int(r["created_at_ms"]), str(r["note"]),
        )

    @staticmethod
    def _to_ckpt(r: sqlite3.Row) -> TankCheckpointRecord:
        return TankCheckpointRecord(
            str(r["tank_id"]), int(r["rule_version"]), int(r["state_version"]),
            int(r["watermark_ms"]), int(r["active_count"]), int(r["masked_count"]),
            str(r["mean_cd"]), str(r["std_cd"]), str(r["grad_norm"]), int(r["burn_quarantined"]),
            TankCellAccumulator.from_dict(json.loads(str(r["accum_json"]))), int(r["updated_at_ms"]),
            str(r["min_cd"]) if "min_cd" in r.keys() and r["min_cd"] is not None else "0",
            str(r["max_cd"]) if "max_cd" in r.keys() and r["max_cd"] is not None else "0",
            int(r["burn_pinhole_count"]) if "burn_pinhole_count" in r.keys() and r["burn_pinhole_count"] is not None else 0,
            str(r["burn_max_score"]) if "burn_max_score" in r.keys() and r["burn_max_score"] is not None else "0",
            int(r["grad_step_index"]) if "grad_step_index" in r.keys() and r["grad_step_index"] is not None else 0,
        )

    @staticmethod
    def _to_commit(r: sqlite3.Row) -> JigCommitRecord:
        return JigCommitRecord(
            str(r["commit_key"]), str(r["tank_id"]), int(r["rule_version"]), int(r["watermark_ms"]),
            int(r["sample_count"]), int(r["active_count"]), str(r["payload_digest"]),
            str(r["status"]), bool(int(r["retracted"])), int(r["committed_at_ms"]),
        )

    def _fetch_ckpt_row(self, cur: sqlite3.Cursor, tank_id: str, rule_version: int) -> sqlite3.Row | None:
        return cur.execute("SELECT * FROM tank_checkpoints WHERE tank_id=? AND rule_version=?", (tank_id, rule_version)).fetchone()

    def get_active_rule(self) -> BathRuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM bath_rule_versions WHERE status='ACTIVE' ORDER BY rule_version DESC LIMIT 1").fetchone()
            if row is None:
                raise RuleVersionNotFoundError("No ACTIVE bath_rule_versions entry found")
            return self._to_rule(row)

    def list_rule_versions(self) -> tuple[BathRuleVersion, ...]:
        with self._lock:
            return tuple(self._to_rule(r) for r in self._conn.execute("SELECT * FROM bath_rule_versions ORDER BY rule_version ASC").fetchall())

    def register_rule_version(
        self, *, rule_version: int, target_cd_ma: float, max_cd_delta: float,
        burn_threshold: float, max_grad_norm: float, learning_rate: float, activate: bool = True, note: str = "",
    ) -> BathRuleVersion:
        now_ms, status = _now_ms(), ("ACTIVE" if activate else "RETIRED")
        with self._write_tx() as cur:
            if activate:
                cur.execute("UPDATE bath_rule_versions SET status='RETIRED' WHERE status='ACTIVE'")
            cur.execute("INSERT INTO bath_rule_versions VALUES (?,?,?,?,?,?,?,?,?)",
                        (rule_version, target_cd_ma, max_cd_delta, burn_threshold, max_grad_norm, learning_rate, status, now_ms, note))
        return BathRuleVersion(rule_version, target_cd_ma, max_cd_delta, burn_threshold, max_grad_norm, learning_rate, status, now_ms, note)

    def rollback_rule_version(self, target_version: int) -> RollbackOutcome:
        with self._write_tx() as cur:
            prev_row = cur.execute("SELECT rule_version FROM bath_rule_versions WHERE status='ACTIVE' LIMIT 1").fetchone()
            prev_ver = int(prev_row["rule_version"]) if prev_row is not None else 0
            if cur.execute("SELECT 1 FROM bath_rule_versions WHERE rule_version=?", (target_version,)).fetchone() is None:
                raise RuleVersionNotFoundError(f"Unknown bath_rule_versions id: {target_version}")
            cur.execute("UPDATE bath_rule_versions SET status='RETIRED' WHERE status='ACTIVE'")
            cur.execute("UPDATE bath_rule_versions SET status='ACTIVE' WHERE rule_version=?", (target_version,))
            iso = cur.execute("SELECT COUNT(*) AS cnt FROM tank_checkpoints WHERE rule_version!=?", (target_version,)).fetchone()
            active_row = cur.execute("SELECT * FROM bath_rule_versions WHERE rule_version=?", (target_version,)).fetchone()
            assert active_row is not None
            return RollbackOutcome(prev_ver, target_version, self._to_rule(active_row), int(iso["cnt"]) if iso else 0)

    def get_checkpoint(self, tank_id: str, rule_version: int | None = None) -> TankCheckpointRecord | None:
        ver = rule_version if rule_version is not None else self.get_active_rule().rule_version
        with self._lock:
            row = self._conn.execute("SELECT * FROM tank_checkpoints WHERE tank_id=? AND rule_version=?", (tank_id, ver)).fetchone()
            return self._to_ckpt(row) if row is not None else None

    def list_checkpoints(self, rule_version: int | None = None) -> tuple[TankCheckpointRecord, ...]:
        ver = rule_version if rule_version is not None else self.get_active_rule().rule_version
        with self._lock:
            return tuple(self._to_ckpt(r) for r in self._conn.execute("SELECT * FROM tank_checkpoints WHERE rule_version=? ORDER BY tank_id ASC", (ver,)).fetchall())

    def list_commits(self, limit: int = 50) -> tuple[JigCommitRecord, ...]:
        with self._lock:
            return tuple(self._to_commit(r) for r in self._conn.execute("SELECT * FROM jig_commits ORDER BY committed_at_ms DESC, commit_key DESC LIMIT ?", (max(1, limit),)).fetchall())

    def ledger_commit_count(self, tank_id: str, rule_version: int) -> int:
        """Number of currently effective (non-retracted) tank commits — the logical step count."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM jig_commits WHERE tank_id=? AND rule_version=? AND retracted=0",
                (tank_id, rule_version),
            ).fetchone()
            return int(row["cnt"]) if row is not None else 0

    def tombstone_exists(self, tank_id: str, rule_version: int, content_fingerprint: str) -> bool:
        if not content_fingerprint:
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM retraction_tombstones WHERE tank_id=? AND rule_version=? AND content_fingerprint=?",
                (tank_id, rule_version, content_fingerprint),
            ).fetchone()
            return row is not None

    def list_tombstones(self, limit: int = 50) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM retraction_tombstones ORDER BY retracted_at_ms DESC, tank_id ASC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return tuple(dict(r) for r in rows)

    def commit_tank_batch(
        self, *, commit_key: str, tank_id: str, rule_version: int, watermark_ms: int, sample_count: int,
        payload_digest: str, delta_accum: TankCellAccumulator, grad_update: RectifierStepUpdate,
        burn_report: TankBurnReport, expected_state_version: int | None = None,
        content_fingerprint: str | None = None, evidence_tier: str | None = None,
        raw_evidence_json: str | None = None,
    ) -> CommitOutcome:
        now_ms = _now_ms()
        grad_json = _canonical_json(grad_update.to_dict())
        burn_json = _canonical_json(burn_report.to_dict())
        tier = evidence_tier or "COMPACT_EVIDENCE"
        with self._write_tx() as cur:
            existing = cur.execute("SELECT * FROM jig_commits WHERE commit_key=?", (commit_key,)).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise CommitConflictError(f"commit_key={commit_key} replayed with mismatched payload_digest")
                ckpt_row = self._fetch_ckpt_row(cur, tank_id, int(existing["rule_version"]))
                if ckpt_row is None:
                    raise CheckpointStoreError("Checkpoint missing for idempotent commit")
                already_retracted = int(existing["retracted"]) == 1
                return CommitOutcome(
                    commit_key, True, self._to_ckpt(ckpt_row),
                    suppressed=already_retracted,
                    suppression_reason="commit_retracted" if already_retracted else None,
                )

            ckpt_row = self._fetch_ckpt_row(cur, tank_id, rule_version)
            current_ver = int(ckpt_row["state_version"]) if ckpt_row is not None else 0
            if expected_state_version is not None and current_ver != expected_state_version:
                raise OptimisticLockError(f"Optimistic lock mismatch for {tank_id}@v{rule_version}: expected={expected_state_version}, actual={current_ver}")

            # Content-addressed tombstone fence: a payload withdrawn earlier (even under a
            # fresh commit_key from a late re-transmission) must never re-enter the tank.
            if content_fingerprint:
                tomb = cur.execute(
                    "SELECT * FROM retraction_tombstones WHERE tank_id=? AND rule_version=? AND content_fingerprint=?",
                    (tank_id, rule_version, content_fingerprint),
                ).fetchone()
                if tomb is not None:
                    cur.execute(
                        "UPDATE retraction_tombstones SET hit_count=hit_count+1, last_hit_at_ms=? "
                        "WHERE tank_id=? AND rule_version=? AND content_fingerprint=?",
                        (now_ms, tank_id, rule_version, content_fingerprint),
                    )
                    blocked_ckpt = self._fetch_ckpt_row(cur, tank_id, rule_version)
                    if blocked_ckpt is None:
                        raise CheckpointStoreError(f"Checkpoint missing while suppressing tombstoned payload for {tank_id}@v{rule_version}")
                    return CommitOutcome(
                        commit_key, True, self._to_ckpt(blocked_ckpt),
                        suppressed=True, suppression_reason="retracted_content_tombstone",
                    )

            base_acc = empty_accumulator(tank_id, rule_version) if ckpt_row is None else TankCellAccumulator.from_dict(json.loads(str(ckpt_row["accum_json"])))
            merged = merge_accumulators(base_acc, delta_accum)
            summary = summarize_accumulator(merged)
            prev_q = int(ckpt_row["burn_quarantined"]) if ckpt_row is not None else 0
            prev_pin = int(ckpt_row["burn_pinhole_count"]) if ckpt_row is not None and "burn_pinhole_count" in ckpt_row.keys() else 0
            prev_max_score = float(str(ckpt_row["burn_max_score"])) if ckpt_row is not None and "burn_max_score" in ckpt_row.keys() and ckpt_row["burn_max_score"] is not None else 0.0
            prev_wm = int(ckpt_row["watermark_ms"]) if ckpt_row is not None else 0
            burn_max_score = max(prev_max_score, float(burn_report.max_raw_score))

            cur.execute(
                """INSERT INTO jig_commits (
                       commit_key, tank_id, rule_version, watermark_ms, sample_count, active_count,
                       payload_digest, status, retracted, delta_accum_json, committed_at_ms,
                       grad_update_json, burn_receipt_json, content_fingerprint, evidence_tier, raw_evidence_json
                   ) VALUES (?,?,?,?,?,?,?,?,0,?,?,?,?,?,?,?)""",
                (commit_key, tank_id, rule_version, watermark_ms, sample_count, delta_accum.active_count,
                 payload_digest, "COMMITTED", json.dumps(delta_accum.to_dict(), sort_keys=True), now_ms,
                 grad_json, burn_json, content_fingerprint, tier, raw_evidence_json),
            )
            cur.execute(
                """INSERT INTO tank_checkpoints (
                       tank_id, rule_version, state_version, watermark_ms, active_count, masked_count,
                       mean_cd, std_cd, grad_norm, burn_quarantined, accum_json, updated_at_ms,
                       min_cd, max_cd, burn_pinhole_count, burn_max_score, grad_step_index
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(tank_id, rule_version) DO UPDATE SET state_version=excluded.state_version,
                   watermark_ms=excluded.watermark_ms, active_count=excluded.active_count, masked_count=excluded.masked_count,
                   mean_cd=excluded.mean_cd, std_cd=excluded.std_cd, grad_norm=excluded.grad_norm,
                   burn_quarantined=excluded.burn_quarantined, accum_json=excluded.accum_json, updated_at_ms=excluded.updated_at_ms,
                   min_cd=excluded.min_cd, max_cd=excluded.max_cd, burn_pinhole_count=excluded.burn_pinhole_count,
                   burn_max_score=excluded.burn_max_score, grad_step_index=excluded.grad_step_index""",
                (tank_id, rule_version, current_ver + 1, max(prev_wm, watermark_ms), merged.active_count,
                 merged.masked_count, summary.mean_cd_str, summary.std_cd_str, f"{grad_update.grad_norm:.12f}",
                 prev_q + burn_report.quarantined_count, json.dumps(merged.to_dict(), sort_keys=True), now_ms,
                 merged.min_cd, merged.max_cd, prev_pin + burn_report.pinhole_count,
                 f"{burn_max_score:.12f}", int(grad_update.step_index)),
            )
            saved = self._fetch_ckpt_row(cur, tank_id, rule_version)
            assert saved is not None
            return CommitOutcome(commit_key, False, self._to_ckpt(saved))

    def _surviving_commit_rows(self, cur: sqlite3.Cursor, tank_id: str, rule_version: int) -> tuple[sqlite3.Row, ...]:
        return tuple(
            cur.execute(
                "SELECT * FROM jig_commits WHERE tank_id=? AND rule_version=? AND retracted=0 ORDER BY rowid ASC",
                (tank_id, rule_version),
            ).fetchall()
        )

    @staticmethod
    def _rebuild_state(rows: Sequence[sqlite3.Row], tank_id: str, rule_version: int) -> dict[str, Any]:
        """Event-source the exact tank state from surviving per-commit evidence."""
        acc = empty_accumulator(tank_id, rule_version)
        burn_q = burn_pin = 0
        burn_max_score = 0.0
        last_grad: dict[str, Any] | None = None
        last_burn: dict[str, Any] | None = None
        max_wm = 0
        for row in rows:
            delta = TankCellAccumulator.from_dict(json.loads(str(row["delta_accum_json"])))
            acc = merge_accumulators(acc, delta)
            max_wm = max(max_wm, int(row["watermark_ms"]))
            burn_raw = row["burn_receipt_json"] if "burn_receipt_json" in row.keys() else None
            if burn_raw:
                burn = json.loads(str(burn_raw))
                last_burn = burn
                burn_q += int(burn.get("quarantined_count", 0))
                burn_pin += int(burn.get("pinhole_count", 0))
                burn_max_score = max(burn_max_score, float(burn.get("max_raw_score", 0.0) or 0.0))
            grad_raw = row["grad_update_json"] if "grad_update_json" in row.keys() else None
            if grad_raw:
                last_grad = json.loads(str(grad_raw))
        summary = summarize_accumulator(acc)
        if last_grad is not None:
            grad_norm = f"{float(last_grad.get('grad_norm', 0.0)):.12f}"
            grad_step_index = int(last_grad.get("step_index", 0))
        else:
            grad_norm = "0.000000000000"
            grad_step_index = 0
        return {
            "accum": acc,
            "summary": summary,
            "watermark_ms": max_wm,
            "burn_quarantined": burn_q,
            "burn_pinhole_count": burn_pin,
            "burn_max_score": f"{burn_max_score:.12f}",
            "grad_norm": grad_norm,
            "grad_step_index": grad_step_index,
            "restored_gradient": last_grad,
            "restored_burn_receipt": last_burn,
            "commit_count": len(rows),
        }

    def retract_commit_receipt(self, commit_key: str) -> RetractReceipt:
        """Withdraw one committed tank batch and rebuild the tank to the never-committed state.

        Unknown keys raise :class:`CommitNotFoundError`. Already-retracted keys return the
        corrected checkpoint as an idempotent retry without mutating version or state.
        """
        now_ms = _now_ms()
        with self._write_tx() as cur:
            row = cur.execute("SELECT * FROM jig_commits WHERE commit_key=?", (commit_key,)).fetchone()
            if row is None:
                raise CommitNotFoundError(f"Commit {commit_key} not found")
            tank_id, rule_ver = str(row["tank_id"]), int(row["rule_version"])
            ckpt_row = self._fetch_ckpt_row(cur, tank_id, rule_ver)
            if ckpt_row is None:
                raise CheckpointStoreError(f"Checkpoint missing for {tank_id}@v{rule_ver}")

            if int(row["retracted"]) == 1:
                saved = self._to_ckpt(ckpt_row)
                survivors = self._surviving_commit_rows(cur, tank_id, rule_ver)
                rebuilt = self._rebuild_state(survivors, tank_id, rule_ver)
                tomb_row = None
                fp = row["content_fingerprint"] if "content_fingerprint" in row.keys() else None
                if fp:
                    tomb_row = cur.execute(
                        "SELECT * FROM retraction_tombstones WHERE tank_id=? AND rule_version=? AND content_fingerprint=?",
                        (tank_id, rule_ver, str(fp)),
                    ).fetchone()
                return RetractReceipt(
                    commit_key=commit_key, tank_id=tank_id, rule_version=rule_ver,
                    retracted_now=False, idempotent_retry=True, checkpoint=saved,
                    rebuilt_from_commits=int(rebuilt["commit_count"]),
                    restored_gradient=rebuilt["restored_gradient"],
                    restored_burn_receipt=rebuilt["restored_burn_receipt"],
                    tombstone=dict(tomb_row) if tomb_row is not None else None,
                )

            fingerprint = row["content_fingerprint"] if "content_fingerprint" in row.keys() else None
            sample_count = int(row["sample_count"])

            # 1) Ledger tombstone marker for the exact key.
            cur.execute("UPDATE jig_commits SET retracted=1, status='RETRACTED' WHERE commit_key=?", (commit_key,))

            # 2) Durable content tombstone so restarted processes and fresh-key late
            #    re-transmissions cannot merge the same bad payload back.
            tombstone_dict: dict[str, Any] | None = None
            if fingerprint:
                cur.execute(
                    """INSERT INTO retraction_tombstones
                           (tank_id, rule_version, content_fingerprint, commit_key, retracted_at_ms,
                            sample_count, hit_count, last_hit_at_ms)
                       VALUES (?,?,?,?,?,?,0,0)
                       ON CONFLICT(tank_id, rule_version, content_fingerprint) DO UPDATE SET
                           commit_key=excluded.commit_key, retracted_at_ms=excluded.retracted_at_ms,
                           sample_count=excluded.sample_count""",
                    (tank_id, rule_ver, str(fingerprint), commit_key, now_ms, sample_count),
                )
                tomb_row = cur.execute(
                    "SELECT * FROM retraction_tombstones WHERE tank_id=? AND rule_version=? AND content_fingerprint=?",
                    (tank_id, rule_ver, str(fingerprint)),
                ).fetchone()
                tombstone_dict = dict(tomb_row) if tomb_row is not None else None

            # 3) Exact event-sourced rebuild from every surviving commit of this tank/version.
            survivors = self._surviving_commit_rows(cur, tank_id, rule_ver)
            rebuilt = self._rebuild_state(survivors, tank_id, rule_ver)
            acc = rebuilt["accum"]
            summary = rebuilt["summary"]

            # 4) Persist the corrected checkpoint. One retraction = exactly one version bump;
            #    the idempotent retry branch above never reaches this UPDATE.
            cur.execute(
                """UPDATE tank_checkpoints SET state_version=?, watermark_ms=?, active_count=?,
                       masked_count=?, mean_cd=?, std_cd=?, grad_norm=?, burn_quarantined=?,
                       accum_json=?, updated_at_ms=?, min_cd=?, max_cd=?, burn_pinhole_count=?,
                       burn_max_score=?, grad_step_index=?
                   WHERE tank_id=? AND rule_version=?""",
                (int(ckpt_row["state_version"]) + 1, int(rebuilt["watermark_ms"]), acc.active_count,
                 acc.masked_count, summary.mean_cd_str, summary.std_cd_str, rebuilt["grad_norm"],
                 int(rebuilt["burn_quarantined"]), json.dumps(acc.to_dict(), sort_keys=True), now_ms,
                 acc.min_cd, acc.max_cd, int(rebuilt["burn_pinhole_count"]), rebuilt["burn_max_score"],
                 int(rebuilt["grad_step_index"]), tank_id, rule_ver),
            )
            saved_row = self._fetch_ckpt_row(cur, tank_id, rule_ver)
            assert saved_row is not None
            return RetractReceipt(
                commit_key=commit_key, tank_id=tank_id, rule_version=rule_ver,
                retracted_now=True, idempotent_retry=False, checkpoint=self._to_ckpt(saved_row),
                rebuilt_from_commits=int(rebuilt["commit_count"]),
                restored_gradient=rebuilt["restored_gradient"],
                restored_burn_receipt=rebuilt["restored_burn_receipt"],
                tombstone=tombstone_dict,
            )

    def retract_commit(self, commit_key: str) -> TankCheckpointRecord:
        """Backward-compatible retract entry returning the corrected checkpoint record."""
        return self.retract_commit_receipt(commit_key).checkpoint

    # -- Retention granularity adjudication credentials ---------------------------------

    def record_retention_decision(self, decision: dict[str, Any]) -> str:
        credential_id = str(decision["credential_id"])
        override = decision.get("tier_override")
        with self._write_tx() as cur:
            cur.execute(
                """INSERT INTO retention_decisions
                       (credential_id, decided_at_ms, selected_tier, selection_rule, red_lines_json,
                        workload_json, candidates_json, reason, decision_hash, tier_override)
                   VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(credential_id) DO UPDATE SET
                       decided_at_ms=excluded.decided_at_ms, selected_tier=excluded.selected_tier,
                       selection_rule=excluded.selection_rule, red_lines_json=excluded.red_lines_json,
                       workload_json=excluded.workload_json, candidates_json=excluded.candidates_json,
                       reason=excluded.reason, decision_hash=excluded.decision_hash,
                       tier_override=excluded.tier_override""",
                (credential_id, int(decision["decided_at_ms"]), str(decision["selected_tier"]),
                 str(decision.get("selection_rule", "")), _canonical_json(decision.get("red_lines", {})),
                 _canonical_json(decision.get("workload", {})),
                 _canonical_json(decision.get("candidates", [])), str(decision.get("reason", "")),
                 str(decision.get("decision_hash", "")),
                 None if override is None else str(override)),
            )
        return credential_id

    def list_retention_decisions(self, limit: int = 10) -> tuple[dict[str, Any], ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM retention_decisions ORDER BY decided_at_ms DESC, credential_id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            result.append({
                "credential_id": str(r["credential_id"]),
                "decided_at_ms": int(r["decided_at_ms"]),
                "selected_tier": str(r["selected_tier"]),
                "selection_rule": str(r["selection_rule"]),
                "red_lines": json.loads(str(r["red_lines_json"])),
                "workload": json.loads(str(r["workload_json"])),
                "candidates": json.loads(str(r["candidates_json"])),
                "reason": str(r["reason"]),
                "decision_hash": str(r["decision_hash"]),
                "tier_override": r["tier_override"] if "tier_override" in r.keys() else None,
            })
        return tuple(result)

    def latest_retention_decision(self) -> dict[str, Any] | None:
        decisions = self.list_retention_decisions(limit=1)
        return decisions[0] if decisions else None
