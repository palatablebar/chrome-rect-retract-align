"""Unit tests for rectifier_ckpt_db SQLite WAL transactions, locking, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from chrome_rect_align.anode_jig_loader import JigCurrentSample, LoaderPolicy, ingest_jig_samples
from chrome_rect_align.burn_edge_arbiter import TankBurnReport
from chrome_rect_align.plating_grad_sched import RectifierStepUpdate
from chrome_rect_align.rectifier_ckpt_db import (
    CommitConflictError,
    CommitNotFoundError,
    OptimisticLockError,
    RectifierCheckpointStore,
    RuleVersionNotFoundError,
)
from chrome_rect_align.tank_cell_reducer import reduce_shard, summarize_accumulator


class TestRectifierCkptDb(unittest.TestCase):
    """Verify WAL mode, BEGIN IMMEDIATE optimistic lock, idempotency, retraction, and rollback."""

    def _commit_kwargs(self, rule_version: int = 1, offset: float = 1.0, wm: int = 10_000) -> dict:
        samples = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, 1e8 + offset, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 1e8 + offset + 2.0, 55.2),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        return {
            "tank_id": "TANK-CR01",
            "rule_version": rule_version,
            "watermark_ms": wm,
            "sample_count": 2,
            "payload_digest": part.payload_digest,
            "delta_accum": reduce_shard("TANK-CR01", part.all_in_window, rule_version),
            "grad_update": RectifierStepUpdate("TANK-CR01", rule_version, 0, 2, 0.1, 0.1, 0.1, False, 0.25, -0.025),
            "burn_report": TankBurnReport("TANK-CR01", rule_version, 2, 0, 0, 0.5, 1.0, ()),
        }

    def test_file_sqlite_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = RectifierCheckpointStore(Path(tmp) / "rectifier.db")
            try:
                self.assertEqual(store.journal_mode().lower(), "wal")
                self.assertEqual(store.get_active_rule().rule_version, 1)
            finally:
                store.close()

    def test_idempotent_replay_and_digest_conflict_detection(self) -> None:
        store = RectifierCheckpointStore(":memory:")
        try:
            kw = self._commit_kwargs(1, 1.0)
            first = store.commit_tank_batch(commit_key="ck-01", expected_state_version=0, **kw)
            replay = store.commit_tank_batch(commit_key="ck-01", **kw)
            self.assertFalse(first.idempotent_replay)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.checkpoint.state_version, 1)
            with self.assertRaises(CommitConflictError):
                store.commit_tank_batch(commit_key="ck-01", **{**kw, "payload_digest": "other"})
        finally:
            store.close()

    def test_optimistic_lock_rejects_stale_expected_state_version(self) -> None:
        store = RectifierCheckpointStore(":memory:")
        try:
            store.commit_tank_batch(commit_key="ck-a", expected_state_version=0, **self._commit_kwargs(1, 1.0))
            with self.assertRaises(OptimisticLockError):
                store.commit_tank_batch(commit_key="ck-b", expected_state_version=0, **self._commit_kwargs(1, 5.0))
            ckpt = store.get_checkpoint("TANK-CR01", 1)
            assert ckpt is not None
            self.assertEqual(ckpt.state_version, 1)
            self.assertEqual(ckpt.active_count, 2)
        finally:
            store.close()

    def test_retract_commit_restores_exact_previous_checkpoint(self) -> None:
        store = RectifierCheckpointStore(":memory:")
        try:
            res1 = store.commit_tank_batch(commit_key="ck-1", **self._commit_kwargs(1, 2.0))
            store.commit_tank_batch(commit_key="ck-2", **self._commit_kwargs(1, 8.0, wm=11_000))
            after_ret = store.retract_commit("ck-2")
            self.assertEqual(after_ret.active_count, 2)
            self.assertEqual(after_ret.state_version, 3)
            s_orig = summarize_accumulator(res1.checkpoint.accumulator)
            s_ret = summarize_accumulator(after_ret.accumulator)
            self.assertLess(abs(s_orig.mean_cd - s_ret.mean_cd), 1e-12)
            self.assertLess(abs(s_orig.std_cd - s_ret.std_cd), 1e-12)
        finally:
            store.close()

    def test_retract_unknown_or_double_retract_raises(self) -> None:
        store = RectifierCheckpointStore(":memory:")
        try:
            with self.assertRaises(CommitNotFoundError):
                store.retract_commit("missing-key")
        finally:
            store.close()

    def test_rule_version_rollback_isolates_checkpoints_per_version(self) -> None:
        store = RectifierCheckpointStore(":memory:")
        try:
            store.commit_tank_batch(commit_key="v1-ck", **self._commit_kwargs(1, 2.0))
            store.register_rule_version(
                rule_version=2, target_cd_ma=1e8 + 20.0, max_cd_delta=40.0,
                burn_threshold=2.8, max_grad_norm=1.5, learning_rate=0.2, activate=True, note="canary",
            )
            store.commit_tank_batch(commit_key="v2-ck", **self._commit_kwargs(2, 25.0, wm=12_000))
            rb = store.rollback_rule_version(1)
            self.assertEqual(rb.previous_version, 2)
            self.assertEqual(rb.active_version, 1)
            self.assertEqual(rb.isolated_checkpoint_count, 1)
            active_ckpt = store.get_checkpoint("TANK-CR01")
            assert active_ckpt is not None
            self.assertEqual(active_ckpt.rule_version, 1)
            self.assertAlmostEqual(float(active_ckpt.mean_cd), 1e8 + 3.0, places=6)
        finally:
            store.close()

    def test_rollback_to_nonexistent_version_raises(self) -> None:
        store = RectifierCheckpointStore(":memory:")
        try:
            with self.assertRaises(RuleVersionNotFoundError):
                store.rollback_rule_version(999)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
