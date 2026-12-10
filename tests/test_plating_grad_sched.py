"""Unit tests for plating_grad_sched micro-batch parity, clipping, and version isolation."""

from __future__ import annotations

import unittest

from chrome_rect_align.anode_jig_loader import (
    JigCurrentSample,
    LoaderPolicy,
    ingest_jig_samples,
)
from chrome_rect_align.plating_grad_sched import (
    GradSchedConfig,
    PlatingGradScheduler,
    accumulate_micro_batch,
    commit_gradient_step,
    compute_cosine_lr,
    empty_grad_accumulator,
    grad_accumulator_from_tank_cell,
    merge_grad_accumulators,
)
from chrome_rect_align.tank_cell_reducer import reduce_shard


class TestPlatingGradSched(unittest.TestCase):
    """Verify exact micro-batch vs full-batch gradient parity, clipping, and rollback isolation."""

    def _samples(self) -> list[JigCurrentSample]:
        wm = 50_000
        deltas = [120.0, -40.0, 210.0, 80.0, 150.0, -20.0]
        return [
            JigCurrentSample("TANK-CR01", f"S{i % 2}", f"J{i}", i, wm - i, 1e8 + d, 55.0)
            for i, d in enumerate(deltas)
        ]

    def test_micro_batch_matches_full_batch_even_when_clipped(self) -> None:
        raw = self._samples()
        part = ingest_jig_samples(raw, LoaderPolicy(watermark_ms=60_000))
        cfg = GradSchedConfig(rule_version=1, target_cd_ma=1e8, max_cd_delta=50.0, max_grad_norm=1.2)

        full_acc = accumulate_micro_batch(empty_grad_accumulator("TANK-CR01", 1), part.all_in_window, cfg)
        full_step = commit_gradient_step(full_acc, cfg, step_index=3)

        micro_acc = empty_grad_accumulator("TANK-CR01", 1)
        for i in range(0, len(part.all_in_window), 2):
            micro_acc = accumulate_micro_batch(micro_acc, part.all_in_window[i : i + 2], cfg)
        micro_step = commit_gradient_step(micro_acc, cfg, step_index=3)

        self.assertTrue(full_step.was_clipped)
        self.assertLess(abs(micro_step.raw_grad - full_step.raw_grad), 1e-12)
        self.assertLess(abs(micro_step.clipped_grad - full_step.clipped_grad), 1e-12)
        self.assertLess(abs(micro_step.ampere_delta - full_step.ampere_delta), 1e-12)

    def test_sharded_merge_matches_tank_cell_derived_gradient(self) -> None:
        raw = self._samples()
        part = ingest_jig_samples(raw, LoaderPolicy(watermark_ms=60_000))
        cfg = GradSchedConfig(rule_version=1, target_cd_ma=1e8, max_cd_delta=50.0)

        left = accumulate_micro_batch(empty_grad_accumulator("TANK-CR01", 1), part.all_in_window[:3], cfg)
        right = accumulate_micro_batch(empty_grad_accumulator("TANK-CR01", 1), part.all_in_window[3:], cfg)
        merged = merge_grad_accumulators(left, right)
        from_cell = grad_accumulator_from_tank_cell(
            reduce_shard("TANK-CR01", part.all_in_window, 1), cfg
        )
        s_merged = commit_gradient_step(merged, cfg, step_index=0)
        s_cell = commit_gradient_step(from_cell, cfg, step_index=0)
        self.assertLess(abs(s_merged.raw_grad - s_cell.raw_grad), 1e-12)

    def test_version_switch_isolates_uncommitted_stale_accumulators(self) -> None:
        raw = self._samples()
        part = ingest_jig_samples(raw, LoaderPolicy(watermark_ms=60_000))
        sched = PlatingGradScheduler(GradSchedConfig(rule_version=1, target_cd_ma=1e8))
        sched.accumulate("TANK-CR01", part.all_in_window[:3])
        self.assertEqual(sched.pending_tanks(), ("TANK-CR01",))

        isolated = sched.switch_config(GradSchedConfig(rule_version=2, target_cd_ma=1e8 + 50.0))
        self.assertEqual(isolated, 1)
        self.assertEqual(sched.pending_tanks(), ())
        empty_commit = sched.commit("TANK-CR01")
        self.assertEqual(empty_commit.active_count, 0)
        self.assertEqual(empty_commit.clipped_grad, 0.0)

    def test_masked_samples_contribute_zero_to_gradient(self) -> None:
        raw = self._samples()[:2]
        padded = raw + [
            JigCurrentSample("TANK-CR01", "S1", "DUMMY", 99, 50_000, 1e8 + 9999.0, 55.0, is_dummy_cathode=True)
        ]
        cfg = GradSchedConfig(rule_version=1, target_cd_ma=1e8)
        g_clean = commit_gradient_step(
            accumulate_micro_batch(
                empty_grad_accumulator("TANK-CR01", 1),
                ingest_jig_samples(raw, LoaderPolicy(60_000)).all_in_window,
                cfg,
            ),
            cfg,
            0,
        )
        g_pad = commit_gradient_step(
            accumulate_micro_batch(
                empty_grad_accumulator("TANK-CR01", 1),
                ingest_jig_samples(padded, LoaderPolicy(60_000)).all_in_window,
                cfg,
            ),
            cfg,
            0,
        )
        self.assertEqual(g_clean.raw_grad, g_pad.raw_grad)
        self.assertEqual(g_clean.active_count, g_pad.active_count)

    def test_cosine_lr_monotonic_decay_and_floor(self) -> None:
        cfg = GradSchedConfig(
            rule_version=1, target_cd_ma=1e8, learning_rate=0.4, min_lr_ratio=0.1, total_steps=10
        )
        lr0 = compute_cosine_lr(0, cfg)
        lr5 = compute_cosine_lr(5, cfg)
        lr10 = compute_cosine_lr(10, cfg)
        lr20 = compute_cosine_lr(20, cfg)
        self.assertAlmostEqual(lr0, 0.4, places=9)
        self.assertGreater(lr0, lr5)
        self.assertGreater(lr5, lr10)
        self.assertAlmostEqual(lr10, 0.04, places=9)
        self.assertAlmostEqual(lr20, 0.04, places=9)

    def test_empty_accumulator_commit_returns_zero_update(self) -> None:
        cfg = GradSchedConfig(rule_version=1, target_cd_ma=1e8)
        update = commit_gradient_step(empty_grad_accumulator("TANK-CR01", 1), cfg, step_index=0)
        self.assertEqual(update.active_count, 0)
        self.assertEqual(update.ampere_delta, 0.0)
        self.assertFalse(update.was_clipped)

    def test_version_mismatch_raises_on_accumulate_and_merge(self) -> None:
        cfg_v2 = GradSchedConfig(rule_version=2, target_cd_ma=1e8)
        acc_v1 = empty_grad_accumulator("TANK-CR01", 1)
        acc_v2 = empty_grad_accumulator("TANK-CR01", 2)
        with self.assertRaises(ValueError):
            accumulate_micro_batch(acc_v1, [], cfg_v2)
        with self.assertRaises(ValueError):
            merge_grad_accumulators(acc_v1, acc_v2)


if __name__ == "__main__":
    unittest.main()
