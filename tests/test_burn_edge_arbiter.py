"""Unit tests for burn_edge_arbiter overflow-safe weights and outlier quarantine."""

from __future__ import annotations

import math
import unittest

from chrome_rect_align.anode_jig_loader import (
    JigCurrentSample,
    LoaderPolicy,
    ingest_jig_samples,
)
from chrome_rect_align.bath_ampere_norm import (
    BathNormRule,
    normalize_tank_samples,
)
from chrome_rect_align.burn_edge_arbiter import (
    BurnArbiterPolicy,
    BurnEdgeArbiter,
    compute_stable_risk_weights,
    evaluate_tank_burn_risk,
)
from chrome_rect_align.tank_cell_reducer import (
    reduce_shard,
    summarize_accumulator,
)


class TestBurnEdgeArbiter(unittest.TestCase):
    """Verify overflow/underflow-safe weighting, quarantine thresholds, and mask exclusion."""

    def test_extreme_positive_and_negative_scores_never_overflow_or_underflow(self) -> None:
        weights_pos = compute_stable_risk_weights([1200.0, 1199.0, -1200.0])
        weights_neg = compute_stable_risk_weights([-1500.0, -1501.0, -2000.0])
        self.assertTrue(all(math.isfinite(w) and 0.0 <= w <= 1.0 for w in weights_pos))
        self.assertTrue(all(math.isfinite(w) and 0.0 <= w <= 1.0 for w in weights_neg))
        self.assertAlmostEqual(math.fsum(weights_pos), 1.0, places=12)
        self.assertAlmostEqual(math.fsum(weights_neg), 1.0, places=12)
        self.assertGreater(weights_pos[0], weights_pos[1])
        self.assertGreater(weights_neg[0], weights_neg[1])

    def test_non_finite_scores_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_stable_risk_weights([1.0, float("nan")])
        with self.assertRaises(ValueError):
            compute_stable_risk_weights([float("inf"), 0.0])

    def test_edge_burn_spike_is_quarantined_deterministically(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, 1e8 + 1.0, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 1e8 - 1.0, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J3", 3, 9000, 1e8 + 0.5, 55.1),
            JigCurrentSample("TANK-CR01", "S1", "J-BURN", 4, 9000, 1e8 + 300.0, 62.0),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        norm = normalize_tank_samples(
            "TANK-CR01", part.all_in_window, BathNormRule(rule_version=1, target_cd_ma=1e8)
        )
        summary = summarize_accumulator(reduce_shard("TANK-CR01", part.all_in_window, 1))
        report = evaluate_tank_burn_risk(norm, summary, BurnArbiterPolicy(rule_version=1))
        self.assertEqual(report.quarantined_count, 1)
        self.assertAlmostEqual(report.weight_sum, 1.0, places=12)
        burn_ids = [d.jig_id for d in report.decisions if d.status == "BURN_QUARANTINED"]
        self.assertEqual(burn_ids, ["J-BURN"])

    def test_masked_jigs_excluded_from_risk_weight_denominator(self) -> None:
        wm = 10_000
        clean = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, 1e8 + 2.0, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 1e8 + 15.0, 56.0),
        ]
        padded = clean + [
            JigCurrentSample("TANK-CR01", "S1", "DUMMY", 3, 9000, 1e8 + 5000.0, 99.0, is_dummy_cathode=True)
        ]
        rule = BathNormRule(rule_version=1, target_cd_ma=1e8)
        policy = BurnArbiterPolicy(rule_version=1)

        p_clean = ingest_jig_samples(clean, LoaderPolicy(wm))
        r_clean = evaluate_tank_burn_risk(
            normalize_tank_samples("TANK-CR01", p_clean.all_in_window, rule),
            summarize_accumulator(reduce_shard("TANK-CR01", p_clean.all_in_window, 1)),
            policy,
        )
        p_pad = ingest_jig_samples(padded, LoaderPolicy(wm))
        r_pad = evaluate_tank_burn_risk(
            normalize_tank_samples("TANK-CR01", p_pad.all_in_window, rule),
            summarize_accumulator(reduce_shard("TANK-CR01", p_pad.all_in_window, 1)),
            policy,
        )
        active_clean = [d.risk_weight for d in r_clean.decisions if d.status != "MASKED"]
        active_pad = [d.risk_weight for d in r_pad.decisions if d.status != "MASKED"]
        self.assertEqual(active_clean, active_pad)
        masked_decisions = [d for d in r_pad.decisions if d.status == "MASKED"]
        self.assertEqual(len(masked_decisions), 1)
        self.assertEqual(masked_decisions[0].risk_weight, 0.0)

    def test_policy_switch_tightens_burn_quarantine_threshold(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, 1e8 + 5.0, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 1e8 + 90.0, 56.5),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(wm))
        arbiter = BurnEdgeArbiter(BurnArbiterPolicy(rule_version=1, burn_score_threshold=10.0))
        r1 = arbiter.evaluate(
            normalize_tank_samples("TANK-CR01", part.all_in_window, BathNormRule(1, 1e8)),
            summarize_accumulator(reduce_shard("TANK-CR01", part.all_in_window, 1)),
        )
        arbiter.switch_policy(BurnArbiterPolicy(rule_version=2, burn_score_threshold=1.5))
        r2 = arbiter.evaluate(
            normalize_tank_samples("TANK-CR01", part.all_in_window, BathNormRule(2, 1e8)),
            summarize_accumulator(reduce_shard("TANK-CR01", part.all_in_window, 2)),
        )
        self.assertEqual(r1.quarantined_count, 0)
        self.assertGreaterEqual(r2.quarantined_count, 1)

    def test_empty_batch_returns_zero_weight_sum_report(self) -> None:
        part = ingest_jig_samples([], LoaderPolicy(10_000))
        norm = normalize_tank_samples("TANK-CR01", part.all_in_window, BathNormRule(1, 1e8))
        summary = summarize_accumulator(reduce_shard("TANK-CR01", part.all_in_window, 1))
        report = evaluate_tank_burn_risk(norm, summary, BurnArbiterPolicy(1))
        self.assertEqual(report.active_count, 0)
        self.assertEqual(report.weight_sum, 0.0)
        self.assertEqual(report.decisions, ())

    def test_rule_version_mismatch_rejected(self) -> None:
        part = ingest_jig_samples([], LoaderPolicy(10_000))
        norm = normalize_tank_samples("TANK-CR01", part.all_in_window, BathNormRule(1, 1e8))
        summary = summarize_accumulator(reduce_shard("TANK-CR01", part.all_in_window, 1))
        with self.assertRaises(ValueError):
            evaluate_tank_burn_risk(norm, summary, BurnArbiterPolicy(2))


if __name__ == "__main__":
    unittest.main()
