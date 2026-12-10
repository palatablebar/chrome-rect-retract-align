"""Unit tests for bath_ampere_norm high-baseline scaling and zero-variance guards."""

from __future__ import annotations

import math
import unittest

from chrome_rect_align.anode_jig_loader import (
    JigCurrentSample,
    LoaderPolicy,
    ingest_jig_samples,
)
from chrome_rect_align.bath_ampere_norm import (
    BathAmpereNormalizer,
    BathNormRule,
    compute_shifted_decimal_stats,
    compute_tank_baseline,
    normalize_tank_samples,
)


class TestBathAmpereNorm(unittest.TestCase):
    """Verify high-baseline cancellation protection, zero-variance guard, and mask isolation."""

    def test_high_baseline_offset_avoids_catastrophic_cancellation(self) -> None:
        base = 100_000_000.0
        values = [base + 0.1, base + 0.2, base + 0.3, base + 0.4]
        anchor, mean_val, std_val = compute_shifted_decimal_stats(values)
        self.assertAlmostEqual(float(anchor), base + 0.1, places=9)
        self.assertAlmostEqual(float(mean_val), base + 0.25, places=9)
        expected_std = math.sqrt(0.0125)
        self.assertLess(abs(float(std_val) - expected_std), 1e-12)

    def test_zero_variance_constant_current_guard(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", f"J{i}", i, 9000, 100_000_000.0, 55.0)
            for i in range(4)
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        rule = BathNormRule(rule_version=1, target_cd_ma=100_000_000.0)
        batch = normalize_tank_samples("TANK-CR01", part.all_in_window, rule)
        self.assertTrue(batch.stats.zero_variance_cd)
        self.assertEqual(batch.stats.std_cd, 0.0)
        for item in batch.active_samples:
            self.assertEqual(item.z_cd, 0.0)
            self.assertEqual(item.target_offset_ratio, 0.0)
            self.assertEqual(item.z_temp, 0.0)

    def test_empty_and_all_masked_tank_guard(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", "D1", 1, 9000, 1e8, 55.0, is_dummy_cathode=True),
            JigCurrentSample("TANK-CR01", "S1", "D2", 2, 9000, None, 55.0, active_mask=False),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        rule = BathNormRule(rule_version=1, target_cd_ma=100_000_000.0)
        batch = normalize_tank_samples("TANK-CR01", part.all_in_window, rule)
        self.assertEqual(batch.stats.active_count, 0)
        self.assertEqual(batch.stats.masked_count, 2)
        self.assertTrue(batch.stats.zero_variance_cd)
        self.assertEqual(len(batch.active_samples), 0)

    def test_masked_samples_do_not_contaminate_baseline_or_z_scores(self) -> None:
        wm = 10_000
        clean = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, 1e8 + 1.0, 54.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 1e8 + 3.0, 56.0),
        ]
        padded = clean + [
            JigCurrentSample("TANK-CR01", "S1", "D1", 3, 9000, 1e8 + 50000.0, 95.0, is_dummy_cathode=True),
            JigCurrentSample("TANK-CR01", "S1", "D2", 4, 9000, 0.0, 10.0, active_mask=False),
        ]
        rule = BathNormRule(rule_version=1, target_cd_ma=1e8)
        b_clean = normalize_tank_samples(
            "TANK-CR01", ingest_jig_samples(clean, LoaderPolicy(wm)).all_in_window, rule
        )
        b_pad = normalize_tank_samples(
            "TANK-CR01", ingest_jig_samples(padded, LoaderPolicy(wm)).all_in_window, rule
        )
        self.assertEqual(b_clean.stats.mean_cd, b_pad.stats.mean_cd)
        self.assertEqual(b_clean.stats.std_cd, b_pad.stats.std_cd)
        self.assertEqual(
            [s.z_cd for s in b_clean.active_samples],
            [s.z_cd for s in b_pad.active_samples],
        )

    def test_rule_version_switch_propagates_target_offset(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, 1e8 + 20.0, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 1e8 + 30.0, 55.5),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        norm = BathAmpereNormalizer(BathNormRule(rule_version=1, target_cd_ma=1e8, max_cd_delta=50.0))
        res_v1 = norm.normalize(part)["TANK-CR01"]
        norm.switch_rule(BathNormRule(rule_version=2, target_cd_ma=1e8 + 25.0, max_cd_delta=25.0))
        res_v2 = norm.normalize(part)["TANK-CR01"]
        self.assertEqual(res_v1.rule_version, 1)
        self.assertEqual(res_v2.rule_version, 2)
        self.assertAlmostEqual(res_v1.active_samples[0].target_offset_ratio, 0.4, places=9)
        self.assertAlmostEqual(res_v2.active_samples[0].target_offset_ratio, -0.2, places=9)

    def test_order_invariance_of_baseline_stats(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", f"J{i}", i, 9000, 1e8 + v, 55.0 + 0.1 * i)
            for i, v in enumerate((0.25, 1.75, -0.5, 2.25, 0.75))
        ]
        rule = BathNormRule(rule_version=1, target_cd_ma=1e8)
        s_fwd = compute_tank_baseline(
            "TANK-CR01", ingest_jig_samples(samples, LoaderPolicy(wm)).all_in_window, rule
        )
        s_rev = compute_tank_baseline(
            "TANK-CR01", ingest_jig_samples(list(reversed(samples)), LoaderPolicy(wm)).all_in_window, rule
        )
        self.assertEqual(s_fwd.mean_cd, s_rev.mean_cd)
        self.assertEqual(s_fwd.std_cd, s_rev.std_cd)
        self.assertEqual(s_fwd.anchor_cd_str, s_rev.anchor_cd_str)

    def test_invalid_rule_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BathNormRule(rule_version=0, target_cd_ma=1e8)
        with self.assertRaises(ValueError):
            BathNormRule(rule_version=1, target_cd_ma=1e8, max_cd_delta=0.0)


if __name__ == "__main__":
    unittest.main()
