"""Unit tests for tank_cell_reducer 24-digit Decimal shard reduction and retraction."""

from __future__ import annotations

import random
import unittest

from chrome_rect_align.anode_jig_loader import (
    JigCurrentSample,
    LoaderPolicy,
    ingest_jig_samples,
)
from chrome_rect_align.tank_cell_reducer import (
    TankCellAccumulator,
    TankCellReducer,
    empty_accumulator,
    merge_accumulators,
    reduce_shard,
    retract_accumulator,
    summarize_accumulator,
)


class TestTankCellReducer(unittest.TestCase):
    """Verify five-mode exact Decimal equivalence, retraction, and version isolation."""

    def _make_samples(self, count: int = 24) -> list[JigCurrentSample]:
        rng = random.Random(42)
        wm = 100_000
        return [
            JigCurrentSample(
                tank_id="TANK-CR01",
                shard_id=f"SHARD-{i % 3}",
                jig_id=f"JIG-{i:02d}",
                sample_seq=i,
                sample_ts_ms=wm - i,
                current_density_ma=100_000_000.0 + round(rng.uniform(-5.0, 5.0), 4),
                bath_temp_c=55.0 + round(rng.uniform(-1.0, 1.0), 3),
                cathode_area_dm2=round(rng.uniform(0.5, 2.0), 3),
            )
            for i in range(count)
        ]

    def test_five_mode_exact_decimal_equivalence(self) -> None:
        raw = self._make_samples(24)
        policy = LoaderPolicy(watermark_ms=200_000)

        full_acc = reduce_shard("TANK-CR01", ingest_jig_samples(raw, policy).all_in_window, 1)
        full_sum = summarize_accumulator(full_acc)

        single_acc = empty_accumulator("TANK-CR01", 1)
        for item in raw:
            p = ingest_jig_samples([item], policy)
            single_acc = merge_accumulators(single_acc, reduce_shard("TANK-CR01", p.all_in_window, 1))
        single_sum = summarize_accumulator(single_acc)

        micro_acc = empty_accumulator("TANK-CR01", 1)
        for i in range(0, len(raw), 5):
            p = ingest_jig_samples(raw[i : i + 5], policy)
            micro_acc = merge_accumulators(micro_acc, reduce_shard("TANK-CR01", p.all_in_window, 1))
        micro_sum = summarize_accumulator(micro_acc)

        shuffled = list(raw)
        random.Random(99).shuffle(shuffled)
        shuf_sum = summarize_accumulator(
            reduce_shard("TANK-CR01", ingest_jig_samples(shuffled, policy).all_in_window, 1)
        )

        reducer = TankCellReducer(rule_version=1)
        sharded_sum = summarize_accumulator(
            reducer.reduce_partition(ingest_jig_samples(raw, policy))["TANK-CR01"]
        )

        for candidate in (single_sum, micro_sum, shuf_sum, sharded_sum):
            self.assertEqual(candidate.digest, full_sum.digest)
            self.assertLess(abs(candidate.mean_cd - full_sum.mean_cd), 1e-12)
            self.assertLess(abs(candidate.std_cd - full_sum.std_cd), 1e-12)
            self.assertLess(abs(candidate.area_weighted_cd - full_sum.area_weighted_cd), 1e-12)

    def test_late_shard_retraction_restores_exact_prior_moments(self) -> None:
        raw = self._make_samples(12)
        policy = LoaderPolicy(watermark_ms=200_000)
        part_a = ingest_jig_samples(raw[:8], policy)
        part_b = ingest_jig_samples(raw[8:], policy)

        acc_a = reduce_shard("TANK-CR01", part_a.all_in_window, 1)
        acc_b = reduce_shard("TANK-CR01", part_b.all_in_window, 1)
        merged = merge_accumulators(acc_a, acc_b)
        retracted = retract_accumulator(merged, acc_b)

        sum_a = summarize_accumulator(acc_a)
        sum_ret = summarize_accumulator(retracted)
        self.assertEqual(sum_ret.active_count, sum_a.active_count)
        self.assertLess(abs(sum_ret.mean_cd - sum_a.mean_cd), 1e-12)
        self.assertLess(abs(sum_ret.std_cd - sum_a.std_cd), 1e-12)

    def test_retract_all_samples_resets_cleanly_to_zero(self) -> None:
        raw = self._make_samples(4)
        part = ingest_jig_samples(raw, LoaderPolicy(watermark_ms=200_000))
        acc = reduce_shard("TANK-CR01", part.all_in_window, 1)
        zeroed = retract_accumulator(acc, acc)
        summary = summarize_accumulator(zeroed)
        self.assertEqual(summary.active_count, 0)
        self.assertEqual(summary.mean_cd, 0.0)
        self.assertEqual(summary.std_cd, 0.0)

    def test_merge_rejects_cross_version_or_cross_tank_accumulators(self) -> None:
        a1 = empty_accumulator("TANK-CR01", 1)
        a2 = empty_accumulator("TANK-CR01", 2)
        b1 = empty_accumulator("TANK-CR02", 1)
        with self.assertRaises(ValueError):
            merge_accumulators(a1, a2)
        with self.assertRaises(ValueError):
            merge_accumulators(a1, b1)

    def test_accumulator_json_roundtrip(self) -> None:
        raw = self._make_samples(6)
        part = ingest_jig_samples(raw, LoaderPolicy(watermark_ms=200_000))
        acc = reduce_shard("TANK-CR01", part.all_in_window, 1)
        restored = TankCellAccumulator.from_dict(acc.to_dict())
        self.assertEqual(acc, restored)

    def test_masked_records_have_zero_effect_on_reduced_moments(self) -> None:
        raw = self._make_samples(6)
        padded = raw + [
            JigCurrentSample("TANK-CR01", "S1", "DUMMY", 99, 100_000, 1e9, 99.0, is_dummy_cathode=True)
        ]
        policy = LoaderPolicy(watermark_ms=200_000)
        s_clean = summarize_accumulator(
            reduce_shard("TANK-CR01", ingest_jig_samples(raw, policy).all_in_window, 1)
        )
        s_pad = summarize_accumulator(
            reduce_shard("TANK-CR01", ingest_jig_samples(padded, policy).all_in_window, 1)
        )
        self.assertEqual(s_clean.digest, s_pad.digest)
        self.assertEqual(s_pad.masked_count, 1)

    def test_retract_rejects_excess_count(self) -> None:
        raw = self._make_samples(4)
        policy = LoaderPolicy(watermark_ms=200_000)
        small = reduce_shard("TANK-CR01", ingest_jig_samples(raw[:2], policy).all_in_window, 1)
        large = reduce_shard("TANK-CR01", ingest_jig_samples(raw, policy).all_in_window, 1)
        with self.assertRaises(ValueError):
            retract_accumulator(small, large)


if __name__ == "__main__":
    unittest.main()
