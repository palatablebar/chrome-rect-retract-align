"""Unit tests for anode_jig_loader ingestion, watermarking, and masking."""

from __future__ import annotations

import math
import unittest

from chrome_rect_align.anode_jig_loader import (
    SENTINEL_MISSING_CD,
    SENTINEL_MISSING_TEMP,
    AnodeJigLoader,
    JigCurrentSample,
    LoaderPolicy,
    ingest_jig_samples,
    iter_bounded_chunks,
    partition_by_tank_and_shard,
)


class TestAnodeJigLoader(unittest.TestCase):
    """Verify causal watermark fencing, zero-contribution masking, and canonical ordering."""

    def test_causal_watermark_quarantines_future_samples(self) -> None:
        wm = 1_700_000_100_000
        samples = [
            JigCurrentSample("TANK-CR01", "SHARD-A", "JIG-01", 1, wm - 100, 100.0, 55.0),
            JigCurrentSample("TANK-CR01", "SHARD-A", "JIG-02", 2, wm, 101.0, 55.1),
            JigCurrentSample("TANK-CR01", "SHARD-A", "JIG-03", 3, wm + 1, 102.0, 55.2),
            JigCurrentSample("TANK-CR01", "SHARD-A", "JIG-04", 4, wm + 5000, 103.0, 55.3),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        self.assertEqual(len(part.active_samples), 2)
        self.assertEqual(len(part.future_quarantined), 2)
        self.assertTrue(all(s.sample_ts_ms <= wm for s in part.all_in_window))

    def test_dummy_cathode_and_inactive_mask_zero_contribution(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, 250.0, 54.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 999.0, 70.0, is_dummy_cathode=True),
            JigCurrentSample("TANK-CR01", "S1", "J3", 3, 9000, 888.0, 60.0, active_mask=False),
            JigCurrentSample("TANK-CR01", "S1", "J4", 4, 9000, 250.0, 55.0, cathode_area_dm2=0.0),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        self.assertEqual(len(part.active_samples), 1)
        self.assertEqual(len(part.masked_samples), 3)
        for masked in part.masked_samples:
            self.assertTrue(masked.is_masked)
            self.assertEqual(masked.current_density_ma, 0.0)
            self.assertEqual(masked.bath_temp_c, 0.0)
            self.assertEqual(masked.cathode_area_dm2, 0.0)

    def test_missing_sentinel_nan_and_inf_are_masked(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 9000, SENTINEL_MISSING_CD, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J2", 2, 9000, 200.0, SENTINEL_MISSING_TEMP),
            JigCurrentSample("TANK-CR01", "S1", "J3", 3, 9000, float("nan"), 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J4", 4, 9000, float("inf"), 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J5", 5, 9000, None, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J6", 6, 9000, 210.0, 55.0),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        self.assertEqual(len(part.active_samples), 1)
        self.assertEqual(part.active_samples[0].jig_id, "J6")
        self.assertEqual(len(part.masked_samples), 5)

    def test_canonical_ordering_and_digest_order_invariance(self) -> None:
        wm = 50_000
        forward = [
            JigCurrentSample("TANK-CR02", "S2", "J2", 2, 4000, 120.5, 55.0),
            JigCurrentSample("TANK-CR01", "S1", "J1", 1, 3000, 110.2, 54.5),
            JigCurrentSample("TANK-CR01", "S2", "J3", 3, 3500, 115.0, 55.2),
        ]
        reversed_order = list(reversed(forward))
        p_fwd = ingest_jig_samples(forward, LoaderPolicy(watermark_ms=wm))
        p_rev = ingest_jig_samples(reversed_order, LoaderPolicy(watermark_ms=wm))
        self.assertEqual(p_fwd.payload_digest, p_rev.payload_digest)
        self.assertEqual(p_fwd.active_samples, p_rev.active_samples)

    def test_partition_by_tank_and_shard_structure(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR02", "SHARD-B", "J1", 1, 9000, 100.0, 55.0),
            JigCurrentSample("TANK-CR01", "SHARD-A", "J2", 2, 9000, 101.0, 55.0),
            JigCurrentSample("TANK-CR01", "SHARD-B", "J3", 3, 9000, 102.0, 55.0),
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        grouped = partition_by_tank_and_shard(part)
        self.assertEqual(list(grouped.keys()), ["TANK-CR01", "TANK-CR02"])
        self.assertEqual(list(grouped["TANK-CR01"].keys()), ["SHARD-A", "SHARD-B"])
        self.assertEqual(len(grouped["TANK-CR02"]["SHARD-B"]), 1)

    def test_loader_from_dicts_and_watermark_update(self) -> None:
        loader = AnodeJigLoader(LoaderPolicy(watermark_ms=1000))
        payloads = [
            {
                "tank_id": "TANK-CR01",
                "shard_id": "SHARD-A",
                "jig_id": "J1",
                "sample_seq": 1,
                "sample_ts_ms": 1500,
                "current_density_ma": 300.0,
                "bath_temp_c": 55.0,
            }
        ]
        p1 = loader.load_from_dicts(payloads)
        self.assertEqual(len(p1.active_samples), 0)
        self.assertEqual(len(p1.future_quarantined), 1)
        loader.update_watermark(2000)
        p2 = loader.load_from_dicts(payloads)
        self.assertEqual(len(p2.active_samples), 1)

    def test_iter_bounded_chunks_and_policy_validation(self) -> None:
        wm = 10_000
        samples = [
            JigCurrentSample("TANK-CR01", "S1", f"J{i}", i, 9000, 100.0 + i, 55.0)
            for i in range(7)
        ]
        part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
        chunks = list(iter_bounded_chunks(part.active_samples, chunk_size=3))
        self.assertEqual([len(c) for c in chunks], [3, 3, 1])
        self.assertTrue(all(math.isfinite(s.current_density_ma) for s in part.active_samples))
        with self.assertRaises(ValueError):
            LoaderPolicy(watermark_ms=-1)
        with self.assertRaises(ValueError):
            list(iter_bounded_chunks(part.active_samples, chunk_size=0))


if __name__ == "__main__":
    unittest.main()
