"""Unit tests for ampere_replay_bench five-mode parity, fault replay, and O(N) bench."""

from __future__ import annotations

import unittest

from chrome_rect_align.ampere_replay_bench import (
    AmpereReplayBench,
    generate_synthetic_jigs,
    run_fault_replay,
    run_memory_latency_bench,
    verify_five_mode_parity,
)


class TestAmpereReplayBench(unittest.TestCase):
    """Verify five-mode equivalence, fault replay checks, and bounded O(N) memory."""

    def test_synthetic_generator_is_deterministic_with_seed(self) -> None:
        wm = 1_700_000_100_000
        a = generate_synthetic_jigs(num_items=30, num_tanks=2, watermark_ms=wm, seed=9913)
        b = generate_synthetic_jigs(num_items=30, num_tanks=2, watermark_ms=wm, seed=9913)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 30)

    def test_five_mode_parity_passes_under_tolerance(self) -> None:
        wm = 1_700_000_100_000
        samples = generate_synthetic_jigs(num_items=36, num_tanks=1, watermark_ms=wm, seed=9913)
        report = verify_five_mode_parity(samples, watermark_ms=wm, micro_batch_size=4, seed=9913)
        self.assertTrue(report.passed)
        self.assertLess(report.max_delta, 1e-12)
        self.assertEqual(len(report.snapshots), 5)

    def test_fault_replay_passes_all_seven_scenarios(self) -> None:
        report = run_fault_replay(seed=9913)
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.checks), 7)
        for check in report.checks:
            self.assertTrue(check.passed, f"Check failed: {check.name} ({check.detail})")

    def test_memory_latency_bench_reports_positive_metrics(self) -> None:
        bench = run_memory_latency_bench(items=60, batches=3, tanks=2, seed=9913)
        self.assertEqual(bench.items, 60)
        self.assertEqual(bench.batches, 3)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertGreaterEqual(bench.p95_latency_ms, 0.0)

    def test_streaming_memory_remains_bounded_across_batch_scaling(self) -> None:
        small = run_memory_latency_bench(items=40, batches=2, tanks=2, seed=9913)
        larger = run_memory_latency_bench(items=120, batches=6, tanks=2, seed=9913)
        self.assertLess(larger.peak_memory_kb, max(small.peak_memory_kb * 4.5, 512.0))

    def test_ampere_replay_bench_facade_methods(self) -> None:
        facade = AmpereReplayBench(seed=9913)
        wm = 1_700_000_100_000
        samples = generate_synthetic_jigs(num_items=16, num_tanks=1, watermark_ms=wm, seed=9913)
        self.assertTrue(facade.verify_parity(samples, watermark_ms=wm).passed)
        self.assertTrue(facade.replay_faults().all_passed)
        self.assertEqual(facade.benchmark(items=40, batches=2, tanks=1).items, 40)


if __name__ == "__main__":
    unittest.main()
