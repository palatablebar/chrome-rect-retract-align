"""Synthetic hard-chrome plating generator, five-mode parity verifier, and benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from collections.abc import Sequence

from chrome_rect_align.anode_jig_loader import (
    SENTINEL_MISSING_CD, JigCurrentSample, LoaderPolicy, ingest_jig_samples, iter_bounded_chunks,
)
from chrome_rect_align.bath_ampere_norm import BathNormRule, normalize_tank_samples
from chrome_rect_align.burn_edge_arbiter import BurnArbiterPolicy, compute_stable_risk_weights, evaluate_tank_burn_risk
from chrome_rect_align.plating_grad_sched import (
    GradSchedConfig, PlatingGradScheduler, accumulate_micro_batch, commit_gradient_step,
    empty_grad_accumulator, merge_grad_accumulators,
)
from chrome_rect_align.rectifier_ckpt_db import OptimisticLockError, RectifierCheckpointStore
from chrome_rect_align.tank_cell_reducer import (
    empty_accumulator, merge_accumulators, reduce_shard, summarize_accumulator, to_baseline_stats,
)

from .schemas import BenchReport, FaultCheckResult, FaultReplayReport, ModeSnapshot, ParityCheckReport


def generate_synthetic_jigs(
    num_items: int = 48, num_tanks: int = 2, watermark_ms: int = 1_700_000_100_000,
    include_faults: bool = True, seed: int = 9913, baseline_cd_ma: float = 100_000_000.0,
) -> list[JigCurrentSample]:
    """Generate realistic high-baseline chromic-acid plating jig samples."""
    rng, shards = random.Random(seed), ("SHARD-A", "SHARD-B", "SHARD-C")
    samples: list[JigCurrentSample] = []
    for idx in range(num_items):
        ts_ms = watermark_ms - (num_items - idx) * 25
        cd_val: float | None = baseline_cd_ma + round(rng.uniform(-12.5, 12.5), 4)
        temp_c = round(55.0 + rng.uniform(-1.6, 1.6), 3)
        is_dummy, active_mask = False, True
        if include_faults and idx % 17 == 15:
            cd_val, temp_c = baseline_cd_ma + 260.0, 61.5
        elif include_faults and idx % 13 == 11:
            is_dummy, cd_val = True, 0.0
        elif include_faults and idx % 19 == 17:
            active_mask, cd_val = False, SENTINEL_MISSING_CD
        elif include_faults and idx % 23 == 21:
            ts_ms = watermark_ms + 5_000
        samples.append(
            JigCurrentSample(
                f"TANK-CR{(idx % max(1, num_tanks)) + 1:02d}", shards[idx % len(shards)],
                f"JIG-{(idx % 16) + 1:03d}", idx, ts_ms, cd_val, temp_c,
                round(rng.uniform(0.8, 2.4), 3), is_dummy, active_mask,
            )
        )
    return samples


def _eval_mode(
    mode: str, tank_id: str, chunks: Sequence[Sequence[JigCurrentSample]],
    watermark_ms: int, rule_version: int, target_cd_ma: float,
) -> ModeSnapshot:
    policy = LoaderPolicy(watermark_ms=watermark_ms)
    norm_rule = BathNormRule(rule_version=rule_version, target_cd_ma=target_cd_ma)
    grad_cfg = GradSchedConfig(rule_version=rule_version, target_cd_ma=target_cd_ma)
    burn_policy = BurnArbiterPolicy(rule_version=rule_version)
    acc = empty_accumulator(tank_id, rule_version)
    grad_acc = empty_grad_accumulator(tank_id, rule_version)
    all_sanitized = []
    for chunk in chunks:
        part = ingest_jig_samples(chunk, policy)
        tank_samples = [s for s in part.all_in_window if s.tank_id == tank_id]
        all_sanitized.extend(tank_samples)
        acc = merge_accumulators(acc, reduce_shard(tank_id, tank_samples, rule_version))
        part_grad = accumulate_micro_batch(empty_grad_accumulator(tank_id, rule_version), tank_samples, grad_cfg)
        grad_acc = merge_grad_accumulators(grad_acc, part_grad)
    summary = summarize_accumulator(acc)
    step = commit_gradient_step(grad_acc, grad_cfg, step_index=0)
    norm_batch = normalize_tank_samples(tank_id, all_sanitized, norm_rule, precomputed_stats=to_baseline_stats(acc))
    burn_report = evaluate_tank_burn_risk(norm_batch, summary, burn_policy)
    return ModeSnapshot(
        mode, summary.active_count, summary.mean_cd, summary.std_cd,
        step.clipped_grad, burn_report.weight_sum, summary.digest,
    )


def verify_five_mode_parity(
    samples: Sequence[JigCurrentSample], watermark_ms: int, rule_version: int = 1,
    micro_batch_size: int = 5, seed: int = 9913, tolerance: float = 1e-12,
    target_cd_ma: float = 100_000_000.0,
) -> ParityCheckReport:
    """Verify single, micro-batch, full-batch, shuffled, and sharded equivalence."""
    tank_id = sorted({s.tank_id for s in samples})[0] if samples else "TANK-CR01"
    tank_raw = [s for s in samples if s.tank_id == tank_id]
    shuffled = list(tank_raw)
    random.Random(seed + 7).shuffle(shuffled)
    by_shard: dict[str, list[JigCurrentSample]] = {}
    for item in tank_raw:
        by_shard.setdefault(item.shard_id, []).append(item)

    mode_inputs = (
        ("single", [[item] for item in tank_raw]),
        ("micro", [tank_raw[i : i + micro_batch_size] for i in range(0, len(tank_raw), max(1, micro_batch_size))]),
        ("full", [tank_raw]),
        ("shuffled", [shuffled]),
        ("sharded", [by_shard[k] for k in sorted(by_shard)]),
    )
    snapshots = tuple(
        _eval_mode(m, tank_id, chunks, watermark_ms, rule_version, target_cd_ma)
        for m, chunks in mode_inputs
    )
    ref, max_delta, digests_match = snapshots[0], 0.0, True
    for snap in snapshots[1:]:
        max_delta = max(
            max_delta, abs(snap.mean_cd - ref.mean_cd), abs(snap.std_cd - ref.std_cd),
            abs(snap.clipped_grad - ref.clipped_grad), abs(snap.burn_weight_sum - ref.burn_weight_sum),
        )
        if snap.digest != ref.digest or snap.active_count != ref.active_count:
            digests_match = False
    return ParityCheckReport(tank_id, max_delta <= tolerance and digests_match, max_delta, tolerance, snapshots)


def run_fault_replay(seed: int = 9913) -> FaultReplayReport:
    """Execute deterministic parity, cancellation, mask, watermark, lock, and rollback checks."""
    wm = 1_700_000_100_000
    samples = generate_synthetic_jigs(num_items=36, num_tanks=1, watermark_ms=wm, seed=seed)
    parity = verify_five_mode_parity(samples, watermark_ms=wm, seed=seed)
    hi_samples = [JigCurrentSample("TANK-CR01", "S1", f"J{i}", i, wm - 10, 1e8 + v, 55.0) for i, v in enumerate((0.1, 0.2, 0.3, 0.4))]
    hi_part = ingest_jig_samples(hi_samples, LoaderPolicy(watermark_ms=wm))
    hi_sum = summarize_accumulator(reduce_shard("TANK-CR01", hi_part.all_in_window, 1))
    std_err = abs(hi_sum.std_cd - math.sqrt(0.0125))

    padded = hi_samples + [
        JigCurrentSample("TANK-CR01", "S1", "DUMMY", 99, wm - 5, 999999.0, 99.0, is_dummy_cathode=True),
        JigCurrentSample("TANK-CR01", "S1", "OFF", 100, wm - 5, float("nan"), 55.0, active_mask=False),
    ]
    pad_sum = summarize_accumulator(reduce_shard("TANK-CR01", ingest_jig_samples(padded, LoaderPolicy(wm)).all_in_window, 1))
    pad_delta = abs(pad_sum.mean_cd - hi_sum.mean_cd) + abs(pad_sum.std_cd - hi_sum.std_cd)
    fut_part = ingest_jig_samples(samples, LoaderPolicy(watermark_ms=wm))
    ext_w = compute_stable_risk_weights([1200.0, -1200.0, 0.0])
    ext_err = abs(math.fsum(ext_w) - 1.0)

    checks: list[FaultCheckResult] = [
        FaultCheckResult("five_mode_parity", parity.passed, f"max_delta={parity.max_delta:.3e}", parity.max_delta),
        FaultCheckResult("high_baseline_cancellation", std_err < 1e-12, f"std_err={std_err:.3e}", std_err),
        FaultCheckResult("padding_mask_isolation", pad_delta == 0.0 and pad_sum.active_count == hi_sum.active_count, f"pad_delta={pad_delta:.3e}", pad_delta),
        FaultCheckResult("causal_watermark_fence", len(fut_part.future_quarantined) > 0 and all(s.sample_ts_ms <= wm for s in fut_part.all_in_window), f"future_quarantined={len(fut_part.future_quarantined)}", float(len(fut_part.future_quarantined))),
        FaultCheckResult("extreme_burn_weights", all(math.isfinite(w) and w >= 0.0 for w in ext_w) and ext_err < 1e-12, f"weight_sum_err={ext_err:.3e}", ext_err),
    ]

    store = RectifierCheckpointStore(":memory:")
    try:
        rule1 = store.get_active_rule()
        acc1 = reduce_shard("TANK-CR01", hi_part.all_in_window, 1)
        sched = PlatingGradScheduler(GradSchedConfig(1, rule1.target_cd_ma))
        sched.accumulate("TANK-CR01", hi_part.all_in_window)
        step1 = sched.commit("TANK-CR01")
        burn1 = evaluate_tank_burn_risk(
            normalize_tank_samples("TANK-CR01", hi_part.all_in_window, BathNormRule(1, rule1.target_cd_ma)),
            summarize_accumulator(acc1), BurnArbiterPolicy(1),
        )
        kw = dict(tank_id="TANK-CR01", rule_version=1, watermark_ms=wm, sample_count=len(hi_samples),
                  payload_digest=hi_part.payload_digest, delta_accum=acc1, grad_update=step1, burn_report=burn1)
        first = store.commit_tank_batch(commit_key="replay-k1", expected_state_version=0, **kw)
        dup = store.commit_tank_batch(commit_key="replay-k1", **kw)
        lock_rejected = False
        try:
            store.commit_tank_batch(commit_key="replay-k2", expected_state_version=0, **kw)
        except OptimisticLockError:
            lock_rejected = True
        checks.append(FaultCheckResult("idempotent_and_optimistic_lock", not first.idempotent_replay and dup.idempotent_replay and lock_rejected, f"dup_replay={dup.idempotent_replay},lock_rejected={lock_rejected}"))

        retracted = store.retract_commit("replay-k1")
        store.register_rule_version(rule_version=2, target_cd_ma=100_000_010.0, max_cd_delta=40.0, burn_threshold=2.8, max_grad_norm=1.5, learning_rate=0.2)
        sched.accumulate("TANK-CR01", hi_part.all_in_window)
        isolated_grads = sched.switch_config(GradSchedConfig(2, 100_000_010.0))
        rb = store.rollback_rule_version(1)
        checks.append(FaultCheckResult("retraction_and_rollback_isolation", retracted.active_count == 0 and isolated_grads == 1 and rb.active_version == 1, f"retracted_active={retracted.active_count},isolated_grads={isolated_grads}"))
    finally:
        store.close()
    return FaultReplayReport(all(c.passed for c in checks), tuple(checks))


def run_memory_latency_bench(
    items: int = 400, batches: int = 4, tanks: int = 2, seed: int = 9913
) -> BenchReport:
    """Measure streaming throughput, P95 latency, and tracemalloc O(N) peak memory."""
    wm, per_batch = 1_700_000_100_000, max(1, items // max(1, batches))
    batch_latencies_ms: list[float] = []
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        policy, norm_rule = LoaderPolicy(wm), BathNormRule(1, 100_000_000.0)
        grad_cfg, burn_policy = GradSchedConfig(1, 100_000_000.0), BurnArbiterPolicy(1)
        tanks_acc = {f"TANK-CR{i + 1:02d}": empty_accumulator(f"TANK-CR{i + 1:02d}", 1) for i in range(max(1, tanks))}
        processed = 0
        for b_idx in range(max(1, batches)):
            b_start = time.perf_counter()
            raw = generate_synthetic_jigs(per_batch, tanks, wm, seed=seed + b_idx)
            part = ingest_jig_samples(raw, policy)
            for chunk in iter_bounded_chunks(part.all_in_window, chunk_size=64):
                for tank_id in list(tanks_acc):
                    t_samples = [s for s in chunk if s.tank_id == tank_id]
                    if not t_samples:
                        continue
                    shard_acc = reduce_shard(tank_id, t_samples, 1)
                    tanks_acc[tank_id] = merge_accumulators(tanks_acc[tank_id], shard_acc)
                    commit_gradient_step(accumulate_micro_batch(empty_grad_accumulator(tank_id, 1), t_samples, grad_cfg), grad_cfg, b_idx)
                    nb = normalize_tank_samples(tank_id, t_samples, norm_rule, precomputed_stats=to_baseline_stats(shard_acc))
                    evaluate_tank_burn_risk(nb, summarize_accumulator(shard_acc), burn_policy)
            processed += len(raw)
            batch_latencies_ms.append((time.perf_counter() - b_start) * 1000.0)
        elapsed_ms = max(1e-3, (time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    sorted_lat = sorted(batch_latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
    return BenchReport(
        processed, max(1, batches), max(1, tanks), elapsed_ms,
        processed / (elapsed_ms / 1000.0), sorted_lat[max(0, p95_idx)] if sorted_lat else 0.0,
        peak_bytes / 1024.0, peak_bytes / float(max(1, processed)),
    )


class AmpereReplayBench:
    """Facade wrapping parity verification, fault replay, and O(N) benchmarking."""

    def __init__(self, seed: int = 9913) -> None:
        self._seed = seed

    def verify_parity(self, samples: Sequence[JigCurrentSample], watermark_ms: int) -> ParityCheckReport:
        return verify_five_mode_parity(samples, watermark_ms=watermark_ms, seed=self._seed)

    def replay_faults(self) -> FaultReplayReport:
        return run_fault_replay(seed=self._seed)

    def benchmark(self, items: int = 400, batches: int = 4, tanks: int = 2) -> BenchReport:
        return run_memory_latency_bench(items=items, batches=batches, tanks=tanks, seed=self._seed)
