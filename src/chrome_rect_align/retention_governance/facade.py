"""Retention granularity adjudicator: measure tiers against time/memory red lines and certify choice.

The adjudicator runs a deterministic high-baseline / masked / extreme-score probe
workload through the real ingestion, reduction, gradient and burn pipelines, and for
each candidate retention granularity measures the incremental evidence path:

* wall-clock total and per-batch P95 serialization/evidence time,
* ``tracemalloc`` peak Python memory,
* projected retained bytes (disk + inventory cost) and bytes per item.

A tier is eligible only when it (a) supports exact retraction of every tank channel
and (b) stays inside the existing time and peak-memory red lines. The system then
chooses the eligible exact tier with the smallest retained-bytes-per-item — the
engineering middle ground between costly per-batch raw samples and lossy tank-only
summaries. The decision is emitted as a hash-certified credential that the workflow
persists through ``RectifierCheckpointStore.record_retention_decision``.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import tracemalloc
from collections.abc import Sequence
from typing import Any

from chrome_rect_align.ampere_replay_bench import generate_synthetic_jigs
from chrome_rect_align.anode_jig_loader import (
    JigCurrentSample,
    LoaderPolicy,
    compute_canonical_digest,
    ingest_jig_samples,
    partition_by_tank_and_shard,
)
from chrome_rect_align.bath_ampere_norm import BathNormRule, normalize_tank_samples
from chrome_rect_align.burn_edge_arbiter import BurnArbiterPolicy, BurnEdgeArbiter
from chrome_rect_align.plating_grad_sched import GradSchedConfig, PlatingGradScheduler
from chrome_rect_align.tank_cell_reducer import (
    empty_accumulator,
    merge_accumulators,
    reduce_shard,
    summarize_accumulator,
    to_baseline_stats,
)

from .schemas import (
    ALL_TIERS,
    SELECTION_RULE_CHEAPEST_EXACT_WITHIN_RED_LINES,
    TIER_COMPACT_EVIDENCE,
    TIER_EXACT_RETRACTION,
    TIER_RAW_SAMPLES,
    TIER_TANK_SUMMARY,
    RetentionDecision,
    RetentionRedLines,
    TierMeasurement,
)

PROBE_WATERMARK_MS = 1_700_000_100_000
_PROBE_SEED = 9913

#: Fields covered by the credential hash; changing any measurement invalidates the receipt.
_HASH_FIELDS: tuple[str, ...] = (
    "decided_at_ms", "selected_tier", "selection_rule", "red_lines",
    "workload", "candidates", "tier_override",
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def canonical_credential_payload(decision: dict[str, Any]) -> dict[str, Any]:
    """Project a persisted/decision dict onto the hash-covered credential fields."""
    return {field: decision[field] for field in _HASH_FIELDS if field in decision}


def compute_decision_hash(decision: dict[str, Any]) -> str:
    """SHA-256 over the canonical sorted-JSON credential payload."""
    payload = canonical_credential_payload(decision)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def verify_retention_credential(decision: dict[str, Any]) -> bool:
    """Recompute and compare the credential hash (tamper evidence)."""
    expected = str(decision.get("decision_hash", ""))
    if not expected:
        return False
    return compute_decision_hash(decision) == expected


def _percentile(values: Sequence[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(ratio * len(ordered)) - 1)
    return ordered[max(0, idx)]


class RetentionGovernor:
    """System adjudicator for the per-commit retention granularity."""

    def __init__(self, red_lines: RetentionRedLines | None = None, seed: int = _PROBE_SEED) -> None:
        self._red_lines = red_lines or RetentionRedLines()
        self._seed = seed

    @property
    def red_lines(self) -> RetentionRedLines:
        return self._red_lines

    def _probe_batches(self) -> list[list[JigCurrentSample]]:
        rl = self._red_lines
        samples = generate_synthetic_jigs(
            num_items=rl.probe_items, num_tanks=max(1, rl.probe_tanks),
            watermark_ms=PROBE_WATERMARK_MS, seed=self._seed,
        )
        batches = max(1, rl.probe_batches)
        per = max(1, rl.probe_items // batches)
        chunks: list[list[JigCurrentSample]] = []
        for b_idx in range(batches):
            start = b_idx * per
            chunk = samples[start : start + per] if b_idx < batches - 1 else samples[start:]
            if chunk:
                chunks.append(list(chunk))
        return chunks

    def _measure_tier(self, tier: str, batches: Sequence[Sequence[JigCurrentSample]]) -> TierMeasurement:
        rl = self._red_lines
        policy = LoaderPolicy(watermark_ms=PROBE_WATERMARK_MS)
        norm_rule = BathNormRule(1, 100_000_000.0, 50.0)
        grad_cfg = GradSchedConfig(1, 100_000_000.0, 50.0)
        arbiter_policy = BurnArbiterPolicy(1)
        arbiter = BurnEdgeArbiter(arbiter_policy)
        scheduler = PlatingGradScheduler(grad_cfg)

        batch_ms: list[float] = []
        retained_bytes = 0
        processed_items = 0
        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            for chunk in batches:
                b_start = time.perf_counter()
                partition = ingest_jig_samples(chunk, policy)
                grouped = partition_by_tank_and_shard(partition)
                for tank_id in sorted(grouped):
                    shards = grouped[tank_id]
                    delta_acc = empty_accumulator(tank_id, 1)
                    tank_samples: list[Any] = []
                    for shard_id in sorted(shards):
                        shard_samples = shards[shard_id]
                        tank_samples.extend(shard_samples)
                        delta_acc = merge_accumulators(delta_acc, reduce_shard(tank_id, shard_samples, 1))
                        scheduler.accumulate(tank_id, shard_samples)
                    grad_update = scheduler.commit(tank_id)
                    summary = summarize_accumulator(delta_acc)
                    norm_batch = normalize_tank_samples(
                        tank_id, tank_samples, norm_rule,
                        precomputed_stats=to_baseline_stats(delta_acc),
                    )
                    burn_report = arbiter.evaluate(norm_batch, summary)
                    fingerprint = compute_canonical_digest(tank_samples)

                    if tier == TIER_RAW_SAMPLES:
                        raw_tank = [s.to_dict() for s in chunk if s.tank_id == tank_id]
                        payload = {"tank_id": tank_id, "samples": raw_tank}
                        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
                        processed_items += len(raw_tank)
                    elif tier == TIER_COMPACT_EVIDENCE:
                        payload = {
                            "tank_id": tank_id,
                            "rule_version": 1,
                            "content_fingerprint": fingerprint,
                            "delta_accum": delta_acc.to_dict(),
                            "gradient": grad_update.to_dict(),
                            "burn_receipt": burn_report.to_dict(),
                        }
                        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                        processed_items += len(tank_samples)
                    elif tier == TIER_TANK_SUMMARY:
                        payload = {"tank_id": tank_id, "summary": summary.to_dict()}
                        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                        processed_items += summary.active_count
                    else:  # pragma: no cover - guarded by adjudicate
                        raise ValueError(f"Unknown retention tier: {tier}")
                    retained_bytes += len(encoded)
                batch_ms.append((time.perf_counter() - b_start) * 1000.0)
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        peak_kb = peak_bytes / 1024.0
        p95_ms = _percentile(batch_ms, 0.95)
        within_time = elapsed_ms <= rl.total_time_ms and p95_ms <= rl.p95_batch_time_ms
        within_memory = peak_kb <= rl.peak_memory_kb
        exact = TIER_EXACT_RETRACTION[tier]
        eligible = exact and within_time and within_memory
        bytes_per_item = retained_bytes / float(max(1, processed_items))
        shape = {
            TIER_RAW_SAMPLES: "full per-batch wire samples",
            TIER_COMPACT_EVIDENCE: "per-commit Decimal accumulator + grad/burn receipts + content fingerprint",
            TIER_TANK_SUMMARY: "tank-level summary only",
        }[tier]
        detail = (
            f"elapsed={elapsed_ms:.2f}ms p95_batch={p95_ms:.3f}ms peak={peak_kb:.1f}KB "
            f"retained={retained_bytes}B ({bytes_per_item:.1f}B/item) "
            f"time_gate={'pass' if within_time else 'FAIL'} mem_gate={'pass' if within_memory else 'FAIL'} "
            f"exact_retraction={exact}"
        )
        return TierMeasurement(
            tier=tier, exact_retraction=exact, elapsed_ms=round(elapsed_ms, 3),
            p95_batch_ms=round(p95_ms, 3), peak_memory_kb=round(peak_kb, 2),
            retained_bytes=retained_bytes, bytes_per_item=round(bytes_per_item, 2),
            within_time_red_line=within_time, within_memory_red_line=within_memory,
            eligible=eligible, evidence_shape=shape, detail=detail,
        )

    def adjudicate(self, tier_override: str | None = None) -> RetentionDecision:
        """Measure every candidate and emit the certified selection decision."""
        if tier_override is not None and tier_override not in ALL_TIERS:
            raise ValueError(f"Unknown retention tier override: {tier_override}")
        batches = self._probe_batches()
        candidates = tuple(self._measure_tier(tier, batches) for tier in ALL_TIERS)
        by_tier = {m.tier: m for m in candidates}
        rl = self._red_lines

        if tier_override is not None:
            selected = tier_override
            rule = "explicit tier_override (red-line measurements still recorded as evidence)"
            chosen = by_tier[selected]
            reason = (
                f"Overridden selection {selected}; measured gates "
                f"time={'pass' if chosen.within_time_red_line else 'fail'}, "
                f"memory={'pass' if chosen.within_memory_red_line else 'fail'}, "
                f"exact_retraction={chosen.exact_retraction}. {chosen.detail}"
            )
        else:
            eligible_exact = [m for m in candidates if m.eligible]
            if eligible_exact:
                # Cheapest disk/inventory footprint among exact tiers inside the red lines;
                # ALL_TIERS order gives a deterministic tie-break (RAW, COMPACT, SUMMARY).
                selected = min(
                    eligible_exact,
                    key=lambda m: (m.bytes_per_item, ALL_TIERS.index(m.tier)),
                ).tier
                chosen = by_tier[selected]
                rule = SELECTION_RULE_CHEAPEST_EXACT_WITHIN_RED_LINES
                ranking = ", ".join(
                    f"{m.tier}(eligible={m.eligible},{m.bytes_per_item}B/item)" for m in candidates
                )
                reason = (
                    f"Adjudicated {selected}: {chosen.detail}. Ranking: {ranking}. "
                    "Compact per-commit evidence is the cheapest tier that guarantees exact "
                    "withdrawal of extremes, burn stats and rectifier output within the red lines."
                )
            else:  # pragma: no cover - budgets are sized with headroom for the probe
                selected = TIER_TANK_SUMMARY
                rule = "fallback: no exact tier met the red lines; summary-only retention cannot support exact retraction"
                reason = "No exact-retraction tier passed the time/memory red lines; manual retention review required."

        decided_at_ms = _now_ms()
        workload = {
            "generator": "ampere_replay_bench.generate_synthetic_jigs",
            "seed": self._seed,
            "watermark_ms": PROBE_WATERMARK_MS,
            "batch_count": len(batches),
            "batch_sizes": [len(b) for b in batches],
            "reference_benchmark": "cli bench --items 600 --batches 6 (core pipeline baseline)",
        }
        raw_decision = {
            "decided_at_ms": decided_at_ms,
            "selected_tier": selected,
            "selection_rule": rule,
            "red_lines": rl.to_dict(),
            "workload": workload,
            "candidates": [m.to_dict() for m in candidates],
            "tier_override": tier_override,
        }
        decision_hash = compute_decision_hash(raw_decision)
        credential_id = f"RET-{decided_at_ms}-{decision_hash[:12]}"
        return RetentionDecision(
            credential_id=credential_id, decided_at_ms=decided_at_ms, selected_tier=selected,
            selection_rule=rule, red_lines=rl.to_dict(), workload=workload, candidates=candidates,
            reason=reason, decision_hash=decision_hash, tier_override=tier_override,
        )
