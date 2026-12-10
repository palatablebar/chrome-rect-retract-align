"""Contracts for retention-granularity adjudication and its tamper-evident credential."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

#: 逐批保留原始采样：撤回可从原始记录完整重算，落盘/盘点成本最高。
TIER_RAW_SAMPLES = "RAW_SAMPLES"
#: 逐提交保留紧凑可回算证据（24 位定点分片累加器 + 整流梯度回执 + 烧边回执 + 内容指纹）。
TIER_COMPACT_EVIDENCE = "COMPACT_EVIDENCE"
#: 仅保留槽级汇总：落盘最省，但缺少极值出处与逐批回执，无法精确撤回。
TIER_TANK_SUMMARY = "TANK_SUMMARY"

ALL_TIERS: tuple[str, ...] = (TIER_RAW_SAMPLES, TIER_COMPACT_EVIDENCE, TIER_TANK_SUMMARY)

#: 各粒度是否支撑“与从未入账完全一致”的精确撤回。
TIER_EXACT_RETRACTION: dict[str, bool] = {
    TIER_RAW_SAMPLES: True,
    TIER_COMPACT_EVIDENCE: True,
    TIER_TANK_SUMMARY: False,
}

SELECTION_RULE_CHEAPEST_EXACT_WITHIN_RED_LINES = (
    "Among tiers with exact_retraction=true and both time/memory red-line gates passed, "
    "select the tier with the smallest measured retained_bytes_per_item (disk/inventory cost); "
    "ties resolve in probe order RAW_SAMPLES > COMPACT_EVIDENCE > TANK_SUMMARY."
)


@dataclass(frozen=True)
class RetentionRedLines:
    """Existing time-cost and peak-memory red lines the retention path must stay inside.

    Budgets are anchored to the shipped ``cli bench --items 600 --batches 6`` reference
    run (roughly 37 ms total / P95 ~6.3 ms / tracemalloc peak ~117 KB / ~200 B per item
    for the core pipeline) and to the O(N) streaming memory scaling invariant enforced by
    ``tests/test_ampere_replay_bench.py``. They gate the *incremental retention path*
    (evidence construction + serialization + staging), which is why the ceilings carry
    explicit headroom rather than reproducing the core-pipeline numbers.
    """

    probe_items: int = 300
    probe_batches: int = 5
    probe_tanks: int = 2
    p95_batch_time_ms: float = 25.0
    total_time_ms: float = 500.0
    peak_memory_kb: float = 1024.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TierMeasurement:
    """Measured cost and gate results for one candidate retention granularity."""

    tier: str
    exact_retraction: bool
    elapsed_ms: float
    p95_batch_ms: float
    peak_memory_kb: float
    retained_bytes: int
    bytes_per_item: float
    within_time_red_line: bool
    within_memory_red_line: bool
    eligible: bool
    evidence_shape: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetentionDecision:
    """The system's adjudication credential: inputs, measurements, gates, choice, and hash."""

    credential_id: str
    decided_at_ms: int
    selected_tier: str
    selection_rule: str
    red_lines: dict[str, Any]
    workload: dict[str, Any]
    candidates: tuple[TierMeasurement, ...] = field(default_factory=tuple)
    reason: str = ""
    decision_hash: str = ""
    tier_override: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "credential_id": self.credential_id,
            "decided_at_ms": self.decided_at_ms,
            "selected_tier": self.selected_tier,
            "selection_rule": self.selection_rule,
            "red_lines": dict(self.red_lines),
            "workload": dict(self.workload),
            "candidates": [c.to_dict() for c in self.candidates],
            "reason": self.reason,
            "decision_hash": self.decision_hash,
            "tier_override": self.tier_override,
        }
