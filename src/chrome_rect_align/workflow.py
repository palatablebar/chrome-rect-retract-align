"""End-to-end hard-chrome plating rectifier micro-batch alignment workflow."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ampere_replay_bench import generate_synthetic_jigs, verify_five_mode_parity
from .anode_jig_loader import AnodeJigLoader, JigCurrentSample, LoaderPolicy, partition_by_tank_and_shard
from .bath_ampere_norm import BathAmpereNormalizer, BathNormRule, normalize_tank_samples
from .burn_edge_arbiter import BurnArbiterPolicy, BurnEdgeArbiter
from .plating_grad_sched import GradSchedConfig, PlatingGradScheduler
from .rectifier_ckpt_db import BathRuleVersion, RectifierCheckpointStore
from .tank_cell_reducer import (
    TankCellReducer,
    empty_accumulator,
    merge_accumulators,
    reduce_shard,
    summarize_accumulator,
    to_baseline_stats,
)


@dataclass(frozen=True)
class BatchAlignmentOutcome:
    """Structured diagnostic result for one aligned rectifier batch submission."""

    commit_key: str
    rule_version: int
    watermark_ms: int
    total_received: int
    active_count: int
    masked_count: int
    future_quarantined: int
    idempotent_replays: int
    tank_results: dict[str, dict[str, Any]]
    payload_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_key": self.commit_key, "rule_version": self.rule_version,
            "watermark_ms": self.watermark_ms, "total_received": self.total_received,
            "active_count": self.active_count, "masked_count": self.masked_count,
            "future_quarantined": self.future_quarantined, "idempotent_replays": self.idempotent_replays,
            "tanks": self.tank_results, "payload_digest": self.payload_digest,
        }


class PlatingAlignmentWorkflow:
    """Coordinates all 7 domain modules with rule-version propagation and SQLite WAL."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._store = RectifierCheckpointStore(db_path=db_path)
        rule = self._store.get_active_rule()
        self._active_rule = rule
        self._loader = AnodeJigLoader(LoaderPolicy(watermark_ms=1_700_000_100_000))
        self._normalizer = BathAmpereNormalizer(BathNormRule(rule.rule_version, rule.target_cd_ma, rule.max_cd_delta))
        self._reducer = TankCellReducer(rule_version=rule.rule_version)
        self._scheduler = PlatingGradScheduler(
            GradSchedConfig(rule.rule_version, rule.target_cd_ma, rule.max_cd_delta, rule.max_grad_norm, rule.learning_rate)
        )
        self._arbiter = BurnEdgeArbiter(BurnArbiterPolicy(rule.rule_version, rule.burn_threshold))

    def _propagate_rule(self, rule: BathRuleVersion) -> int:
        self._active_rule = rule
        self._normalizer.switch_rule(BathNormRule(rule.rule_version, rule.target_cd_ma, rule.max_cd_delta))
        self._reducer.switch_rule_version(rule.rule_version)
        isolated_grads = self._scheduler.switch_config(
            GradSchedConfig(rule.rule_version, rule.target_cd_ma, rule.max_cd_delta, rule.max_grad_norm, rule.learning_rate)
        )
        self._arbiter.switch_policy(BurnArbiterPolicy(rule.rule_version, rule.burn_threshold))
        return isolated_grads

    @property
    def store(self) -> RectifierCheckpointStore:
        return self._store

    @property
    def active_rule(self) -> BathRuleVersion:
        return self._active_rule

    def close(self) -> None:
        self._store.close()

    def register_rule(
        self, *, rule_version: int, target_cd_ma: float, max_cd_delta: float = 50.0,
        burn_threshold: float = 3.2, max_grad_norm: float = 2.0, learning_rate: float = 0.25,
        activate: bool = True, note: str = "",
    ) -> BathRuleVersion:
        created = self._store.register_rule_version(
            rule_version=rule_version, target_cd_ma=target_cd_ma, max_cd_delta=max_cd_delta,
            burn_threshold=burn_threshold, max_grad_norm=max_grad_norm, learning_rate=learning_rate,
            activate=activate, note=note,
        )
        if activate:
            self._propagate_rule(created)
        return created

    def rollback_rule(self, target_version: int) -> dict[str, Any]:
        outcome = self._store.rollback_rule_version(target_version)
        isolated_grads = self._propagate_rule(outcome.active_rule)
        return {
            "previous_version": outcome.previous_version, "active_version": outcome.active_version,
            "active_rule": outcome.active_rule.to_dict(),
            "isolated_checkpoints": outcome.isolated_checkpoint_count, "isolated_grad_buffers": isolated_grads,
        }

    def align_batch(
        self, samples: Sequence[JigCurrentSample], *, watermark_ms: int,
        commit_key: str | None = None, expected_state_versions: dict[str, int] | None = None,
    ) -> BatchAlignmentOutcome:
        self._loader.update_watermark(watermark_ms)
        partition = self._loader.load(samples)
        rule_ver = self._active_rule.rule_version
        base_key = commit_key if commit_key else f"batch-v{rule_ver}-{watermark_ms}-{partition.payload_digest[:12]}"
        grouped = partition_by_tank_and_shard(partition)
        tank_results: dict[str, dict[str, Any]] = {}
        idempotent_replays = 0

        for tank_id in sorted(grouped):
            shards = grouped[tank_id]
            delta_acc = empty_accumulator(tank_id, rule_ver)
            tank_samples = []
            for shard_id in sorted(shards):
                shard_samples = shards[shard_id]
                tank_samples.extend(shard_samples)
                delta_acc = merge_accumulators(delta_acc, reduce_shard(tank_id, shard_samples, rule_ver))
                self._scheduler.accumulate(tank_id, shard_samples)

            grad_update = self._scheduler.commit(tank_id)
            delta_summary = summarize_accumulator(delta_acc)
            norm_batch = normalize_tank_samples(
                tank_id, tank_samples, self._normalizer.rule, precomputed_stats=to_baseline_stats(delta_acc)
            )
            burn_report = self._arbiter.evaluate(norm_batch, delta_summary)
            tank_commit_key = f"{base_key}:{tank_id}"
            tank_digest = hashlib.sha256(
                f"{tank_id}|{rule_ver}|{delta_summary.digest}|{len(tank_samples)}".encode("utf-8")
            ).hexdigest()[:24]
            commit_res = self._store.commit_tank_batch(
                commit_key=tank_commit_key, tank_id=tank_id, rule_version=rule_ver,
                watermark_ms=watermark_ms, sample_count=len(tank_samples), payload_digest=tank_digest,
                delta_accum=delta_acc, grad_update=grad_update, burn_report=burn_report,
                expected_state_version=expected_state_versions.get(tank_id) if expected_state_versions else None,
            )
            if commit_res.idempotent_replay:
                idempotent_replays += 1
            tank_results[tank_id] = {
                "commit_key": tank_commit_key, "idempotent_replay": commit_res.idempotent_replay,
                "state_version": commit_res.checkpoint.state_version,
                "summary": summarize_accumulator(commit_res.checkpoint.accumulator).to_dict(),
                "gradient": grad_update.to_dict(), "burn": burn_report.to_dict(),
            }

        return BatchAlignmentOutcome(
            base_key, rule_ver, watermark_ms, len(samples), len(partition.active_samples),
            len(partition.masked_samples), len(partition.future_quarantined), idempotent_replays,
            tank_results, partition.payload_digest,
        )

    def retract_commit(self, commit_key: str) -> dict[str, Any]:
        ckpt = self._store.retract_commit(commit_key)
        return {"retracted": True, "commit_key": commit_key, "checkpoint": ckpt.to_dict()}

    def get_state_snapshot(self) -> dict[str, Any]:
        ckpts = self._store.list_checkpoints(self._active_rule.rule_version)
        return {
            "active_rule": self._active_rule.to_dict(),
            "rule_versions": [r.to_dict() for r in self._store.list_rule_versions()],
            "checkpoints": [c.to_dict() for c in ckpts],
            "journal_mode": self._store.journal_mode(),
        }

    def get_audit_snapshot(self, limit: int = 30) -> dict[str, Any]:
        commits = self._store.list_commits(limit=limit)
        ckpts = self._store.list_checkpoints(self._active_rule.rule_version)
        return {
            "active_rule_version": self._active_rule.rule_version,
            "commits": [c.to_dict() for c in commits],
            "summary": {
                "commit_count": len(commits), "retracted_count": sum(1 for c in commits if c.retracted),
                "total_burn_quarantined": sum(c.burn_quarantined for c in ckpts),
                "checkpoint_tanks": [c.tank_id for c in ckpts],
            },
        }

    def run_demo_scenario(self, seed: int = 9913) -> dict[str, Any]:
        wm = 1_700_000_100_000
        samples = generate_synthetic_jigs(num_items=48, num_tanks=2, watermark_ms=wm, seed=seed)
        outcome = self.align_batch(samples, watermark_ms=wm, commit_key="demo-hardchrome-01")
        parity = verify_five_mode_parity(samples, watermark_ms=wm, seed=seed)
        ckpts = self._store.list_checkpoints(self._active_rule.rule_version)
        ckpt_digest = hashlib.sha256("|".join(f"{c.tank_id}:{c.mean_cd[:18]}" for c in ckpts).encode("utf-8")).hexdigest()[:24]
        return {
            "active_rule_version": self._active_rule.rule_version, "watermark_ms": wm,
            "parity_passed": parity.passed, "parity_max_delta": parity.max_delta,
            "active_samples": outcome.active_count, "masked_samples": outcome.masked_count,
            "quarantined_future": outcome.future_quarantined,
            "burn_quarantined": sum(c.burn_quarantined for c in ckpts),
            "checkpoint_digest": ckpt_digest, "tanks": outcome.tank_results,
        }
