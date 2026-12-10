"""End-to-end hard-chrome plating rectifier micro-batch alignment workflow."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ampere_replay_bench import generate_synthetic_jigs, verify_five_mode_parity
from .anode_jig_loader import (
    AnodeJigLoader,
    JigCurrentSample,
    LoaderPolicy,
    compute_canonical_digest,
    partition_by_tank_and_shard,
)
from .bath_ampere_norm import BathAmpereNormalizer, BathNormRule, normalize_tank_samples
from .burn_edge_arbiter import BurnArbiterPolicy, BurnEdgeArbiter
from .plating_grad_sched import GradSchedConfig, PlatingGradScheduler
from .rectifier_ckpt_db import BathRuleVersion, RectifierCheckpointStore
from .retention_governance import (
    TIER_RAW_SAMPLES,
    RetentionGovernor,
    RetentionDecision,
)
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
    suppressed_count: int = 0
    retention_tier: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_key": self.commit_key, "rule_version": self.rule_version,
            "watermark_ms": self.watermark_ms, "total_received": self.total_received,
            "active_count": self.active_count, "masked_count": self.masked_count,
            "future_quarantined": self.future_quarantined, "idempotent_replays": self.idempotent_replays,
            "tanks": self.tank_results, "payload_digest": self.payload_digest,
            "suppressed_count": self.suppressed_count, "retention_tier": self.retention_tier,
        }


class PlatingAlignmentWorkflow:
    """Coordinates the domain modules with rule-version propagation, SQLite WAL, and retention governance."""

    def __init__(self, db_path: str | Path = ":memory:", *, retention_tier: str | None = None) -> None:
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
        # The system itself adjudicates the retention granularity inside the existing
        # time/memory red lines and persists the hash-certified credential with the ledger.
        self._governor = RetentionGovernor()
        self._retention_decision = self._governor.adjudicate(tier_override=retention_tier)
        self._store.record_retention_decision(self._retention_decision.to_dict())
        # Restart reconciliation: resume the cosine step cursors at the surviving ledger
        # step count so a reopened file DB continues the schedule where the ledger left off.
        for ckpt in self._store.list_checkpoints(rule.rule_version):
            self._scheduler.reconcile_step_cursor(
                ckpt.tank_id, self._store.ledger_commit_count(ckpt.tank_id, rule.rule_version)
            )

    @property
    def retention_decision(self) -> RetentionDecision | None:
        return self._retention_decision

    @property
    def retention_governor(self) -> RetentionGovernor:
        return self._governor

    def adjudicate_retention(self, tier_override: str | None = None) -> dict[str, Any]:
        """Re-run the granularity adjudication, persist a fresh credential, and return it."""
        decision = self._governor.adjudicate(tier_override=tier_override)
        self._retention_decision = decision
        self._store.record_retention_decision(decision.to_dict())
        return decision.to_dict()

    def get_retention_credential(self) -> dict[str, Any]:
        """Return the latest durable retention adjudication credential."""
        durable = self._store.latest_retention_decision()
        if durable is not None:
            return durable
        if self._retention_decision is not None:
            return self._retention_decision.to_dict()
        decision = self._governor.adjudicate()
        self._retention_decision = decision
        self._store.record_retention_decision(decision.to_dict())
        return decision.to_dict()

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
        suppressed_count = 0
        selected_tier = self._retention_decision.selected_tier if self._retention_decision else "COMPACT_EVIDENCE"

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
            # Content-addressed fingerprint over the exact active in-window samples of this
            # tank commit; survives commit_key changes and backs the retraction tombstone.
            content_fingerprint = compute_canonical_digest(tank_samples)
            raw_evidence_json: str | None = None
            if selected_tier == TIER_RAW_SAMPLES:
                raw_tank_records = [sample.to_dict() for sample in samples if sample.tank_id == tank_id]
                raw_evidence_json = json.dumps(raw_tank_records, sort_keys=True, ensure_ascii=False)
            commit_res = self._store.commit_tank_batch(
                commit_key=tank_commit_key, tank_id=tank_id, rule_version=rule_ver,
                watermark_ms=watermark_ms, sample_count=len(tank_samples), payload_digest=tank_digest,
                delta_accum=delta_acc, grad_update=grad_update, burn_report=burn_report,
                expected_state_version=expected_state_versions.get(tank_id) if expected_state_versions else None,
                content_fingerprint=content_fingerprint, evidence_tier=selected_tier,
                raw_evidence_json=raw_evidence_json,
            )
            if commit_res.idempotent_replay:
                idempotent_replays += 1
            if commit_res.suppressed:
                suppressed_count += 1
                # Keep the in-memory rectifier step cursor aligned with the persisted ledger:
                # a suppressed redelivery must not consume a logical step.
                self._scheduler.reconcile_step_cursor(
                    tank_id, self._store.ledger_commit_count(tank_id, rule_ver)
                )
            tank_results[tank_id] = {
                "commit_key": tank_commit_key, "idempotent_replay": commit_res.idempotent_replay,
                "suppressed": commit_res.suppressed, "suppression_reason": commit_res.suppression_reason,
                "content_fingerprint": content_fingerprint, "evidence_tier": selected_tier,
                "state_version": commit_res.checkpoint.state_version,
                "summary": summarize_accumulator(commit_res.checkpoint.accumulator).to_dict(),
                "gradient": grad_update.to_dict(), "burn": burn_report.to_dict(),
            }

        return BatchAlignmentOutcome(
            base_key, rule_ver, watermark_ms, len(samples), len(partition.active_samples),
            len(partition.masked_samples), len(partition.future_quarantined), idempotent_replays,
            tank_results, partition.payload_digest, suppressed_count, selected_tier,
        )

    def retract_commit(self, commit_key: str) -> dict[str, Any]:
        receipt = self._store.retract_commit_receipt(commit_key)
        # Align the process-local cosine step cursor with the rebuilt surviving ledger so the
        # next rectifier update uses the same step ordinal as if the bad batch never arrived.
        self._scheduler.reconcile_step_cursor(receipt.tank_id, receipt.rebuilt_from_commits)
        payload = receipt.to_dict()
        payload["retracted"] = True
        if self._retention_decision is not None:
            payload["retention_credential_id"] = self._retention_decision.credential_id
        return payload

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
        tombstones = self._store.list_tombstones(limit=limit)
        credential = self._store.latest_retention_decision()
        return {
            "active_rule_version": self._active_rule.rule_version,
            "commits": [c.to_dict() for c in commits],
            "retraction_tombstones": tombstones,
            "retention_credential_id": credential["credential_id"] if credential else None,
            "retention_tier": credential["selected_tier"] if credential else (
                self._retention_decision.selected_tier if self._retention_decision else None
            ),
            "summary": {
                "commit_count": len(commits), "retracted_count": sum(1 for c in commits if c.retracted),
                "tombstone_count": len(tombstones),
                "tombstone_hit_count": sum(int(t.get("hit_count", 0)) for t in tombstones),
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
