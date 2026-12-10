"""Overflow-safe edge-burn risk weighting and outlier jig isolation."""

from __future__ import annotations

import math
from collections.abc import Sequence

from chrome_rect_align.bath_ampere_norm.schemas import (
    NormalizedJigSample,
    NormalizedTankBatch,
)
from chrome_rect_align.tank_cell_reducer.schemas import TankCellSummary

from .schemas import BurnArbiterPolicy, JigBurnDecision, TankBurnReport

_EXP_UNDERFLOW_FLOOR = -700.0


def compute_stable_risk_weights(scores: Sequence[float]) -> tuple[float, ...]:
    """Compute overflow/underflow-safe normalized exponential weights over arbitrary finite scores.

    Shifting scores by the maximum value guarantees all exponents are <= 0,
    preventing overflow on extreme positive spikes (+1200) and guaranteeing
    denominators >= 1.0 even when every score is deeply negative (-1200).
    """
    if not scores:
        return ()

    for score in scores:
        if not math.isfinite(score):
            raise ValueError(f"Non-finite burn risk score encountered: {score!r}")

    peak = max(scores)
    shifted_exps: list[float] = []
    for score in scores:
        delta = score - peak
        if delta < _EXP_UNDERFLOW_FLOOR:
            shifted_exps.append(0.0)
        else:
            shifted_exps.append(math.exp(delta))

    denom = math.fsum(shifted_exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(scores))
        return tuple(uniform for _ in scores)

    return tuple(val / denom for val in shifted_exps)


def score_normalized_sample(
    sample: NormalizedJigSample,
    tank_std_cd: float,
    policy: BurnArbiterPolicy,
) -> float:
    """Compute raw burn-edge severity score for an active normalized jig sample."""
    if sample.is_masked:
        return 0.0
    spread_term = abs(sample.z_cd)
    offset_term = policy.offset_weight * abs(sample.target_offset_ratio)
    temp_term = policy.temp_weight * abs(sample.z_temp)
    dispersion_bonus = 0.05 * min(tank_std_cd / 50.0, 2.0) if tank_std_cd > 0.0 else 0.0
    raw = (spread_term + offset_term + temp_term + dispersion_bonus) * policy.logit_scale
    return raw


def evaluate_tank_burn_risk(
    batch: NormalizedTankBatch,
    summary: TankCellSummary,
    policy: BurnArbiterPolicy,
) -> TankBurnReport:
    """Evaluate burn-edge quarantine and pinhole drift decisions for a tank."""
    if batch.rule_version != policy.rule_version:
        raise ValueError(
            f"Rule version mismatch in burn arbiter: batch={batch.rule_version} vs policy={policy.rule_version}"
        )

    ordered = sorted(batch.samples, key=lambda item: item.canonical_key())
    active_indices: list[int] = []
    active_scores: list[float] = []

    for idx, sample in enumerate(ordered):
        if sample.is_masked:
            continue
        active_indices.append(idx)
        active_scores.append(score_normalized_sample(sample, summary.std_cd, policy))

    active_weights = compute_stable_risk_weights(active_scores)
    weight_by_idx = {
        idx: (score, weight)
        for idx, score, weight in zip(active_indices, active_scores, active_weights)
    }

    decisions: list[JigBurnDecision] = []
    quarantined_count = 0
    pinhole_count = 0

    for idx, sample in enumerate(ordered):
        if sample.is_masked:
            decisions.append(
                JigBurnDecision(
                    tank_id=sample.tank_id,
                    shard_id=sample.shard_id,
                    jig_id=sample.jig_id,
                    sample_seq=sample.sample_seq,
                    raw_score=0.0,
                    risk_weight=0.0,
                    status="MASKED",
                    reason="zero_contribution_masked",
                )
            )
            continue

        raw_score, risk_weight = weight_by_idx[idx]
        if raw_score >= policy.burn_score_threshold:
            status = "BURN_QUARANTINED"
            reason = "edge_burn_threshold_exceeded"
            quarantined_count += 1
        elif (
            abs(sample.z_cd) >= policy.pinhole_z_threshold
            or abs(sample.z_temp) >= policy.pinhole_z_threshold
        ):
            status = "PINHOLE_DRIFT"
            reason = "pinhole_dispersion_drift"
            pinhole_count += 1
        else:
            status = "NORMAL"
            reason = "within_plating_envelope"

        decisions.append(
            JigBurnDecision(
                tank_id=sample.tank_id,
                shard_id=sample.shard_id,
                jig_id=sample.jig_id,
                sample_seq=sample.sample_seq,
                raw_score=raw_score,
                risk_weight=risk_weight,
                status=status,
                reason=reason,
            )
        )

    max_score = max(active_scores) if active_scores else 0.0
    weight_sum = math.fsum(active_weights) if active_weights else 0.0

    return TankBurnReport(
        tank_id=batch.tank_id,
        rule_version=policy.rule_version,
        active_count=len(active_indices),
        quarantined_count=quarantined_count,
        pinhole_count=pinhole_count,
        max_raw_score=max_score,
        weight_sum=weight_sum,
        decisions=tuple(decisions),
    )


class BurnEdgeArbiter:
    """Version-aware arbiter facade for burn-edge and pinhole isolation."""

    def __init__(self, policy: BurnArbiterPolicy) -> None:
        self._policy = policy

    @property
    def policy(self) -> BurnArbiterPolicy:
        """Current active arbitration policy."""
        return self._policy

    def switch_policy(self, policy: BurnArbiterPolicy) -> None:
        """Propagate updated or rolled-back rule thresholds."""
        self._policy = policy

    def evaluate(
        self,
        batch: NormalizedTankBatch,
        summary: TankCellSummary,
    ) -> TankBurnReport:
        """Run deterministic burn-edge arbitration for one tank."""
        return evaluate_tank_burn_risk(batch, summary, self._policy)
