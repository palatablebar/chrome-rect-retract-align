"""High-baseline shifted-center normalization with zero-variance protection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from chrome_rect_align.anode_jig_loader.schemas import LoadedJigPartition, SanitizedJigSample

from .schemas import BathNormRule, NormalizedJigSample, NormalizedTankBatch, TankBaselineStats

_QUANT_24 = Decimal("1e-24")
_CALC_PREC = 48


def _to_dec(value: float) -> Decimal:
    return Decimal(str(value))


def compute_shifted_decimal_stats(values: Sequence[float]) -> tuple[Decimal, Decimal, Decimal]:
    """Compute (anchor, mean, std) via minimum-shifted high-precision Decimal."""
    if not values:
        z = Decimal("0")
        return z, z, z
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        dec_vals = [_to_dec(v) for v in values]
        anchor, count = min(dec_vals), Decimal(len(dec_vals))
        sum_dx = sum_dx2 = Decimal("0")
        for val in dec_vals:
            dx = val - anchor
            sum_dx += dx
            sum_dx2 += dx * dx
        mean_dx = sum_dx / count
        variance = (sum_dx2 / count) - (mean_dx * mean_dx)
        std_val = Decimal("0") if variance <= Decimal("0") else variance.sqrt()
        return anchor.quantize(_QUANT_24), (anchor + mean_dx).quantize(_QUANT_24), std_val.quantize(_QUANT_24)


def compute_tank_baseline(
    tank_id: str, samples: Sequence[SanitizedJigSample], rule: BathNormRule
) -> TankBaselineStats:
    """Compute mask-isolated tank baseline statistics under the active rule."""
    active = [s for s in samples if not s.is_masked]
    masked_count = len(samples) - len(active)
    if not active:
        return TankBaselineStats(tank_id, rule.rule_version, 0, masked_count, "0", 0.0, 0.0, 0.0, 0.0, True, True)

    cd_anc, cd_mean, cd_std = compute_shifted_decimal_stats([s.current_density_ma for s in active])
    _, t_mean, t_std = compute_shifted_decimal_stats([s.bath_temp_c for s in active])
    eps = Decimal(str(rule.zero_var_eps))
    z_cd, z_t = cd_std <= eps, t_std <= eps
    return TankBaselineStats(
        tank_id, rule.rule_version, len(active), masked_count, format(cd_anc, "f"),
        float(cd_mean), 0.0 if z_cd else float(cd_std), float(t_mean), 0.0 if z_t else float(t_std), z_cd, z_t,
    )


def normalize_tank_samples(
    tank_id: str,
    samples: Sequence[SanitizedJigSample],
    rule: BathNormRule,
    precomputed_stats: TankBaselineStats | None = None,
) -> NormalizedTankBatch:
    """Center and scale tank samples with exact zero-variance and mask guards."""
    stats = precomputed_stats if precomputed_stats is not None else compute_tank_baseline(tank_id, samples, rule)
    ordered = sorted(samples, key=lambda item: item.canonical_key())
    normalized: list[NormalizedJigSample] = []

    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        m_cd, s_cd = _to_dec(stats.mean_cd), _to_dec(stats.std_cd)
        tgt_cd, max_d = _to_dec(rule.target_cd_ma), _to_dec(rule.max_cd_delta)
        nom_t, sc_t = _to_dec(rule.nominal_temp_c), _to_dec(rule.temp_scale_c)
        m_t, s_t = _to_dec(stats.mean_temp_c), _to_dec(stats.std_temp_c)

        for item in ordered:
            if item.is_masked:
                normalized.append(
                    NormalizedJigSample(
                        item.tank_id, item.shard_id, item.jig_id, item.sample_seq,
                        item.sample_ts_ms, 0.0, 0.0, 0.0, 0.0, 0.0, True, rule.rule_version,
                    )
                )
                continue
            cd_d, t_d = _to_dec(item.current_density_ma), _to_dec(item.bath_temp_c)
            z_cd = 0.0 if (stats.zero_variance_cd or s_cd == Decimal("0")) else float((cd_d - m_cd) / s_cd)
            off = float((cd_d - tgt_cd) / max_d)
            z_t = (
                float((t_d - nom_t) / sc_t)
                if (stats.zero_variance_temp or s_t == Decimal("0"))
                else float((t_d - m_t) / s_t)
            )
            normalized.append(
                NormalizedJigSample(
                    item.tank_id, item.shard_id, item.jig_id, item.sample_seq,
                    item.sample_ts_ms, item.current_density_ma, z_cd, off, z_t,
                    item.cathode_area_dm2, False, rule.rule_version,
                )
            )

    return NormalizedTankBatch(tank_id, rule.rule_version, stats, tuple(normalized))


def normalize_partition(partition: LoadedJigPartition, rule: BathNormRule) -> dict[str, NormalizedTankBatch]:
    """Normalize every tank in a loaded partition independently."""
    by_tank: dict[str, list[SanitizedJigSample]] = defaultdict(list)
    for sample in partition.all_in_window:
        by_tank[sample.tank_id].append(sample)
    return {tid: normalize_tank_samples(tid, by_tank[tid], rule) for tid in sorted(by_tank)}


class BathAmpereNormalizer:
    """Version-aware bath current density and temperature normalizer facade."""

    def __init__(self, rule: BathNormRule) -> None:
        self._rule = rule

    @property
    def rule(self) -> BathNormRule:
        return self._rule

    def switch_rule(self, rule: BathNormRule) -> None:
        self._rule = rule

    def normalize(self, partition: LoadedJigPartition) -> dict[str, NormalizedTankBatch]:
        return normalize_partition(partition, self._rule)
