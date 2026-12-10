"""Deterministic 24-digit quantized Decimal shard reduction and retraction."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from chrome_rect_align.anode_jig_loader.schemas import LoadedJigPartition, SanitizedJigSample
from chrome_rect_align.bath_ampere_norm.schemas import TankBaselineStats

from .schemas import DECIMAL_QUANT_24, TankCellAccumulator, TankCellSummary

_CALC_PREC = 48
_ZERO = Decimal("0")


def _fmt_dec(value: Decimal) -> str:
    """Format Decimal quantized to 24 fractional digits without scientific notation."""
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        quantized = value.quantize(DECIMAL_QUANT_24)
        if quantized == _ZERO:
            quantized = _ZERO.quantize(DECIMAL_QUANT_24)
        return format(quantized, "f")


def _shift_channel(
    count: int, old_anchor: Decimal, sum_dx: Decimal, sum_dx2: Decimal, new_anchor: Decimal
) -> tuple[Decimal, Decimal]:
    """Shift first and second central offsets from old_anchor to new_anchor."""
    if count == 0 or old_anchor == new_anchor:
        return sum_dx, sum_dx2
    delta = old_anchor - new_anchor
    n_dec = Decimal(count)
    return (
        sum_dx + n_dec * delta,
        sum_dx2 + Decimal(2) * delta * sum_dx + n_dec * delta * delta,
    )


def empty_accumulator(
    tank_id: str, rule_version: int, masked_count: int = 0
) -> TankCellAccumulator:
    """Create a zero-state TankCellAccumulator bound to tank_id and rule_version."""
    z = _fmt_dec(_ZERO)
    return TankCellAccumulator(
        tank_id=tank_id, rule_version=rule_version, active_count=0, masked_count=masked_count,
        anchor_cd=z, sum_dx_cd=z, sum_dx2_cd=z, anchor_temp=z, sum_dx_temp=z, sum_dx2_temp=z,
        min_cd=z, max_cd=z, weighted_amp_sum=z, total_area_sum=z,
    )


def reduce_shard(
    tank_id: str, samples: Sequence[SanitizedJigSample], rule_version: int
) -> TankCellAccumulator:
    """Reduce a shard of sanitized samples into a deterministic shifted accumulator."""
    active = [s for s in samples if not s.is_masked]
    masked_count = len(samples) - len(active)
    if not active:
        return empty_accumulator(tank_id, rule_version, masked_count=masked_count)

    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        cd_vals = [Decimal(str(s.current_density_ma)) for s in active]
        temp_vals = [Decimal(str(s.bath_temp_c)) for s in active]
        area_vals = [Decimal(str(s.cathode_area_dm2)) for s in active]

        anc_cd, max_cd, anc_t = min(cd_vals), max(cd_vals), min(temp_vals)
        sdx_cd = sdx2_cd = sdx_t = sdx2_t = w_amp = tot_area = _ZERO
        for cd_val, temp_val, area_val in zip(cd_vals, temp_vals, area_vals):
            d_cd, d_t = cd_val - anc_cd, temp_val - anc_t
            sdx_cd += d_cd
            sdx2_cd += d_cd * d_cd
            sdx_t += d_t
            sdx2_t += d_t * d_t
            w_amp += cd_val * area_val
            tot_area += area_val

        return TankCellAccumulator(
            tank_id=tank_id, rule_version=rule_version, active_count=len(active),
            masked_count=masked_count, anchor_cd=_fmt_dec(anc_cd), sum_dx_cd=_fmt_dec(sdx_cd),
            sum_dx2_cd=_fmt_dec(sdx2_cd), anchor_temp=_fmt_dec(anc_t), sum_dx_temp=_fmt_dec(sdx_t),
            sum_dx2_temp=_fmt_dec(sdx2_t), min_cd=_fmt_dec(anc_cd), max_cd=_fmt_dec(max_cd),
            weighted_amp_sum=_fmt_dec(w_amp), total_area_sum=_fmt_dec(tot_area),
        )


def merge_accumulators(
    left: TankCellAccumulator, right: TankCellAccumulator
) -> TankCellAccumulator:
    """Associatively and commutatively merge two accumulators of the same tank and rule."""
    if left.tank_id != right.tank_id:
        raise ValueError(f"Cannot merge different tanks: {left.tank_id} vs {right.tank_id}")
    if left.rule_version != right.rule_version:
        raise ValueError(f"Rule version mismatch during merge: {left.rule_version} vs {right.rule_version}")

    total_masked = left.masked_count + right.masked_count
    if left.active_count == 0 and right.active_count == 0:
        return empty_accumulator(left.tank_id, left.rule_version, masked_count=total_masked)
    if left.active_count == 0:
        return TankCellAccumulator(**{**right.to_dict(), "masked_count": total_masked})
    if right.active_count == 0:
        return TankCellAccumulator(**{**left.to_dict(), "masked_count": total_masked})

    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        l_ac, r_ac = Decimal(left.anchor_cd), Decimal(right.anchor_cd)
        new_ac = min(l_ac, r_ac)
        l_dx, l_dx2 = _shift_channel(left.active_count, l_ac, Decimal(left.sum_dx_cd), Decimal(left.sum_dx2_cd), new_ac)
        r_dx, r_dx2 = _shift_channel(right.active_count, r_ac, Decimal(right.sum_dx_cd), Decimal(right.sum_dx2_cd), new_ac)

        l_at, r_at = Decimal(left.anchor_temp), Decimal(right.anchor_temp)
        new_at = min(l_at, r_at)
        l_dt, l_dt2 = _shift_channel(left.active_count, l_at, Decimal(left.sum_dx_temp), Decimal(left.sum_dx2_temp), new_at)
        r_dt, r_dt2 = _shift_channel(right.active_count, r_at, Decimal(right.sum_dx_temp), Decimal(right.sum_dx2_temp), new_at)

        return TankCellAccumulator(
            tank_id=left.tank_id, rule_version=left.rule_version,
            active_count=left.active_count + right.active_count, masked_count=total_masked,
            anchor_cd=_fmt_dec(new_ac), sum_dx_cd=_fmt_dec(l_dx + r_dx), sum_dx2_cd=_fmt_dec(l_dx2 + r_dx2),
            anchor_temp=_fmt_dec(new_at), sum_dx_temp=_fmt_dec(l_dt + r_dt), sum_dx2_temp=_fmt_dec(l_dt2 + r_dt2),
            min_cd=_fmt_dec(min(Decimal(left.min_cd), Decimal(right.min_cd))),
            max_cd=_fmt_dec(max(Decimal(left.max_cd), Decimal(right.max_cd))),
            weighted_amp_sum=_fmt_dec(Decimal(left.weighted_amp_sum) + Decimal(right.weighted_amp_sum)),
            total_area_sum=_fmt_dec(Decimal(left.total_area_sum) + Decimal(right.total_area_sum)),
        )


def retract_accumulator(
    base: TankCellAccumulator, retracted: TankCellAccumulator
) -> TankCellAccumulator:
    """Subtract a late or faulty shard accumulator from base deterministically."""
    if base.tank_id != retracted.tank_id:
        raise ValueError(f"Tank mismatch during retraction: {base.tank_id} vs {retracted.tank_id}")
    if base.rule_version != retracted.rule_version:
        raise ValueError(f"Rule version mismatch during retraction: {base.rule_version} vs {retracted.rule_version}")
    if retracted.active_count > base.active_count:
        raise ValueError("Cannot retract more active samples than present in accumulator")

    rem_masked = max(0, base.masked_count - retracted.masked_count)
    rem_active = base.active_count - retracted.active_count
    if rem_active == 0:
        return empty_accumulator(base.tank_id, base.rule_version, masked_count=rem_masked)
    if retracted.active_count == 0:
        return TankCellAccumulator(**{**base.to_dict(), "masked_count": rem_masked})

    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        ret_dx, ret_dx2 = _shift_channel(
            retracted.active_count, Decimal(retracted.anchor_cd),
            Decimal(retracted.sum_dx_cd), Decimal(retracted.sum_dx2_cd), Decimal(base.anchor_cd),
        )
        ret_dt, ret_dt2 = _shift_channel(
            retracted.active_count, Decimal(retracted.anchor_temp),
            Decimal(retracted.sum_dx_temp), Decimal(retracted.sum_dx2_temp), Decimal(base.anchor_temp),
        )
        return TankCellAccumulator(
            tank_id=base.tank_id, rule_version=base.rule_version,
            active_count=rem_active, masked_count=rem_masked,
            anchor_cd=base.anchor_cd, sum_dx_cd=_fmt_dec(Decimal(base.sum_dx_cd) - ret_dx),
            sum_dx2_cd=_fmt_dec(max(_ZERO, Decimal(base.sum_dx2_cd) - ret_dx2)),
            anchor_temp=base.anchor_temp, sum_dx_temp=_fmt_dec(Decimal(base.sum_dx_temp) - ret_dt),
            sum_dx2_temp=_fmt_dec(max(_ZERO, Decimal(base.sum_dx2_temp) - ret_dt2)),
            min_cd=base.min_cd, max_cd=base.max_cd,
            weighted_amp_sum=_fmt_dec(Decimal(base.weighted_amp_sum) - Decimal(retracted.weighted_amp_sum)),
            total_area_sum=_fmt_dec(max(_ZERO, Decimal(base.total_area_sum) - Decimal(retracted.total_area_sum))),
        )


def _compute_mean_std(
    count: int, anchor: Decimal, sum_dx: Decimal, sum_dx2: Decimal
) -> tuple[Decimal, Decimal]:
    if count <= 0:
        return _ZERO, _ZERO
    n_dec = Decimal(count)
    mean_dx = sum_dx / n_dec
    variance = (sum_dx2 / n_dec) - (mean_dx * mean_dx)
    return anchor + mean_dx, (_ZERO if variance <= _ZERO else variance.sqrt())


def summarize_accumulator(acc: TankCellAccumulator) -> TankCellSummary:
    """Compute canonical quantized mean, std, and SHA-256 digest from an accumulator."""
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        mean_cd, std_cd = _compute_mean_std(
            acc.active_count, Decimal(acc.anchor_cd), Decimal(acc.sum_dx_cd), Decimal(acc.sum_dx2_cd)
        )
        mean_t, std_t = _compute_mean_std(
            acc.active_count, Decimal(acc.anchor_temp), Decimal(acc.sum_dx_temp), Decimal(acc.sum_dx2_temp)
        )
        total_area = Decimal(acc.total_area_sum)
        area_weighted = Decimal(acc.weighted_amp_sum) / total_area if total_area > _ZERO else _ZERO
        mean_cd_str, std_cd_str = _fmt_dec(mean_cd), _fmt_dec(std_cd)
        digest_src = f"{acc.tank_id}|{acc.rule_version}|{acc.active_count}|{mean_cd_str[:26]}|{std_cd_str[:26]}|{_fmt_dec(mean_t)[:22]}"
        return TankCellSummary(
            tank_id=acc.tank_id, rule_version=acc.rule_version, active_count=acc.active_count,
            masked_count=acc.masked_count, mean_cd_str=mean_cd_str, std_cd_str=std_cd_str,
            mean_cd=float(mean_cd), std_cd=float(std_cd), mean_temp_c=float(mean_t),
            std_temp_c=float(std_t), min_cd=float(Decimal(acc.min_cd)), max_cd=float(Decimal(acc.max_cd)),
            area_weighted_cd=float(area_weighted), digest=hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:24],
        )


def to_baseline_stats(acc: TankCellAccumulator, zero_var_eps: float = 1e-12) -> TankBaselineStats:
    """Project TankCellAccumulator into bath_ampere_norm.TankBaselineStats."""
    summary = summarize_accumulator(acc)
    zero_cd = summary.active_count == 0 or summary.std_cd <= zero_var_eps
    zero_t = summary.active_count == 0 or summary.std_temp_c <= zero_var_eps
    return TankBaselineStats(
        tank_id=acc.tank_id, rule_version=acc.rule_version, active_count=acc.active_count,
        masked_count=acc.masked_count, anchor_cd_str=acc.anchor_cd, mean_cd=summary.mean_cd,
        std_cd=0.0 if zero_cd else summary.std_cd, mean_temp_c=summary.mean_temp_c,
        std_temp_c=0.0 if zero_t else summary.std_temp_c, zero_variance_cd=zero_cd, zero_variance_temp=zero_t,
    )


class TankCellReducer:
    """High-level deterministic reducer supporting sharded and streaming folds."""

    def __init__(self, rule_version: int) -> None:
        self._rule_version = rule_version

    @property
    def rule_version(self) -> int:
        return self._rule_version

    def switch_rule_version(self, rule_version: int) -> None:
        self._rule_version = rule_version

    def reduce_partition(self, partition: LoadedJigPartition) -> dict[str, TankCellAccumulator]:
        by_tank_shard: dict[str, dict[str, list[SanitizedJigSample]]] = defaultdict(lambda: defaultdict(list))
        for sample in partition.all_in_window:
            by_tank_shard[sample.tank_id][sample.shard_id].append(sample)
        output: dict[str, TankCellAccumulator] = {}
        for tank_id in sorted(by_tank_shard):
            acc = empty_accumulator(tank_id, self._rule_version)
            for shard_id in sorted(by_tank_shard[tank_id]):
                acc = merge_accumulators(acc, reduce_shard(tank_id, by_tank_shard[tank_id][shard_id], self._rule_version))
            output[tank_id] = acc
        return output
