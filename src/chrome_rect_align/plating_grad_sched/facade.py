"""Rectifier ampere gradient micro-batch accumulation, clipping, and version isolation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from chrome_rect_align.anode_jig_loader.schemas import SanitizedJigSample
from chrome_rect_align.tank_cell_reducer.schemas import DECIMAL_QUANT_24, TankCellAccumulator

from .schemas import GradSchedConfig, RectifierGradAccumulator, RectifierStepUpdate

_CALC_PREC = 48
_ZERO = Decimal("0")


def _fmt_dec(value: Decimal) -> str:
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        quant = value.quantize(DECIMAL_QUANT_24)
        if quant == _ZERO:
            quant = _ZERO.quantize(DECIMAL_QUANT_24)
        return format(quant, "f")


def empty_grad_accumulator(tank_id: str, rule_version: int) -> RectifierGradAccumulator:
    """Create a fresh gradient accumulator tied to a single tank and rule version."""
    z = _fmt_dec(_ZERO)
    return RectifierGradAccumulator(tank_id, rule_version, 0, 0, z, z)


def accumulate_micro_batch(
    acc: RectifierGradAccumulator, samples: Sequence[SanitizedJigSample], config: GradSchedConfig
) -> RectifierGradAccumulator:
    """Accumulate raw ampere gradient residuals in Decimal without premature clipping."""
    if acc.rule_version != config.rule_version:
        raise ValueError(f"Stale gradient accumulator version {acc.rule_version} != active {config.rule_version}")
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        target, scale = Decimal(str(config.target_cd_ma)), Decimal(str(config.max_cd_delta))
        grad_sum, area_sum, added = Decimal(acc.grad_sum_str), Decimal(acc.area_weight_sum_str), 0
        for sample in samples:
            if sample.is_masked or sample.tank_id != acc.tank_id:
                continue
            grad_sum += (Decimal(str(sample.current_density_ma)) - target) / scale
            area_sum += Decimal(str(sample.cathode_area_dm2))
            added += 1
        return RectifierGradAccumulator(
            acc.tank_id, acc.rule_version, acc.micro_batches + 1,
            acc.active_count + added, _fmt_dec(grad_sum), _fmt_dec(area_sum),
        )


def merge_grad_accumulators(
    left: RectifierGradAccumulator, right: RectifierGradAccumulator
) -> RectifierGradAccumulator:
    """Merge two sharded gradient accumulators with strict rule-version check."""
    if left.tank_id != right.tank_id:
        raise ValueError(f"Tank mismatch in gradient merge: {left.tank_id} vs {right.tank_id}")
    if left.rule_version != right.rule_version:
        raise ValueError(f"Rule version mismatch in gradient merge: {left.rule_version} vs {right.rule_version}")
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        return RectifierGradAccumulator(
            left.tank_id, left.rule_version, left.micro_batches + right.micro_batches,
            left.active_count + right.active_count,
            _fmt_dec(Decimal(left.grad_sum_str) + Decimal(right.grad_sum_str)),
            _fmt_dec(Decimal(left.area_weight_sum_str) + Decimal(right.area_weight_sum_str)),
        )


def compute_cosine_lr(step_index: int, config: GradSchedConfig) -> float:
    """Compute bounded cosine-decay learning rate for rectifier step_index."""
    progress = min(max(step_index, 0), config.total_steps) / float(config.total_steps)
    factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.learning_rate * (config.min_lr_ratio + (1.0 - config.min_lr_ratio) * factor)


def commit_gradient_step(
    acc: RectifierGradAccumulator, config: GradSchedConfig, step_index: int
) -> RectifierStepUpdate:
    """Normalize accumulated gradient, clip once at step boundary, and schedule delta."""
    if acc.rule_version != config.rule_version:
        raise ValueError(f"Cannot commit gradient v{acc.rule_version} under rule v{config.rule_version}")
    eff_lr = compute_cosine_lr(step_index, config)
    if acc.active_count <= 0:
        return RectifierStepUpdate(acc.tank_id, config.rule_version, step_index, 0, 0.0, 0.0, 0.0, False, eff_lr, 0.0)
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        raw_dec = Decimal(acc.grad_sum_str) / Decimal(acc.active_count)
        norm_dec, max_dec = abs(raw_dec), Decimal(str(config.max_grad_norm))
        was_clipped = norm_dec > max_dec
        clipped_dec = raw_dec * (max_dec / norm_dec) if (was_clipped and norm_dec > _ZERO) else raw_dec
        clipped = float(clipped_dec)
        return RectifierStepUpdate(
            acc.tank_id, config.rule_version, step_index, acc.active_count,
            float(raw_dec), clipped, float(norm_dec), was_clipped, eff_lr, -eff_lr * clipped,
        )


def grad_accumulator_from_tank_cell(
    cell: TankCellAccumulator, config: GradSchedConfig
) -> RectifierGradAccumulator:
    """Derive exact equivalent gradient accumulator directly from TankCellAccumulator."""
    if cell.rule_version != config.rule_version:
        raise ValueError("TankCellAccumulator rule_version does not match GradSchedConfig")
    if cell.active_count == 0:
        return empty_grad_accumulator(cell.tank_id, config.rule_version)
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = _CALC_PREC, ROUND_HALF_EVEN
        total_offset = Decimal(cell.active_count) * (Decimal(cell.anchor_cd) - Decimal(str(config.target_cd_ma))) + Decimal(cell.sum_dx_cd)
        return RectifierGradAccumulator(
            cell.tank_id, config.rule_version, 1, cell.active_count,
            _fmt_dec(total_offset / Decimal(str(config.max_cd_delta))), cell.total_area_sum,
        )


class PlatingGradScheduler:
    """Stateful micro-batch gradient scheduler with automatic rule-version isolation."""

    def __init__(self, config: GradSchedConfig) -> None:
        self._config = config
        self._accumulators: dict[str, RectifierGradAccumulator] = {}
        self._steps: dict[str, int] = {}

    @property
    def config(self) -> GradSchedConfig:
        return self._config

    def switch_config(self, new_config: GradSchedConfig) -> int:
        isolated = len(self._accumulators) if new_config.rule_version != self._config.rule_version else 0
        if isolated:
            self._accumulators.clear()
        self._config = new_config
        return isolated

    def accumulate(self, tank_id: str, samples: Sequence[SanitizedJigSample]) -> RectifierGradAccumulator:
        acc = self._accumulators.get(tank_id)
        if acc is None or acc.rule_version != self._config.rule_version:
            acc = empty_grad_accumulator(tank_id, self._config.rule_version)
        updated = accumulate_micro_batch(acc, samples, self._config)
        self._accumulators[tank_id] = updated
        return updated

    def commit(self, tank_id: str, step_index: int | None = None) -> RectifierStepUpdate:
        acc = self._accumulators.pop(tank_id, empty_grad_accumulator(tank_id, self._config.rule_version))
        idx = self._steps.get(tank_id, 0) if step_index is None else step_index
        self._steps[tank_id] = idx + 1
        return commit_gradient_step(acc, self._config, idx)

    def reconcile_step_cursor(self, tank_id: str, next_step_index: int) -> None:
        """Rewind/seed the per-tank logical step cursor after a retraction or restart.

        ``next_step_index`` is the zero-based index the next committed step must use;
        normally it equals the number of currently surviving ledger commits for the
        tank/rule version. Any uncommitted micro-batch buffer for the tank is dropped.
        """
        self._accumulators.pop(tank_id, None)
        self._steps[tank_id] = max(0, int(next_step_index))

    def step_cursor(self, tank_id: str) -> int:
        """Return the next step index the scheduler will assign to this tank."""
        return int(self._steps.get(tank_id, 0))

    def pending_tanks(self) -> tuple[str, ...]:
        return tuple(sorted(self._accumulators))
