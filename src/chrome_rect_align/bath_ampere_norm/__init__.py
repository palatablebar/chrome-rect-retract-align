"""Public facade for high-baseline chromic-acid bath current normalization."""

from .facade import (
    BathAmpereNormalizer,
    compute_shifted_decimal_stats,
    compute_tank_baseline,
    normalize_partition,
    normalize_tank_samples,
)
from .schemas import (
    BathNormRule,
    NormalizedJigSample,
    NormalizedTankBatch,
    TankBaselineStats,
)

__all__ = [
    "BathNormRule",
    "TankBaselineStats",
    "NormalizedJigSample",
    "NormalizedTankBatch",
    "BathAmpereNormalizer",
    "compute_shifted_decimal_stats",
    "compute_tank_baseline",
    "normalize_tank_samples",
    "normalize_partition",
]
