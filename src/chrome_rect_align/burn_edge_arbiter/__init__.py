"""Public facade for workpiece edge-burn and pinhole drift arbitration."""

from .facade import (
    BurnEdgeArbiter,
    compute_stable_risk_weights,
    evaluate_tank_burn_risk,
    score_normalized_sample,
)
from .schemas import (
    BurnArbiterPolicy,
    JigBurnDecision,
    TankBurnReport,
)

__all__ = [
    "BurnArbiterPolicy",
    "JigBurnDecision",
    "TankBurnReport",
    "BurnEdgeArbiter",
    "compute_stable_risk_weights",
    "score_normalized_sample",
    "evaluate_tank_burn_risk",
]
