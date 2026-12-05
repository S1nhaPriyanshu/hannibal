"""Multi-strategy hybrid MoE memory-budget solver and roofline estimator."""

from __future__ import annotations

from hannibal.solver.engine import solve
from hannibal.solver.models import (
    CandidatePlan,
    GpuAllocation,
    QuantAdvice,
    RamBudget,
    RamVerdict,
    RooflineEstimate,
    SolverOptions,
    SolverResult,
    StrategyKind,
    WorkloadProfile,
)

__all__ = [
    "CandidatePlan",
    "GpuAllocation",
    "QuantAdvice",
    "RamBudget",
    "RamVerdict",
    "RooflineEstimate",
    "SolverOptions",
    "SolverResult",
    "StrategyKind",
    "WorkloadProfile",
    "solve",
]
