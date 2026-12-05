"""Pydantic v2 models for closed-loop auto-tuning."""

from __future__ import annotations

from pydantic import BaseModel

from hannibal.solver.models import StrategyKind, WorkloadProfile


class TrialConfig(BaseModel):
    """A single ``llama-bench`` trial configuration."""

    strategy: StrategyKind
    label: str
    n_cpu_moe: int | None = None
    cpu_moe: bool = False
    moe_cache_mib: int | None = None
    moe_cache_cpu_share: float | None = None
    threads: int
    ctx: int
    cache_type_k: str
    cache_type_v: str
    extra_args: list[str] = []


class TrialResult(BaseModel):
    """Measured throughput and thrash telemetry for one trial."""

    config: TrialConfig
    ok: bool
    rejected_reason: str | None = None
    prompt_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    peak_majflt_per_sec: float = 0.0
    thrashing: bool = False
    duration_s: float = 0.0


class TunedProfile(BaseModel):
    """Hardware-fingerprinted auto-tune result persisted to ``profiles.json``."""

    fingerprint: str
    model_id: str
    arch: str
    ctx: int
    workload: WorkloadProfile
    winner: TrialResult | None = None
    all_trials: list[TrialResult] = []
    timestamp: float
