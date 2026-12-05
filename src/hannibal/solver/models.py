"""Pydantic v2 models for the Hannibal MoE solver."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

WorkloadProfile = Literal["balanced", "decode", "prefill"]
RamVerdict = Literal["fit", "tight", "thrash"]
StrategyKind = Literal["full_gpu", "layer_split", "lru_cache", "ot_fallback"]


class GpuAllocation(BaseModel):
    """Per-GPU memory allocation for a candidate plan."""

    index: int
    name: str
    total_mib: int
    free_mib: int | None = None
    margin_mib: int
    usable_mib: int
    fixed_vram_mib: float
    experts_vram_mib: float
    cache_mib: int = 0
    used_vram_mib: float
    headroom_mib: float
    tensor_split_share: float


class RamBudget(BaseModel):
    """Host RAM budget and thrash verdict for a candidate plan."""

    total_mib: int
    available_mib: int
    resident_experts_mib: float
    non_expert_ram_mib: float = 0.0
    kv_ram_mib: float = 0.0
    overhead_mib: int
    required_mib: float
    headroom_mib: float
    verdict: RamVerdict


class RooflineEstimate(BaseModel):
    """Grounded decode throughput estimate (tok/s) and bottleneck."""

    decode_tok_s: float
    gpu_bound_tok_s: float
    cpu_bound_tok_s: float
    active_gpu_bytes: int
    active_cpu_bytes: int
    assumed_cache_hit_rate: float | None = None
    bottleneck: Literal["gpu", "cpu_ram", "pcie_cache", "thrash"]


class CandidatePlan(BaseModel):
    """A single evaluated offloading strategy with CLI flags."""

    strategy: StrategyKind
    label: str
    recommended: bool = False
    feasible: bool
    advisory: bool = False
    reasons: list[str] = []
    n_cpu_moe: int | None = None
    cpu_moe: bool = False
    moe_cache_mib: int | None = None
    moe_cache_cpu_share: float | None = None
    override_tensors: list[str] = []
    tensor_split: list[float] | None = None
    ctx: int
    cache_type_k: str
    cache_type_v: str
    threads: int
    gpu_allocations: list[GpuAllocation] = []
    ram_budget: RamBudget
    roofline: RooflineEstimate
    cli_args: list[str] = []


class QuantAdvice(BaseModel):
    """Quant step-down recommendation when the current quant does not fit cleanly."""

    suggested_label: str
    suggested_bytes: int | None = None
    target_max_bytes: int
    reason: str


class SolverOptions(BaseModel):
    """User-configurable solver parameters."""

    ctx: int = 8192
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    n_seq: int = 1
    ubatch: int = 512
    swa_full: bool = False
    workload: WorkloadProfile = "balanced"
    vram_margin_mib: list[int] | None = None
    use_fit_guard: bool = False
    flash_attn: bool = True
    offload_mmproj: bool = True
    ram_overhead_mib: int = 1024
    compute_scratch_mib: int | None = None


class SolverResult(BaseModel):
    """Complete solver output with ranked candidate plans and quant advice."""

    arch: str
    display_name: str
    is_moe: bool
    active_decode_set_mib: float
    recommended: CandidatePlan | None = None
    candidates: list[CandidatePlan] = []
    quant_advice: list[QuantAdvice] = []
    notes: list[str] = []
    warnings: list[str] = []
