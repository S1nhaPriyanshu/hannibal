"""VRAM, host RAM, tensor-split, and LRU-cache budget calculations."""

from __future__ import annotations

import os

from hannibal.gguf.geometry import ModelGeometry
from hannibal.gguf.kv import KvBreakdown
from hannibal.probe.models import GpuDevice, MemoryInfo
from hannibal.solver.models import RamBudget, RamVerdict, SolverOptions

MIB = 1024 * 1024


def resolve_vram_margins(n_gpus: int, explicit: list[int] | None) -> list[int]:
    """Resolve per-GPU VRAM safety margins in MiB.

    Priority: ``explicit`` > ``HANNIBAL_VRAM_MARGIN_MIB`` env > ``[1024]``.
    A single value is broadcast across all ``n_gpus``.
    """
    if n_gpus <= 0:
        return []

    raw = explicit
    if raw is None:
        env_val = os.environ.get("HANNIBAL_VRAM_MARGIN_MIB", "").strip()
        raw = [int(x.strip()) for x in env_val.split(",") if x.strip()] if env_val else [1024]

    if len(raw) == 1:
        return raw * n_gpus
    if len(raw) != n_gpus:
        raise ValueError(
            f"Expected 1 or {n_gpus} VRAM margin values, got {len(raw)}: {raw}"
        )
    return list(raw)


def compute_gpu_usable_mib(gpu: GpuDevice, margin_mib: int) -> int:
    """Compute usable VRAM in MiB: ``min(total - margin, free - 512)``."""
    if gpu.total_mib is None:
        return 0
    static_cap = gpu.total_mib - margin_mib
    if gpu.free_mib is not None:
        return max(0, min(static_cap, gpu.free_mib - 512))
    return max(0, static_cap)


def compute_tensor_split(usable_mibs: list[int]) -> list[float]:
    """Compute proportional ``--tensor-split`` shares from usable VRAM."""
    if not usable_mibs:
        return []
    total = sum(usable_mibs)
    if total <= 0:
        eq = round(1.0 / len(usable_mibs), 4)
        return [eq] * len(usable_mibs)
    return [round(u / total, 4) for u in usable_mibs]


def compute_fixed_vram_mib(
    geom: ModelGeometry,
    kv: KvBreakdown,
    options: SolverOptions,
) -> float:
    """Compute non-expert + KV + optional mmproj + compute scratch VRAM in MiB."""
    non_expert_mib = geom.non_expert_total / MIB
    kv_mib = kv.total_bytes / MIB
    proj_mib = (geom.projector_bytes / MIB) if options.offload_mmproj else 0.0
    if options.compute_scratch_mib is not None:
        scratch_mib = float(options.compute_scratch_mib)
    elif geom.is_moe:
        scratch_mib = max(640.0, min(1280.0, 0.15 * non_expert_mib + 450.0))
    else:
        scratch_mib = max(384.0, min(1024.0, 0.10 * non_expert_mib + 256.0))
    return non_expert_mib + kv_mib + proj_mib + scratch_mib


def compute_lru_cache_max_mib(
    usable_mibs: list[int],
    fixed_mibs: list[float],
    shares: list[float],
) -> int:
    """Compute max ``--moe-cache-mib`` constrained by the tightest GPU, floored to 64 MiB."""
    if not usable_mibs or not shares:
        return 0
    caps: list[float] = []
    for u, f, s in zip(usable_mibs, fixed_mibs, shares, strict=True):
        if s <= 0:
            continue
        caps.append((u - f) / s)
    if not caps:
        return 0
    raw_max = min(caps)
    if raw_max <= 0:
        return 0
    return int(raw_max // 64) * 64


def compute_active_decode_set_bytes(geom: ModelGeometry) -> int:
    """Compute ``sum(n_expert_used * expert_bytes_per_expert)`` across MoE layers."""
    return sum(
        geom.n_expert_used * layer.expert_bytes_per_expert
        for layer in geom.layers
        if layer.is_moe_layer
    )


def evaluate_ram_budget(
    memory: MemoryInfo,
    resident_experts_mib: float,
    overhead_mib: int,
    non_expert_ram_mib: float = 0.0,
    kv_ram_mib: float = 0.0,
) -> RamBudget:
    """Evaluate host RAM headroom and classify into ``fit``, ``tight``, or ``thrash``."""
    required_mib = resident_experts_mib + non_expert_ram_mib + kv_ram_mib + overhead_mib
    headroom_mib = memory.available_mib - required_mib

    verdict: RamVerdict
    if headroom_mib < 0 or required_mib > memory.total_mib * 0.85:
        verdict = "thrash"
    elif headroom_mib < 1024:
        verdict = "tight"
    else:
        verdict = "fit"

    return RamBudget(
        total_mib=memory.total_mib,
        available_mib=memory.available_mib,
        resident_experts_mib=round(resident_experts_mib, 1),
        non_expert_ram_mib=round(non_expert_ram_mib, 1),
        kv_ram_mib=round(kv_ram_mib, 1),
        overhead_mib=overhead_mib,
        required_mib=round(required_mib, 1),
        headroom_mib=round(headroom_mib, 1),
        verdict=verdict,
    )
