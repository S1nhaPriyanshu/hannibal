"""Grounded roofline throughput estimator for hybrid GPU/CPU MoE execution."""

from __future__ import annotations

import math

from hannibal.gguf.geometry import ModelGeometry
from hannibal.gguf.kv import KvBreakdown
from hannibal.probe.models import GpuDevice, SystemProfile
from hannibal.solver.budget import compute_active_decode_set_bytes
from hannibal.solver.models import RamVerdict, RooflineEstimate, StrategyKind

_GPU_BW_TABLE: tuple[tuple[str, float], ...] = (
    ("4090", 1008.0),
    ("4080", 716.0),
    ("4070 ti", 504.0),
    ("4070", 256.0),
    ("4060", 272.0),
    ("3090", 936.0),
    ("3080", 760.0),
    ("3060", 360.0),
    ("3050", 192.0),
    ("apple", 150.0),
)

_PCIE_GEN_GBPS_PER_LANE: dict[int, float] = {
    3: 0.985,
    4: 1.969,
    5: 3.938,
}


def estimate_gpu_bandwidth_gbps(gpus: list[GpuDevice]) -> float:
    """Estimate aggregate GPU memory bandwidth in GB/s from device names."""
    if not gpus:
        return 0.0
    total = 0.0
    for gpu in gpus:
        name_l = gpu.name.lower()
        bw = 256.0
        for key, val in _GPU_BW_TABLE:
            if key in name_l:
                bw = val
                break
        total += bw
    if len(gpus) > 1:
        total *= 0.85
    return total


def estimate_pcie_bandwidth_gbps(gpus: list[GpuDevice]) -> float:
    """Estimate effective PCIe host-to-device bandwidth in GB/s."""
    if not gpus:
        return 12.0
    g0 = gpus[0]
    if g0.pcie_gen_max and g0.pcie_width_max:
        per_lane = _PCIE_GEN_GBPS_PER_LANE.get(g0.pcie_gen_max, 1.969)
        return round(per_lane * g0.pcie_width_max * 0.70, 2)
    return 12.0


def estimate_roofline(
    geom: ModelGeometry,
    kv: KvBreakdown,
    profile: SystemProfile,
    strategy: StrategyKind,
    n_cpu_moe: int | None,
    cache_mib: int | None,
    ram_verdict: RamVerdict,
) -> RooflineEstimate:
    """Estimate decode tok/s and bottleneck for a candidate offloading strategy."""
    ram_gbps = (
        profile.bandwidth.multi_thread_gbps
        if profile.bandwidth is not None and profile.bandwidth.multi_thread_gbps > 0
        else 35.0
    )
    gpu_gbps = estimate_gpu_bandwidth_gbps(profile.gpus)
    pcie_gbps = estimate_pcie_bandwidth_gbps(profile.gpus)

    eta_gpu = 0.65
    eta_cpu = 0.55

    gpu_non_expert_bytes = max(
        1,
        (geom.non_expert_total - geom.token_embd_bytes) + int(0.5 * kv.total_bytes),
    )
    active_decode_bytes = compute_active_decode_set_bytes(geom)
    hit_rate: float | None = None
    t_pcie = 0.0

    if strategy == "full_gpu":
        active_gpu_experts = active_decode_bytes
        active_cpu_experts = 0
    elif strategy in ("layer_split", "ot_fallback"):
        split_n = n_cpu_moe or 0
        active_cpu_experts = sum(
            geom.n_expert_used * layer.expert_bytes_per_expert
            for layer in geom.layers[:split_n]
            if layer.is_moe_layer
        )
        active_gpu_experts = max(0, active_decode_bytes - active_cpu_experts)
    elif strategy == "lru_cache":
        cache_bytes = (cache_mib or 0) * 1024 * 1024
        ratio = cache_bytes / max(1, active_decode_bytes)
        if ratio < 1.0:
            hit_rate = 0.35 * ratio
        else:
            hit_rate = min(0.88, 0.35 + 0.53 * (1.0 - math.exp(-0.22 * (ratio - 1.0))))
        active_gpu_experts = int(round(hit_rate * active_decode_bytes))
        active_cpu_experts = max(0, active_decode_bytes - active_gpu_experts)
        t_pcie = active_cpu_experts / (pcie_gbps * 1e9)
    else:
        active_gpu_experts = 0
        active_cpu_experts = active_decode_bytes

    active_gpu_bytes = gpu_non_expert_bytes + active_gpu_experts
    active_cpu_bytes = active_cpu_experts

    t_gpu = active_gpu_bytes / (eta_gpu * max(1.0, gpu_gbps) * 1e9) if gpu_gbps > 0 else 1.0
    t_cpu = active_cpu_bytes / (eta_cpu * ram_gbps * 1e9) if active_cpu_bytes > 0 else 0.0

    gpu_bound_tok_s = round(1.0 / max(1e-6, t_gpu), 1)
    cpu_bound_tok_s = round(1.0 / max(1e-6, t_cpu), 1) if t_cpu > 0 else gpu_bound_tok_s

    total_time = t_gpu + t_cpu + t_pcie
    decode_tok_s = round(1.0 / max(1e-6, total_time), 1)

    if ram_verdict == "thrash":
        decode_tok_s = min(decode_tok_s, 2.0)
        bottleneck = "thrash"
    elif t_pcie > t_cpu and t_pcie > t_gpu:
        bottleneck = "pcie_cache"
    elif t_cpu > t_gpu:
        bottleneck = "cpu_ram"
    else:
        bottleneck = "gpu"

    return RooflineEstimate(
        decode_tok_s=decode_tok_s,
        gpu_bound_tok_s=gpu_bound_tok_s,
        cpu_bound_tok_s=cpu_bound_tok_s,
        active_gpu_bytes=active_gpu_bytes,
        active_cpu_bytes=active_cpu_bytes,
        assumed_cache_hit_rate=round(hit_rate, 3) if hit_rate is not None else None,
        bottleneck=bottleneck,
    )
