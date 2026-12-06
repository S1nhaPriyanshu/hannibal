"""Multi-strategy hybrid MoE solver engine."""

from __future__ import annotations

from hannibal.gguf.geometry import ModelGeometry
from hannibal.gguf.hf import QuantEntry
from hannibal.gguf.kv import KvBreakdown, kv_cache_bytes
from hannibal.probe.models import SystemProfile
from hannibal.solver.budget import (
    MIB,
    compute_active_decode_set_bytes,
    compute_fixed_vram_mib,
    compute_gpu_usable_mib,
    compute_lru_cache_max_mib,
    compute_tensor_split,
    evaluate_ram_budget,
    resolve_vram_margins,
)
from hannibal.solver.models import (
    CandidatePlan,
    GpuAllocation,
    QuantAdvice,
    SolverOptions,
    SolverResult,
)
from hannibal.solver.roofline import estimate_roofline

_DEFAULT_CAPS: dict[str, bool] = {
    "n_cpu_moe": True,
    "cpu_moe": True,
    "override_tensor": True,
    "moe_cache_mib": True,
    "moe_cache_cpu_share": False,
    "fit": True,
    "fit_target": True,
    "tensor_split": True,
    "flash_attn": True,
    "cache_type_k": True,
    "no_mmproj_offload": True,
    "no_op_offload": True,
}


def _common_cli_args(
    options: SolverOptions,
    threads: int,
    caps: dict[str, bool],
    tensor_split: list[float] | None,
    margins: list[int],
) -> list[str]:
    args: list[str] = [
        "-c",
        str(options.ctx),
        "-ctk",
        options.cache_type_k,
        "-ctv",
        options.cache_type_v,
        "-t",
        str(threads),
        "-b",
        "1024",
        "-ub",
        str(options.ubatch),
    ]
    if options.flash_attn and caps.get("flash_attn", True):
        args.extend(["-fa", "on"])
    if tensor_split and len(tensor_split) > 1 and caps.get("tensor_split", True):
        args.extend(["-ts", ",".join(str(s) for s in tensor_split)])
    if options.use_fit_guard and caps.get("fit", True):
        args.extend(["--fit", "on"])
        if margins and caps.get("fit_target", True):
            args.extend(["--fit-target", ",".join(str(m) for m in margins)])
    else:
        args.extend(["-ngl", "all", "--fit", "off"])
    return args


def _build_gpu_allocations(
    profile: SystemProfile,
    margins: list[int],
    usable_mibs: list[int],
    shares: list[float],
    fixed_vram_mib: float,
    experts_vram_mib: float,
    cache_mib: int = 0,
) -> list[GpuAllocation]:
    allocs: list[GpuAllocation] = []
    for gpu, margin, usable, share in zip(
        profile.gpus, margins, usable_mibs, shares, strict=True
    ):
        f_i = round(fixed_vram_mib * share, 1)
        e_i = round(experts_vram_mib * share, 1)
        c_i = int(round(cache_mib * share))
        used_i = round(f_i + e_i + c_i, 1)
        allocs.append(
            GpuAllocation(
                index=gpu.index,
                name=gpu.name,
                total_mib=gpu.total_mib or 0,
                free_mib=gpu.free_mib,
                margin_mib=margin,
                usable_mib=usable,
                fixed_vram_mib=f_i,
                experts_vram_mib=e_i,
                cache_mib=c_i,
                used_vram_mib=used_i,
                headroom_mib=round(usable - used_i, 1),
                tensor_split_share=share,
            )
        )
    return allocs


def _make_ot_pattern(n_cpu_moe: int) -> str:
    if n_cpu_moe <= 0:
        return ""
    joined = "|".join(str(i) for i in range(n_cpu_moe))
    return f"blk\\.({joined})\\.ffn_.*_exps=CPU"


def solve(
    geom: ModelGeometry,
    profile: SystemProfile,
    options: SolverOptions | None = None,
    repo_quants: list[QuantEntry] | None = None,
) -> SolverResult:
    """Solve for optimal MoE offloading strategies given model geometry and hardware."""
    opts = options or SolverOptions()
    notes: list[str] = []
    warnings: list[str] = list(geom.warnings)

    if profile.runtime.found:
        caps = profile.runtime.capabilities
    else:
        caps = dict(_DEFAULT_CAPS)
        notes.append("llama-server not found; assuming modern llama.cpp flag capabilities.")

    kv: KvBreakdown = kv_cache_bytes(
        geom,
        ctx=opts.ctx,
        cache_type_k=opts.cache_type_k,
        cache_type_v=opts.cache_type_v,
        n_seq=opts.n_seq,
        ubatch=opts.ubatch,
        swa_full=opts.swa_full,
    )

    n_gpus = len(profile.gpus)
    margins = resolve_vram_margins(n_gpus, opts.vram_margin_mib)
    usable_mibs = [
        compute_gpu_usable_mib(g, m) for g, m in zip(profile.gpus, margins, strict=True)
    ]
    total_usable_vram = sum(usable_mibs)
    shares = compute_tensor_split(usable_mibs)
    ts_arg = shares if n_gpus > 1 else None

    fixed_vram_mib = compute_fixed_vram_mib(geom, kv, opts)
    proj_ram_mib = 0.0
    extra_runtime_flags: list[str] = []
    if (
        geom.projector_bytes > 0
        and opts.offload_mmproj
        and total_usable_vram <= 10240
        and caps.get("no_mmproj_offload", False)
    ):
        proj_ram_mib = geom.projector_bytes / MIB
        fixed_vram_mib = max(0.0, fixed_vram_mib - proj_ram_mib)
        extra_runtime_flags.append("--no-mmproj-offload")
        notes.append(
            f"Keeping multimodal projector ({proj_ram_mib:.0f} MiB) on CPU (--no-mmproj-offload) "
            "to preserve VRAM."
        )

    hybrid_extra_flags = list(extra_runtime_flags)
    if geom.is_moe and total_usable_vram <= 8192 and caps.get("no_op_offload", False):
        hybrid_extra_flags.append("--no-op-offload")

    total_experts_mib = geom.expert_total / MIB
    active_decode_bytes = compute_active_decode_set_bytes(geom)
    active_decode_mib = round(active_decode_bytes / MIB, 1)
    threads = max(
        1,
        min(len(profile.cpu.p_cores) or profile.cpu.physical, profile.cpu.physical),
    )

    candidates: list[CandidatePlan] = []
    common_args = [*_common_cli_args(opts, threads, caps, ts_arg, margins), *extra_runtime_flags]
    hybrid_args = [*_common_cli_args(opts, threads, caps, ts_arg, margins), *hybrid_extra_flags]

    # 1. Full GPU
    if n_gpus > 0:
        full_vram_needed = fixed_vram_mib + total_experts_mib
        full_allocs = _build_gpu_allocations(
            profile, margins, usable_mibs, shares, fixed_vram_mib, total_experts_mib
        )
        full_feasible = all(a.headroom_mib >= 0 for a in full_allocs)
        full_ram = evaluate_ram_budget(profile.memory, 0.0, opts.ram_overhead_mib)
        full_roof = estimate_roofline(
            geom, kv, profile, "full_gpu", 0, None, full_ram.verdict
        )
        candidates.append(
            CandidatePlan(
                strategy="full_gpu",
                label="Full GPU",
                feasible=full_feasible,
                advisory=opts.use_fit_guard,
                reasons=(
                    ["Entire model + KV fits in usable VRAM."]
                    if full_feasible
                    else [
                        f"Needs {full_vram_needed:.0f} MiB VRAM, "
                        f"only {total_usable_vram} MiB usable."
                    ]
                ),
                tensor_split=ts_arg,
                ctx=opts.ctx,
                cache_type_k=opts.cache_type_k,
                cache_type_v=opts.cache_type_v,
                threads=threads,
                gpu_allocations=full_allocs,
                ram_budget=full_ram,
                roofline=full_roof,
                cli_args=list(common_args),
            )
        )

    # 2. Strategy A: Layer Split (-ncmoe N) or -ot fallback
    if geom.is_moe and n_gpus > 0:
        avail_for_experts = total_usable_vram - fixed_vram_mib
        best_n: int | None = None
        for n in range(1, geom.n_layers + 1):
            gpu_exp_mib = sum(layer.expert_bytes for layer in geom.layers[n:]) / MIB
            if gpu_exp_mib <= avail_for_experts:
                best_n = n
                break
        if best_n is None:
            best_n = geom.n_layers

        gpu_exp_mib = sum(layer.expert_bytes for layer in geom.layers[best_n:]) / MIB
        cpu_exp_mib = sum(layer.expert_bytes for layer in geom.layers[:best_n]) / MIB
        a_allocs = _build_gpu_allocations(
            profile, margins, usable_mibs, shares, fixed_vram_mib, gpu_exp_mib
        )
        a_ram = evaluate_ram_budget(
            profile.memory,
            cpu_exp_mib,
            opts.ram_overhead_mib,
            non_expert_ram_mib=proj_ram_mib,
        )
        a_feasible = all(a.headroom_mib >= 0 for a in a_allocs) and a_ram.verdict != "thrash"

        if caps.get("n_cpu_moe", False):
            a_args = ["-ncmoe", str(best_n), *hybrid_args]
            a_roof = estimate_roofline(
                geom, kv, profile, "layer_split", best_n, None, a_ram.verdict
            )
            candidates.append(
                CandidatePlan(
                    strategy="layer_split",
                    label=f"Layer Split (-ncmoe {best_n})",
                    feasible=a_feasible,
                    advisory=opts.use_fit_guard,
                    reasons=[
                        f"First {best_n}/{geom.n_layers} expert layers on CPU "
                        f"({cpu_exp_mib:.0f} MiB RAM); deterministic placement."
                    ],
                    n_cpu_moe=best_n,
                    tensor_split=ts_arg,
                    ctx=opts.ctx,
                    cache_type_k=opts.cache_type_k,
                    cache_type_v=opts.cache_type_v,
                    threads=threads,
                    gpu_allocations=a_allocs,
                    ram_budget=a_ram,
                    roofline=a_roof,
                    cli_args=a_args,
                )
            )
        elif not caps.get("moe_cache_mib", False):
            ot_pat = _make_ot_pattern(best_n)
            ot_args = ["-ot", ot_pat, *common_args] if ot_pat else list(common_args)
            ot_roof = estimate_roofline(
                geom, kv, profile, "ot_fallback", best_n, None, a_ram.verdict
            )
            candidates.append(
                CandidatePlan(
                    strategy="ot_fallback",
                    label=f"Override Tensor (-ot {best_n} layers)",
                    feasible=a_feasible,
                    advisory=opts.use_fit_guard,
                    reasons=["--n-cpu-moe unavailable; using -ot regex fallback."],
                    n_cpu_moe=best_n,
                    override_tensors=[ot_pat] if ot_pat else [],
                    tensor_split=ts_arg,
                    ctx=opts.ctx,
                    cache_type_k=opts.cache_type_k,
                    cache_type_v=opts.cache_type_v,
                    threads=threads,
                    gpu_allocations=a_allocs,
                    ram_budget=a_ram,
                    roofline=ot_roof,
                    cli_args=ot_args,
                )
            )

    # 3. Strategy B: GPU LRU Expert Cache (--cpu-moe --moe-cache-mib X)
    if (
        geom.is_moe
        and n_gpus > 0
        and caps.get("moe_cache_mib", False)
        and caps.get("cpu_moe", False)
    ):
        fixed_per_gpu = [fixed_vram_mib * s for s in shares]
        x_max = compute_lru_cache_max_mib(usable_mibs, fixed_per_gpu, shares)
        b_allocs = _build_gpu_allocations(
            profile, margins, usable_mibs, shares, fixed_vram_mib, 0.0, cache_mib=x_max
        )
        b_ram = evaluate_ram_budget(
            profile.memory,
            total_experts_mib,
            opts.ram_overhead_mib,
            non_expert_ram_mib=proj_ram_mib,
        )
        b_feasible = (
            x_max >= 64
            and all(a.headroom_mib >= 0 for a in b_allocs)
            and b_ram.verdict != "thrash"
        )
        share_val = 0.0 if caps.get("moe_cache_cpu_share", False) else None
        b_args = ["--cpu-moe", "--moe-cache-mib", str(x_max), *hybrid_args]
        if share_val is not None:
            b_args = ["--moe-cache-cpu-share", str(share_val), *b_args]
        b_roof = estimate_roofline(
            geom, kv, profile, "lru_cache", geom.n_layers, x_max, b_ram.verdict
        )
        candidates.append(
            CandidatePlan(
                strategy="lru_cache",
                label=f"GPU LRU Cache ({x_max} MiB)",
                feasible=b_feasible,
                advisory=opts.use_fit_guard,
                reasons=[
                    f"All experts in RAM ({total_experts_mib:.0f} MiB) with "
                    f"{x_max} MiB GPU hot-expert cache."
                ],
                cpu_moe=True,
                moe_cache_mib=x_max,
                moe_cache_cpu_share=share_val,
                tensor_split=ts_arg,
                ctx=opts.ctx,
                cache_type_k=opts.cache_type_k,
                cache_type_v=opts.cache_type_v,
                threads=threads,
                gpu_allocations=b_allocs,
                ram_budget=b_ram,
                roofline=b_roof,
                cli_args=b_args,
            )
        )

    # 4. Selection & Promotion Rule
    full_plan = next((c for c in candidates if c.strategy == "full_gpu" and c.feasible), None)
    a_plan = next((c for c in candidates if c.strategy in ("layer_split", "ot_fallback")), None)
    b_plan = next((c for c in candidates if c.strategy == "lru_cache"), None)

    recommended: CandidatePlan | None = None
    if full_plan is not None:
        recommended = full_plan
    else:
        promote_b = False
        if b_plan is not None and b_plan.feasible:
            cond1 = geom.n_expert_used < geom.n_expert
            cond2 = b_plan.ram_budget.verdict != "thrash"
            cond3 = (b_plan.moe_cache_mib or 0) * MIB >= active_decode_bytes
            cond4 = opts.workload == "decode" or (
                a_plan is not None
                and b_plan.roofline.decode_tok_s >= 1.10 * a_plan.roofline.decode_tok_s
            )
            promote_b = cond1 and cond2 and cond3 and cond4
            if promote_b:
                b_plan.reasons.append(
                    "Promoted over Strategy A (sparsity, RAM, cache >= active set, decode/gain)."
                )
            else:
                b_plan.reasons.append("Not promoted over Strategy A; shown as fast alternative.")

        if promote_b and b_plan is not None:
            recommended = b_plan
        elif a_plan is not None and a_plan.feasible:
            recommended = a_plan
        elif b_plan is not None and b_plan.feasible:
            recommended = b_plan

    if recommended is not None:
        recommended.recommended = True

    # 5. Quant Step-Down Advisor
    quant_advice: list[QuantAdvice] = []
    if (
        recommended is None
        or recommended.ram_budget.verdict == "thrash"
        or not recommended.feasible
    ):
        target_max_mib = max(
            0, profile.memory.available_mib + total_usable_vram - opts.ram_overhead_mib
        )
        target_max_bytes = int(target_max_mib * MIB)
        if repo_quants:
            smaller = [q for q in repo_quants if q.total_bytes <= target_max_bytes]
            for q in smaller[-2:]:
                quant_advice.append(
                    QuantAdvice(
                        suggested_label=q.label,
                        suggested_bytes=q.total_bytes,
                        target_max_bytes=target_max_bytes,
                        reason=f"Fits combined VRAM+RAM budget ({target_max_mib / 1024:.1f} GiB).",
                    )
                )
        if not quant_advice:
            quant_advice.append(
                QuantAdvice(
                    suggested_label="Q3_K_M / IQ3_XXS",
                    suggested_bytes=None,
                    target_max_bytes=target_max_bytes,
                    reason=(
                        f"Current quant exceeds available memory; try a smaller quant under "
                        f"{target_max_mib / 1024:.1f} GiB."
                    ),
                )
            )

    return SolverResult(
        arch=geom.arch,
        display_name=geom.display_name,
        is_moe=geom.is_moe,
        active_decode_set_mib=active_decode_mib,
        recommended=recommended,
        candidates=candidates,
        quant_advice=quant_advice,
        notes=notes,
        warnings=warnings,
    )
