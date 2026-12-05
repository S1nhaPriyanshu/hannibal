"""Unit tests for the multi-strategy MoE solver, budget, roofline, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hannibal.cli import main
from hannibal.gguf.geometry import LayerGeom, ModelGeometry
from hannibal.probe.models import (
    BandwidthResult,
    CpuInfo,
    DiskInfo,
    GpuDevice,
    MemoryInfo,
    RuntimeInfo,
    SystemProfile,
)
from hannibal.solver import SolverOptions, solve
from hannibal.solver.budget import MIB
from tests.builders import write_synthetic_gguf


def _make_geom(
    n_layers: int = 48,
    expert_mib_per_layer: float = 340.0,
    non_expert_mib: float = 950.0,
    n_expert: int = 128,
    n_expert_used: int = 8,
) -> ModelGeometry:
    exp_bytes = int(expert_mib_per_layer * MIB)
    per_exp = exp_bytes // n_expert
    layers = [
        LayerGeom(
            index=i,
            kind="attn_full",
            n_kv_heads=4,
            k_dim=128,
            v_dim=128,
            is_moe_layer=True,
            expert_bytes=exp_bytes,
            expert_bytes_per_expert=per_exp,
        )
        for i in range(n_layers)
    ]
    return ModelGeometry(
        arch="qwen3moe",
        display_name="Synthetic-MoE-30B",
        quant_hint="Q4_K_M",
        n_layers=n_layers,
        n_embd=2048,
        ctx_train=32768,
        is_moe=True,
        n_expert=n_expert,
        n_expert_used=n_expert_used,
        n_expert_shared=0,
        leading_dense=0,
        layers=layers,
        token_embd_bytes=int(160 * MIB),
        output_bytes=int(240 * MIB),
        tied_output=False,
        other_global_bytes=0,
        expert_total=exp_bytes * n_layers,
        non_expert_total=int(non_expert_mib * MIB),
        file_total=exp_bytes * n_layers + int(non_expert_mib * MIB),
    )


def _make_profile(
    gpus: list[GpuDevice],
    ram_total_mib: int = 16000,
    ram_avail_mib: int = 12000,
    caps: dict[str, bool] | None = None,
    runtime_found: bool = True,
) -> SystemProfile:
    default_caps = {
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
    }
    return SystemProfile(
        fingerprint="testfp0123456789",
        platform="linux",
        gpus=gpus,
        cpu=CpuInfo(
            model="Test CPU",
            logical=16,
            physical=8,
            p_cores=list(range(8)),
            e_cores=[],
            isa_flags=["avx2"],
            numa_nodes={0: list(range(16))},
        ),
        memory=MemoryInfo(
            total_mib=ram_total_mib,
            available_mib=ram_avail_mib,
            swap_total_mib=0,
            swap_free_mib=0,
        ),
        bandwidth=BandwidthResult(
            single_thread_gbps=25.0,
            multi_thread_gbps=40.0,
            threads=8,
            buffer_mib=256,
            duration_ms=200.0,
        ),
        runtime=RuntimeInfo(
            found=runtime_found,
            capabilities=caps if caps is not None else default_caps,
        ),
        disk=DiskInfo(path="/tmp", free_mib=100000),
    )


def test_6gb_vram_16gb_ram_triggers_thrash_and_quant_advice() -> None:
    geom = _make_geom(n_layers=48, expert_mib_per_layer=350.0)
    gpu = GpuDevice(
        index=0, vendor="nvidia", name="RTX 3060 6GB", backend="cuda", total_mib=6144, free_mib=5800
    )
    # Only 6 GiB available RAM -> 16+ GiB experts will thrash.
    profile = _make_profile([gpu], ram_total_mib=16000, ram_avail_mib=6000)
    res = solve(geom, profile, SolverOptions(ctx=8192))
    assert res.recommended is None or res.recommended.ram_budget.verdict == "thrash"
    assert len(res.quant_advice) >= 1


def test_8gb_vram_rtx_4070_budget_and_a_default() -> None:
    geom = _make_geom(n_layers=48, expert_mib_per_layer=340.0)
    gpu = GpuDevice(
        index=0,
        vendor="nvidia",
        name="NVIDIA GeForce RTX 4070 Laptop GPU",
        backend="cuda",
        total_mib=8188,
        free_mib=7523,
    )
    profile = _make_profile([gpu], ram_total_mib=32000, ram_avail_mib=24000)
    res = solve(geom, profile, SolverOptions(ctx=8192, workload="balanced"))
    assert res.recommended is not None
    # min(8188 - 1024, 7523 - 512) = 7011
    assert res.recommended.gpu_allocations[0].usable_mib == 7011
    assert res.recommended.strategy == "layer_split"
    assert any(c.strategy == "lru_cache" for c in res.candidates)


def test_16gb_vram_32gb_ram_promotes_b_on_decode() -> None:
    geom = _make_geom(n_layers=48, expert_mib_per_layer=340.0)
    gpu = GpuDevice(
        index=0,
        vendor="nvidia",
        name="RTX 4080 16GB",
        backend="cuda",
        total_mib=16384,
        free_mib=15500,
    )
    profile = _make_profile([gpu], ram_total_mib=32000, ram_avail_mib=26000)
    res = solve(geom, profile, SolverOptions(ctx=8192, workload="decode"))
    assert res.recommended is not None
    assert res.recommended.strategy == "lru_cache"
    assert "--cpu-moe" in res.recommended.cli_args
    assert "--moe-cache-mib" in res.recommended.cli_args
    assert "--moe-cache-cpu-share" not in res.recommended.cli_args


def test_heterogeneous_multi_gpu_tensor_split_and_cache() -> None:
    geom = _make_geom(n_layers=48, expert_mib_per_layer=340.0)
    g0 = GpuDevice(
        index=0, vendor="nvidia", name="RTX 4070", backend="cuda", total_mib=8192, free_mib=7800
    )
    g1 = GpuDevice(
        index=1, vendor="nvidia", name="RTX 3060", backend="cuda", total_mib=12288, free_mib=11800
    )
    profile = _make_profile([g0, g1], ram_total_mib=64000, ram_avail_mib=48000)
    res = solve(geom, profile, SolverOptions(ctx=8192))
    b_plan = next(c for c in res.candidates if c.strategy == "lru_cache")
    assert b_plan.tensor_split is not None
    assert len(b_plan.tensor_split) == 2
    assert "-ts" in b_plan.cli_args
    assert b_plan.moe_cache_mib is not None and b_plan.moe_cache_mib > 0


def test_capability_matrix_and_fit_guard() -> None:
    geom = _make_geom(n_layers=6, expert_mib_per_layer=1500.0)
    gpu = GpuDevice(
        index=0, vendor="nvidia", name="RTX 4070", backend="cuda", total_mib=8192, free_mib=7800
    )
    # Neither -ncmoe nor cache -> -ot fallback
    profile_ot = _make_profile(
        [gpu],
        ram_total_mib=32000,
        ram_avail_mib=24000,
        caps={
            "n_cpu_moe": False,
            "cpu_moe": False,
            "moe_cache_mib": False,
            "override_tensor": True,
        },
    )
    res_ot = solve(geom, profile_ot, SolverOptions(use_fit_guard=True))
    assert res_ot.recommended is not None
    assert res_ot.recommended.strategy == "ot_fallback"
    assert res_ot.recommended.advisory is True
    assert "--fit" in res_ot.recommended.cli_args
    assert "--fit-target" in res_ot.recommended.cli_args


def test_vram_margin_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HANNIBAL_VRAM_MARGIN_MIB", "512")
    geom = _make_geom(n_layers=6, expert_mib_per_layer=500.0)
    gpu = GpuDevice(
        index=0, vendor="nvidia", name="RTX 4070", backend="cuda", total_mib=8192, free_mib=8000
    )
    profile = _make_profile([gpu], ram_total_mib=32000, ram_avail_mib=24000)
    res = solve(geom, profile)
    assert res.candidates[0].gpu_allocations[0].margin_mib == 512


def test_cli_plan_json_synthetic(tmp_path: Path, capsys) -> None:
    gguf_path = write_synthetic_gguf(
        tmp_path / "m.gguf",
        arch="qwen3moe",
        metadata={
            "qwen3moe.block_count": 2,
            "qwen3moe.expert_count": 8,
            "qwen3moe.expert_used_count": 2,
            "qwen3moe.attention.head_count": 4,
            "qwen3moe.attention.head_count_kv": 2,
            "qwen3moe.attention.key_length": 64,
            "qwen3moe.attention.value_length": 64,
        },
        tensors=[("blk.0.ffn_gate_exps.weight", (64, 64), np.float32)],
    )
    rc = main(["plan", str(gguf_path), "--no-bench", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["arch"] == "qwen3moe"
    assert "candidates" in out
