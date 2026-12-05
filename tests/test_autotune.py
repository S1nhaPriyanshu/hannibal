"""Unit tests for closed-loop auto-tuner, llama-bench parser, and ProfileStore."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hannibal.autotune import ProfileStore, TrialConfig, TrialResult, autotune, rank_trials
from hannibal.autotune.tuner import parse_llama_bench_json
from hannibal.cli import main
from hannibal.probe.models import (
    BandwidthResult,
    CpuInfo,
    DiskInfo,
    GpuDevice,
    MemoryInfo,
    RuntimeInfo,
    SystemProfile,
)
from hannibal.solver import SolverOptions
from tests.builders import write_synthetic_gguf


def test_parse_llama_bench_json() -> None:
    sample = json.dumps(
        [
            {"n_prompt": 256, "n_gen": 0, "avg_ts": 412.5},
            {"n_prompt": 0, "n_gen": 64, "avg_ts": 28.7},
        ]
    )
    p_tps, d_tps = parse_llama_bench_json(sample)
    assert p_tps == 412.5
    assert d_tps == 28.7


def test_rank_trials_rejects_thrashing() -> None:
    c1 = TrialConfig(
        strategy="layer_split",
        label="A",
        n_cpu_moe=18,
        threads=8,
        ctx=8192,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
    )
    c2 = TrialConfig(
        strategy="lru_cache",
        label="B",
        cpu_moe=True,
        moe_cache_mib=4096,
        threads=8,
        ctx=8192,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
    )
    t1 = TrialResult(config=c1, ok=True, prompt_tok_s=200.0, decode_tok_s=18.0)
    t2 = TrialResult(
        config=c2, ok=False, thrashing=True, prompt_tok_s=300.0, decode_tok_s=35.0
    )
    winner = rank_trials([t1, t2], "decode")
    assert winner is not None
    assert winner.config.label == "A"


def test_autotune_and_profile_store_roundtrip(tmp_path: Path) -> None:
    gguf_path = write_synthetic_gguf(
        tmp_path / "moe.gguf",
        arch="qwen3moe",
        metadata={
            "qwen3moe.block_count": 4,
            "qwen3moe.expert_count": 16,
            "qwen3moe.expert_used_count": 2,
            "qwen3moe.attention.head_count": 4,
            "qwen3moe.attention.head_count_kv": 2,
            "qwen3moe.attention.key_length": 64,
            "qwen3moe.attention.value_length": 64,
        },
        tensors=[
            (f"blk.{i}.ffn_gate_exps.weight", (256, 256), np.float32) for i in range(4)
        ],
    )
    profile = SystemProfile(
        fingerprint="fp_autotune_test",
        platform="linux",
        gpus=[
            GpuDevice(
                index=0,
                vendor="nvidia",
                name="RTX 4070",
                backend="cuda",
                total_mib=8188,
                free_mib=7500,
            )
        ],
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
            total_mib=32000, available_mib=24000, swap_total_mib=0, swap_free_mib=0
        ),
        bandwidth=BandwidthResult(
            single_thread_gbps=25.0,
            multi_thread_gbps=40.0,
            threads=8,
            buffer_mib=256,
            duration_ms=200.0,
        ),
        runtime=RuntimeInfo(
            found=True,
            capabilities={
                "n_cpu_moe": True,
                "cpu_moe": True,
                "moe_cache_mib": True,
                "moe_cache_cpu_share": False,
            },
        ),
        disk=DiskInfo(path="/tmp", free_mib=100000),
    )

    store = ProfileStore(path=tmp_path / "profiles.json")

    def fake_runner(_cmd: list[str], cfg: TrialConfig) -> TrialResult:
        tps = 24.0 if cfg.strategy == "lru_cache" else 16.0
        return TrialResult(config=cfg, ok=True, prompt_tok_s=200.0, decode_tok_s=tps)

    tuned = autotune(
        gguf_path,
        profile,
        options=SolverOptions(ctx=8192, workload="decode"),
        store=store,
        runner=fake_runner,
    )
    assert tuned.winner is not None
    assert tuned.winner.decode_tok_s == 24.0
    loaded = store.get("fp_autotune_test", "moe", 8192, "decode")
    assert loaded is not None
    assert loaded.winner is not None
    assert loaded.winner.decode_tok_s == 24.0


def test_cli_profiles_json(capsys) -> None:
    rc = main(["profiles", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data, list)
