"""Unit tests for KV-cache and recurrent-state formulas across architectures."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hannibal.gguf.geometry import build_geometry
from hannibal.gguf.kv import kv_cache_bytes
from hannibal.gguf.reader import read_header
from hannibal.gguf.sources import LocalSource
from tests.builders import write_synthetic_gguf


def _geom_from_meta(tmp_path: Path, name: str, arch: str, meta: dict, tensors=None):
    p = write_synthetic_gguf(tmp_path / name, arch=arch, metadata=meta, tensors=tensors or [])
    with LocalSource(p) as src:
        return build_geometry(read_header(src))


def test_kv_qwen3_30b_a3b(tmp_path: Path) -> None:
    geom = _geom_from_meta(
        tmp_path,
        "qwen3.gguf",
        "qwen3moe",
        {
            "qwen3moe.block_count": 48,
            "qwen3moe.expert_count": 128,
            "qwen3moe.expert_used_count": 8,
            "qwen3moe.attention.head_count": 32,
            "qwen3moe.attention.head_count_kv": 4,
            "qwen3moe.attention.key_length": 128,
            "qwen3moe.attention.value_length": 128,
        },
    )
    kv = kv_cache_bytes(geom, ctx=32768, cache_type_k="f16", cache_type_v="f16")
    assert kv.per_token_bytes_full == 96 * 1024
    assert kv.total_bytes == 3 * 1024 * 1024 * 1024


def test_kv_mixtral_8x7b(tmp_path: Path) -> None:
    geom = _geom_from_meta(
        tmp_path,
        "mixtral.gguf",
        "llama",
        {
            "llama.block_count": 32,
            "llama.expert_count": 8,
            "llama.expert_used_count": 2,
            "llama.attention.head_count": 32,
            "llama.attention.head_count_kv": 8,
            "llama.attention.key_length": 128,
            "llama.attention.value_length": 128,
        },
    )
    kv = kv_cache_bytes(geom, ctx=4096, cache_type_k="f16", cache_type_v="f16")
    assert kv.per_token_bytes_full == 128 * 1024


def test_kv_gpt_oss_20b_alternating_swa(tmp_path: Path) -> None:
    geom = _geom_from_meta(
        tmp_path,
        "gptoss.gguf",
        "gpt-oss",
        {
            "gpt-oss.block_count": 24,
            "gpt-oss.expert_count": 32,
            "gpt-oss.expert_used_count": 4,
            "gpt-oss.attention.head_count": 64,
            "gpt-oss.attention.head_count_kv": 8,
            "gpt-oss.attention.key_length": 64,
            "gpt-oss.attention.value_length": 64,
            "gpt-oss.attention.sliding_window": 128,
        },
    )
    kv = kv_cache_bytes(geom, ctx=32768, cache_type_k="f16", cache_type_v="f16", ubatch=512)
    assert kv.per_token_bytes_full == 24 * 1024
    assert kv.swa_bytes == 12 * (128 + 512) * 8 * (64 * 2 + 64 * 2)


def test_kv_deepseek_v2_lite_mla(tmp_path: Path) -> None:
    tensors = [(f"blk.{i}.attn_k_b.weight", (4, 4), np.float32) for i in range(27)]
    geom = _geom_from_meta(
        tmp_path,
        "ds2.gguf",
        "deepseek2",
        {
            "deepseek2.block_count": 27,
            "deepseek2.expert_count": 64,
            "deepseek2.expert_used_count": 6,
            "deepseek2.attention.head_count": 16,
            "deepseek2.attention.kv_lora_rank": 512,
            "deepseek2.rope.dimension_count": 64,
        },
        tensors=tensors,
    )
    kv = kv_cache_bytes(geom, ctx=4096, cache_type_k="f16", cache_type_v="f16")
    assert kv.per_token_bytes_full == 31104


def test_kv_gemma4_k_eq_v_halves_global_term(tmp_path: Path) -> None:
    tensors = [
        ("blk.0.attn_k.weight", (128, 64), np.float32),
        # No attn_v.weight -> k_eq_v=True
    ]
    geom = _geom_from_meta(
        tmp_path,
        "gemma4_kv.gguf",
        "gemma4",
        {
            "gemma4.block_count": 1,
            "gemma4.expert_count": 8,
            "gemma4.attention.head_count": 4,
            "gemma4.attention.head_count_kv": 2,
        },
        tensors=tensors,
    )
    kv = kv_cache_bytes(geom, ctx=1024, cache_type_k="f16", cache_type_v="f16")
    # 2 kv heads * 64 dim * 2 bytes (K only, V dropped) = 256 B/token
    assert kv.per_token_bytes_full == 256
