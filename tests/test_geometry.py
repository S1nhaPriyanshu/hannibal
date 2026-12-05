"""Unit tests for architecture-generic geometry extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hannibal.gguf.geometry import build_geometry
from hannibal.gguf.reader import read_header
from hannibal.gguf.sources import LocalSource
from tests.builders import write_synthetic_gguf


def test_geometry_gemma4_kv_eq_v_and_swa(tmp_path: Path) -> None:
    # 6 layers: 0..4 SWA (with attn_v), 5 global (no attn_v -> k_eq_v=True)
    tensors = [("token_embd.weight", (64, 64), np.float32)]
    for i in range(6):
        tensors.append((f"blk.{i}.attn_k.weight", (128, 64), np.float32))
        if i != 5:
            tensors.append((f"blk.{i}.attn_v.weight", (128, 64), np.float32))
        tensors.append((f"blk.{i}.ffn_gate_exps.weight", (64, 64), np.float32))

    path = write_synthetic_gguf(
        tmp_path / "gemma4.gguf",
        arch="gemma4",
        metadata={
            "gemma4.block_count": 6,
            "gemma4.embedding_length": 64,
            "gemma4.expert_count": 8,
            "gemma4.expert_used_count": 2,
            "gemma4.attention.head_count": 4,
            "gemma4.attention.head_count_kv": 2,
            "gemma4.attention.sliding_window": 1024,
        },
        tensors=tensors,
    )
    with LocalSource(path) as src:
        geom = build_geometry(read_header(src))

    assert geom.is_moe is True
    assert [layer.kind for layer in geom.layers] == ["attn_swa"] * 5 + ["attn_full"]
    assert geom.layers[5].k_eq_v is True
    assert geom.layers[0].k_eq_v is False
    assert geom.layers[0].k_dim == 64  # 128 / 2 kv heads
    assert geom.tied_output is True


def test_geometry_dense_model_warns(tmp_path: Path) -> None:
    path = write_synthetic_gguf(
        tmp_path / "dense.gguf",
        arch="llama",
        metadata={
            "llama.block_count": 1,
            "llama.embedding_length": 64,
            "llama.attention.head_count": 2,
        },
        tensors=[("blk.0.attn_k.weight", (64, 64), np.float32)],
    )
    with LocalSource(path) as src:
        geom = build_geometry(read_header(src))

    assert geom.is_moe is False
    assert any("Dense model" in w for w in geom.warnings)
