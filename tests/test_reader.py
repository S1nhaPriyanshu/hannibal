"""Tests for binary GGUF header reader, offset-delta fallback, and split merge."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hannibal.gguf import reader as reader_mod
from hannibal.gguf.reader import header_from_json, header_to_json, read_header, read_split
from hannibal.gguf.sources import LocalSource
from tests.builders import write_synthetic_gguf


def test_read_header_decodes_small_arrays_and_tensor_bytes(tmp_path: Path) -> None:
    path = write_synthetic_gguf(
        tmp_path / "model.gguf",
        arch="gemma4",
        metadata={
            "gemma4.block_count": 2,
            "gemma4.attention.head_count_kv": [8, 4],
            "gemma4.attention.sliding_window_pattern": [True, False],
        },
        tensors=[
            ("token_embd.weight", (256, 1024), np.float32),  # 1 MiB
            ("blk.0.ffn_gate_exps.weight", (512, 1024), np.float32),  # 2 MiB
        ],
    )
    with LocalSource(path) as src:
        hdr = read_header(src)

    assert hdr.version == 3
    assert hdr.metadata["general.architecture"] == "gemma4"
    assert hdr.metadata["gemma4.attention.head_count_kv"] == [8, 4]
    assert hdr.metadata["gemma4.attention.sliding_window_pattern"] == [True, False]
    assert hdr.tensors[0].n_bytes == 1024 * 1024
    assert hdr.tensors[1].n_bytes == 2 * 1024 * 1024

    # JSON round-trip
    restored = header_from_json(header_to_json(hdr))
    assert restored == hdr


def test_read_header_offset_delta_fallback_for_unknown_quant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_synthetic_gguf(
        tmp_path / "unknown_q.gguf",
        arch="gpt-oss",
        metadata={"gpt-oss.block_count": 1},
        tensors=[
            ("blk.0.attn_k.weight", (128, 1024), np.float32),  # 512 KiB
            ("blk.0.attn_v.weight", (256, 1024), np.float32),  # 1 MiB
        ],
    )
    # Force GGMLQuantizationType(0) (F32) to raise ValueError so offset-delta fallback runs.
    monkeypatch.setattr(
        reader_mod,
        "GGMLQuantizationType",
        lambda x: (_ for _ in ()).throw(ValueError("unknown")),
    )
    with LocalSource(path) as src:
        hdr = read_header(src)

    assert hdr.tensors[0].type_name == "UNKNOWN(0)"
    assert hdr.tensors[0].n_bytes == 128 * 1024 * 4
    assert hdr.tensors[1].n_bytes == 256 * 1024 * 4


def test_read_split_merges_tensors(tmp_path: Path) -> None:
    s1 = write_synthetic_gguf(
        tmp_path / "m-00001-of-00002.gguf",
        arch="qwen3moe",
        metadata={"split.count": 2, "qwen3moe.block_count": 2},
        tensors=[("blk.0.attn_k.weight", (64, 64), np.float32)],
    )
    s2 = write_synthetic_gguf(
        tmp_path / "m-00002-of-00002.gguf",
        arch="qwen3moe",
        metadata={"split.count": 2},
        tensors=[("blk.1.attn_k.weight", (64, 64), np.float32)],
    )
    with LocalSource(s1) as src1, LocalSource(s2) as src2:
        merged = read_split([src1, src2])

    assert len(merged.tensors) == 2
    assert [t.name for t in merged.tensors] == ["blk.0.attn_k.weight", "blk.1.attn_k.weight"]
    assert merged.metadata["qwen3moe.block_count"] == 2
