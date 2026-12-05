"""Offline CLI tests for ``hannibal probe``, ``inspect``, and ``dump-header``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hannibal.cli import main
from tests.builders import write_synthetic_gguf


def test_cli_probe_json(capsys) -> None:
    rc = main(["probe", "--no-bench", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert "fingerprint" in data
    assert "cpu" in data
    assert "memory" in data


def test_cli_inspect_and_dump_header_local(tmp_path: Path, capsys) -> None:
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

    rc = main(["inspect", str(gguf_path), "--ctx", "4096", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["geometry"]["arch"] == "qwen3moe"
    assert "4096" in out["kv"]

    hdr_out = tmp_path / "hdr.json"
    rc2 = main(["dump-header", str(gguf_path), "-o", str(hdr_out)])
    assert rc2 == 0
    assert hdr_out.is_file()


def test_cli_bad_input_returns_2(capsys) -> None:
    rc = main(["inspect", "not-a-valid-ref"])
    assert rc == 2
