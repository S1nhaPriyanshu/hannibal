"""Network integration test for remote Hugging Face GGUF inspection."""

from __future__ import annotations

import json

import pytest

from hannibal.cli import main


@pytest.mark.network
def test_network_inspect_qwen3_30b_a3b(capsys) -> None:
    rc = main(
        [
            "inspect",
            "unsloth/Qwen3-30B-A3B-GGUF",
            "--quant",
            "Q4_K_M",
            "--json",
            "--no-cache",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["geometry"]["arch"] == "qwen3moe"
    assert out["geometry"]["n_layers"] == 48
    assert out["bytes_fetched"] < 25_000_000
