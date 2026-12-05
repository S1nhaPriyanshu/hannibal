"""Offline tests for Hannibal MCP server tools."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hannibal.mcp_server import create_mcp_server
from tests.builders import write_synthetic_gguf


def test_mcp_server_tools_registered_and_callable(tmp_path: Path) -> None:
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
    mcp = create_mcp_server()
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    expected = {
        "probe_hardware",
        "inspect_gguf",
        "plan_model",
        "start_model",
        "stop_model",
        "server_status",
        "server_logs",
    }
    assert expected <= set(tools)

    insp = tools["inspect_gguf"].fn(ref=str(gguf_path), ctx=4096)
    assert insp["geometry"]["arch"] == "qwen3moe"

    plan = tools["plan_model"].fn(ref=str(gguf_path), ctx=4096)
    assert plan["arch"] == "qwen3moe"

    st = tools["server_status"].fn()
    assert st["running"] is False
