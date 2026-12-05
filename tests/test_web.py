"""Offline FastAPI TestClient tests for Hannibal Web UI backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from hannibal.web import create_web_app
from tests.builders import write_synthetic_gguf


def test_web_ui_endpoints_and_static_index(tmp_path: Path) -> None:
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

    app = create_web_app()
    with TestClient(app) as tc:
        r_root = tc.get("/")
        assert r_root.status_code == 200
        assert "Hannibal" in r_root.text

        r_probe = tc.get("/api/probe")
        assert r_probe.status_code == 200
        assert "fingerprint" in r_probe.json()

        r_insp = tc.post("/api/inspect", json={"ref": str(gguf_path), "ctx": 4096})
        assert r_insp.status_code == 200
        assert r_insp.json()["geometry"]["arch"] == "qwen3moe"

        r_plan = tc.post("/api/plan", json={"ref": str(gguf_path), "ctx": 4096})
        assert r_plan.status_code == 200
        assert r_plan.json()["plan"]["arch"] == "qwen3moe"

        assert tc.get("/api/profiles").status_code == 200
        assert tc.get("/api/status").json()["running"] is False

        r_scan = tc.post("/api/scan-dir", json={"path": str(tmp_path)})
        assert r_scan.status_code == 200
        files = r_scan.json()["files"]
        assert len(files) == 1
        assert files[0]["name"] == "m.gguf"
