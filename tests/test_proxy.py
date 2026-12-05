"""Offline FastAPI TestClient tests for hot-swap OpenAI + Anthropic proxy."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

from hannibal.proxy.app import ModelRegistry, create_app
from hannibal.runtime.supervisor import LlamaSupervisor
from tests.builders import write_synthetic_gguf


class _FakeProc:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.terminated = False
        self.stdout = None

    def poll(self) -> int | None:
        return 0 if self.terminated else None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float = 5.0) -> int:
        self.terminated = True
        return 0

    def kill(self) -> None:
        self.terminated = True


def test_proxy_hot_swap_openai_and_anthropic(tmp_path: Path) -> None:
    meta = {
        "qwen3moe.block_count": 1,
        "qwen3moe.expert_count": 4,
        "qwen3moe.expert_used_count": 2,
    }
    m1 = write_synthetic_gguf(
        tmp_path / "m1.gguf",
        arch="qwen3moe",
        metadata=meta,
        tensors=[("blk.0.ffn_gate_exps.weight", (32, 32), np.float32)],
    )
    m2 = write_synthetic_gguf(
        tmp_path / "m2.gguf",
        arch="qwen3moe",
        metadata=meta,
        tensors=[("blk.0.ffn_gate_exps.weight", (32, 32), np.float32)],
    )

    procs: list[_FakeProc] = []
    sup = LlamaSupervisor(
        server_path=tmp_path / "llama-server",
        backend_port=8081,
        pin_p_cores=False,
        process_factory=lambda args, **_kw: procs.append(_FakeProc(100 + len(procs))) or procs[-1],
        health_check_fn=lambda _p: True,
    )
    reg = ModelRegistry({"m1": m1, "m2": m2})

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"<think>ok</think>hi"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": "<think>r</think>ans"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    client_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(sup, reg, upstream_client=client_http)

    with TestClient(app) as tc:
        assert tc.get("/v1/models").status_code == 200
        r1 = tc.post(
            "/v1/chat/completions",
            json={"model": "m1", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r1.status_code == 200
        assert r1.json()["choices"][0]["message"]["content"] == "ans"
        assert r1.json()["choices"][0]["message"]["reasoning_content"] == "r"

        # Hot-swap to m2 via Anthropic /v1/messages
        r2 = tc.post(
            "/v1/messages",
            json={"model": "m2", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert r2.status_code == 200
        assert r2.json()["content"][0]["text"] == "ans"
        assert procs[0].terminated is True

        # Streaming SSE
        r_sse = tc.post(
            "/v1/chat/completions",
            json={"model": "m2", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert r_sse.status_code == 200
        assert "reasoning_content" in r_sse.text

        assert tc.post("/admin/stop").json()["running"] is False
