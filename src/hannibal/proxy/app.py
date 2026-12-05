"""FastAPI hot-swap OpenAI + Anthropic proxy for ``llama-server``."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from hannibal.gguf.geometry import build_geometry
from hannibal.gguf.reader import read_header
from hannibal.gguf.sources import LocalSource
from hannibal.probe import probe_system
from hannibal.proxy.reasoning import ReasoningStreamParser, normalize_chat_response
from hannibal.runtime.supervisor import LlamaSupervisor
from hannibal.solver import SolverOptions, solve


class ModelRegistry:
    """Maps model aliases to local GGUF paths (also accepts direct file paths)."""

    def __init__(self, models: dict[str, Path] | None = None) -> None:
        self._models: dict[str, Path] = {k: Path(v) for k, v in (models or {}).items()}

    def register(self, alias: str, path: Path | str) -> None:
        """Register a model alias."""
        self._models[alias] = Path(path)

    def resolve(self, model_name: str) -> Path:
        """Resolve ``model_name`` to a local GGUF path, or raise ``KeyError``."""
        if model_name in self._models:
            return self._models[model_name]
        p = Path(model_name).expanduser()
        if p.is_file():
            return p
        raise KeyError(f"Unknown model {model_name!r}")

    def list_models(self) -> list[dict[str, Any]]:
        """Return OpenAI ``/v1/models`` entries."""
        now = int(time.time())
        return [
            {
                "id": alias,
                "object": "model",
                "created": now,
                "owned_by": "hannibal",
            }
            for alias in sorted(self._models)
        ]


def _plan_args_for_model(gguf_path: Path, options: SolverOptions) -> tuple[list[str], list[int]]:
    with LocalSource(gguf_path) as src:
        geom = build_geometry(read_header(src))
    profile = probe_system(run_bench=False)
    res = solve(geom, profile, options=options)
    if res.recommended is not None:
        return res.recommended.cli_args, profile.cpu.p_cores
    return ["-c", str(options.ctx)], profile.cpu.p_cores


def create_app(
    supervisor: LlamaSupervisor,
    registry: ModelRegistry,
    default_options: SolverOptions | None = None,
    upstream_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create the FastAPI hot-swap OpenAI + Anthropic proxy application."""
    opts = default_options or SolverOptions()
    swap_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            supervisor.stop()

    app = FastAPI(title="Hannibal Proxy", lifespan=lifespan)

    def _get_client() -> tuple[httpx.AsyncClient, bool]:
        if upstream_client is not None:
            return upstream_client, False
        return httpx.AsyncClient(timeout=300.0), True

    async def _ensure_loaded(model_name: str) -> int:
        try:
            gguf_path = registry.resolve(model_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async with swap_lock:
            status = supervisor.status()
            if not status.running or status.active_model != model_name:
                cli_args, p_cores = _plan_args_for_model(gguf_path, opts)
                status = supervisor.ensure_model(
                    model_id=model_name,
                    gguf_path=gguf_path,
                    cli_args=cli_args,
                    p_cores=p_cores,
                )
            return status.backend_port or supervisor.backend_port

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return supervisor.status().model_dump()

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {"object": "list", "data": registry.list_models()}

    @app.post("/admin/stop")
    async def admin_stop() -> dict[str, Any]:
        async with swap_lock:
            return supervisor.stop().model_dump()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body: dict[str, Any] = await request.json()
        model_name = str(body.get("model", ""))
        if not model_name:
            raise HTTPException(status_code=400, detail="Missing 'model' field.")

        port = await _ensure_loaded(model_name)
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        stream = bool(body.get("stream", False))

        client, owns = _get_client()
        if not stream:
            try:
                resp = await client.post(url, json=body)
                data = normalize_chat_response(resp.json())
                return JSONResponse(content=data, status_code=resp.status_code)
            finally:
                if owns:
                    await client.aclose()

        async def _sse_gen() -> AsyncIterator[bytes]:
            parser = ReasoningStreamParser()
            try:
                async with client.stream("POST", url, json=body) as resp:
                    async for line in resp.aiter_lines():
                        if not line:
                            yield b"\n"
                            continue
                        if line.startswith("data: "):
                            raw_json = line[6:].strip()
                            if raw_json == "[DONE]":
                                yield b"data: [DONE]\n\n"
                                continue
                            with contextlib.suppress(json.JSONDecodeError):
                                chunk = json.loads(raw_json)
                                for ch in chunk.get("choices", []):
                                    delta = ch.get("delta", {})
                                    if isinstance(delta.get("content"), str):
                                        c_d, r_d = parser.feed(delta["content"])
                                        if c_d is not None:
                                            delta["content"] = c_d
                                        else:
                                            delta.pop("content", None)
                                        if r_d is not None:
                                            delta["reasoning_content"] = r_d
                                line = f"data: {json.dumps(chunk)}"
                        yield (line + "\n").encode("utf-8")
            finally:
                if owns:
                    await client.aclose()

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> JSONResponse:
        body: dict[str, Any] = await request.json()
        model_name = str(body.get("model", ""))
        if not model_name:
            raise HTTPException(status_code=400, detail="Missing 'model' field.")

        port = await _ensure_loaded(model_name)
        messages: list[dict[str, Any]] = []
        if body.get("system"):
            messages.append({"role": "system", "content": body["system"]})
        for msg in body.get("messages", []):
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    b.get("text", "")
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                content = "\n".join(text_parts)
            messages.append({"role": msg.get("role", "user"), "content": content})

        oai_req: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": body.get("max_tokens", 1024),
            "stream": False,
        }
        if "temperature" in body:
            oai_req["temperature"] = body["temperature"]

        client, owns = _get_client()
        try:
            resp = await client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=oai_req)
            oai_data = normalize_chat_response(resp.json())
        finally:
            if owns:
                await client.aclose()

        choice = (oai_data.get("choices") or [{}])[0]
        text = choice.get("message", {}).get("content", "")
        usage = oai_data.get("usage", {})
        anth_resp = {
            "id": oai_data.get("id", "msg_hannibal"),
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            },
        }
        return JSONResponse(content=anth_resp, status_code=resp.status_code)

    return app
