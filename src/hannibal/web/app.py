"""FastAPI web backend for the Hannibal interactive visual shelf UI."""

from __future__ import annotations

import asyncio
import contextlib
import json
import select
import sys
import threading
import webbrowser
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from hannibal.autotune import ProfileStore
from hannibal.cli import BadInputError, NetworkRangeError, _load_header_for_ref
from hannibal.config import LocalModelEntry, load_user_config, save_user_config
from hannibal.gguf.downloader import ModelDownloadManager
from hannibal.gguf.geometry import build_geometry
from hannibal.gguf.hf import list_quants
from hannibal.gguf.kv import kv_cache_bytes
from hannibal.probe import probe_system
from hannibal.proxy.reasoning import ReasoningStreamParser
from hannibal.runtime.downloader import install_llama_runtime
from hannibal.runtime.supervisor import LlamaSupervisor
from hannibal.solver import SolverOptions, solve
from hannibal.solver.models import WorkloadProfile
from hannibal.web.chats import ChatRecord, ChatStore
from hannibal.web.terminal import PtySession
from hannibal.web.workspace import create_workspace_entry, list_workspace_tree, read_workspace_file

_MEIPASS = getattr(sys, "_MEIPASS", None)
STATIC_DIR = (
    Path(_MEIPASS) / "hannibal" / "web" / "static"
    if _MEIPASS
    else Path(__file__).parent / "static"
)


class InspectRequest(BaseModel):
    """Request payload for ``POST /api/inspect``."""

    ref: str
    quant: str | None = None
    mmproj: str | None = None
    ctx: int = 8192
    ctk: str = "f16"
    ctv: str = "f16"
    no_cache: bool = False


class PlanRequest(BaseModel):
    """Request payload for ``POST /api/plan``."""

    ref: str
    quant: str | None = None
    mmproj: str | None = None
    ctx: int = 8192
    ctk: str = "q8_0"
    ctv: str = "q8_0"
    workload: WorkloadProfile = "balanced"
    vram_margin_mib: list[int] | None = None
    use_fit_guard: bool = False
    no_cache: bool = False


class ScanDirRequest(BaseModel):
    """Request payload for ``POST /api/scan-dir``."""

    path: str


class LaunchRequest(BaseModel):
    """Request payload for ``POST /api/launch``."""

    model_id: str
    gguf_path: str
    mmproj_path: str | None = None
    cli_args: list[str] = []


class WorkspaceTreeRequest(BaseModel):
    """Request payload for ``POST /api/workspace/tree``."""

    path: str


class WorkspaceReadRequest(BaseModel):
    """Request payload for ``POST /api/workspace/read``."""

    root: str
    rel_path: str


class WorkspaceCreateRequest(BaseModel):
    """Request payload for ``POST /api/workspace/create``."""

    root: str
    rel_path: str
    is_dir: bool = False
    content: str = ""


class ChatAttachment(BaseModel):
    """Text or image attachment for ``POST /api/chat``."""

    name: str
    kind: str  # "text" | "image"
    content: str  # raw text or data:image/... URI


class ChatRequest(BaseModel):
    """Request payload for ``POST /api/chat``."""

    messages: list[dict[str, Any]]
    attachments: list[ChatAttachment] = []
    temperature: float = 0.7
    max_tokens: int = 2048


class DownloadModelRequest(BaseModel):
    """Request payload for ``POST /api/models/download``."""

    repo_id: str
    quant: str
    revision: str = "main"
    files: list[str] | None = None
    total_bytes: int = 0
    mmproj_file: str | None = None


class AddLocalModelRequest(BaseModel):
    """Request payload for ``POST /api/local-models/add``."""

    path: str
    alias: str | None = None
    mmproj: str | None = None


class RuntimeInstallRequest(BaseModel):
    """Request payload for ``POST /api/runtime/install``."""

    backend: str = "auto"


class OpenUrlRequest(BaseModel):
    """Request payload for ``POST /api/open-url``."""

    url: str


def _scan_gguf_dir(root: Path, max_depth: int = 4) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    root_resolved = root.resolve()
    for p in root_resolved.rglob("*.gguf"):
        try:
            rel_parts = p.relative_to(root_resolved).parts
            if len(rel_parts) > max_depth:
                continue
            if p.is_file():
                results.append(
                    {
                        "name": p.name,
                        "path": str(p),
                        "size_bytes": p.stat().st_size,
                        "is_mmproj": "mmproj" in p.name.lower(),
                    }
                )
        except OSError:
            continue
    results.sort(key=lambda item: item["name"].lower())
    return results


def create_web_app(
    supervisor: LlamaSupervisor | None = None,
    config_path: Path | None = None,
    download_manager: ModelDownloadManager | None = None,
) -> FastAPI:
    """Create the Hannibal Web UI FastAPI application."""
    app = FastAPI(title="Hannibal Studio")
    sup = supervisor or LlamaSupervisor()
    dl_mgr = download_manager or ModelDownloadManager(config_path=config_path)
    chat_store = ChatStore()
    active_pty: dict[str, PtySession | None] = {"session": None}
    runtime_lock = threading.Lock()
    runtime_install_state: dict[str, Any] = {
        "status": "idle",
        "backend": None,
        "path": None,
        "error": None,
    }

    @app.get("/api/probe")
    def api_probe(bench: bool = False) -> dict[str, Any]:
        return probe_system(run_bench=bench).model_dump()

    @app.post("/api/inspect")
    def api_inspect(req: InspectRequest) -> JSONResponse:
        try:
            hdr, listing, bytes_fetched, list_ms, header_ms = _load_header_for_ref(
                req.ref, quant=req.quant, no_cache=req.no_cache
            )
        except BadInputError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except NetworkRangeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        if hdr is None and listing is not None:
            return JSONResponse({"listing": listing.model_dump(), "list_ms": list_ms})

        assert hdr is not None
        proj_hdr = None
        if req.mmproj:
            try:
                proj_hdr, _, _, _, _ = _load_header_for_ref(req.mmproj, no_cache=req.no_cache)
            except Exception:  # noqa: BLE001
                proj_hdr = None

        geom = build_geometry(hdr, projector=proj_hdr, quant_hint=req.quant or "")
        kv = kv_cache_bytes(geom, ctx=req.ctx, cache_type_k=req.ctk, cache_type_v=req.ctv)
        return JSONResponse(
            {
                "geometry": geom.model_dump(),
                "kv": kv.model_dump(),
                "list_ms": list_ms,
                "header_ms": header_ms,
                "bytes_fetched": bytes_fetched,
            }
        )

    @app.post("/api/plan")
    def api_plan(req: PlanRequest) -> JSONResponse:
        try:
            hdr, listing, _, _, _ = _load_header_for_ref(
                req.ref, quant=req.quant, no_cache=req.no_cache
            )
        except BadInputError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except NetworkRangeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        if hdr is None:
            raise HTTPException(
                status_code=400,
                detail="Select a quant before running the solver.",
            )

        proj_hdr = None
        if req.mmproj:
            try:
                proj_hdr, _, _, _, _ = _load_header_for_ref(req.mmproj, no_cache=req.no_cache)
            except Exception:  # noqa: BLE001
                proj_hdr = None

        geom = build_geometry(hdr, projector=proj_hdr, quant_hint=req.quant or "")
        profile = probe_system(run_bench=False)
        opts = SolverOptions(
            ctx=req.ctx,
            cache_type_k=req.ctk,
            cache_type_v=req.ctv,
            workload=req.workload,
            vram_margin_mib=req.vram_margin_mib,
            use_fit_guard=req.use_fit_guard,
        )
        repo_quants = listing.quants if listing is not None else None
        plan = solve(geom, profile, options=opts, repo_quants=repo_quants)
        return JSONResponse({"geometry": geom.model_dump(), "plan": plan.model_dump()})

    @app.get("/api/profiles")
    def api_profiles() -> list[dict[str, Any]]:
        return [p.model_dump() for p in ProfileStore().list_profiles()]

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        return sup.status().model_dump()

    @app.post("/api/stop")
    def api_stop() -> dict[str, Any]:
        return sup.stop().model_dump()

    @app.post("/api/scan-dir")
    def api_scan_dir(req: ScanDirRequest) -> JSONResponse:
        target = Path(req.path).expanduser()
        if not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Directory not found: {req.path}")
        return JSONResponse({"files": _scan_gguf_dir(target)})

    @app.get("/api/local-models")
    def api_local_models() -> JSONResponse:
        cfg = load_user_config(config_path)
        seen_paths: set[str] = set()
        models: list[dict[str, Any]] = []
        for alias, entry in cfg.models.items():
            p = Path(entry.path).expanduser()
            resolved = str(p.resolve()) if p.exists() else entry.path
            seen_paths.add(resolved)
            models.append(
                {
                    "alias": alias,
                    "name": p.name,
                    "path": entry.path,
                    "mmproj": entry.mmproj,
                    "size_bytes": p.stat().st_size if p.is_file() else 0,
                    "exists": p.is_file(),
                }
            )
        for d_str in cfg.model_dirs:
            d = Path(d_str).expanduser()
            if not d.is_dir():
                continue
            for item in _scan_gguf_dir(d):
                if item["is_mmproj"]:
                    continue
                if item["path"] not in seen_paths:
                    seen_paths.add(item["path"])
                    models.append(
                        {
                            "alias": Path(item["path"]).stem,
                            "name": item["name"],
                            "path": item["path"],
                            "mmproj": None,
                            "size_bytes": item["size_bytes"],
                            "exists": True,
                        }
                    )
        return JSONResponse({"models": models})

    @app.post("/api/local-models/add")
    def api_local_models_add(req: AddLocalModelRequest) -> JSONResponse:
        target = Path(req.path).expanduser()
        if not target.exists():
            raise HTTPException(status_code=400, detail=f"Path not found: {req.path}")
        resolved = target.resolve()
        cfg = load_user_config(config_path)

        if resolved.is_dir():
            dir_str = str(resolved)
            if dir_str not in cfg.model_dirs:
                cfg.model_dirs.append(dir_str)
                save_user_config(cfg, config_path)
            return JSONResponse({"kind": "dir", "path": dir_str})

        if not resolved.is_file() or resolved.suffix.lower() != ".gguf":
            raise HTTPException(
                status_code=400,
                detail="Please provide a .gguf file or a folder containing .gguf models.",
            )

        alias = (req.alias or "").strip() or resolved.stem
        mmproj_path = req.mmproj
        if not mmproj_path:
            sibling = next(
                (
                    p
                    for p in sorted(resolved.parent.glob("*.gguf"))
                    if "mmproj" in p.name.lower() and p.is_file()
                ),
                None,
            )
            if sibling is not None:
                mmproj_path = str(sibling)

        cfg.models[alias] = LocalModelEntry(
            alias=alias,
            path=str(resolved),
            mmproj=mmproj_path,
        )
        save_user_config(cfg, config_path)
        return JSONResponse(
            {
                "kind": "file",
                "alias": alias,
                "path": str(resolved),
                "mmproj": mmproj_path,
            }
        )

    @app.delete("/api/local-models/{alias}")
    def api_local_models_delete(alias: str) -> JSONResponse:
        cfg = load_user_config(config_path)
        existed = alias in cfg.models
        if existed:
            del cfg.models[alias]
            save_user_config(cfg, config_path)
        return JSONResponse({"deleted": existed})

    @app.post("/api/models/download")
    def api_models_download(req: DownloadModelRequest) -> JSONResponse:
        files = list(req.files or [])
        total_bytes = req.total_bytes
        if not files:
            try:
                listing = list_quants(req.repo_id, revision=req.revision)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            match = next(
                (q for q in listing.quants if q.label.lower() == req.quant.lower()),
                None,
            )
            if match is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Quant {req.quant!r} not found in {req.repo_id}.",
                )
            files = match.files
            total_bytes = match.total_bytes

        job = dl_mgr.start_download(
            repo_id=req.repo_id,
            quant=req.quant,
            files=files,
            total_bytes=total_bytes,
            revision=req.revision,
            mmproj_file=req.mmproj_file,
        )
        return JSONResponse(job.model_dump())

    @app.get("/api/models/downloads")
    def api_models_downloads() -> JSONResponse:
        return JSONResponse({"jobs": [j.model_dump() for j in dl_mgr.list_jobs()]})

    @app.post("/api/models/downloads/{job_id}/cancel")
    def api_models_download_cancel(job_id: str) -> JSONResponse:
        return JSONResponse({"cancelled": dl_mgr.cancel_job(job_id)})

    @app.post("/api/runtime/install")
    def api_runtime_install(req: RuntimeInstallRequest) -> JSONResponse:
        with runtime_lock:
            if runtime_install_state["status"] == "installing":
                return JSONResponse(dict(runtime_install_state))
            runtime_install_state.update(
                {"status": "installing", "backend": req.backend, "path": None, "error": None}
            )

        def _worker() -> None:
            try:
                server_path = install_llama_runtime(backend=req.backend)
                cfg = load_user_config(config_path)
                cfg.llama_server_path = str(server_path)
                save_user_config(cfg, config_path)
                sup.server_path = server_path
                with runtime_lock:
                    runtime_install_state.update(
                        {"status": "done", "path": str(server_path), "error": None}
                    )
            except Exception as exc:  # noqa: BLE001
                with runtime_lock:
                    runtime_install_state.update({"status": "error", "error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()
        with runtime_lock:
            return JSONResponse(dict(runtime_install_state))

    @app.get("/api/runtime/install-status")
    def api_runtime_install_status() -> JSONResponse:
        with runtime_lock:
            return JSONResponse(dict(runtime_install_state))

    @app.post("/api/open-url")
    def api_open_url(req: OpenUrlRequest) -> JSONResponse:
        parsed = urlparse(req.url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise HTTPException(
                status_code=400,
                detail="Only valid http:// or https:// URLs can be opened.",
            )
        webbrowser.open(req.url.strip())
        return JSONResponse({"opened": True, "url": req.url.strip()})

    @app.post("/api/launch")
    def api_launch(req: LaunchRequest) -> dict[str, Any]:
        profile = probe_system(run_bench=False)
        if sup.server_path is None:
            if not profile.runtime.found or not profile.runtime.server_path:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "llama-server not found. Configure via 'hannibal config set-runtime' "
                        "or 'hannibal runtime install'."
                    ),
                )
            sup.server_path = Path(profile.runtime.server_path)
        args = list(req.cli_args)
        if req.mmproj_path:
            args.extend(["-mm", req.mmproj_path])
        status = sup.start(
            model_id=req.model_id,
            gguf_path=req.gguf_path,
            cli_args=args,
            p_cores=profile.cpu.p_cores,
        )
        return status.model_dump()

    @app.get("/api/logs")
    def api_logs(tail: int = 80) -> dict[str, Any]:
        return {"lines": sup.get_logs(tail=tail)}

    @app.post("/api/workspace/tree")
    def api_workspace_tree(req: WorkspaceTreeRequest) -> JSONResponse:
        try:
            tree = list_workspace_tree(req.path)
            return JSONResponse({"root": str(Path(req.path).expanduser().resolve()), "tree": tree})
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/workspace/read")
    def api_workspace_read(req: WorkspaceReadRequest) -> JSONResponse:
        try:
            return JSONResponse(read_workspace_file(req.root, req.rel_path))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/workspace/create")
    def api_workspace_create(req: WorkspaceCreateRequest) -> JSONResponse:
        try:
            return JSONResponse(
                create_workspace_entry(
                    req.root, req.rel_path, is_dir=req.is_dir, content=req.content
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/chats")
    def api_list_chats() -> list[dict[str, Any]]:
        return [c.model_dump() for c in chat_store.list_chats()]

    @app.post("/api/chats")
    def api_save_chat(chat: ChatRecord) -> dict[str, Any]:
        return chat_store.save_chat(chat).model_dump()

    @app.delete("/api/chats/{chat_id}")
    def api_delete_chat(chat_id: str) -> dict[str, Any]:
        return {"deleted": chat_store.delete_chat(chat_id)}

    @app.get("/api/terminal/recent")
    def api_terminal_recent() -> dict[str, Any]:
        sess = active_pty["session"]
        return {"output": sess.recent_output() if sess else ""}

    @app.websocket("/ws/terminal")
    async def ws_terminal(websocket: WebSocket, cwd: str | None = None) -> None:
        await websocket.accept()
        sess = PtySession(cwd=cwd)
        try:
            sess.start()
        except Exception as exc:  # noqa: BLE001
            await websocket.send_text(f"\r\n[Terminal error: {exc}]\r\n")
            await websocket.close()
            return

        active_pty["session"] = sess
        loop = asyncio.get_running_loop()
        stop_evt = threading.Event()

        def _read_pty() -> None:
            while not stop_evt.is_set() and sess.fd_master is not None:
                try:
                    r, _, _ = select.select([sess.fd_master], [], [], 0.1)
                    if r:
                        data = sess.read_chunk(4096)
                        if not data:
                            break
                        asyncio.run_coroutine_threadsafe(websocket.send_bytes(data), loop)
                except Exception:  # noqa: BLE001
                    break

        t = threading.Thread(target=_read_pty, daemon=True)
        t.start()

        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("text") is not None:
                    txt = msg["text"]
                    if txt.startswith("{"):
                        with contextlib.suppress(json.JSONDecodeError):
                            obj = json.loads(txt)
                            if obj.get("type") == "resize":
                                sess.resize(int(obj.get("rows", 24)), int(obj.get("cols", 80)))
                                continue
                    sess.write(txt.encode("utf-8"))
                elif msg.get("bytes") is not None:
                    sess.write(msg["bytes"])
        except WebSocketDisconnect:
            pass
        finally:
            stop_evt.set()
            sess.close()
            if active_pty["session"] is sess:
                active_pty["session"] = None

    @app.post("/api/chat")
    async def api_chat(req: ChatRequest) -> StreamingResponse:
        st = sup.status()
        if not st.running or st.backend_port is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No llama-server is running. "
                    "Launch a model from the Switchboard or Orchestrator first."
                ),
            )
        if not st.healthy:
            raise HTTPException(
                status_code=503,
                detail="Model is still loading into GPU/RAM — wait until status turns READY.",
            )

        msgs = [dict(m) for m in req.messages]
        if req.attachments and msgs:
            last = msgs[-1]
            text_ctx = []
            img_parts = []
            for att in req.attachments:
                if att.kind == "text":
                    text_ctx.append(f"\n\n--- Attached: {att.name} ---\n{att.content}")
                elif att.kind == "image":
                    img_parts.append({"type": "image_url", "image_url": {"url": att.content}})
            base_text = str(last.get("content", "")) + "".join(text_ctx)
            if img_parts:
                last["content"] = [{"type": "text", "text": base_text}, *img_parts]
            else:
                last["content"] = base_text

        payload = {
            "model": st.active_model or "local",
            "messages": msgs,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "stream": True,
        }
        url = f"http://127.0.0.1:{st.backend_port}/v1/chat/completions"

        async def _stream() -> AsyncIterator[bytes]:
            parser = ReasoningStreamParser()
            try:
                async with (
                    httpx.AsyncClient(timeout=300.0) as client,
                    client.stream("POST", url, json=payload) as resp,
                ):
                    if resp.status_code != 200:
                        err = (await resp.aread()).decode("utf-8", errors="replace")
                        yield f"data: {json.dumps({'type': 'error', 'detail': err})}\n\n".encode()
                        return
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        raw = line[6:].strip()
                        if raw == "[DONE]":
                            yield f"data: {json.dumps({'type': 'done'})}\n\n".encode()
                            break
                        with contextlib.suppress(json.JSONDecodeError):
                            chunk = json.loads(raw)
                            timings = chunk.get("timings")
                            if isinstance(timings, dict) and "predicted_per_second" in timings:
                                tps = round(timings["predicted_per_second"], 1)
                                ev = {"type": "stats", "tok_s": tps}
                                yield f"data: {json.dumps(ev)}\n\n".encode()
                            for ch in chunk.get("choices", []):
                                delta = ch.get("delta", {})
                                if isinstance(delta.get("reasoning_content"), str):
                                    ev = {"type": "reasoning", "text": delta["reasoning_content"]}
                                    yield f"data: {json.dumps(ev)}\n\n".encode()
                                if isinstance(delta.get("content"), str):
                                    c_d, r_d = parser.feed(delta["content"])
                                    if r_d:
                                        ev_r = {"type": "reasoning", "text": r_d}
                                        yield f"data: {json.dumps(ev_r)}\n\n".encode()
                                    if c_d:
                                        ev_c = {"type": "content", "text": c_d}
                                        yield f"data: {json.dumps(ev_c)}\n\n".encode()
            except Exception as exc:  # noqa: BLE001
                yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n".encode()

        return StreamingResponse(_stream(), media_type="text/event-stream")

    if STATIC_DIR.is_dir() and (STATIC_DIR / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return app
