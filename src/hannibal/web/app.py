"""FastAPI web backend for the Hannibal interactive visual shelf UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from hannibal.autotune import ProfileStore
from hannibal.cli import BadInputError, NetworkRangeError, _load_header_for_ref
from hannibal.gguf.geometry import build_geometry
from hannibal.gguf.kv import kv_cache_bytes
from hannibal.probe import probe_system
from hannibal.runtime.supervisor import LlamaSupervisor
from hannibal.solver import SolverOptions, solve
from hannibal.solver.models import WorkloadProfile

STATIC_DIR = Path(__file__).parent / "static"


class InspectRequest(BaseModel):
    """Request payload for ``POST /api/inspect``."""

    ref: str
    quant: str | None = None
    ctx: int = 8192
    ctk: str = "f16"
    ctv: str = "f16"
    no_cache: bool = False


class PlanRequest(BaseModel):
    """Request payload for ``POST /api/plan``."""

    ref: str
    quant: str | None = None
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


def create_web_app(supervisor: LlamaSupervisor | None = None) -> FastAPI:
    """Create the Hannibal Web UI FastAPI application."""
    app = FastAPI(title="Hannibal Web UI")
    sup = supervisor or LlamaSupervisor()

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
        geom = build_geometry(hdr, quant_hint=req.quant or "")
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

        geom = build_geometry(hdr, quant_hint=req.quant or "")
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

    if STATIC_DIR.is_dir() and (STATIC_DIR / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return app
