"""Stdio MCP server exposing Hannibal's probe, inspect, plan, and supervisor tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from hannibal.cli import _load_header_for_ref
from hannibal.gguf.geometry import build_geometry
from hannibal.gguf.kv import kv_cache_bytes
from hannibal.probe import probe_system
from hannibal.runtime.supervisor import LlamaSupervisor
from hannibal.solver import SolverOptions, solve


def create_mcp_server(supervisor: LlamaSupervisor | None = None) -> MCPServer:
    """Create and configure the Hannibal ``MCPServer``."""
    mcp = MCPServer("hannibal")
    sup = supervisor or LlamaSupervisor()

    @mcp.tool()
    def probe_hardware(run_bench: bool = False) -> dict[str, Any]:
        """Probe GPUs, CPU P/E cores, RAM, and llama.cpp runtime capabilities."""
        return probe_system(run_bench=run_bench).model_dump()

    @mcp.tool()
    def inspect_gguf(
        ref: str,
        quant: str | None = None,
        ctx: int = 8192,
    ) -> dict[str, Any]:
        """Inspect a local or Hugging Face GGUF (or list quants if quant is omitted)."""
        hdr, listing, bytes_fetched, list_ms, header_ms = _load_header_for_ref(ref, quant=quant)
        if hdr is None and listing is not None:
            return {"listing": listing.model_dump(), "list_ms": list_ms}
        assert hdr is not None
        geom = build_geometry(hdr, quant_hint=quant or "")
        kv = kv_cache_bytes(geom, ctx=ctx)
        return {
            "geometry": geom.model_dump(),
            "kv": kv.model_dump(),
            "list_ms": list_ms,
            "header_ms": header_ms,
            "bytes_fetched": bytes_fetched,
        }

    @mcp.tool()
    def plan_model(
        ref: str,
        quant: str | None = None,
        ctx: int = 8192,
        workload: str = "balanced",
    ) -> dict[str, Any]:
        """Compute optimal MoE offloading strategies for the current hardware."""
        hdr, listing, _, _, _ = _load_header_for_ref(ref, quant=quant)
        if hdr is None:
            raise ValueError("Pass quant when planning a Hugging Face repository.")
        geom = build_geometry(hdr, quant_hint=quant or "")
        profile = probe_system(run_bench=False)
        opts = SolverOptions(ctx=ctx, workload=workload)  # type: ignore[arg-type]
        repo_quants = listing.quants if listing is not None else None
        return solve(geom, profile, options=opts, repo_quants=repo_quants).model_dump()

    @mcp.tool()
    def start_model(
        model_path: str,
        ctx: int = 8192,
        workload: str = "balanced",
    ) -> dict[str, Any]:
        """Plan and start ``llama-server`` for a local GGUF file."""
        p = Path(model_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"GGUF file not found: {model_path}")
        profile = probe_system(run_bench=False)
        if sup.server_path is None:
            if not profile.runtime.found or not profile.runtime.server_path:
                raise RuntimeError("llama-server not found. Run 'hannibal runtime install' first.")
            sup.server_path = Path(profile.runtime.server_path)
        hdr, _, _, _, _ = _load_header_for_ref(str(p))
        assert hdr is not None
        geom = build_geometry(hdr)
        opts = SolverOptions(ctx=ctx, workload=workload)  # type: ignore[arg-type]
        res = solve(geom, profile, options=opts)
        cli_args = res.recommended.cli_args if res.recommended else ["-c", str(ctx)]
        status = sup.ensure_model(p.stem, p, cli_args, p_cores=profile.cpu.p_cores)
        return status.model_dump()

    @mcp.tool()
    def stop_model() -> dict[str, Any]:
        """Stop the currently running ``llama-server`` process."""
        return sup.stop().model_dump()

    @mcp.tool()
    def server_status() -> dict[str, Any]:
        """Return live ``llama-server`` supervisor status and majflt/s thrash metrics."""
        return sup.status().model_dump()

    @mcp.tool()
    def server_logs(tail: int = 50) -> list[str]:
        """Return the last ``tail`` lines of ``llama-server`` logs."""
        return sup.get_logs(tail=tail)

    @mcp.tool()
    def list_tuned_profiles() -> list[dict[str, Any]]:
        """List saved hardware-fingerprinted auto-tune profiles."""
        from hannibal.autotune import ProfileStore

        return [p.model_dump() for p in ProfileStore().list_profiles()]

    return mcp
