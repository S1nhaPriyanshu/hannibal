"""Hannibal CLI: ``probe``, ``inspect``, and ``dump-header``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console
from rich.table import Table

from hannibal import __version__
from hannibal.gguf.geometry import ModelGeometry, build_geometry
from hannibal.gguf.hf import (
    list_quants,
    load_remote_header,
    parse_model_ref,
    resolve_url,
)
from hannibal.gguf.kv import KvBreakdown, kv_cache_bytes
from hannibal.gguf.reader import GGUFHeader, header_to_json, read_header, read_split
from hannibal.gguf.sources import LocalSource, RangeNotSupported
from hannibal.probe import probe_system
from hannibal.solver import SolverOptions, solve

console = Console()
err_console = Console(stderr=True)


class BadInputError(ValueError):
    """Raised on invalid CLI arguments or missing local/quant references."""


class NetworkRangeError(RuntimeError):
    """Raised on HTTP/HF network or Range-request failures."""


def _mib(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.1f} MiB"


def _gib(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024 * 1024):.2f} GiB"


def _load_header_for_ref(
    ref_str: str,
    quant: str | None = None,
    no_cache: bool = False,
) -> tuple[GGUFHeader | None, Any, int, float, float]:
    """Return ``(header, repo_listing_or_none, bytes_fetched, list_ms, header_ms)``."""
    try:
        mref = parse_model_ref(ref_str)
    except ValueError as exc:
        raise BadInputError(str(exc)) from exc

    if mref.kind in ("local_file", "local_dir"):
        if not mref.paths:
            raise BadInputError(f"No GGUF files found at {ref_str!r}")
        t_hdr = time.perf_counter()
        sources = [LocalSource(p) for p in mref.paths]
        try:
            hdr = read_split(sources) if len(sources) > 1 else read_header(sources[0])
        finally:
            for s in sources:
                s.close()
        header_ms = round((time.perf_counter() - t_hdr) * 1000.0, 1)
        return hdr, None, 0, 0.0, header_ms

    if mref.kind == "hf_url":
        assert mref.url is not None
        t_hdr = time.perf_counter()
        try:
            hdr, fetched = load_remote_header(mref.url, no_cache=no_cache)
            header_ms = round((time.perf_counter() - t_hdr) * 1000.0, 1)
            return hdr, None, fetched, 0.0, header_ms
        except RangeNotSupported as exc:
            raise NetworkRangeError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise NetworkRangeError(f"HTTP error fetching {mref.url}: {exc}") from exc

    # hf_repo
    assert mref.repo_id is not None
    chosen_quant = quant or mref.quant
    t_list = time.perf_counter()
    try:
        listing = list_quants(mref.repo_id, revision=mref.revision)
    except Exception as exc:  # noqa: BLE001
        raise NetworkRangeError(f"Failed to list Hugging Face repo {mref.repo_id}: {exc}") from exc
    list_ms = round((time.perf_counter() - t_list) * 1000.0, 1)

    if not chosen_quant:
        return None, listing, 0, list_ms, 0.0

    match = next(
        (q for q in listing.quants if q.label.lower() == chosen_quant.lower()),
        None,
    )
    if match is None:
        avail = ", ".join(q.label for q in listing.quants) or "none"
        raise BadInputError(
            f"Quant {chosen_quant!r} not found in {mref.repo_id}. Available: {avail}"
        )

    urls = [resolve_url(mref.repo_id, f, mref.revision) for f in match.files]
    total_fetched = 0
    headers: list[GGUFHeader] = []
    t_hdr = time.perf_counter()
    try:
        for u in urls:
            h, fetched = load_remote_header(u, no_cache=no_cache)
            headers.append(h)
            total_fetched += fetched
    except RangeNotSupported as exc:
        raise NetworkRangeError(str(exc)) from exc
    except httpx.HTTPError as exc:
        raise NetworkRangeError(f"HTTP error fetching {mref.repo_id}: {exc}") from exc
    header_ms = round((time.perf_counter() - t_hdr) * 1000.0, 1)

    if len(headers) == 1:
        return headers[0], listing, total_fetched, list_ms, header_ms

    primary = headers[0]
    all_tensors = []
    total_size = 0
    for h in headers:
        all_tensors.extend(h.tensors)
        if h.file_size:
            total_size += h.file_size
    merged = GGUFHeader(
        version=primary.version,
        metadata=primary.metadata,
        array_lengths=primary.array_lengths,
        tensors=all_tensors,
        data_start=primary.data_start,
        alignment=primary.alignment,
        file_size=total_size or primary.file_size,
    )
    return merged, listing, total_fetched, list_ms, header_ms


def _cmd_probe(args: argparse.Namespace) -> int:
    profile = probe_system(
        run_bench=not args.no_bench,
        rebench=args.rebench,
        llama_server=args.llama_server,
    )
    if args.json:
        print(profile.model_dump_json(indent=2))
        return 0

    console.print(
        f"[bold]Hannibal {__version__}[/bold] · "
        f"Fingerprint: [cyan]{profile.fingerprint}[/cyan] ({profile.platform})"
    )

    gpu_tbl = Table(title="GPUs")
    gpu_tbl.add_column("Idx")
    gpu_tbl.add_column("Vendor")
    gpu_tbl.add_column("Name")
    gpu_tbl.add_column("Backend")
    gpu_tbl.add_column("Total / Free")
    for g in profile.gpus:
        tot = f"{g.total_mib} MiB" if g.total_mib is not None else "?"
        free = f"{g.free_mib} MiB" if g.free_mib is not None else "?"
        gpu_tbl.add_row(str(g.index), g.vendor, g.name, g.backend, f"{tot} / {free}")
    if not profile.gpus:
        gpu_tbl.add_row("-", "-", "No GPU detected", "cpu", "-")
    console.print(gpu_tbl)

    c = profile.cpu
    console.print(
        f"[bold]CPU:[/bold] {c.model} ({c.physical}P/{c.logical}L) · "
        f"P-cores={len(c.p_cores)}, E-cores={len(c.e_cores)} · "
        f"ISA: {', '.join(c.isa_flags) or 'none'}"
    )
    m = profile.memory
    console.print(
        f"[bold]RAM:[/bold] {m.total_mib} MiB total, {m.available_mib} MiB available · "
        f"Swap: {m.swap_total_mib} MiB"
    )
    if profile.bandwidth:
        bw = profile.bandwidth
        console.print(
            f"[bold]RAM Bandwidth:[/bold] {bw.single_thread_gbps} GB/s (1T) · "
            f"{bw.multi_thread_gbps} GB/s ({bw.threads}T)"
        )
    rt = profile.runtime
    if rt.found:
        caps = [k for k, v in rt.capabilities.items() if v]
        console.print(
            f"[bold]llama-server:[/bold] {rt.server_path} "
            f"({rt.version or 'unknown'}) · caps: {', '.join(caps)}"
        )
    else:
        console.print("[bold]llama-server:[/bold] not found")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    hdr, listing, bytes_fetched, list_ms, header_ms = _load_header_for_ref(
        args.ref, quant=args.quant, no_cache=args.no_cache
    )

    if hdr is None and listing is not None:
        if args.json:
            print(listing.model_dump_json(indent=2))
            return 0
        tbl = Table(title=f"Available GGUFs in {listing.repo_id}")
        tbl.add_column("Quant")
        tbl.add_column("Size")
        tbl.add_column("Shards")
        for q in listing.quants:
            tbl.add_row(q.label, _gib(q.total_bytes), str(q.shards))
        console.print(tbl)
        if listing.projectors:
            console.print(
                "[bold]Projectors:[/bold] "
                + ", ".join(f"{p.label} ({_mib(p.total_bytes)})" for p in listing.projectors)
            )
        console.print("[dim]Pass --quant <LABEL> to inspect a specific quant.[/dim]")
        return 0

    assert hdr is not None
    proj_hdr: GGUFHeader | None = None
    if args.mmproj:
        proj_hdr, _, proj_fetched, _, proj_ms = _load_header_for_ref(
            args.mmproj, no_cache=args.no_cache
        )
        bytes_fetched += proj_fetched
        header_ms = round(header_ms + proj_ms, 1)

    geom: ModelGeometry = build_geometry(hdr, projector=proj_hdr, quant_hint=args.quant or "")
    ctxs = [int(x.strip()) for x in args.ctx.split(",") if x.strip()]
    kvs: dict[int, KvBreakdown] = {
        c: kv_cache_bytes(geom, ctx=c, cache_type_k=args.ctk, cache_type_v=args.ctv)
        for c in ctxs
    }

    if args.json:
        payload = {
            "geometry": geom.model_dump(),
            "kv": {str(k): v.model_dump() for k, v in kvs.items()},
            "list_ms": list_ms,
            "header_ms": header_ms,
            "bytes_fetched": bytes_fetched,
        }
        print(json.dumps(payload, indent=2))
        return 0

    moe_badge = (
        f"MoE {geom.n_expert}E/{geom.n_expert_used}A"
        + (f" (+{geom.n_expert_shared} shared)" if geom.n_expert_shared else "")
        if geom.is_moe
        else "Dense"
    )
    console.print(
        f"[bold cyan]{geom.arch}[/bold cyan] · {moe_badge} · "
        f"{geom.n_layers} layers · {geom.display_name}"
    )
    console.print(
        f"Experts: [bold]{_gib(geom.expert_total)}[/bold] · "
        f"Non-expert: [bold]{_gib(geom.non_expert_total)}[/bold] "
        f"(embd={_mib(geom.token_embd_bytes)}, out={_mib(geom.output_bytes)})"
    )
    if geom.projector_bytes:
        console.print(f"Projector: {_mib(geom.projector_bytes)}")

    kv_tbl = Table(title=f"KV Cache ({args.ctk}/{args.ctv})")
    kv_tbl.add_column("Context")
    kv_tbl.add_column("Total")
    kv_tbl.add_column("Full")
    kv_tbl.add_column("SWA")
    kv_tbl.add_column("MLA")
    kv_tbl.add_column("Recurrent")
    for c, kv in kvs.items():
        kv_tbl.add_row(
            str(c),
            _mib(kv.total_bytes),
            _mib(kv.full_bytes),
            _mib(kv.swa_bytes),
            _mib(kv.mla_bytes),
            _mib(kv.recurrent_state_bytes),
        )
    console.print(kv_tbl)

    for w in geom.warnings:
        console.print(f"[yellow]Warning:[/yellow] {w}")
    for n in geom.notes:
        console.print(f"[dim]Note: {n}[/dim]")
    console.print(
        f"[dim]list_ms={list_ms} · header_ms={header_ms} · "
        f"remote bytes fetched: {bytes_fetched}[/dim]"
    )
    return 0


def _cmd_dump_header(args: argparse.Namespace) -> int:
    hdr, _, bytes_fetched, _, _ = _load_header_for_ref(
        args.ref, quant=args.quant, no_cache=args.no_cache
    )
    if hdr is None:
        raise BadInputError("Pass --quant when dumping a Hugging Face repository header.")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header_to_json(hdr), encoding="utf-8")
    if args.json:
        print(
            json.dumps(
                {
                    "output": str(out_path),
                    "tensors": len(hdr.tensors),
                    "bytes_fetched": bytes_fetched,
                },
                indent=2,
            )
        )
    else:
        console.print(f"Wrote header JSON to {out_path}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    hdr, listing, _, _, _ = _load_header_for_ref(
        args.ref, quant=args.quant, no_cache=args.no_cache
    )
    if hdr is None:
        raise BadInputError("Pass --quant when planning for a Hugging Face repository.")

    proj_hdr: GGUFHeader | None = None
    if args.mmproj:
        proj_hdr, _, _, _, _ = _load_header_for_ref(args.mmproj, no_cache=args.no_cache)

    geom = build_geometry(hdr, projector=proj_hdr, quant_hint=args.quant or "")
    profile = probe_system(run_bench=not args.no_bench, llama_server=args.llama_server)

    margins = (
        [int(x.strip()) for x in args.vram_margin_mib.split(",") if x.strip()]
        if args.vram_margin_mib
        else None
    )
    opts = SolverOptions(
        ctx=args.ctx,
        cache_type_k=args.ctk,
        cache_type_v=args.ctv,
        workload=args.workload,
        vram_margin_mib=margins,
        use_fit_guard=args.fit_guard,
    )
    repo_quants = listing.quants if listing is not None else None
    result = solve(geom, profile, options=opts, repo_quants=repo_quants)

    if args.json:
        print(result.model_dump_json(indent=2))
        return 0

    console.print(
        f"[bold cyan]{result.arch}[/bold cyan] · {result.display_name} · "
        f"Active decode set: [bold]{result.active_decode_set_mib} MiB[/bold]"
    )

    tbl = Table(title="Candidate Strategies")
    tbl.add_column("Strategy")
    tbl.add_column("Feasible")
    tbl.add_column("VRAM Used")
    tbl.add_column("RAM Req / Verdict")
    tbl.add_column("Est. Decode")
    tbl.add_column("Bottleneck")
    for c in result.candidates:
        tag = "[green]*[/green] " if c.recommended else "  "
        vram_used = sum(g.used_vram_mib for g in c.gpu_allocations)
        vram_usable = sum(g.usable_mib for g in c.gpu_allocations)
        verdict_color = {"fit": "green", "tight": "yellow", "thrash": "red"}[c.ram_budget.verdict]
        v_str = f"[{verdict_color}]{c.ram_budget.verdict}[/{verdict_color}]"
        tbl.add_row(
            f"{tag}{c.label}",
            "yes" if c.feasible else "[red]no[/red]",
            f"{vram_used:.0f} / {vram_usable} MiB",
            f"{c.ram_budget.required_mib:.0f} MiB ({v_str})",
            f"{c.roofline.decode_tok_s} tok/s",
            c.roofline.bottleneck,
        )
    console.print(tbl)

    if result.recommended:
        rec = result.recommended
        console.print(f"[bold green]Recommended:[/bold green] {rec.label}")
        console.print(f"[bold]Flags:[/bold] llama-server {' '.join(rec.cli_args)}")
    else:
        console.print("[bold red]No feasible plan found within current VRAM/RAM limits.[/bold red]")

    for adv in result.quant_advice:
        console.print(f"[yellow]Quant advice:[/yellow] {adv.suggested_label} — {adv.reason}")
    for w in result.warnings:
        console.print(f"[yellow]Warning:[/yellow] {w}")
    for n in result.notes:
        console.print(f"[dim]Note: {n}[/dim]")
    return 0


def _cmd_runtime(args: argparse.Namespace) -> int:
    from hannibal.runtime.downloader import install_llama_runtime

    if args.runtime_command == "install":
        server_path = install_llama_runtime(backend=args.backend, tag=args.tag)
        if args.json:
            print(json.dumps({"server_path": str(server_path)}, indent=2))
        else:
            console.print(f"[green]Installed llama-server:[/green] {server_path}")
        return 0
    return 2


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from hannibal.proxy.app import ModelRegistry, create_app
    from hannibal.runtime.supervisor import LlamaSupervisor

    profile = probe_system(run_bench=False, llama_server=args.llama_server)
    server_path = args.llama_server or profile.runtime.server_path
    if not server_path:
        raise BadInputError(
            "llama-server not found. Pass --llama-server or run 'hannibal runtime install'."
        )

    registry = ModelRegistry()
    for item in args.model or []:
        if "=" not in item:
            raise BadInputError(f"Expected ALIAS=PATH for --model, got {item!r}")
        alias, path_str = item.split("=", 1)
        registry.register(alias.strip(), Path(path_str.strip()).expanduser())

    sup = LlamaSupervisor(server_path=server_path)
    opts = SolverOptions(ctx=args.ctx)
    app = create_app(sup, registry, default_options=opts)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_mcp(_args: argparse.Namespace) -> int:
    from hannibal.mcp_server import create_mcp_server

    mcp = create_mcp_server()
    mcp.run()
    return 0


def _cmd_tune(args: argparse.Namespace) -> int:
    from hannibal.autotune import autotune

    p = Path(args.model_path).expanduser()
    if not p.is_file():
        raise BadInputError(f"GGUF file not found: {args.model_path}")
    profile = probe_system(run_bench=False)
    opts = SolverOptions(
        ctx=args.ctx,
        cache_type_k=args.ctk,
        cache_type_v=args.ctv,
        workload=args.workload,
    )
    tuned = autotune(
        p,
        profile,
        options=opts,
        bench_path=args.llama_bench,
        thrash_threshold=args.thrash_threshold,
    )
    if args.json:
        print(tuned.model_dump_json(indent=2))
        return 0

    tbl = Table(title=f"Auto-Tune Results ({tuned.model_id})")
    tbl.add_column("Trial")
    tbl.add_column("OK")
    tbl.add_column("Prompt tok/s")
    tbl.add_column("Decode tok/s")
    tbl.add_column("Peak majflt/s")
    for tr in tuned.all_trials:
        is_win = tuned.winner is not None and tr.config == tuned.winner.config
        tag = "[green]*[/green] " if is_win else "  "
        tbl.add_row(
            f"{tag}{tr.config.label}",
            "yes" if tr.ok else f"[red]no ({tr.rejected_reason or 'err'})[/red]",
            str(tr.prompt_tok_s),
            str(tr.decode_tok_s),
            str(tr.peak_majflt_per_sec),
        )
    console.print(tbl)
    if tuned.winner:
        console.print(
            f"[bold green]Winner:[/bold green] {tuned.winner.config.label} "
            f"({tuned.winner.decode_tok_s} tok/s)"
        )
    else:
        console.print("[yellow]No passing non-thrashing trial found.[/yellow]")
    return 0


def _cmd_profiles(args: argparse.Namespace) -> int:
    from hannibal.autotune import ProfileStore

    store = ProfileStore()
    profiles = store.list_profiles()
    if args.json:
        print(json.dumps([p.model_dump() for p in profiles], indent=2))
        return 0
    tbl = Table(title="Saved Tuned Profiles")
    tbl.add_column("Fingerprint")
    tbl.add_column("Model")
    tbl.add_column("Ctx")
    tbl.add_column("Workload")
    tbl.add_column("Winner")
    tbl.add_column("Decode tok/s")
    for p in profiles:
        win_lbl = p.winner.config.label if p.winner else "-"
        win_tps = str(p.winner.decode_tok_s) if p.winner else "-"
        tbl.add_row(p.fingerprint, p.model_id, str(p.ctx), p.workload, win_lbl, win_tps)
    console.print(tbl)
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    import webbrowser

    import uvicorn

    from hannibal.web import create_web_app

    use_desktop = not args.browser and not args.no_open
    if use_desktop:
        try:
            import webview  # noqa: F401

            from hannibal.desktop import launch_desktop_window

            launch_desktop_window(host=args.host, port=args.port)
            return 0
        except ImportError:
            console.print(
                "[yellow]Tip:[/yellow] Install 'hannibal-moe[desktop]' for a standalone "
                "desktop window; falling back to browser."
            )

    url = f"http://{args.host}:{args.port}"
    if not args.no_open:
        webbrowser.open(url)
    uvicorn.run(create_web_app(), host=args.host, port=args.port)
    return 0


def _cmd_config(args: argparse.Namespace) -> int:
    from hannibal.config import LocalModelEntry, load_user_config, save_user_config

    cfg = load_user_config()
    sub = args.config_command
    if sub == "show":
        if args.json:
            print(cfg.model_dump_json(indent=2))
        else:
            console.print(f"[bold]llama-server:[/bold] {cfg.llama_server_path or 'not set'}")
            console.print(f"[bold]lib_dirs:[/bold] {', '.join(cfg.llama_lib_dirs) or 'none'}")
            console.print(f"[bold]model_dirs:[/bold] {', '.join(cfg.model_dirs) or 'none'}")
            console.print(f"[bold]models ({len(cfg.models)}):[/bold]")
            for alias, m in cfg.models.items():
                mm_note = f" (mmproj: {m.mmproj})" if m.mmproj else ""
                console.print(f"  {alias}: {m.path}{mm_note}")
        return 0
    if sub == "set-runtime":
        cfg.llama_server_path = str(Path(args.server_path).expanduser())
        if args.lib_dir:
            cfg.llama_lib_dirs = [str(Path(d).expanduser()) for d in args.lib_dir]
        save_user_config(cfg)
        console.print(f"[green]Saved runtime:[/green] {cfg.llama_server_path}")
        return 0
    if sub == "add-model":
        cfg.models[args.alias] = LocalModelEntry(
            alias=args.alias,
            path=str(Path(args.path).expanduser()),
            mmproj=str(Path(args.mmproj).expanduser()) if args.mmproj else None,
        )
        save_user_config(cfg)
        console.print(f"[green]Added model:[/green] {args.alias}")
        return 0
    if sub == "remove-model":
        if args.alias not in cfg.models:
            raise BadInputError(f"Model alias not found: {args.alias}")
        del cfg.models[args.alias]
        save_user_config(cfg)
        console.print(f"[green]Removed model:[/green] {args.alias}")
        return 0
    if sub == "add-dir":
        d = str(Path(args.dir_path).expanduser())
        if d not in cfg.model_dirs:
            cfg.model_dirs.append(d)
        save_user_config(cfg)
        console.print(f"[green]Added model directory:[/green] {d}")
        return 0
    return 2


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``hannibal`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="hannibal",
        description="Universal MoE GGUF inspector & probe",
    )
    parser.add_argument("--debug", action="store_true", help="Show full tracebacks on error")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Probe GPUs, CPU, RAM, bandwidth, and llama.cpp")
    p_probe.add_argument("--json", action="store_true", help="Output JSON")
    p_probe.add_argument("--no-bench", action="store_true", help="Skip RAM bandwidth benchmark")
    p_probe.add_argument("--rebench", action="store_true", help="Force RAM bandwidth re-benchmark")
    p_probe.add_argument("--llama-server", default=None, help="Explicit path to llama-server")

    p_insp = sub.add_parser("inspect", help="Inspect a local or Hugging Face GGUF")
    p_insp.add_argument("ref", help="Local path, HF URL, or owner/repo[:quant]")
    p_insp.add_argument("--quant", default=None, help="Quant label (e.g. Q4_K_M, UD-Q4_K_XL)")
    p_insp.add_argument("--mmproj", default=None, help="Optional projector GGUF ref")
    p_insp.add_argument("--ctx", default="8192,32768", help="Comma-separated context lengths")
    p_insp.add_argument("--ctk", default="f16", help="KV cache K type (default: f16)")
    p_insp.add_argument("--ctv", default="f16", help="KV cache V type (default: f16)")
    p_insp.add_argument("--json", action="store_true", help="Output JSON")
    p_insp.add_argument("--no-cache", action="store_true", help="Bypass header cache")

    p_dump = sub.add_parser("dump-header", help="Dump parsed GGUF header JSON (no weights)")
    p_dump.add_argument("ref", help="Local path, HF URL, or owner/repo[:quant]")
    p_dump.add_argument("--quant", default=None, help="Quant label")
    p_dump.add_argument("-o", "--output", required=True, help="Output JSON file path")
    p_dump.add_argument("--json", action="store_true", help="Output JSON")
    p_dump.add_argument("--no-cache", action="store_true", help="Bypass header cache")

    p_plan = sub.add_parser("plan", help="Solve optimal MoE offloading strategy for this host")
    p_plan.add_argument("ref", help="Local path, HF URL, or owner/repo[:quant]")
    p_plan.add_argument("--quant", default=None, help="Quant label")
    p_plan.add_argument("--mmproj", default=None, help="Optional projector GGUF ref")
    p_plan.add_argument("--ctx", type=int, default=8192, help="Context length (default: 8192)")
    p_plan.add_argument("--ctk", default="q8_0", help="KV cache K type (default: q8_0)")
    p_plan.add_argument("--ctv", default="q8_0", help="KV cache V type (default: q8_0)")
    p_plan.add_argument(
        "--workload",
        choices=["balanced", "decode", "prefill"],
        default="balanced",
        help="Workload profile (default: balanced)",
    )
    p_plan.add_argument(
        "--vram-margin-mib",
        default=None,
        help="Comma-separated per-GPU VRAM safety margin in MiB (default: 1024)",
    )
    p_plan.add_argument("--fit-guard", action="store_true", help="Emit --fit on --fit-target")
    p_plan.add_argument("--no-bench", action="store_true", help="Skip RAM bandwidth benchmark")
    p_plan.add_argument("--llama-server", default=None, help="Explicit path to llama-server")
    p_plan.add_argument("--json", action="store_true", help="Output JSON")
    p_plan.add_argument("--no-cache", action="store_true", help="Bypass header cache")

    p_rt = sub.add_parser("runtime", help="Manage llama.cpp runtime binaries")
    rt_sub = p_rt.add_subparsers(dest="runtime_command", required=True)
    p_rt_inst = rt_sub.add_parser("install", help="Download official llama.cpp release")
    p_rt_inst.add_argument(
        "--backend",
        choices=["auto", "cuda", "vulkan", "rocm", "cpu"],
        default="auto",
        help="Target backend (default: auto)",
    )
    p_rt_inst.add_argument("--tag", default="latest", help="Release tag (default: latest)")
    p_rt_inst.add_argument("--json", action="store_true", help="Output JSON")

    p_serve = sub.add_parser("serve", help="Run hot-swap OpenAI/Anthropic proxy server")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    p_serve.add_argument(
        "--model",
        action="append",
        default=[],
        help="Register model alias as ALIAS=PATH (repeatable)",
    )
    p_serve.add_argument("--ctx", type=int, default=8192, help="Default context length")
    p_serve.add_argument("--llama-server", default=None, help="Explicit path to llama-server")

    sub.add_parser("mcp", help="Run Hannibal stdio MCP server")

    p_tune = sub.add_parser("tune", help="Run closed-loop llama-bench auto-tuner")
    p_tune.add_argument("model_path", help="Local GGUF file path")
    p_tune.add_argument("--ctx", type=int, default=8192, help="Context length (default: 8192)")
    p_tune.add_argument("--ctk", default="q8_0", help="KV cache K type (default: q8_0)")
    p_tune.add_argument("--ctv", default="q8_0", help="KV cache V type (default: q8_0)")
    p_tune.add_argument(
        "--workload",
        choices=["balanced", "decode", "prefill"],
        default="balanced",
        help="Workload profile (default: balanced)",
    )
    p_tune.add_argument("--llama-bench", default=None, help="Explicit path to llama-bench")
    p_tune.add_argument(
        "--thrash-threshold",
        type=float,
        default=50.0,
        help="Max majflt/s before rejecting trial (default: 50.0)",
    )
    p_tune.add_argument("--json", action="store_true", help="Output JSON")

    p_prof = sub.add_parser("profiles", help="List saved hardware-fingerprinted profiles")
    p_prof.add_argument("--json", action="store_true", help="Output JSON")

    p_ui = sub.add_parser("ui", help="Launch Hannibal interactive visual shelf Web UI")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    p_ui.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    p_ui.add_argument("--browser", action="store_true", help="Force opening in a browser tab")

    p_cfg = sub.add_parser("config", help="Manage user-local runtime and model config")
    cfg_sub = p_cfg.add_subparsers(dest="config_command", required=True)
    p_cfg_show = cfg_sub.add_parser("show", help="Show current user configuration")
    p_cfg_show.add_argument("--json", action="store_true", help="Output JSON")
    p_cfg_rt = cfg_sub.add_parser(
        "set-runtime", help="Set llama-server path and CUDA/ROCm lib dirs"
    )
    p_cfg_rt.add_argument("server_path", help="Path to llama-server binary")
    p_cfg_rt.add_argument("--lib-dir", action="append", default=[], help="Extra shared library dir")
    p_cfg_am = cfg_sub.add_parser("add-model", help="Register a local GGUF model alias")
    p_cfg_am.add_argument("alias", help="Short alias")
    p_cfg_am.add_argument("path", help="Path to .gguf file")
    p_cfg_am.add_argument("--mmproj", default=None, help="Optional mmproj .gguf path")
    p_cfg_rm = cfg_sub.add_parser("remove-model", help="Remove a registered model alias")
    p_cfg_rm.add_argument("alias", help="Alias to remove")
    p_cfg_ad = cfg_sub.add_parser("add-dir", help="Add a local directory to scan for GGUFs")
    p_cfg_ad.add_argument("dir_path", help="Directory path")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            return _cmd_probe(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "dump-header":
            return _cmd_dump_header(args)
        if args.command == "plan":
            return _cmd_plan(args)
        if args.command == "runtime":
            return _cmd_runtime(args)
        if args.command == "serve":
            return _cmd_serve(args)
        if args.command == "mcp":
            return _cmd_mcp(args)
        if args.command == "tune":
            return _cmd_tune(args)
        if args.command == "profiles":
            return _cmd_profiles(args)
        if args.command == "ui":
            return _cmd_ui(args)
        if args.command == "config":
            return _cmd_config(args)
        return 2
    except BadInputError as exc:
        if args.debug:
            raise
        err_console.print(f"[red]Error:[/red] {exc}")
        return 2
    except NetworkRangeError as exc:
        if args.debug:
            raise
        err_console.print(f"[red]Network error:[/red] {exc}")
        return 3
    except Exception as exc:  # noqa: BLE001
        if args.debug:
            raise
        err_console.print(f"[red]Unexpected error:[/red] {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
