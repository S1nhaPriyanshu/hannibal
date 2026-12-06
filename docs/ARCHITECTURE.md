# Hannibal Architecture

Hannibal (`hannibal-moe`) is organized into seven modular subsystems:

1. **Hardware & Bandwidth Prober (`hannibal.probe`)**
   - Detects NVIDIA (`nvidia-smi`), AMD (`/sys/class/drm/card*/device/`), Vulkan (`vulkaninfo --summary`), and Apple Silicon (`sysctl hw.memsize`) GPUs.
   - Detects Intel/AMD hybrid P-core vs. E-core topology, ISA flags (`AVX2`, `AVX-512`, `AMX`), NUMA nodes, and runs a 200 ms `numpy.copyto` host RAM bandwidth microbenchmark.
   - Discovers `llama-server` from `--llama-server`, `HANNIBAL_LLAMA_SERVER`, `~/.config/hannibal/config.json`, `~/.local/share/hannibal/runtime/`, or `PATH`, and feature-detects supported CLI flags from `--help`.

2. **Binary & HTTP-Range GGUF Inspector & Downloader (`hannibal.gguf`)**
   - Parses GGUF v2/v3 headers and tensor tables (`LocalSource` and `HttpRangeSource`) without loading weights or large vocabulary arrays, with offset-delta sizing fallback for newer quant types.
   - Extracts architecture-generic layer geometry (`attn_full`, `attn_swa`, `attn_mla`, `recurrent`, `attn_shared_kv`) and computes exact KV/state footprints.
   - Includes `downloader.py` for background Hugging Face GGUF downloads with HTTP `Range` resume, multi-shard + `mmproj` support, and automatic registration in `~/.config/hannibal/config.json`.

3. **Hybrid MoE Solver (`hannibal.solver`)**
   - Evaluates `Full GPU`, `Layer Split (-ncmoe)`, `GPU LRU Cache (--moe-cache-mib)`, and `-ot` fallback against per-GPU `1024 MiB` safety margins, multi-GPU `--tensor-split`, and host-RAM thrash limits.

4. **Runtime Downloader & Supervisor (`hannibal.runtime`)**
   - Zero-`sudo` `llama.cpp` release downloader with path-traversal-safe archive extraction.
   - Single-slot `LlamaSupervisor` with Linux `PR_SET_PDEATHSIG`, optional P-core pinning, `/proc/<pid>/stat` `majflt/s` thrash monitoring, and a 500-line log ring buffer.

5. **Closed-Loop Auto-Tuner (`hannibal.autotune`)**
   - Sweeps feasible `llama-bench` trials, rejects thrashing configurations, and persists winning profiles in `~/.local/share/hannibal/profiles.json` keyed by hardware fingerprint.

6. **Hot-Swap Proxy & MCP Server (`hannibal.proxy`, `hannibal.mcp_server`)**
   - FastAPI proxy for OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) clients with universal `<think>` / `<|channel>thought` reasoning extraction, plus a stdio MCP server.

7. **Standalone Desktop Studio (`hannibal.web`, `hannibal.desktop`, `web/`, `packaging/`)**
   - 3-pane Svelte 5 + Vite frontend bundled inside the Python wheel and hosted in a native `pywebview` / Qt6 window (`hannibal ui`), or packaged as a standalone binary via `packaging/hannibal.spec` and `scripts/build_standalone.py`.
   - Includes `workspace.py` (sandboxed file tree/reader/creator), `terminal.py` (Linux PTY WebSocket), `chats.py` (chat persistence), `customizations.py` (Antigravity-compatible Rules & Skills), and `executor.py` (plan checklist parser, unified diff preview, safe apply, and planner handoff).

## Security Design
- Local proxy and Web UI servers bind to `127.0.0.1` by default.
- Hugging Face tokens are never logged or written to disk caches.
- Archive extraction validates every member path against directory traversal.
