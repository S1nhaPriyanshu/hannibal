# Hannibal Architecture (v0.1.0)

Hannibal (`hannibal-moe`) is a universal, hardware-adaptive Mixture-of-Experts (MoE) GGUF inspector, memory-budget solver, closed-loop auto-tuner, and `llama.cpp` orchestrator.

## 7-Module Design

1. **Cross-Platform Hardware & Bandwidth Prober (`hannibal.probe`)**
   - **GPUs:** NVIDIA (`nvidia-smi`), AMD (`/sys/class/drm/card*/device/`), Vulkan (`vulkaninfo --summary`), Apple Silicon (`sysctl hw.memsize`).
   - **CPU & Memory:** `psutil` RAM/swap, Intel hybrid P/E cores (`/sys/devices/cpu_core/cpus` & `cpu_atom/cpus`, `lscpu` fallback), ISA flags (`/proc/cpuinfo`), NUMA topology.
   - **200 ms RAM Bandwidth Microbenchmark:** Measures real host RAM copy throughput (single-thread and multi-thread via `numpy.copyto`) and caches by hardware fingerprint.
   - **Runtime Discovery:** Checks `--llama-server`, `HANNIBAL_LLAMA_SERVER`, `<user_data_dir>/runtime/**/llama-server`, and `PATH` (never auto-picking Ollama's bundled binary). Feature-detects supported flags from `--help` (e.g., `--n-cpu-moe`, `--moe-cache-mib`, `--fit`, `--tensor-split`; the tested build did not advertise `--moe-cache-cpu-share`, though current upstream builds advertise both, so Hannibal feature-detects all flags).

2. **Local + Pre-Download HTTP-Range GGUF Inspector (`hannibal.gguf`)**
   - Binary GGUF v2/v3 header + tensor-table parser (`reader.py`) with `LocalSource` and `HttpRangeSource` (`sources.py`), skipping large vocab arrays and falling back to offset-delta sizing for unknown quant types.
   - Hugging Face repo/URL resolution (`hf.py`) with ETag-keyed on-disk header caching.
   - Architecture-generic geometry (`geometry.py`, `arch_rules.py`) and exact KV-cache / recurrent-state math (`kv.py`).

3. **3-Strategy Hybrid MoE Solver (`hannibal.solver`)**
   - Evaluates `Full GPU`, `Layer Split (-ncmoe N)`, `GPU LRU Cache (--cpu-moe --moe-cache-mib X)`, and `-ot` fallback against per-GPU `1024 MiB` safety margins, multi-GPU `--tensor-split`, and host-RAM thrash limits (`fit` / `tight` / `thrash`).
   - Grounds throughput estimates with GPU, RAM, and PCIe roofline modeling and advises quant step-downs when memory is exceeded.

4. **Zero-Sudo Runtime Downloader & Supervisor (`hannibal.runtime`)**
   - Downloads official `ggml-org/llama.cpp` GitHub Release binaries into `~/.local/share/hannibal/runtime/<tag>/` with path-traversal-safe extraction.
   - Single-slot `LlamaSupervisor` with Linux `PR_SET_PDEATHSIG`, optional P-core pinning (`os.sched_setaffinity`), `/proc/<pid>/stat` `majflt/s` thrash monitoring, and a 500-line log ring buffer.

5. **Closed-Loop Auto-Tuner & Profile DB (`hannibal.autotune`)**
   - Sweeps feasible `-ncmoe`, `--moe-cache-mib`, and `-t` trials via `llama-bench`, rejecting any trial that triggers `majflt/s` thrashing, and persists winning configs in `~/.local/share/hannibal/profiles.json` keyed by hardware fingerprint.

6. **Hot-Swap OpenAI + Anthropic Proxy & MCP Server (`hannibal.proxy`, `hannibal.mcp_server`)**
   - FastAPI proxy exposing `/v1/chat/completions` (streaming & non-streaming), `/v1/messages` (Anthropic adapter), `/v1/models`, `/health`, and `/admin/stop`, with universal `<think>` / `<|channel>thought` reasoning extraction.
   - Stdio MCP server (`hannibal mcp`) exposing hardware probe, GGUF inspection, solver planning, live supervisor control, and saved profiles.

7. **Interactive Visual Shelf Web UI (`hannibal.web`, `web/`)**
   - Svelte 5 + Vite frontend bundled inside the Python wheel (`src/hannibal/web/static/`), served by `hannibal ui` with dynamic N-layer shelves, Layer Split vs. GPU LRU Cache toggle, and Obsidian Gold / Minimalist Dark themes.
