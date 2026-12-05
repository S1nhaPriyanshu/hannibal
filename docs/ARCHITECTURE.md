# Hannibal Architecture

Hannibal (`hannibal-moe`) is a universal, hardware-adaptive Mixture-of-Experts (MoE) GGUF inspector, memory-budget solver, and `llama.cpp` orchestrator.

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

3. **3-Strategy Hybrid MoE Solver** *(Phase 2)*
4. **Pluggable Backend Adapters** *(Phase 3)*
5. **Closed-Loop Auto-Tuner & Runtime Thrash Guard (`majflt/s`)** *(Phase 4)*
6. **Universal OpenAI + Anthropic Proxy & MCP Server** *(Phase 3)*
7. **Interactive Visual Shelf UI + CLI/TUI** *(Phase 5)*
