# Hannibal Roadmap

| Phase | Milestone | Concrete Deliverables | Verification Gate |
| --- | --- | --- | --- |
| **Phase 1** | **Universal GGUF & Hardware Core** | Cross-platform `probe` + binary `gguf` reader (local + HTTP `Range`), arch-generic geometry, KV/state math, CLI (`probe`, `inspect`, `dump-header`). | Offline pytest + ruff clean; real public headers for `gemma4`, `qwen3moe`, `gpt-oss`, `deepseek2`, `qwen3next` dumped & tested offline. |
| **Phase 2** | **Multi-Strategy Solver & Roofline** | `solver.py` supporting `-ncmoe`, `--moe-cache-mib`, `--tensor-split`, RAM thrash gate, quant step-down advisor. | Deterministic unit tests for 6–16 GB & multi-GPU rigs. |
| **Phase 3** | **Supervisor, Hot-Swap Proxy & MCP** | `LlamaManager` with `PR_SET_PDEATHSIG`, P-core/NUMA pinning, `majflt` thrash guard, `/v1/*` hot-swap proxy, MCP server. | Integration test switching two local GGUFs on 8 GB VRAM with zero OOM. |
| **Phase 4** | **Closed-Loop Auto-Tuner** | `autotune.py` comparing `-ncmoe` vs `--moe-cache-mib` + `-t`, saving hardware-fingerprinted profiles. | Live sweep on RTX 4070 Laptop saving winning profile. |
| **Phase 5** | **Generalized GUI + CLI/TUI** | Svelte 5 UI bundled in wheel, dynamic N-layer / multi-GPU shelves, mode toggle, theme switcher. | `npm run build` + live end-to-end test with 2+ MoE families. |
| **Phase 6** | **Packaging & Open-Source Release** | PyPI `hannibal-moe`, Linux `.tar.gz`/`.AppImage`, CI, benchmark docs. | Clean install in fresh venv; CI green on Python 3.11–3.13. |
