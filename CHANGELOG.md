# Changelog

## v0.1.0 (2026-12-05)
Initial public release of **Hannibal (`hannibal-moe`)**.

- **GGUF Inspection**: Binary GGUF v2/v3 header & tensor-table reader supporting local files, split shards, and remote Hugging Face repositories via HTTP `Range` requests with ETag caching.
- **KV & State Math**: Exact per-layer calculation for standard GQA, Sliding Window Attention (SWA), `K=V` global layers, Multi-head Latent Attention (MLA), and DeltaNet/SSM recurrent states.
- **Hardware Probe**: Cross-platform detection for NVIDIA, AMD, Vulkan, and Apple Metal GPUs, Intel/AMD hybrid P/E cores, ISA flags, NUMA topology, and a 200 ms host RAM bandwidth benchmark.
- **Hybrid MoE Solver**: Evaluates `Full GPU`, `Layer Split (-ncmoe)`, `GPU LRU Cache (--moe-cache-mib)`, and `-ot` fallback with `1024 MiB` VRAM safety margins, host-RAM thrash gating, roofline `tok/s` estimation, and quant step-down advice.
- **Runtime & Proxy**: Zero-`sudo` `llama.cpp` release downloader, single-slot `LlamaSupervisor` (`PR_SET_PDEATHSIG`, P-core pinning, `majflt/s` thrash guard), hot-swap OpenAI + Anthropic proxy, and universal reasoning-token parser.
- **Auto-Tuner & MCP**: Closed-loop `llama-bench` tuner with hardware-fingerprinted `profiles.json` persistence and stdio MCP server.
- **Desktop Studio**: 3-pane standalone `pywebview` / Qt6 workbench (*The Brass Cartographer's Switchboard*) with Agent Chatbox, Workspace Explorer, integrated PTY Terminal, in-app Hugging Face GGUF downloader, Beginner's Guide & searchable Glossary, Antigravity-compatible Rules & Skills, External-Planner → Local-Executor (`Implement`) workbench, and PyInstaller standalone executable packaging.
