# Changelog

## v0.1.0 (2026-12-05)
- **Phase 1**: Cross-platform hardware & RAM bandwidth probe; binary GGUF v2/v3 + HTTP `Range` reader; architecture-generic geometry & KV/state math (GQA, SWA, `K=V`, MLA, DeltaNet/SSM).
- **Phase 2**: Multi-strategy hybrid MoE solver (`-ncmoe` vs `--moe-cache-mib`), multi-GPU `--tensor-split`, `1024 MiB` VRAM safety margin, host-RAM thrash gate, and quant step-down advisor.
- **Phase 3**: Zero-`sudo` `llama.cpp` runtime downloader, single-slot `LlamaSupervisor` (`PR_SET_PDEATHSIG`, P-core pinning, `majflt/s` thrash guard), hot-swap OpenAI + Anthropic proxy, universal reasoning parser, and stdio MCP server.
- **Phase 4**: Closed-loop `llama-bench` auto-tuner and hardware-fingerprinted `profiles.json` store.
- **Phase 5**: Interactive Svelte 5 Visual Shelf Web UI bundled inside the Python wheel (`hannibal ui`).
- **Phase 6**: PEP 639 packaging (`hannibal-moe`), GitHub Actions CI/release workflows, and documentation.
