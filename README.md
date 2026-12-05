# Hannibal (`hannibal-moe`)

> *"I will either find a way or make one."*

**Hannibal** is a universal, hardware-adaptive Mixture-of-Experts (MoE) GGUF inspector, memory-budget solver, closed-loop auto-tuner, and `llama.cpp` orchestrator for consumer GPUs (6 GB, 8 GB, 12 GB, 16 GB, and multi-GPU rigs).

## Architecture

```mermaid
flowchart LR
  HF["HF Repo / Local GGUF"] --> GGUF["Binary + HTTP-Range Reader\n(GQA / SWA / MLA / DeltaNet)"]
  HW["Hardware Probe\n(NVIDIA / AMD / Vulkan / Metal + RAM BW)"] --> SOLVER["3-Strategy MoE Solver\n(-ncmoe vs --moe-cache-mib)"]
  GGUF --> SOLVER
  SOLVER --> TUNE["llama-bench Auto-Tuner\n(majflt/s Thrash Guard)"]
  TUNE --> SUP["Single-Slot Supervisor\n(Hot-Swap + P-Core Pin)"]
  SUP --> API["OpenAI + Anthropic Proxy\n& MCP Server"]
  SUP --> UI["Interactive Visual Shelf UI"]
```

## Quick Start

```bash
pipx install hannibal-moe
# or: pip install hannibal-moe
```

No Node.js required — the prebuilt Svelte 5 Visual Shelf UI is bundled inside the Python wheel.

```bash
hannibal probe
hannibal inspect unsloth/Qwen3-30B-A3B-GGUF
hannibal plan unsloth/Qwen3-30B-A3B-GGUF --quant Q4_K_M
hannibal ui
```

## CLI Commands

| Command | Description |
| --- | --- |
| `hannibal probe` | Detect GPUs, CPU P/E cores, ISA flags, NUMA, RAM bandwidth, and `llama.cpp` flags. |
| `hannibal inspect REF` | Inspect any local `.gguf` or Hugging Face repo via HTTP `Range` requests (no full download). |
| `hannibal plan REF` | Solve optimal `-ncmoe` vs `--moe-cache-mib` offloading, VRAM/RAM budgets, and quant step-downs. |
| `hannibal tune MODEL` | Run closed-loop `llama-bench` sweep with `majflt/s` thrash rejection and save winning profile. |
| `hannibal profiles` | List saved hardware-fingerprinted auto-tune profiles. |
| `hannibal runtime install` | Zero-`sudo` download of official `ggml-org/llama.cpp` release binaries. |
| `hannibal serve` | Start the hot-swap OpenAI (`/v1/chat/completions`) + Anthropic (`/v1/messages`) proxy. |
| `hannibal mcp` | Start the stdio MCP server for AI coding agents. |
| `hannibal ui` | Launch the interactive Visual Shelf Web UI. |

## Documentation
- [User Guide](docs/USER_GUIDE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [KV Cache & Recurrent State Formulas](docs/KV_CACHE.md)
- [Solver Design](docs/SOLVER.md)
- [Proxy & MCP Server](docs/PROXY_AND_MCP.md)
- [Auto-Tuner](docs/AUTOTUNE.md)
- [Roadmap](docs/ROADMAP.md)
