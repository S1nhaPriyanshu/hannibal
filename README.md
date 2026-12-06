# Hannibal (`hannibal-moe`)

[![CI](https://github.com/S1nhaPriyanshu/hannibal/actions/workflows/ci.yml/badge.svg)](https://github.com/S1nhaPriyanshu/hannibal/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-c5a059?style=flat-square&logo=python&logoColor=16130f)
![License: MIT](https://img.shields.io/badge/License-MIT-7d8f69?style=flat-square)

**Hannibal** is a universal, hardware-adaptive Mixture-of-Experts (MoE) GGUF inspector, memory-budget solver, closed-loop auto-tuner, and `llama.cpp` orchestrator for consumer GPUs (6 GB, 8 GB, 12 GB, 16 GB, and multi-GPU rigs).

## Key Capabilities
- **Zero-Download GGUF Inspection:** Parses local `.gguf` files or remote Hugging Face repositories via HTTP `Range` requests, extracting exact per-layer expert sizes and KV/recurrent-state math (GQA, SWA, `K=V`, MLA, DeltaNet/SSM).
- **3-Strategy Hybrid MoE Solver:** Evaluates `Full GPU`, `Layer Split (-ncmoe)`, and `GPU LRU Cache (--moe-cache-mib)` against per-GPU `1024 MiB` safety margins, multi-GPU `--tensor-split`, and host-RAM thrash limits (`fit` / `tight` / `thrash`).
- **Closed-Loop Auto-Tuner:** Sweeps feasible `llama-bench` configurations with live `/proc/<pid>/stat` `majflt/s` thrash rejection and saves winning profiles by hardware fingerprint.
- **Hot-Swap Proxy & MCP Server:** Single-slot OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) proxy with universal reasoning-token extraction, plus a stdio MCP server.
- **3-Pane Standalone Desktop Studio:** Native `pywebview` / Qt6 workbench (*The Brass Cartographer's Switchboard*) with Agent Chatbox (files & images), Workspace Explorer, integrated PTY Terminal, in-app Hugging Face GGUF downloader, and built-in Beginner's Guide & searchable Glossary.
- **Rules, Skills & Local Implementation Workbench:** Antigravity-compatible Rules (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.agents/rules/*.md`) and Skills (`.agents/skills/*/SKILL.md`), plus an **Implement** tab to paste plans from Claude or Gemini, run steps locally, preview unified diffs, apply file edits safely, run terminal commands, and copy handoff packets back to external planners.

## Architecture

```mermaid
flowchart LR
  HF["HF Repo / Local GGUF"] --> GGUF["Binary + HTTP-Range Reader\n(GQA / SWA / MLA / DeltaNet)"]
  HW["Hardware Probe\n(NVIDIA / AMD / Vulkan / Metal + RAM BW)"] --> SOLVER["3-Strategy MoE Solver\n(-ncmoe vs --moe-cache-mib)"]
  GGUF --> SOLVER
  SOLVER --> TUNE["llama-bench Auto-Tuner\n(majflt/s Thrash Guard)"]
  TUNE --> SUP["Single-Slot Supervisor\n(Hot-Swap + P-Core Pin)"]
  SUP --> API["OpenAI + Anthropic Proxy\n& MCP Server"]
  SUP --> UI["Standalone Desktop Studio"]
```

## Installation

```bash
pipx install "hannibal-moe[desktop]"
# or CLI/headless only:
pipx install hannibal-moe
```

To build a standalone native desktop executable from source:
```bash
python scripts/build_standalone.py
```

## Quick Start

```bash
hannibal probe
hannibal inspect unsloth/Qwen3-30B-A3B-GGUF
hannibal plan unsloth/Qwen3-30B-A3B-GGUF --quant Q4_K_M
hannibal ui
```

## Documentation
- [Beginner's Guide & Model Download Resources](docs/BEGINNER_GUIDE.md)
- [Getting Started](docs/GETTING_STARTED.md)
- [CLI Reference](docs/CLI_REFERENCE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Solver & KV-Cache Math](docs/SOLVER_AND_KV.md)
- [Proxy, Auto-Tuner & MCP](docs/PROXY_AUTOTUNE_MCP.md)
- [Design System](docs/DESIGN_SYSTEM.md)

## Verification

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -q
```

Offline suite passes locally (`63 passed, 1 skipped` — the remaining test is `@pytest.mark.network` and runs with `--run-network`).

## License
MIT — see [LICENSE](LICENSE).
