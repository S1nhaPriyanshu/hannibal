# Hannibal (`hannibal-moe`)

> *"I will either find a way or make one."*

**Hannibal** is a universal, hardware-adaptive Mixture-of-Experts (MoE) GGUF inspector, memory-budget solver, and `llama.cpp` orchestrator for consumer GPUs (6 GB, 8 GB, 12 GB, 16 GB, and multi-GPU rigs).

## Phase 1 (Current)
- **Zero-download GGUF inspection**: Fast binary header + tensor table parser supporting both local files and remote Hugging Face URLs via HTTP `Range` requests.
- **Architecture-generic geometry & KV cache math**: Supports GQA, Sliding Window Attention (SWA), Gemma 4 `K=V` global layers, DeepSeek MLA, and Qwen3-Next / Qwen3.5 Gated DeltaNet / SSM recurrent layers.
- **Cross-platform hardware probe**: Detects NVIDIA, AMD, Vulkan, and Metal GPUs, hybrid P/E CPU cores, ISA flags, NUMA topology, and measures host RAM bandwidth.

## Quick Start

```bash
hannibal probe
hannibal inspect unsloth/Qwen3-30B-A3B-GGUF
hannibal inspect unsloth/Qwen3-30B-A3B-GGUF --quant Q4_K_M --ctx 8192,32768
```
