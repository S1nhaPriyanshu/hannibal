# Phase 1 Verification Report

## Results Table (Public Hugging Face GGUFs)

| Model (HF Repo : Quant) | Arch | List ms | Header ms (cold) | Header ms (cached) | Bytes (cold) | KV @ 32768 (f16) |
| --- | --- | --- | --- | --- | --- | --- |
| `unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL` | `gemma4` | 623.4 ms | 24261.7 ms | — | 16,777,217 (16 MiB) | 620.0 MiB |
| `unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M` | `qwen3moe` | 697.4 ms | 15597.3 ms | 1215.0 ms (1 B) | 6,291,457 (6 MiB) | 3072.0 MiB (3.0 GiB) |
| `ggml-org/gpt-oss-20b-GGUF:MXFP4` | `gpt-oss` | n/a (pre-split timing) | 29403.8 ms | — | 14,680,064 (14 MiB) | 783.0 MiB |
| `mradermacher/DeepSeek-V2-Lite-GGUF:Q4_K_M` | `deepseek2` | n/a (pre-split timing) | 16332.7 ms | — | 8,388,608 (8 MiB) | 8640.0 MiB (full-KV fallback) |
| `bartowski/Qwen_Qwen3-Next-80B-A3B-Instruct-GGUF:Q4_K_M` | `qwen3next` | n/a (pre-split timing) | 17301.4 ms | — | 8,388,608 (8 MiB) | 843.4 MiB (768.0 full + 75.4 recurrent) |

## Deviations from Plan
- Used `uv venv .venv --python 3.12` (system Python is 3.14.4).
- `mradermacher/DeepSeek-V2-Lite-GGUF` does not contain `attn_k_b.weight`, so Hannibal's full-KV fallback triggered as designed with an explicit note.

## Open Questions for Phase 2 (Solver)
1. Should the solver default to Strategy A (`-ncmoe`) when `--moe-cache-mib` is not present, or always evaluate both when `--moe-cache-mib` is supported?
2. What default safety margin (MiB) should be reserved for desktop/compositor VRAM on 8 GB GPUs?
3. The DeepSeek MLA latent path is only covered by synthetic tests. The real V2-Lite fixture is an old conversion without `attn_k_b`. Find a re-converted MLA GGUF in Phase 2.
