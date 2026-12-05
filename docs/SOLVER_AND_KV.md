# Solver & KV-Cache Math

## 1. KV-Cache & Recurrent State Formulas
Context length `ctx` is padded up to a multiple of 256 (matching `llama.cpp`).

- **Bytes per Element:** `f32=4`, `f16/bf16=2`, `q8_0=34/32`, `q5_1=24/32`, `q5_0=22/32`, `q4_1=20/32`, `q4_0/iq4_nl=18/32`.
- **Full Attention (`attn_full`):** `ctx * n_kv_heads * (k_dim * bpe_k + v_dim * bpe_v) * n_seq` (drops `V` when `k_eq_v` is True).
- **Sliding Window (`attn_swa`):** Same formula with `tokens = ctx if swa_full else min(ctx, sliding_window + ubatch)`.
- **Multi-head Latent Attention (`attn_mla`):** `ctx * (kv_lora_rank + rope_dim) * bpe_k * n_seq` (when `attn_k_b.weight` is present; otherwise falls back to full KV).
- **Shared KV (`attn_shared_kv`):** `0` bytes.
- **Recurrent / SSM (`recurrent`):** `((d_conv - 1) * (d_inner + 2 * n_group * d_state) + d_state * d_inner) * 4 * n_seq` (F32, independent of `ctx`).

## 2. VRAM Safety Margin & Host RAM Thrash Gate
Every GPU reserves a configurable safety margin (`--vram-margin-mib` or `HANNIBAL_VRAM_MARGIN_MIB`, default `1024 MiB`):
```text
usable_mib = min(total_mib - margin_mib, free_mib - 512)
```

Host RAM is classified into `fit` (`>= 1024 MiB` headroom), `tight` (`0–1024 MiB`), or `thrash` (`< 0` headroom or `required > 85%` of total RAM).

## 3. Strategy Selection & Promotion Rule
1. **Full GPU:** Recommended whenever all weights + KV + scratch fit in usable VRAM.
2. **Strategy A (`-ncmoe N`):** Default hybrid recommendation; deterministic placement where only the first `N` expert layers reside in host RAM.
3. **Strategy B (`--cpu-moe --moe-cache-mib X`):** On multi-GPU rigs, `X_max = min_i((usable_i - fixed_i) / share_i)`. Promoted over Strategy A only when `n_expert_used < n_expert`, RAM does not thrash, `X_max >= active_decode_set`, and either `workload == "decode"` or modeled `tok/s` exceeds Strategy A by `>= 10%`.
