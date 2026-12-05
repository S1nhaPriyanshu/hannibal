# KV Cache & Recurrent State Formulas

Context length `ctx` is padded up to a multiple of 256 (matching `llama.cpp`).

## Bytes per Element
- `f32`: `4`
- `f16` / `bf16`: `2`
- `q8_0`: `34 / 32`
- `q5_1`: `24 / 32`, `q5_0`: `22 / 32`
- `q4_1`: `20 / 32`, `q4_0` / `iq4_nl`: `18 / 32`

## Per-Layer Formulas
- **Full Attention (`attn_full`)**:
  `ctx * n_kv_heads * (k_dim * bpe_k + v_dim * bpe_v) * n_seq`
  *(When `k_eq_v` is True, as in Gemma 4 global layers without `attn_v.weight`, the `V` term is dropped.)*
- **Sliding Window Attention (`attn_swa`)**:
  Same as full attention, with `tokens = ctx if swa_full else min(ctx, sliding_window + ubatch)`.
- **Multi-head Latent Attention (`attn_mla`)**:
  `ctx * (kv_lora_rank + rope_dim) * bpe_k * n_seq` (when `attn_k_b.weight` is present).
- **Shared KV (`attn_shared_kv`)**: `0` bytes.
- **Recurrent / SSM (`recurrent`)**:
  `((d_conv - 1) * (d_inner + 2 * n_group * d_state) + d_state * d_inner) * 4 * n_seq` (F32, independent of `ctx`, approximate).
