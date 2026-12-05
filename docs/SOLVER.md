# Hannibal Solver Design (`hannibal.solver`)

## 1. VRAM Safety Margin & Budget
Every GPU reserves a configurable safety margin (`--vram-margin-mib` or `HANNIBAL_VRAM_MARGIN_MIB`, default `1024 MiB` per GPU to match `llama.cpp --fit-target`):

```text
usable_mib = min(total_mib - margin_mib, free_mib - 512)
```

When `free_mib` is unavailable, `total_mib - margin_mib` is used.

## 2. Host RAM Thrash Gate
For each candidate plan, Hannibal computes:
```text
required_mib = resident_experts_mib + non_expert_ram_mib + kv_ram_mib + overhead_mib
headroom_mib = available_mib - required_mib
```
- `thrash`: `headroom_mib < 0` or `required_mib > 0.85 * total_mib`
- `tight`: `0 <= headroom_mib < 1024`
- `fit`: `headroom_mib >= 1024`

## 3. Multi-Strategy Evaluation & Promotion Rule
1. **Full GPU (`full_gpu`)**: Recommended whenever all weights + KV + scratch fit in usable VRAM.
2. **Strategy A (`layer_split`, `-ncmoe N`)**: Default recommendation for hybrid MoE runs. Deterministic placement; only the first `N` expert layers require host RAM.
3. **Strategy B (`lru_cache`, `--cpu-moe --moe-cache-mib X`)**: Evaluated whenever `--moe-cache-mib` and `--cpu-moe` are supported (never gated on `--moe-cache-cpu-share`). On multi-GPU rigs, `X_max = min_i((usable_i - fixed_i) / share_i)`. Promoted over Strategy A **only** when:
   - `n_expert_used < n_expert`
   - `ram_budget.verdict != "thrash"`
   - `X_max >= active_decode_set` (`sum(n_expert_used * expert_bytes_per_expert)`)
   - `workload == "decode"` or modeled decode `tok/s` exceeds Strategy A by `>= 10%`.
4. **Fallback (`ot_fallback`)**: Emits `-ot "blk\.(0|1|...)\.ffn_.*_exps=CPU"` when neither `-ncmoe` nor `--moe-cache-mib` is supported.
