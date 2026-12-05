"""Exact KV-cache and recurrent-state memory calculator across MoE architectures."""

from __future__ import annotations

from pydantic import BaseModel

from hannibal.gguf.geometry import ModelGeometry

KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}


class KvBreakdown(BaseModel):
    """Per-kind and per-layer KV-cache and recurrent-state byte breakdown."""

    ctx_padded: int
    cache_type_k: str
    cache_type_v: str
    n_seq: int
    full_bytes: int
    swa_bytes: int
    mla_bytes: int
    recurrent_state_bytes: int
    total_bytes: int
    per_token_bytes_full: int
    per_layer_bytes: list[int]
    notes: list[str] = []


def _pad_ctx(ctx: int) -> int:
    return ((max(1, ctx) + 255) // 256) * 256


def kv_cache_bytes(
    geom: ModelGeometry,
    ctx: int,
    cache_type_k: str = "f16",
    cache_type_v: str = "f16",
    n_seq: int = 1,
    ubatch: int = 512,
    swa_full: bool = False,
) -> KvBreakdown:
    """Compute exact KV-cache and recurrent-state bytes for ``geom`` at ``ctx``."""
    bpe_k = KV_BYTES_PER_ELEMENT.get(cache_type_k.lower())
    bpe_v = KV_BYTES_PER_ELEMENT.get(cache_type_v.lower())
    if bpe_k is None:
        raise ValueError(f"Unsupported cache_type_k: {cache_type_k!r}")
    if bpe_v is None:
        raise ValueError(f"Unsupported cache_type_v: {cache_type_v!r}")

    ctx_padded = _pad_ctx(ctx)
    full_bytes = 0
    swa_bytes = 0
    mla_bytes = 0
    recurrent_bytes = 0
    per_token_full = 0
    per_layer: list[int] = []
    notes: list[str] = []

    has_swa = any(layer.kind == "attn_swa" for layer in geom.layers)
    has_recurrent = any(layer.kind == "recurrent" for layer in geom.layers)

    if has_swa and not swa_full:
        notes.append(f"SWA layers capped at min(ctx, sw + ubatch={ubatch}) * n_seq.")
    if has_recurrent:
        notes.append("Recurrent/SSM state size is F32, independent of ctx, and approximate.")

    for layer in geom.layers:
        if layer.kind == "attn_shared_kv":
            b = 0
        elif layer.kind == "attn_full":
            per_tok = layer.n_kv_heads * (
                layer.k_dim * bpe_k + (0.0 if layer.k_eq_v else layer.v_dim * bpe_v)
            )
            per_token_full += int(round(per_tok))
            b = int(round(ctx_padded * per_tok * n_seq))
            full_bytes += b
        elif layer.kind == "attn_swa":
            tokens = ctx_padded if swa_full else min(ctx_padded, layer.sliding_window + ubatch)
            per_tok = layer.n_kv_heads * (
                layer.k_dim * bpe_k + (0.0 if layer.k_eq_v else layer.v_dim * bpe_v)
            )
            b = int(round(tokens * per_tok * n_seq))
            swa_bytes += b
        elif layer.kind == "attn_mla":
            per_tok = (geom.kv_lora_rank + geom.rope_dim) * bpe_k
            per_token_full += int(round(per_tok))
            b = int(round(ctx_padded * per_tok * n_seq))
            mla_bytes += b
        elif layer.kind == "recurrent":
            d_conv = geom.ssm_conv_kernel or 4
            d_inner = geom.ssm_inner_size or geom.n_embd or 2048
            n_group = geom.ssm_group_count or 1
            d_state = geom.ssm_state_size or 128
            r_elems = max(0, d_conv - 1) * (d_inner + 2 * n_group * d_state)
            s_elems = d_state * d_inner
            b = (r_elems + s_elems) * 4 * n_seq
            recurrent_bytes += b
        else:
            b = 0
        per_layer.append(b)

    total = full_bytes + swa_bytes + mla_bytes + recurrent_bytes
    return KvBreakdown(
        ctx_padded=ctx_padded,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        n_seq=n_seq,
        full_bytes=full_bytes,
        swa_bytes=swa_bytes,
        mla_bytes=mla_bytes,
        recurrent_state_bytes=recurrent_bytes,
        total_bytes=total,
        per_token_bytes_full=per_token_full,
        per_layer_bytes=per_layer,
        notes=notes,
    )
