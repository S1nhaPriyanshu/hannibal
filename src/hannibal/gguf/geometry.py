"""Architecture-generic GGUF tensor geometry extraction."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel

from hannibal.gguf.arch_rules import infer_swa_layer
from hannibal.gguf.reader import GGUFHeader, TensorInfo

_EXPERT_TENSOR_RE = re.compile(
    r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_(ch)?exps\.(weight|bias|scale)$"
)
_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

LayerKind = Literal["attn_full", "attn_swa", "attn_mla", "recurrent", "attn_shared_kv"]


class LayerGeom(BaseModel):
    """Per-layer tensor footprint and attention/state geometry."""

    index: int
    kind: LayerKind
    n_kv_heads: int
    k_dim: int
    v_dim: int
    k_eq_v: bool = False
    is_moe_layer: bool = False
    expert_bytes: int = 0
    expert_bytes_per_expert: int = 0
    attn_bytes: int = 0
    dense_ffn_bytes: int = 0
    shared_expert_bytes: int = 0
    other_bytes: int = 0
    sliding_window: int = 0


class ModelGeometry(BaseModel):
    """Complete model geometry derived from a ``GGUFHeader``."""

    arch: str
    display_name: str
    quant_hint: str
    is_projector: bool = False
    n_layers: int
    n_embd: int
    ctx_train: int
    is_moe: bool
    n_expert: int
    n_expert_used: int
    n_expert_shared: int
    leading_dense: int
    layers: list[LayerGeom]
    token_embd_bytes: int
    output_bytes: int
    tied_output: bool
    other_global_bytes: int
    expert_total: int
    non_expert_total: int
    file_total: int
    projector_bytes: int = 0
    sliding_window: int = 0
    kv_lora_rank: int = 0
    rope_dim: int = 0
    ssm_conv_kernel: int = 0
    ssm_inner_size: int = 0
    ssm_state_size: int = 0
    ssm_group_count: int = 0
    notes: list[str] = []
    warnings: list[str] = []


def _meta_int(meta: dict[str, Any], arch: str, suffix: str, default: int = 0) -> int:
    val = meta.get(f"{arch}.{suffix}")
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(val)
    return default


def _per_layer_kv_heads(meta: dict[str, Any], arch: str, layer_idx: int, default_heads: int) -> int:
    val = meta.get(f"{arch}.attention.head_count_kv")
    if isinstance(val, list) and layer_idx < len(val):
        return int(val[layer_idx])
    if isinstance(val, int) and val > 0:
        return val
    return default_heads


def build_geometry(
    header: GGUFHeader,
    projector: GGUFHeader | None = None,
    quant_hint: str = "",
) -> ModelGeometry:
    """Build ``ModelGeometry`` from a parsed ``GGUFHeader`` (and optional projector)."""
    meta = header.metadata
    arch = str(meta.get("general.architecture", "unknown"))
    display_name = str(meta.get("general.name", arch))
    if not quant_hint:
        ft = meta.get("general.file_type")
        quant_hint = f"file_type={ft}" if ft is not None else "unknown"

    if arch.lower() in ("clip", "mmproj"):
        total_bytes = sum(t.n_bytes for t in header.tensors)
        return ModelGeometry(
            arch=arch,
            display_name=display_name,
            quant_hint=quant_hint,
            is_projector=True,
            n_layers=0,
            n_embd=0,
            ctx_train=0,
            is_moe=False,
            n_expert=0,
            n_expert_used=0,
            n_expert_shared=0,
            leading_dense=0,
            layers=[],
            token_embd_bytes=0,
            output_bytes=0,
            tied_output=True,
            other_global_bytes=total_bytes,
            expert_total=0,
            non_expert_total=total_bytes,
            file_total=header.file_size or total_bytes,
            projector_bytes=total_bytes,
            notes=["Detected vision/multimodal projector GGUF."],
        )

    n_embd = _meta_int(meta, arch, "embedding_length", 0)
    ctx_train = _meta_int(meta, arch, "context_length", 0)
    n_heads = _meta_int(meta, arch, "attention.head_count", 1) or 1
    n_expert = _meta_int(meta, arch, "expert_count", 0)
    n_expert_used = _meta_int(meta, arch, "expert_used_count", 0)
    n_expert_shared = _meta_int(meta, arch, "expert_shared_count", 0)
    leading_dense = _meta_int(meta, arch, "leading_dense_block_count", 0)
    full_attn_interval = _meta_int(meta, arch, "full_attention_interval", 0)
    shared_kv_layers = _meta_int(meta, arch, "attention.shared_kv_layers", 0)
    sliding_window = _meta_int(meta, arch, "attention.sliding_window", 0)
    kv_lora_rank = _meta_int(meta, arch, "attention.kv_lora_rank", 0)
    rope_dim = _meta_int(meta, arch, "rope.dimension_count", 0)

    ssm_conv_kernel = _meta_int(meta, arch, "ssm.conv_kernel", 0)
    ssm_inner_size = _meta_int(meta, arch, "ssm.inner_size", 0)
    ssm_state_size = _meta_int(meta, arch, "ssm.state_size", 0)
    ssm_group_count = _meta_int(meta, arch, "ssm.group_count", 0)

    meta_key_len = _meta_int(meta, arch, "attention.key_length", 0)
    meta_val_len = _meta_int(meta, arch, "attention.value_length", 0)
    meta_key_len_swa = _meta_int(meta, arch, "attention.key_length_swa", 0)
    meta_val_len_swa = _meta_int(meta, arch, "attention.value_length_swa", 0)

    per_layer_tensors: dict[int, dict[str, TensorInfo]] = {}
    token_embd_bytes = 0
    output_bytes = 0
    has_output_weight = False
    other_global_bytes = 0
    max_layer_idx = -1

    for t in header.tensors:
        m_blk = _BLK_RE.match(t.name)
        if m_blk:
            idx = int(m_blk.group(1))
            suffix = m_blk.group(2)
            max_layer_idx = max(max_layer_idx, idx)
            per_layer_tensors.setdefault(idx, {})[suffix] = t
        elif t.name == "token_embd.weight":
            token_embd_bytes += t.n_bytes
        elif t.name in ("output.weight", "output_norm.weight"):
            output_bytes += t.n_bytes
            if t.name == "output.weight":
                has_output_weight = True
        else:
            other_global_bytes += t.n_bytes

    n_layers = max(_meta_int(meta, arch, "block_count", 0), max_layer_idx + 1)
    notes: list[str] = []
    warnings: list[str] = []
    recorded_flags: set[str] = set()
    layers: list[LayerGeom] = []

    for il in range(n_layers):
        tmap = per_layer_tensors.get(il, {})
        expert_bytes = 0
        attn_bytes = 0
        dense_ffn_bytes = 0
        shared_expert_bytes = 0
        other_bytes = 0

        for suffix, t in tmap.items():
            full_name = f"blk.{il}.{suffix}"
            if _EXPERT_TENSOR_RE.match(full_name):
                expert_bytes += t.n_bytes
            elif "shexp" in suffix:
                shared_expert_bytes += t.n_bytes
            elif suffix.startswith("attn_"):
                attn_bytes += t.n_bytes
            elif suffix.startswith(("ffn_gate.", "ffn_up.", "ffn_down.")) and "inp" not in suffix:
                dense_ffn_bytes += t.n_bytes
            else:
                other_bytes += t.n_bytes

        is_moe_layer = expert_bytes > 0
        per_exp = (expert_bytes // n_expert) if (is_moe_layer and n_expert > 0) else 0

        has_ssm = any(s.startswith("ssm_") for s in tmap)
        has_attn_k = "attn_k.weight" in tmap
        has_attn_v = "attn_v.weight" in tmap
        has_attn_k_b = "attn_k_b.weight" in tmap
        has_attn_qkv = "attn_qkv.weight" in tmap

        is_shared_kv = shared_kv_layers > 0 and il >= (n_layers - shared_kv_layers)
        is_recurrent = (has_ssm and not has_attn_k and not has_attn_qkv) or (
            full_attn_interval > 0 and ((il + 1) % full_attn_interval) != 0
        )

        n_kv = _per_layer_kv_heads(meta, arch, il, n_heads)
        k_eq_v = has_attn_k and not has_attn_v

        if is_shared_kv:
            kind: LayerKind = "attn_shared_kv"
            k_dim, v_dim, layer_sw = 0, 0, 0
        elif is_recurrent:
            kind = "recurrent"
            k_dim, v_dim, layer_sw = 0, 0, 0
        elif kv_lora_rank > 0 and has_attn_k_b:
            kind = "attn_mla"
            k_dim = kv_lora_rank + rope_dim
            v_dim = 0
            layer_sw = 0
        else:
            if kv_lora_rank > 0 and not has_attn_k_b and "mla_fallback" not in recorded_flags:
                recorded_flags.add("mla_fallback")
                notes.append(
                    "kv_lora_rank present without attn_k_b.weight; using full KV dimensions."
                )
                n_kv = n_heads

            is_swa, layer_sw = infer_swa_layer(arch, il, meta, notes, recorded_flags)
            kind = "attn_swa" if is_swa else "attn_full"

            # Derive head dims: attn_k_norm.weight -> attn_k.weight -> metadata -> n_embd/n_heads.
            k_norm = tmap.get("attn_k_norm.weight")
            k_w = tmap.get("attn_k.weight")
            v_w = tmap.get("attn_v.weight")
            if k_norm is not None and k_norm.dims:
                k_dim = int(k_norm.dims[0])
            elif k_w is not None and len(k_w.dims) >= 2 and n_kv > 0:
                k_dim = int(k_w.dims[1]) // n_kv
            elif is_swa and meta_key_len_swa > 0:
                k_dim = meta_key_len_swa
            elif meta_key_len > 0:
                k_dim = meta_key_len
            else:
                k_dim = (n_embd // n_heads) if n_embd > 0 else 128

            if k_eq_v:
                v_dim = k_dim
            elif v_w is not None and len(v_w.dims) >= 2 and n_kv > 0:
                v_dim = int(v_w.dims[1]) // n_kv
            elif is_swa and meta_val_len_swa > 0:
                v_dim = meta_val_len_swa
            elif meta_val_len > 0:
                v_dim = meta_val_len
            else:
                v_dim = k_dim

        layers.append(
            LayerGeom(
                index=il,
                kind=kind,
                n_kv_heads=n_kv,
                k_dim=k_dim,
                v_dim=v_dim,
                k_eq_v=k_eq_v,
                is_moe_layer=is_moe_layer,
                expert_bytes=expert_bytes,
                expert_bytes_per_expert=per_exp,
                attn_bytes=attn_bytes,
                dense_ffn_bytes=dense_ffn_bytes,
                shared_expert_bytes=shared_expert_bytes,
                other_bytes=other_bytes,
                sliding_window=layer_sw,
            )
        )

    expert_total = sum(layer.expert_bytes for layer in layers)
    is_moe = expert_total > 0 or n_expert > 0
    if not is_moe:
        warnings.append("Dense model detected: Hannibal targets MoE models.")

    tensor_total = sum(t.n_bytes for t in header.tensors)
    non_expert_total = tensor_total - expert_total
    proj_bytes = sum(t.n_bytes for t in projector.tensors) if projector else 0

    return ModelGeometry(
        arch=arch,
        display_name=display_name,
        quant_hint=quant_hint,
        is_projector=False,
        n_layers=n_layers,
        n_embd=n_embd,
        ctx_train=ctx_train,
        is_moe=is_moe,
        n_expert=n_expert,
        n_expert_used=n_expert_used,
        n_expert_shared=n_expert_shared,
        leading_dense=leading_dense,
        layers=layers,
        token_embd_bytes=token_embd_bytes,
        output_bytes=output_bytes,
        tied_output=not has_output_weight,
        other_global_bytes=other_global_bytes,
        expert_total=expert_total,
        non_expert_total=non_expert_total,
        file_total=header.file_size or tensor_total,
        projector_bytes=proj_bytes,
        sliding_window=sliding_window,
        kv_lora_rank=kv_lora_rank,
        rope_dim=rope_dim,
        ssm_conv_kernel=ssm_conv_kernel,
        ssm_inner_size=ssm_inner_size,
        ssm_state_size=ssm_state_size,
        ssm_group_count=ssm_group_count,
        notes=notes,
        warnings=warnings,
    )
