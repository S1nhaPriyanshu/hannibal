"""Architecture-specific fallback rules for SWA, iRoPE, and recurrent layers.

Each rule cites ``llama.cpp`` (``src/llama-model.cpp``) and records an explicit
assumption note when metadata alone does not specify the per-layer pattern.
"""

from __future__ import annotations

from typing import Any


def infer_swa_layer(
    arch: str,
    layer_idx: int,
    metadata: dict[str, Any],
    notes: list[str],
    recorded_flags: set[str],
) -> tuple[bool, int]:
    """Return ``(is_swa, effective_window)`` for ``layer_idx``.

    Only applies SWA when ``sliding_window > 0`` (or ``llama4`` chunked attention).
    """
    sw = int(metadata.get(f"{arch}.attention.sliding_window", 0) or 0)
    pattern = metadata.get(f"{arch}.attention.sliding_window_pattern")

    # 1. Explicit per-layer bool array in GGUF metadata.
    if isinstance(pattern, list) and layer_idx < len(pattern):
        is_swa = bool(pattern[layer_idx]) and sw > 0
        return is_swa, sw if is_swa else 0

    # 2. Explicit integer period: layer il is SWA unless (il + 1) % p == 0.
    if isinstance(pattern, int) and pattern > 0 and sw > 0:
        is_swa = ((layer_idx + 1) % pattern) != 0
        return is_swa, sw if is_swa else 0

    # 3. Architecture fallbacks (assumption: matches llama.cpp src/llama-model.cpp).
    arch_l = arch.lower()
    if arch_l in ("gpt-oss", "gpt_oss") and sw > 0:
        if "swa_gpt_oss" not in recorded_flags:
            recorded_flags.add("swa_gpt_oss")
            notes.append(
                "Assumed gpt-oss alternating SWA on even layers (llama.cpp src/llama-model.cpp)."
            )
        is_swa = (layer_idx % 2) == 0
        return is_swa, sw if is_swa else 0

    if arch_l in ("gemma2", "gemma3", "gemma3n", "gemma4") and sw > 0:
        if "swa_gemma" not in recorded_flags:
            recorded_flags.add("swa_gemma")
            notes.append(
                f"Assumed {arch} 5:1 SWA-to-global pattern "
                "(period 6, llama.cpp src/llama-model.cpp)."
            )
        is_swa = ((layer_idx + 1) % 6) != 0
        return is_swa, sw if is_swa else 0

    if arch_l == "llama4":
        chunk = int(metadata.get(f"{arch}.attention.chunk_size", 0) or 0) or 8192
        if "swa_llama4" not in recorded_flags:
            recorded_flags.add("swa_llama4")
            notes.append(
                f"Assumed llama4 iRoPE chunked attention (window={chunk}) on (il+1)%4!=0 "
                "(llama.cpp src/llama-model.cpp)."
            )
        is_swa = ((layer_idx + 1) % 4) != 0
        return is_swa, chunk if is_swa else 0

    # 4. Conservative fallback: treat all layers as full attention.
    if sw > 0 and "swa_fallback" not in recorded_flags:
        recorded_flags.add("swa_fallback")
        notes.append(
            f"sliding_window={sw} present without pattern; "
            "conservatively treating layers as full attention."
        )
    return False, 0
