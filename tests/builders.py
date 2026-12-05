"""Synthetic GGUF file builders for offline unit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from gguf import GGUFWriter


def write_synthetic_gguf(
    path: Path,
    arch: str = "qwen3moe",
    metadata: dict[str, object] | None = None,
    tensors: list[tuple[str, tuple[int, ...], np.dtype]] | None = None,
) -> Path:
    """Create a small valid GGUF file using ``GGUFWriter``."""
    writer = GGUFWriter(str(path), arch)
    for key, val in (metadata or {}).items():
        if isinstance(val, bool):
            writer.add_bool(key, val)
        elif isinstance(val, int):
            writer.add_uint32(key, val)
        elif isinstance(val, float):
            writer.add_float32(key, val)
        elif isinstance(val, str):
            writer.add_string(key, val)
        elif isinstance(val, list):
            writer.add_array(key, val)
        else:
            raise TypeError(f"Unsupported synthetic metadata type: {type(val)}")

    for name, shape, dtype in (tensors or []):
        writer.add_tensor(name, np.zeros(shape, dtype=dtype))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path
