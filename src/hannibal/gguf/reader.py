"""Fast binary GGUF v2/v3 header and tensor-table reader."""

from __future__ import annotations

import math
import struct
from typing import Any, Protocol

from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType
from pydantic import BaseModel

_MAX_DECODED_ARRAY_LEN = 4096

_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    GGUFValueType.UINT8.value: ("<B", 1),
    GGUFValueType.INT8.value: ("<b", 1),
    GGUFValueType.UINT16.value: ("<H", 2),
    GGUFValueType.INT16.value: ("<h", 2),
    GGUFValueType.UINT32.value: ("<I", 4),
    GGUFValueType.INT32.value: ("<i", 4),
    GGUFValueType.FLOAT32.value: ("<f", 4),
    GGUFValueType.BOOL.value: ("<?", 1),
    GGUFValueType.UINT64.value: ("<Q", 8),
    GGUFValueType.INT64.value: ("<q", 8),
    GGUFValueType.FLOAT64.value: ("<d", 8),
}


class SeekableSource(Protocol):
    """Minimal seekable binary source protocol."""

    @property
    def size(self) -> int: ...
    def read(self, n: int = -1) -> bytes: ...
    def seek(self, offset: int, whence: int = 0) -> int: ...
    def tell(self) -> int: ...


class TensorInfo(BaseModel):
    """Metadata for a single tensor in a GGUF file."""

    name: str
    dims: list[int]
    ggml_type: int
    type_name: str
    offset: int
    n_bytes: int


class GGUFHeader(BaseModel):
    """Parsed GGUF header, metadata, and tensor table (no weights loaded)."""

    version: int
    metadata: dict[str, Any]
    array_lengths: dict[str, int]
    tensors: list[TensorInfo]
    data_start: int
    alignment: int
    file_size: int | None = None


def _read_exact(src: SeekableSource, n: int) -> bytes:
    data = src.read(n)
    if len(data) != n:
        raise EOFError(f"Expected {n} bytes, got {len(data)} at offset {src.tell()}")
    return data


def _read_u32(src: SeekableSource) -> int:
    return struct.unpack("<I", _read_exact(src, 4))[0]


def _read_u64(src: SeekableSource) -> int:
    return struct.unpack("<Q", _read_exact(src, 8))[0]


def _read_str(src: SeekableSource) -> str:
    slen = _read_u64(src)
    return _read_exact(src, slen).decode("utf-8", errors="replace")


def _skip_value(src: SeekableSource, vtype: int) -> None:
    """Skip one GGUF metadata value without decoding string/array payloads."""
    if vtype == GGUFValueType.STRING.value:
        src.seek(_read_u64(src), 1)
    elif vtype == GGUFValueType.ARRAY.value:
        elem_type = _read_u32(src)
        count = _read_u64(src)
        scalar = _SCALAR_STRUCTS.get(elem_type)
        if scalar is not None:
            src.seek(count * scalar[1], 1)
        elif elem_type == GGUFValueType.STRING.value:
            for _ in range(count):
                src.seek(_read_u64(src), 1)
        else:
            for _ in range(count):
                _skip_value(src, elem_type)
    else:
        scalar = _SCALAR_STRUCTS.get(vtype)
        if scalar is None:
            raise ValueError(f"Unsupported GGUF value type: {vtype}")
        src.seek(scalar[1], 1)


def _read_kv_value(
    src: SeekableSource,
    vtype: int,
    key: str,
    array_lengths: dict[str, int],
) -> tuple[bool, Any]:
    """Decode scalars, strings, and small scalar arrays; skip large/string arrays."""
    if vtype == GGUFValueType.STRING.value:
        return True, _read_str(src)

    if vtype == GGUFValueType.ARRAY.value:
        elem_type = _read_u32(src)
        count = _read_u64(src)
        array_lengths[key] = count
        scalar = _SCALAR_STRUCTS.get(elem_type)
        if scalar is not None and count <= _MAX_DECODED_ARRAY_LEN:
            fmt, size = scalar
            raw = _read_exact(src, count * size)
            elem_char = fmt[1:]
            vals = list(struct.unpack(f"<{count}{elem_char}", raw))
            return True, vals
        if scalar is not None:
            src.seek(count * scalar[1], 1)
            return False, None
        if elem_type == GGUFValueType.STRING.value:
            for _ in range(count):
                src.seek(_read_u64(src), 1)
            return False, None
        for _ in range(count):
            _skip_value(src, elem_type)
        return False, None

    scalar = _SCALAR_STRUCTS.get(vtype)
    if scalar is None:
        raise ValueError(f"Unsupported GGUF value type {vtype} for key {key!r}")
    fmt, size = scalar
    return True, struct.unpack(fmt, _read_exact(src, size))[0]


def read_header(src: SeekableSource) -> GGUFHeader:
    """Parse a GGUF v2/v3 header and tensor table from ``src``."""
    src.seek(0)
    magic = _read_exact(src, 4)
    if magic != b"GGUF":
        raise ValueError(f"Not a valid GGUF file (magic={magic!r})")

    version = _read_u32(src)
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version}; only v2 and v3 are supported")

    tensor_count = _read_u64(src)
    kv_count = _read_u64(src)

    metadata: dict[str, Any] = {}
    array_lengths: dict[str, int] = {}

    for _ in range(kv_count):
        key = _read_str(src)
        vtype = _read_u32(src)
        decoded, val = _read_kv_value(src, vtype, key, array_lengths)
        if decoded:
            metadata[key] = val

    tensors: list[TensorInfo] = []
    has_unknown_type = False

    for _ in range(tensor_count):
        name = _read_str(src)
        n_dims = _read_u32(src)
        dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(src, 8 * n_dims)))
        ggml_type = _read_u32(src)
        offset = _read_u64(src)

        n_elems = math.prod(dims) if dims else 0
        try:
            qtype = GGMLQuantizationType(ggml_type)
            block_size, type_size = GGML_QUANT_SIZES[qtype]
            type_name = qtype.name
            n_bytes = (n_elems // block_size) * type_size
        except (ValueError, KeyError):
            has_unknown_type = True
            type_name = f"UNKNOWN({ggml_type})"
            n_bytes = -1

        tensors.append(
            TensorInfo(
                name=name,
                dims=dims,
                ggml_type=ggml_type,
                type_name=type_name,
                offset=offset,
                n_bytes=n_bytes,
            )
        )

    end_pos = src.tell()
    alignment = int(metadata.get("general.alignment", 32) or 32)
    data_start = ((end_pos + alignment - 1) // alignment) * alignment
    total_size = src.size

    if has_unknown_type and tensors:
        by_offset = sorted(range(len(tensors)), key=lambda idx: tensors[idx].offset)
        for pos, idx in enumerate(by_offset):
            if tensors[idx].n_bytes >= 0:
                continue
            cur_off = tensors[idx].offset
            if pos + 1 < len(by_offset):
                next_off = tensors[by_offset[pos + 1]].offset
                tensors[idx].n_bytes = max(0, next_off - cur_off)
            else:
                tensors[idx].n_bytes = max(0, total_size - data_start - cur_off)

    return GGUFHeader(
        version=version,
        metadata=metadata,
        array_lengths=array_lengths,
        tensors=tensors,
        data_start=data_start,
        alignment=alignment,
        file_size=total_size,
    )


def read_split(sources: list[SeekableSource]) -> GGUFHeader:
    """Read and merge a split (multi-shard) GGUF into a single ``GGUFHeader``."""
    if not sources:
        raise ValueError("read_split requires at least one source")
    headers = [read_header(s) for s in sources]
    primary = headers[0]
    all_tensors: list[TensorInfo] = []
    total_size = 0
    for h in headers:
        all_tensors.extend(h.tensors)
        if h.file_size is not None:
            total_size += h.file_size

    return GGUFHeader(
        version=primary.version,
        metadata=primary.metadata,
        array_lengths=primary.array_lengths,
        tensors=all_tensors,
        data_start=primary.data_start,
        alignment=primary.alignment,
        file_size=total_size or primary.file_size,
    )


def header_to_json(header: GGUFHeader) -> str:
    """Serialize a ``GGUFHeader`` to JSON."""
    return header.model_dump_json(indent=2)


def header_from_json(text: str) -> GGUFHeader:
    """Deserialize a ``GGUFHeader`` from JSON."""
    return GGUFHeader.model_validate_json(text)
