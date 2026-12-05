"""Tests for LocalSource and HttpRangeSource."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest

from hannibal.gguf.reader import read_header
from hannibal.gguf.sources import HttpRangeSource, LocalSource, RangeNotSupported
from tests.builders import write_synthetic_gguf


def _make_range_transport(data: bytes, status_override: int | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if status_override == 200:
            return httpx.Response(200, content=data)
        range_hdr = request.headers.get("Range", "")
        assert range_hdr.startswith("bytes=")
        start_s, end_s = range_hdr.removeprefix("bytes=").split("-")
        start = int(start_s)
        end = min(int(end_s), len(data) - 1)
        chunk = data[start : end + 1]
        return httpx.Response(
            206,
            content=chunk,
            headers={
                "Content-Range": f"bytes {start}-{end}/{len(data)}",
                "ETag": '"test-etag-123"',
            },
        )

    return httpx.MockTransport(handler)


def test_http_range_source_parses_identically_and_fetches_less_than_file(tmp_path: Path) -> None:
    # Create a > 10 MiB synthetic GGUF so initial 8 MiB fetch does not pull the whole file.
    gguf_path = write_synthetic_gguf(
        tmp_path / "large.gguf",
        arch="qwen3moe",
        metadata={"qwen3moe.block_count": 2},
        tensors=[
            ("token_embd.weight", (1024, 1024), np.float32),  # 4 MiB
            ("blk.0.ffn_gate_exps.weight", (2048, 1024), np.float32),  # 8 MiB
        ],
    )
    raw = gguf_path.read_bytes()
    assert len(raw) > 12 * 1024 * 1024

    with LocalSource(gguf_path) as lsrc:
        local_hdr = read_header(lsrc)

    client = httpx.Client(transport=_make_range_transport(raw))
    with HttpRangeSource(
        "https://example.com/large.gguf",
        chunk_size=1024 * 1024,
        initial_chunk_size=2 * 1024 * 1024,
        client=client,
    ) as rsrc:
        remote_hdr = read_header(rsrc)
        assert rsrc.bytes_fetched < len(raw)
        assert rsrc.etag == '"test-etag-123"'

    assert remote_hdr.version == local_hdr.version
    assert remote_hdr.metadata == local_hdr.metadata
    assert remote_hdr.tensors == local_hdr.tensors


def test_http_range_source_raises_on_200() -> None:
    transport = _make_range_transport(b"GGUF" + b"\x00" * 100, status_override=200)
    client = httpx.Client(transport=transport)
    with (
        HttpRangeSource("https://example.com/no-range.gguf", client=client) as rsrc,
        pytest.raises(RangeNotSupported),
    ):
        rsrc.read(4)


def test_load_remote_header_uses_etag_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hannibal.gguf import hf as hf_mod

    monkeypatch.setattr(hf_mod, "get_headers_cache_dir", lambda: tmp_path)
    gguf_path = write_synthetic_gguf(
        tmp_path / "cached.gguf",
        arch="qwen3moe",
        metadata={"qwen3moe.block_count": 1},
        tensors=[("token_embd.weight", (512, 512), np.float32)],
    )
    raw = gguf_path.read_bytes()
    client = httpx.Client(transport=_make_range_transport(raw))
    url = "https://example.com/cached.gguf"

    hdr1, fetched1 = hf_mod.load_remote_header(url, no_cache=False, client=client)
    hdr2, fetched2 = hf_mod.load_remote_header(url, no_cache=False, client=client)
    assert hdr1 == hdr2
    assert fetched1 > 1024
    assert fetched2 <= 1024
