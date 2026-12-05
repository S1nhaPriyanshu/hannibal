"""Seekable byte sources for local files and remote HTTP Range requests."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import BinaryIO

import httpx
from huggingface_hub import get_token

_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")


class RangeNotSupported(RuntimeError):
    """Raised when a remote server does not honor HTTP 206 Partial Content."""


class LocalSource:
    """Seekable read-only byte source backed by a local file."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._fh: BinaryIO = self.path.open("rb")
        self._size: int = os.fstat(self._fh.fileno()).st_size

    @property
    def size(self) -> int:
        """Total file size in bytes."""
        return self._size

    def read(self, n: int = -1) -> bytes:
        """Read up to ``n`` bytes from the current position."""
        return self._fh.read(n)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        """Move the read cursor."""
        return self._fh.seek(offset, whence)

    def tell(self) -> int:
        """Return the current cursor offset."""
        return self._fh.tell()

    def close(self) -> None:
        """Close the underlying file handle."""
        self._fh.close()

    def __enter__(self) -> LocalSource:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class HttpRangeSource:
    """Seekable read-only byte source backed by HTTP ``Range`` requests."""

    def __init__(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        chunk_size: int = 2 * 1024 * 1024,
        initial_chunk_size: int = 8 * 1024 * 1024,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.url = url
        self.chunk_size = chunk_size
        self.initial_chunk_size = initial_chunk_size
        self._owns_client = client is None
        self._client = client or httpx.Client(follow_redirects=True, timeout=timeout)

        req_headers = dict(headers or {})
        if "Authorization" not in req_headers:
            token = get_token()
            if token:
                req_headers["Authorization"] = f"Bearer {token}"
        self._headers = req_headers

        self._pos = 0
        self._size: int | None = None
        self._etag: str | None = None
        self._chunks: list[tuple[int, bytes]] = []
        self.bytes_fetched = 0
        self.requests = 0

    @property
    def size(self) -> int:
        """Total remote object size in bytes (triggers initial fetch if unknown)."""
        if self._size is None:
            self._fetch_range(0, self.initial_chunk_size - 1)
        assert self._size is not None
        return self._size

    @property
    def etag(self) -> str | None:
        """ETag or X-Linked-Etag observed from the remote server."""
        return self._etag

    def probe(self) -> tuple[int, str | None]:
        """Send a 1-byte Range request to discover total size and ETag without fetching 8 MiB."""
        if self._size is None:
            self._fetch_range(0, 0)
        assert self._size is not None
        return self._size, self._etag

    def _fetch_range(self, start: int, end: int) -> bytes:
        if self._size is not None:
            if start >= self._size:
                return b""
            end = min(end, self._size - 1)

        headers = dict(self._headers)
        headers["Range"] = f"bytes={start}-{end}"
        resp = self._client.get(self.url, headers=headers)
        self.requests += 1

        if resp.status_code == 200:
            raise RangeNotSupported(
                f"Server returned HTTP 200 instead of 206 Partial Content for {self.url}"
            )
        if resp.status_code != 206:
            resp.raise_for_status()

        if self._etag is None:
            self._etag = resp.headers.get("X-Linked-Etag") or resp.headers.get("ETag")

        cr = resp.headers.get("Content-Range", "")
        m = _CONTENT_RANGE_RE.match(cr.strip())
        if m and m.group(3) != "*":
            self._size = int(m.group(3))

        data = resp.content
        self.bytes_fetched += len(data)
        if self._size is None:
            # Fallback if server omitted total in Content-Range.
            self._size = start + len(data)
        self._chunks.append((start, data))
        return data

    def _read_from_cache(self, pos: int, n: int) -> bytes | None:
        for c_start, c_data in self._chunks:
            c_end = c_start + len(c_data)
            if c_start <= pos < c_end:
                avail = c_end - pos
                take = min(n, avail)
                offset = pos - c_start
                return c_data[offset : offset + take]
        return None

    def read(self, n: int = -1) -> bytes:
        """Read up to ``n`` bytes from the current position."""
        if n == 0:
            return b""
        if n < 0:
            total = self.size
            n = max(0, total - self._pos)
        if self._size is not None and self._pos >= self._size:
            return b""

        out = bytearray()
        while len(out) < n:
            if self._size is not None and self._pos >= self._size:
                break
            need = n - len(out)
            cached = self._read_from_cache(self._pos, need)
            if cached is not None:
                out.extend(cached)
                self._pos += len(cached)
                continue

            if not self._chunks and self._pos == 0:
                end = max(self.initial_chunk_size - 1, need - 1)
                self._fetch_range(0, end)
            else:
                aligned_start = (self._pos // self.chunk_size) * self.chunk_size
                aligned_end = max(
                    aligned_start + self.chunk_size - 1,
                    self._pos + need - 1,
                )
                self._fetch_range(aligned_start, aligned_end)

        return bytes(out)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        """Move the read cursor."""
        if whence == os.SEEK_SET:
            new_pos = offset
        elif whence == os.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == os.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if new_pos < 0:
            raise ValueError(f"Negative seek position: {new_pos}")
        self._pos = new_pos
        return self._pos

    def tell(self) -> int:
        """Return the current cursor offset."""
        return self._pos

    def close(self) -> None:
        """Close the HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> HttpRangeSource:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
