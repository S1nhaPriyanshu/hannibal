"""Hugging Face model reference parsing, quant grouping, and header caching."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Literal

import httpx
from huggingface_hub import HfApi
from pydantic import BaseModel

from hannibal.gguf.reader import GGUFHeader, header_from_json, header_to_json, read_header
from hannibal.gguf.sources import HttpRangeSource
from hannibal.paths import get_headers_cache_dir

_HF_URL_RE = re.compile(
    r"^https?://huggingface\.co/([^/]+/[^/]+)/(?:resolve|blob)/([^/]+)/(.+?)(?:\?.*)?$"
)

# Matches Unsloth UD-* quants, standard K/0/1/S/M/L quants, IQ*, MXFP4, BF16, F16, F32, Q8_0.
_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(UD-(?:IQ|Q)\d+_[A-Za-z0-9_]+|IQ\d+_[A-Za-z0-9_]+|Q\d+_[A-Za-z0-9_]+|MXFP4(?:_MOE)?|BF16|F16|F32)"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)


class ModelRef(BaseModel):
    """Parsed user model reference."""

    kind: Literal["local_file", "local_dir", "hf_url", "hf_repo"]
    raw: str
    repo_id: str | None = None
    revision: str = "main"
    quant: str | None = None
    url: str | None = None
    paths: list[Path] = []


class QuantEntry(BaseModel):
    """A quantized GGUF variant (possibly multi-shard) in a repository."""

    label: str
    files: list[str]
    total_bytes: int
    shards: int


class RepoListing(BaseModel):
    """Available GGUF quants and projectors in a Hugging Face repository."""

    repo_id: str
    revision: str
    quants: list[QuantEntry]
    projectors: list[QuantEntry]


def parse_model_ref(ref: str) -> ModelRef:
    """Parse a local path, Hugging Face URL, or ``owner/repo[:quant]`` string."""
    s = ref.strip()
    p = Path(s).expanduser()
    if p.is_file():
        return ModelRef(kind="local_file", raw=ref, paths=[p])
    if p.is_dir():
        ggufs = sorted(
            f for f in p.glob("*.gguf") if "mmproj" not in f.name.lower()
        )
        return ModelRef(kind="local_dir", raw=ref, paths=ggufs)

    m_url = _HF_URL_RE.match(s)
    if m_url:
        repo_id, rev, file_path = m_url.groups()
        resolve = resolve_url(repo_id, file_path, rev)
        return ModelRef(
            kind="hf_url",
            raw=ref,
            repo_id=repo_id,
            revision=rev,
            url=resolve,
        )

    cleaned = s.removeprefix("hf://")
    quant: str | None = None
    if ":" in cleaned:
        repo_part, quant = cleaned.split(":", 1)
        quant = quant.strip() or None
    else:
        repo_part = cleaned

    if "/" not in repo_part or repo_part.startswith(("http://", "https://")):
        raise ValueError(f"Unrecognized model reference: {ref!r}")

    return ModelRef(kind="hf_repo", raw=ref, repo_id=repo_part, quant=quant)


def resolve_url(repo_id: str, file_path: str, revision: str = "main") -> str:
    """Build a Hugging Face ``resolve`` URL for a repository file."""
    clean_path = file_path.lstrip("/")
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{clean_path}"


def _extract_quant_label(path_str: str) -> str:
    p = Path(path_str)
    for candidate in (p.stem, p.parent.name):
        m = _QUANT_RE.search(candidate)
        if m:
            return m.group(1).upper()
    return p.stem


def group_gguf_files(
    entries: list[tuple[str, int]],
) -> tuple[list[QuantEntry], list[QuantEntry]]:
    """Group ``(path, size_bytes)`` pairs into sorted model quants and projectors."""
    quant_groups: dict[str, list[tuple[str, int]]] = {}
    proj_groups: dict[str, list[tuple[str, int]]] = {}

    for path_str, size_bytes in entries:
        if not path_str.lower().endswith(".gguf"):
            continue
        name_lower = Path(path_str).name.lower()
        label = _extract_quant_label(path_str)
        target = proj_groups if "mmproj" in name_lower else quant_groups
        target.setdefault(label, []).append((path_str, size_bytes))

    def _to_entries(groups: dict[str, list[tuple[str, int]]]) -> list[QuantEntry]:
        out = [
            QuantEntry(
                label=label,
                files=sorted(f for f, _ in items),
                total_bytes=sum(sz for _, sz in items),
                shards=len(items),
            )
            for label, items in groups.items()
        ]
        out.sort(key=lambda e: (e.total_bytes, e.label))
        return out

    return _to_entries(quant_groups), _to_entries(proj_groups)


def list_quants(repo_id: str, revision: str = "main") -> RepoListing:
    """Query Hugging Face Hub for all ``.gguf`` files in ``repo_id``."""
    api = HfApi()
    tree = api.list_repo_tree(repo_id=repo_id, revision=revision, recursive=True)
    pairs: list[tuple[str, int]] = []
    for item in tree:
        path = getattr(item, "path", None)
        size = getattr(item, "size", None)
        if size is None:
            lfs = getattr(item, "lfs", None)
            size = getattr(lfs, "size", None) if lfs is not None else None
        if path and path.lower().endswith(".gguf") and isinstance(size, int):
            pairs.append((path, size))
    quants, projectors = group_gguf_files(pairs)
    return RepoListing(
        repo_id=repo_id,
        revision=revision,
        quants=quants,
        projectors=projectors,
    )


def load_remote_header(
    url: str,
    no_cache: bool = False,
    client: httpx.Client | None = None,
) -> tuple[GGUFHeader, int]:
    """Probe ETag via 1-byte Range, return cached header on hit, else fetch & cache."""
    with HttpRangeSource(url, client=client) as rsrc:
        _, etag = rsrc.probe()
        if not no_cache:
            cached = load_cached_header(url, etag)
            if cached is not None:
                return cached, rsrc.bytes_fetched
        hdr = read_header(rsrc)
        if not no_cache and rsrc.etag:
            save_cached_header(url, rsrc.etag, hdr)
        return hdr, rsrc.bytes_fetched


def _header_cache_path(url: str, etag: str) -> Path:
    digest = hashlib.sha256(f"{url}|{etag}".encode()).hexdigest()
    return get_headers_cache_dir() / f"{digest}.json"


def load_cached_header(url: str, etag: str | None) -> GGUFHeader | None:
    """Return a cached ``GGUFHeader`` if ``etag`` is known and present on disk."""
    if not etag:
        return None
    path = _header_cache_path(url, etag)
    if not path.is_file():
        return None
    try:
        return header_from_json(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def save_cached_header(url: str, etag: str | None, header: GGUFHeader) -> None:
    """Persist a parsed ``GGUFHeader`` to the on-disk cache."""
    if not etag:
        return
    path = _header_cache_path(url, etag)
    path.write_text(header_to_json(header), encoding="utf-8")
