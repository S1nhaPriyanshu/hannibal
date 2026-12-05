"""Zero-sudo downloader for official ``ggml-org/llama.cpp`` release binaries."""

from __future__ import annotations

import platform
import stat
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import httpx

from hannibal.paths import get_runtime_dir

_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases"


def select_release_asset(
    assets: list[dict[str, Any]],
    backend: str = "auto",
    os_name: str | None = None,
    arch: str | None = None,
) -> dict[str, Any] | None:
    """Select the best matching ``llama.cpp`` release asset for the target platform."""
    sys_os = (os_name or platform.system()).lower()
    sys_arch = (arch or platform.machine()).lower()

    os_tokens = {
        "linux": ("ubuntu", "linux"),
        "darwin": ("macos", "darwin"),
        "windows": ("win",),
    }.get(sys_os, (sys_os,))

    arch_tokens = {
        "x86_64": ("x64", "x86_64"),
        "amd64": ("x64", "x86_64"),
        "arm64": ("arm64", "aarch64"),
        "aarch64": ("arm64", "aarch64"),
    }.get(sys_arch, (sys_arch,))

    backend_l = backend.lower()
    if backend_l == "auto":
        backend_l = "vulkan" if sys_os == "linux" else "cpu"

    candidates: list[dict[str, Any]] = []
    for asset in assets:
        name = str(asset.get("name", "")).lower()
        if not name.endswith((".tar.gz", ".zip")):
            continue
        if "llama-" not in name:
            continue
        if not any(tok in name for tok in os_tokens):
            continue
        if not any(tok in name for tok in arch_tokens):
            continue
        candidates.append(asset)

    if not candidates:
        return None

    for asset in candidates:
        name = str(asset.get("name", "")).lower()
        if backend_l in name:
            return asset

    # Fallback to CPU/generic build if requested backend is not in release assets.
    for asset in candidates:
        name = str(asset.get("name", "")).lower()
        if "vulkan" not in name and "cuda" not in name and "rocm" not in name:
            return asset

    return candidates[0]


def _safe_extract(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract ``.tar.gz`` or ``.zip`` into ``dest_dir``, rejecting path traversal."""
    dest_resolved = dest_dir.resolve()
    name_l = archive_path.name.lower()

    if name_l.endswith(".tar.gz") or name_l.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                target = (dest_resolved / member.name).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise ValueError(f"Unsafe path in tar archive: {member.name!r}")
            tf.extractall(dest_resolved)
    elif name_l.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                target = (dest_resolved / info.filename).resolve()
                if not str(target).startswith(str(dest_resolved)):
                    raise ValueError(f"Unsafe path in zip archive: {info.filename!r}")
            zf.extractall(dest_resolved)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name}")


def install_llama_runtime(
    backend: str = "auto",
    tag: str = "latest",
    client: httpx.Client | None = None,
) -> Path:
    """Download and extract ``llama.cpp`` release binaries into user data dir."""
    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=120.0)
    try:
        url = f"{_RELEASES_API}/latest" if tag == "latest" else f"{_RELEASES_API}/tags/{tag}"
        resp = http.get(url, headers={"Accept": "application/vnd.github+json"})
        resp.raise_for_status()
        rel = resp.json()
        rel_tag = str(rel.get("tag_name", tag))
        assets = rel.get("assets", [])

        asset = select_release_asset(assets, backend=backend)
        if asset is None:
            raise RuntimeError(
                f"No compatible llama.cpp release asset found for backend={backend!r}"
            )

        dest_dir = get_runtime_dir() / rel_tag
        dest_dir.mkdir(parents=True, exist_ok=True)
        archive_path = dest_dir / str(asset["name"])

        dl_url = str(asset["browser_download_url"])
        with http.stream("GET", dl_url) as stream:
            stream.raise_for_status()
            with archive_path.open("wb") as fh:
                for chunk in stream.iter_bytes():
                    fh.write(chunk)

        _safe_extract(archive_path, dest_dir)
        archive_path.unlink(missing_ok=True)

        for bin_name in ("llama-server", "llama-bench"):
            for found in dest_dir.rglob(bin_name):
                if found.is_file():
                    found.chmod(found.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)

        server = next(dest_dir.rglob("llama-server"), None)
        if server is None or not server.is_file():
            raise RuntimeError(f"llama-server binary not found after extracting {asset['name']}")
        return server
    finally:
        if owns_client:
            http.close()
