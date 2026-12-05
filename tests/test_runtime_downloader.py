"""Unit tests for llama.cpp release asset selection and safe archive extraction."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from hannibal.runtime.downloader import _safe_extract, select_release_asset


def test_select_release_asset_matrix() -> None:
    assets = [
        {"name": "llama-b5000-bin-ubuntu-x64.tar.gz"},
        {"name": "llama-b5000-bin-ubuntu-vulkan-x64.tar.gz"},
        {"name": "llama-b5000-bin-macos-arm64.tar.gz"},
        {"name": "llama-b5000-bin-win-cuda-cu12.4-x64.zip"},
    ]
    vk = select_release_asset(assets, backend="vulkan", os_name="Linux", arch="x86_64")
    assert vk is not None and "vulkan" in vk["name"]

    mac = select_release_asset(assets, backend="auto", os_name="Darwin", arch="arm64")
    assert mac is not None and "macos-arm64" in mac["name"]

    win = select_release_asset(assets, backend="cuda", os_name="Windows", arch="AMD64")
    assert win is not None and "win-cuda" in win["name"]


def test_safe_extract_rejects_path_traversal(tmp_path: Path) -> None:
    bad_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        info = tarfile.TarInfo("../escape.txt")
        data = b"oops"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    with pytest.raises(ValueError, match="Unsafe path"):
        _safe_extract(bad_tar, tmp_path / "out")
