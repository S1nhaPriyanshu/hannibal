#!/usr/bin/env python3
"""Fetch third-party GUI assets declared in ``web/public/assets/manifest.toml``."""

from __future__ import annotations

import argparse
import fnmatch
import io
import tomllib
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "web" / "public" / "assets"
MANIFEST_PATH = ASSETS_DIR / "manifest.toml"
USER_AGENT = "hannibal-asset-fetcher/0.1 (+local build script)"


def fetch_assets(force: bool = False) -> None:
    """Download and extract missing assets declared in ``manifest.toml``."""
    with MANIFEST_PATH.open("rb") as fh:
        entries = tomllib.load(fh).get("asset", [])

    for entry in entries:
        dest = (ASSETS_DIR / entry["dest"]).resolve()
        if not force and dest.exists():
            continue
        req = urllib.request.Request(entry["url"], headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        patterns = entry.get("extract")
        if patterns:
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    if any(fnmatch.fnmatch(info.filename, pat) for pat in patterns):
                        (dest / Path(info.filename).name).write_bytes(zf.read(info))
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch Hannibal GUI assets")
    parser.add_argument("--force", action="store_true", help="Re-download existing assets")
    args = parser.parse_args()
    fetch_assets(force=args.force)
