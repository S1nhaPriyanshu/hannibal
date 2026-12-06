"""Safe workspace file-tree explorer, reader, and creator for Hannibal Studio."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

_SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "build",
}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def _safe_resolve(root: Path, rel_path: str) -> Path:
    root_res = root.expanduser().resolve()
    target = (root_res / rel_path).resolve()
    if target != root_res and root_res not in target.parents:
        raise ValueError(f"Path escapes workspace root: {rel_path!r}")
    return target


def list_workspace_tree(root: Path | str, max_depth: int = 4) -> list[dict[str, Any]]:
    """Return a nested file/folder tree under ``root``."""
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"Workspace directory not found: {root}")

    def _walk(cur: Path, depth: int) -> list[dict[str, Any]]:
        if depth > max_depth:
            return []
        entries: list[dict[str, Any]] = []
        try:
            items = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return []
        for item in items:
            if item.name in _SKIP_DIRS:
                continue
            rel = str(item.relative_to(root_path))
            if item.is_dir():
                entries.append(
                    {
                        "name": item.name,
                        "path": rel,
                        "is_dir": True,
                        "children": _walk(item, depth + 1),
                    }
                )
            elif item.is_file():
                try:
                    sz = item.stat().st_size
                except OSError:
                    sz = 0
                entries.append(
                    {
                        "name": item.name,
                        "path": rel,
                        "is_dir": False,
                        "size_bytes": sz,
                    }
                )
        return entries

    return _walk(root_path, 1)


def read_workspace_file(
    root: Path | str, rel_path: str, max_bytes: int = 200_000
) -> dict[str, Any]:
    """Read a workspace file as text or base64 data URI (for images)."""
    root_path = Path(root).expanduser().resolve()
    target = _safe_resolve(root_path, rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found: {rel_path}")

    ext = target.suffix.lower()
    if ext in _IMAGE_EXTS:
        raw = target.read_bytes()[: 5 * 1024 * 1024]
        mime, _ = mimetypes.guess_type(target.name)
        mime = mime or "image/png"
        b64 = base64.b64encode(raw).decode("ascii")
        return {
            "path": rel_path,
            "name": target.name,
            "kind": "image",
            "mime": mime,
            "data_uri": f"data:{mime};base64,{b64}",
        }

    raw = target.read_bytes()[:max_bytes]
    text = raw.decode("utf-8", errors="replace")
    return {
        "path": rel_path,
        "name": target.name,
        "kind": "text",
        "content": text,
        "truncated": target.stat().st_size > max_bytes,
    }


def create_workspace_entry(
    root: Path | str, rel_path: str, is_dir: bool = False, content: str = ""
) -> dict[str, Any]:
    """Create a new file or folder inside ``root``."""
    root_path = Path(root).expanduser().resolve()
    target = _safe_resolve(root_path, rel_path)
    if is_dir:
        target.mkdir(parents=True, exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return {"path": rel_path, "is_dir": is_dir, "ok": True}
