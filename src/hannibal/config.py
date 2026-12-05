"""User-local configuration stored outside the repository in ``~/.config/hannibal/config.json``."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from hannibal.paths import get_config_dir


class LocalModelEntry(BaseModel):
    """A user-registered local GGUF model and optional multimodal projector."""

    alias: str
    path: str
    mmproj: str | None = None


class UserConfig(BaseModel):
    """Per-user local runtime and model configuration."""

    llama_server_path: str | None = None
    llama_lib_dirs: list[str] = []
    model_dirs: list[str] = []
    models: dict[str, LocalModelEntry] = {}


def get_user_config_path() -> Path:
    """Return the default ``config.json`` path."""
    return get_config_dir() / "config.json"


def load_user_config(path: Path | None = None) -> UserConfig:
    """Load ``UserConfig`` from disk, returning defaults if absent or invalid."""
    cfg_path = path or get_user_config_path()
    if not cfg_path.is_file():
        return UserConfig()
    try:
        return UserConfig.model_validate_json(cfg_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return UserConfig()


def save_user_config(cfg: UserConfig, path: Path | None = None) -> Path:
    """Persist ``UserConfig`` to disk and return the written path."""
    cfg_path = path or get_user_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(cfg.model_dump(), indent=2),
        encoding="utf-8",
    )
    return cfg_path
