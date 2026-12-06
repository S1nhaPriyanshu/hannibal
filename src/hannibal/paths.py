"""Platform-aware cache, data, and configuration directories for Hannibal."""

from __future__ import annotations

from pathlib import Path

from platformdirs import user_cache_dir, user_config_dir, user_data_dir

APP_NAME = "hannibal"


def get_cache_dir() -> Path:
    """Return the user cache directory, creating it if needed."""
    path = Path(user_cache_dir(APP_NAME))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_data_dir() -> Path:
    """Return the user data directory, creating it if needed."""
    path = Path(user_data_dir(APP_NAME))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_config_dir() -> Path:
    """Return the user config directory, creating it if needed."""
    path = Path(user_config_dir(APP_NAME))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_headers_cache_dir() -> Path:
    """Return the directory for cached remote GGUF headers."""
    path = get_cache_dir() / "headers"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_runtime_dir() -> Path:
    """Return the directory where downloaded llama.cpp runtimes are stored."""
    path = get_data_dir() / "runtime"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_dir() -> Path:
    """Return the directory where downloaded GGUF models are stored."""
    path = get_data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path
