"""Unit tests for user-local configuration and ``hannibal config`` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hannibal.cli import main
from hannibal.config import LocalModelEntry, UserConfig, load_user_config, save_user_config


def test_user_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = UserConfig(
        llama_server_path="/opt/llama/llama-server",
        llama_lib_dirs=["/opt/cuda/lib64"],
        model_dirs=["/models"],
        models={
            "q3": LocalModelEntry(alias="q3", path="/models/q3.gguf", mmproj="/models/mm.gguf")
        },
    )
    save_user_config(cfg, path=cfg_path)
    loaded = load_user_config(path=cfg_path)
    assert loaded == cfg


def test_cli_config_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr("hannibal.config.get_user_config_path", lambda: cfg_file)

    assert (
        main(["config", "set-runtime", "/usr/local/bin/llama-server", "--lib-dir", "/opt/cuda"])
        == 0
    )
    assert main(["config", "add-dir", "/tmp/models"]) == 0
    assert main(["config", "add-model", "mymodel", "/tmp/models/m.gguf"]) == 0
    capsys.readouterr()
    assert main(["config", "show", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["llama_server_path"] == "/usr/local/bin/llama-server"
    assert out["llama_lib_dirs"] == ["/opt/cuda"]
    assert "mymodel" in out["models"]

    assert main(["config", "remove-model", "mymodel"]) == 0
    assert load_user_config(cfg_file).models == {}
