"""Persistent conversation store for Hannibal Studio."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from hannibal.paths import get_data_dir


class ChatRecord(BaseModel):
    """A saved conversation."""

    id: str
    title: str
    model: str = ""
    created_at: float
    updated_at: float
    messages: list[dict[str, Any]] = []


class ChatStore:
    """JSON-backed store for Studio conversations."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (get_data_dir() / "chats.json")

    def _load_raw(self) -> dict[str, dict[str, Any]]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def _save_raw(self, data: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def list_chats(self) -> list[ChatRecord]:
        """Return all saved chats sorted by most recently updated."""
        raw = self._load_raw()
        chats = [ChatRecord.model_validate(v) for v in raw.values()]
        chats.sort(key=lambda c: c.updated_at, reverse=True)
        return chats

    def save_chat(self, chat: ChatRecord) -> ChatRecord:
        """Save or update a conversation."""
        raw = self._load_raw()
        chat.updated_at = time.time()
        raw[chat.id] = chat.model_dump()
        self._save_raw(raw)
        return chat

    def delete_chat(self, chat_id: str) -> bool:
        """Delete a conversation by ID."""
        raw = self._load_raw()
        if chat_id not in raw:
            return False
        del raw[chat_id]
        self._save_raw(raw)
        return True
