"""Unit tests for Hannibal Studio workspace, chat store, and API endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hannibal.web import create_web_app
from hannibal.web.chats import ChatRecord, ChatStore
from hannibal.web.workspace import create_workspace_entry, list_workspace_tree, read_workspace_file


def test_workspace_tree_read_create_and_traversal_guard(tmp_path: Path) -> None:
    create_workspace_entry(tmp_path, "src/hello.py", is_dir=False, content="print('hi')\n")
    create_workspace_entry(tmp_path, "docs", is_dir=True)

    tree = list_workspace_tree(tmp_path)
    names = {n["name"] for n in tree}
    assert {"src", "docs"} <= names

    read_res = read_workspace_file(tmp_path, "src/hello.py")
    assert read_res["kind"] == "text"
    assert "print('hi')" in read_res["content"]

    with pytest.raises(ValueError, match="escapes"):
        read_workspace_file(tmp_path, "../outside.txt")


def test_chat_store_roundtrip(tmp_path: Path) -> None:
    store = ChatStore(path=tmp_path / "chats.json")
    rec = ChatRecord(
        id="c1",
        title="Test Chat",
        model="qwen",
        created_at=1.0,
        updated_at=1.0,
        messages=[{"role": "user", "content": "hello"}],
    )
    store.save_chat(rec)
    listed = store.list_chats()
    assert len(listed) == 1
    assert listed[0].title == "Test Chat"
    assert store.delete_chat("c1") is True
    assert store.list_chats() == []


def test_studio_api_endpoints(tmp_path: Path) -> None:
    (tmp_path / "note.md").write_text("# Note\n", encoding="utf-8")
    app = create_web_app()
    with TestClient(app) as tc:
        r_tree = tc.post("/api/workspace/tree", json={"path": str(tmp_path)})
        assert r_tree.status_code == 200
        assert r_tree.json()["tree"][0]["name"] == "note.md"

        r_read = tc.post(
            "/api/workspace/read",
            json={"root": str(tmp_path), "rel_path": "note.md"},
        )
        assert r_read.status_code == 200
        assert "# Note" in r_read.json()["content"]

        assert tc.get("/api/logs?tail=10").status_code == 200
        assert tc.get("/api/chats").status_code == 200

        # No llama-server running -> 400
        r_chat = tc.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r_chat.status_code == 400
