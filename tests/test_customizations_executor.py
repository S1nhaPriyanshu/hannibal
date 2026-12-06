"""Tests for Antigravity-compatible Rules/Skills and External-Planner -> Local-Executor."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hannibal.web.app import create_web_app
from hannibal.web.customizations import CustomizationStore
from hannibal.web.executor import (
    apply_file_edit,
    parse_file_blocks,
    parse_plan_steps,
    parse_shell_blocks,
    preview_file_diff,
)


def test_customization_store_discovery_toggle_and_delete(tmp_path: Path) -> None:
    base_dir = tmp_path / "cfg"
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    (ws_dir / "AGENTS.md").write_text("Always write type hints.", encoding="utf-8")
    (ws_dir / ".agents" / "skills" / "py-test").mkdir(parents=True)
    (ws_dir / ".agents" / "skills" / "py-test" / "SKILL.md").write_text(
        "---\nname: py-test\ndescription: Run pytest\n---\n\nRun pytest -q.",
        encoding="utf-8",
    )

    store = CustomizationStore(base_dir=base_dir)
    g_rule = store.save_item("rule", "clean-code", "Keep functions small.", scope="global")
    assert g_rule.enabled is True

    items = store.discover(workspace_root=str(ws_dir))
    names = {it.name for it in items}
    assert "AGENTS.md" in names
    assert "clean-code" in names
    assert "py-test" in names

    # Skills default to disabled until enabled
    sk = next(it for it in items if it.name == "py-test")
    assert sk.enabled is False
    store.set_enabled(sk.id, "skill", True)

    prompt, r_cnt, s_cnt, est = store.build_system_prompt(
        workspace_root=str(ws_dir),
        implementation_mode=True,
        active_plan="- [ ] Step 1",
    )
    assert r_cnt == 2
    assert s_cnt == 1
    assert est > 0
    assert "Local Implementation Contract" in prompt
    assert "Run pytest -q." in prompt

    with pytest.raises(ValueError):
        store.delete_item(str(ws_dir / "AGENTS.md"), workspace_root=str(ws_dir))

    assert store.delete_item(g_rule.path, workspace_root=str(ws_dir)) is True


def test_executor_plan_blocks_diff_and_apply(tmp_path: Path) -> None:
    plan_md = """
### Step 1: Create helper
Add a greeting helper.
"""
    steps = parse_plan_steps(plan_md)
    assert len(steps) == 1
    assert steps[0]["title"] == "Create helper"
    assert "greeting helper" in steps[0]["body"]

    chk_steps = parse_plan_steps("- [x] Existing setup\n- [ ] Add tests\n")
    assert len(chk_steps) == 2
    assert chk_steps[0]["status"] == "done"
    assert chk_steps[1]["status"] == "pending"

    resp_md = """
Here is the file:
```python src/hello.py
def greet() -> str:
    return "hi"
```

```bash
pytest -q
```
"""
    files = parse_file_blocks(resp_md)
    assert len(files) == 1
    assert files[0]["path"] == "src/hello.py"
    assert 'return "hi"' in files[0]["content"]

    cmds = parse_shell_blocks(resp_md)
    assert cmds == ["pytest -q"]

    diff_new = preview_file_diff(tmp_path, "src/hello.py", files[0]["content"])
    assert diff_new["is_new"] is True
    assert diff_new["added"] == 2

    res = apply_file_edit(tmp_path, "src/hello.py", files[0]["content"])
    assert res["applied"] is True
    assert (tmp_path / "src" / "hello.py").is_file()

    with pytest.raises(ValueError):
        apply_file_edit(tmp_path, "../escape.py", "bad")


def test_web_customizations_and_executor_endpoints(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    app = create_web_app(
        config_path=tmp_path / "config.json",
        customizations_dir=tmp_path / "custom",
    )
    client = TestClient(app)

    preset = client.post(
        "/api/customizations/install-executor-preset",
        json={"scope": "global"},
    )
    assert preset.status_code == 200
    assert preset.json()["name"] == "strict-local-executor"

    listed = client.get("/api/customizations")
    assert listed.status_code == 200
    assert listed.json()["active_rules"] == 1

    parsed = client.post("/api/plan/parse", json={"markdown": "- [ ] Build API\n- [ ] Test"})
    assert parsed.status_code == 200
    assert len(parsed.json()["steps"]) == 2

    applied = client.post(
        "/api/workspace/apply",
        json={"root": str(ws_dir), "rel_path": "app.py", "content": "x = 1\n"},
    )
    assert applied.status_code == 200
    assert (ws_dir / "app.py").read_text(encoding="utf-8") == "x = 1\n"

    diff = client.post(
        "/api/workspace/diff",
        json={"root": str(ws_dir), "rel_path": "app.py", "content": "x = 2\n"},
    )
    assert diff.status_code == 200
    assert "-x = 1" in diff.json()["diff"]
    assert "+x = 2" in diff.json()["diff"]
