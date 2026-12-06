"""Antigravity-compatible Rules and Skills discovery, persistence, and prompt builder."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from hannibal.paths import get_config_dir

MAX_RULE_BYTES = 24_000
STRICT_EXECUTOR_RULE_NAME = "strict-local-executor"
STRICT_EXECUTOR_RULE_CONTENT = """# Strict Local Executor Contract

You are a local implementation engine executing an architectural plan created by a larger planner.
Follow these rules strictly:
1. Execute ONLY the requested step(s); do not re-architect or invent unrelated changes.
2. Output complete updated files inside fenced code blocks tagged with their relative path:
   ```python src/example.py
   # full updated file content
   ```
3. Output any verification or test commands inside ```bash fenced blocks.
4. Keep explanations brief and concrete.
"""


class CustomizationItem(BaseModel):
    """A discovered or user-created Rule or Skill."""

    id: str
    kind: Literal["rule", "skill"]
    name: str
    slug: str
    scope: Literal["global", "workspace"]
    path: str
    description: str = ""
    content: str
    enabled: bool = True
    editable: bool = True
    estimated_tokens: int = 0


def _safe_slug(name: str) -> str:
    """Convert a rule or skill name into a safe lowercase slug."""
    slug = re.sub(r"[^a-z0-9_-]+", "-", name.strip().lower()).strip("-_")
    return slug or "custom"


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Extract simple ``key: value`` YAML frontmatter from leading ``---`` block."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return {}, text
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip().lower()
        val = v.strip().strip('"').strip("'")
        if key in ("name", "description", "summary") and val:
            meta[key] = val
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


def _truncate_bytes(text: str, max_bytes: int = MAX_RULE_BYTES) -> str:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text
    out_lines: list[str] = []
    used = 0
    for line in text.splitlines(keepends=True):
        lb = len(line.encode("utf-8", errors="replace"))
        if used + lb > max_bytes:
            break
        out_lines.append(line)
        used += lb
    return "".join(out_lines) + "\n\n[Truncated at 24 KB limit]"


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text.strip() else 0


class CustomizationStore:
    """Manages global and workspace Rules (always-on) and Skills (on-demand)."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self._base_dir = (base_dir or get_config_dir()).expanduser()
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._state_path = self._base_dir / "customizations_state.json"

    def _load_state(self) -> dict[str, list[str]]:
        if not self._state_path.is_file():
            return {"disabled_rules": [], "enabled_skills": []}
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            return {
                "disabled_rules": list(data.get("disabled_rules", [])),
                "enabled_skills": list(data.get("enabled_skills", [])),
            }
        except Exception:  # noqa: BLE001
            return {"disabled_rules": [], "enabled_skills": []}

    def _save_state(self, state: dict[str, list[str]]) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def _make_id(self, scope: str, kind: str, resolved_path: Path) -> str:
        digest = hashlib.sha1(str(resolved_path).encode("utf-8")).hexdigest()[:8]
        return f"{scope}:{kind}:{digest}"

    def discover(self, workspace_root: str | None = None) -> list[CustomizationItem]:
        """Discover and deduplicate global and workspace Rules and Skills."""
        state = self._load_state()
        disabled_rules = set(state["disabled_rules"])
        enabled_skills = set(state["enabled_skills"])

        seen_paths: set[Path] = set()
        items: list[CustomizationItem] = []

        def _add_file(
            path: Path,
            kind: Literal["rule", "skill"],
            scope: Literal["global", "workspace"],
            default_name: str,
        ) -> None:
            try:
                res = path.resolve()
                if not res.is_file() or res in seen_paths:
                    return
                raw_text = res.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return
            seen_paths.add(res)
            meta, body = _parse_frontmatter(raw_text)
            trimmed = _truncate_bytes(body if kind == "skill" else raw_text)
            item_id = self._make_id(scope, kind, res)
            name = meta.get("name") or default_name
            desc = meta.get("description") or meta.get("summary") or ""
            enabled = (
                (item_id not in disabled_rules)
                if kind == "rule"
                else (item_id in enabled_skills)
            )
            items.append(
                CustomizationItem(
                    id=item_id,
                    kind=kind,
                    name=name,
                    slug=_safe_slug(name),
                    scope=scope,
                    path=str(res),
                    description=desc,
                    content=trimmed,
                    enabled=enabled,
                    editable=True,
                    estimated_tokens=_estimate_tokens(trimmed),
                )
            )

        if workspace_root:
            ws = Path(workspace_root).expanduser()
            if ws.is_dir():
                for fname in ("AGENTS.md", "CLAUDE.md", "GEMINI.md"):
                    _add_file(ws / fname, "rule", "workspace", fname)
                for rdir in (ws / ".agents" / "rules", ws / ".hannibal" / "rules"):
                    if rdir.is_dir():
                        for f in sorted(rdir.glob("*.md")):
                            _add_file(f, "rule", "workspace", f.stem)
                for sdir in (ws / ".agents" / "skills", ws / ".hannibal" / "skills"):
                    if sdir.is_dir():
                        for sk in sorted(sdir.glob("*/SKILL.md")):
                            _add_file(sk, "skill", "workspace", sk.parent.name)

        g_rules = self._base_dir / "rules"
        if g_rules.is_dir():
            for f in sorted(g_rules.glob("*.md")):
                _add_file(f, "rule", "global", f.stem)

        g_skills = self._base_dir / "skills"
        if g_skills.is_dir():
            for sk in sorted(g_skills.glob("*/SKILL.md")):
                _add_file(sk, "skill", "global", sk.parent.name)

        return items

    def save_item(
        self,
        kind: Literal["rule", "skill"],
        name: str,
        content: str,
        description: str = "",
        scope: Literal["global", "workspace"] = "global",
        workspace_root: str | None = None,
    ) -> CustomizationItem:
        """Create or update a Rule or Skill on disk and enable it."""
        slug = _safe_slug(name)
        if scope == "workspace":
            if not workspace_root or not Path(workspace_root).expanduser().is_dir():
                raise ValueError("A valid workspace folder is required for workspace-scoped items.")
            root = Path(workspace_root).expanduser().resolve() / ".agents"
        else:
            root = self._base_dir

        if kind == "rule":
            target_dir = root / "rules"
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / f"{slug}.md"
            target.write_text(content, encoding="utf-8")
        else:
            target_dir = root / "skills" / slug
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / "SKILL.md"
            desc_line = description.strip() or f"Skill for {name.strip()}"
            full = f"---\nname: {slug}\ndescription: {desc_line}\n---\n\n{content.lstrip()}"
            target.write_text(full, encoding="utf-8")

        item_id = self._make_id(scope, kind, target.resolve())
        self.set_enabled(item_id, kind, True)
        for item in self.discover(workspace_root=workspace_root):
            if item.id == item_id:
                return item
        raise RuntimeError("Saved customization could not be reloaded.")

    def set_enabled(self, item_id: str, kind: Literal["rule", "skill"], enabled: bool) -> None:
        """Persist the enabled/disabled state of a Rule or Skill."""
        state = self._load_state()
        disabled_rules = set(state["disabled_rules"])
        enabled_skills = set(state["enabled_skills"])
        if kind == "rule":
            if enabled:
                disabled_rules.discard(item_id)
            else:
                disabled_rules.add(item_id)
        else:
            if enabled:
                enabled_skills.add(item_id)
            else:
                enabled_skills.discard(item_id)
        self._save_state(
            {
                "disabled_rules": sorted(disabled_rules),
                "enabled_skills": sorted(enabled_skills),
            }
        )

    def delete_item(self, item_path: str, workspace_root: str | None = None) -> bool:
        """Safely delete a Rule or Skill file inside managed customization directories."""
        target = Path(item_path).expanduser().resolve()
        allowed_roots = [
            (self._base_dir / "rules").resolve(),
            (self._base_dir / "skills").resolve(),
        ]
        if workspace_root:
            ws = Path(workspace_root).expanduser().resolve()
            allowed_roots.extend(
                [
                    (ws / ".agents" / "rules").resolve(),
                    (ws / ".agents" / "skills").resolve(),
                    (ws / ".hannibal" / "rules").resolve(),
                    (ws / ".hannibal" / "skills").resolve(),
                ]
            )

        if not any(root in target.parents for root in allowed_roots):
            raise ValueError(
                f"Refusing to delete file outside customization directories: {item_path}"
            )

        if not target.is_file():
            return False
        parent = target.parent
        target.unlink()
        if target.name == "SKILL.md" and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
        return True

    def build_system_prompt(
        self,
        workspace_root: str | None = None,
        implementation_mode: bool = False,
        active_plan: str | None = None,
    ) -> tuple[str, int, int, int]:
        """Build combined system prompt from active Rules, Skills, and Implementation Contract."""
        items = self.discover(workspace_root=workspace_root)
        active_rules = [it for it in items if it.kind == "rule" and it.enabled]
        active_skills = [it for it in items if it.kind == "skill" and it.enabled]

        parts: list[str] = []
        for r in active_rules:
            parts.append(f"## Rule: {r.name} ({r.scope})\n{r.content.strip()}")
        for s in active_skills:
            parts.append(f"## Skill: {s.name} ({s.scope})\n{s.content.strip()}")

        if implementation_mode:
            contract = (
                "## Local Implementation Contract\n"
                "You are executing an approved plan locally. Implement only what is asked.\n"
                "Whenever you create or modify a file, output the COMPLETE updated file inside a "
                "fenced code block tagged with its workspace-relative path, e.g.:\n"
                "```python src/module.py\n...\n```\n"
                "Include verification commands in ```bash blocks."
            )
            if active_plan and active_plan.strip():
                contract += f"\n\n### Active Plan\n{active_plan.strip()[:6000]}"
            parts.append(contract)

        prompt = "\n\n".join(parts).strip()
        return prompt, len(active_rules), len(active_skills), _estimate_tokens(prompt)
