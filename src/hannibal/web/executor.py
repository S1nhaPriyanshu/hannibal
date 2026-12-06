"""Plan parser, fenced file-block extractor, diff previewer, and safe workspace applier."""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from hannibal.web.workspace import _safe_resolve, list_workspace_tree

_CHECKLIST_RE = re.compile(r"^\s*[-*]\s+\[( |x|X)\]\s+(.+)$")
_STEP_HEAD_RE = re.compile(
    r"^\s{0,3}#{1,4}\s+(?:Step\s+\d+[:.\-\s]*|\d+[.)]\s+)(.+)$", re.IGNORECASE
)
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_FENCE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
_FILE_MARKER_RE = re.compile(
    r"^\s*(?:#|//|--|<!--)\s*file:\s*([^\s>]+)(?:\s*-->)?\s*$",
    re.IGNORECASE,
)

_SHELL_LANGS = {"bash", "sh", "shell", "zsh", "console"}


def parse_plan_steps(markdown_text: str) -> list[dict[str, Any]]:
    """Parse checklists, step headings, or numbered lists into executable steps."""
    steps: list[dict[str, Any]] = []
    lines = markdown_text.splitlines()
    idx = 0

    while idx < len(lines):
        line = lines[idx]
        m_chk = _CHECKLIST_RE.match(line)
        if m_chk:
            done = m_chk.group(1).lower() == "x"
            steps.append(
                {
                    "id": f"step-{len(steps) + 1}",
                    "title": m_chk.group(2).strip(),
                    "body": "",
                    "status": "done" if done else "pending",
                }
            )
            idx += 1
            continue

        m_head = _STEP_HEAD_RE.match(line)
        if m_head:
            title = m_head.group(1).strip()
            body_lines: list[str] = []
            idx += 1
            while idx < len(lines) and not _STEP_HEAD_RE.match(lines[idx]):
                if lines[idx].lstrip().startswith("#"):
                    break
                body_lines.append(lines[idx])
                idx += 1
            steps.append(
                {
                    "id": f"step-{len(steps) + 1}",
                    "title": title,
                    "body": "\n".join(body_lines).strip(),
                    "status": "pending",
                }
            )
            continue

        m_num = _NUMBERED_RE.match(line)
        if m_num:
            steps.append(
                {
                    "id": f"step-{len(steps) + 1}",
                    "title": m_num.group(1).strip(),
                    "body": "",
                    "status": "pending",
                }
            )
        idx += 1

    return steps


def parse_file_blocks(markdown_text: str) -> list[dict[str, str]]:
    """Extract fenced code blocks that specify a target workspace file path."""
    results: list[dict[str, str]] = []
    for match in _FENCE_RE.finditer(markdown_text):
        info = match.group(1).strip()
        body = match.group(2)
        lang = ""
        rel_path = ""

        if info:
            if ":" in info and not info.startswith(("http:", "https:")):
                lang_part, path_part = info.split(":", 1)
                lang = lang_part.strip()
                rel_path = path_part.strip()
            else:
                tokens = info.split()
                if len(tokens) >= 2:
                    lang, rel_path = tokens[0].strip(), tokens[1].strip()
                elif len(tokens) == 1:
                    tok = tokens[0].strip()
                    if "/" in tok or "." in tok:
                        rel_path = tok
                    else:
                        lang = tok

        if not rel_path:
            body_lines = body.splitlines()
            if body_lines:
                m_file = _FILE_MARKER_RE.match(body_lines[0])
                if m_file:
                    rel_path = m_file.group(1).strip()
                    body = "\n".join(body_lines[1:])

        if not rel_path:
            continue
        if lang.lower() in _SHELL_LANGS and "/" not in rel_path and "." not in rel_path:
            continue

        results.append(
            {
                "path": rel_path.lstrip("./"),
                "language": lang or "text",
                "content": body.rstrip("\n") + "\n",
            }
        )
    return results


def parse_shell_blocks(markdown_text: str) -> list[str]:
    """Extract runnable shell commands from ``bash``/``sh`` fenced blocks."""
    commands: list[str] = []
    for match in _FENCE_RE.finditer(markdown_text):
        info = match.group(1).strip().lower()
        lang = info.split()[0] if info else ""
        if lang in _SHELL_LANGS and "/" not in info:
            cmd = match.group(2).strip()
            if cmd:
                commands.append(cmd)
    return commands


def preview_file_diff(root: Path | str, rel_path: str, new_content: str) -> dict[str, Any]:
    """Compute a unified diff between the existing workspace file and ``new_content``."""
    root_path = Path(root).expanduser().resolve()
    target = _safe_resolve(root_path, rel_path)
    is_new = not target.is_file()
    old_lines = (
        target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        if not is_new
        else []
    )
    new_lines = new_content.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel_path}" if not is_new else "/dev/null",
            tofile=f"b/{rel_path}",
        )
    )
    added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
    return {
        "path": rel_path,
        "is_new": is_new,
        "added": added,
        "removed": removed,
        "diff": "".join(diff_lines),
    }


def apply_file_edit(root: Path | str, rel_path: str, new_content: str) -> dict[str, Any]:
    """Safely write ``new_content`` to ``rel_path`` inside ``root``."""
    root_path = Path(root).expanduser().resolve()
    target = _safe_resolve(root_path, rel_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(new_content, encoding="utf-8")
    return {
        "path": rel_path,
        "applied": True,
        "bytes": len(new_content.encode("utf-8")),
    }


def build_planner_handoff(
    workspace_root: str | None,
    plan_text: str,
    steps: list[dict[str, Any]],
    terminal_output: str,
    rules_summary: list[str],
) -> str:
    """Build a concise Markdown context packet for external planners (Claude/Gemini)."""
    lines: list[str] = ["# Hannibal -> External Planner Handoff", ""]
    if workspace_root:
        lines.append(f"**Workspace:** `{workspace_root}`")
        try:
            tree = list_workspace_tree(workspace_root, max_depth=2)
            names = [f"{n['name']}/" if n["is_dir"] else n["name"] for n in tree[:40]]
            if names:
                lines.append(f"**Top-Level Files:** {', '.join(names)}")
        except Exception:  # noqa: BLE001
            pass
    if rules_summary:
        lines.append(f"**Active Rules:** {', '.join(rules_summary)}")
    lines.append("")

    if steps:
        lines.append("## Plan Progress")
        for st in steps:
            mark = "x" if st.get("status") == "done" else " "
            lines.append(f"- [{mark}] {st.get('title', '')}")
        lines.append("")
    elif plan_text.strip():
        lines.append("## Current Plan")
        lines.append(plan_text.strip()[:3000])
        lines.append("")

    if terminal_output.strip():
        lines.append("## Recent Terminal Output")
        lines.append("```text")
        lines.append(terminal_output.strip()[-2500:])
        lines.append("```")
        lines.append("")

    lines.append("Please review progress/errors and provide the next updated steps.")
    return "\n".join(lines)
