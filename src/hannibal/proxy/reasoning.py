"""Universal reasoning-token parser for ``<think>`` and ``<|channel>thought``."""

from __future__ import annotations

import re
from typing import Any

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CHANNEL_THOUGHT_RE = re.compile(r"<\|channel>thought\s*(.*?)<channel\|>", re.DOTALL)
_THOUGHT_TAG_RE = re.compile(r"<\|thought\|>(.*?)</\|thought\|>", re.DOTALL)


def split_reasoning(text: str) -> tuple[str, str | None]:
    """Extract reasoning blocks from ``text`` and return ``(clean_content, reasoning)``."""
    reasons: list[str] = []
    cleaned = text

    for pattern in (_THINK_RE, _CHANNEL_THOUGHT_RE, _THOUGHT_TAG_RE):
        matches = pattern.findall(cleaned)
        if matches:
            reasons.extend(m.strip() for m in matches if m.strip())
            cleaned = pattern.sub("", cleaned)

    cleaned = cleaned.strip()
    reasoning = "\n\n".join(reasons) if reasons else None
    return cleaned, reasoning


def normalize_chat_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize OpenAI chat completion choices by separating reasoning tokens."""
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return payload

    for choice in choices:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str) and not msg.get("reasoning_content"):
            clean, reasoning = split_reasoning(content)
            if reasoning is not None:
                msg["content"] = clean
                msg["reasoning_content"] = reasoning
    return payload


class ReasoningStreamParser:
    """Stateful SSE delta parser routing ``<think>...</think>`` into ``reasoning_content``."""

    def __init__(self) -> None:
        self._in_think = False

    def feed(self, text: str) -> tuple[str | None, str | None]:
        """Process one delta string and return ``(content_delta, reasoning_delta)``."""
        if not text:
            return None, None

        content_parts: list[str] = []
        reason_parts: list[str] = []
        pos = 0

        while pos < len(text):
            if not self._in_think:
                idx = text.find("<think>", pos)
                if idx == -1:
                    content_parts.append(text[pos:])
                    break
                if idx > pos:
                    content_parts.append(text[pos:idx])
                self._in_think = True
                pos = idx + len("<think>")
            else:
                idx = text.find("</think>", pos)
                if idx == -1:
                    reason_parts.append(text[pos:])
                    break
                if idx > pos:
                    reason_parts.append(text[pos:idx])
                self._in_think = False
                pos = idx + len("</think>")

        c_out = "".join(content_parts) or None
        r_out = "".join(reason_parts) or None
        return c_out, r_out
