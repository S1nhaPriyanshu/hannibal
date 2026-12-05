"""Unit tests for universal reasoning-token parser."""

from __future__ import annotations

from hannibal.proxy.reasoning import (
    ReasoningStreamParser,
    normalize_chat_response,
    split_reasoning,
)


def test_split_reasoning_think_and_channel() -> None:
    clean, r1 = split_reasoning("<think>step 1\nstep 2</think>\nFinal answer.")
    assert clean == "Final answer."
    assert r1 == "step 1\nstep 2"

    clean2, r2 = split_reasoning("<|channel>thought\ninternal<channel|>Hello!")
    assert clean2 == "Hello!"
    assert r2 == "internal"

    clean3, r3 = split_reasoning("Plain response")
    assert clean3 == "Plain response"
    assert r3 is None


def test_normalize_chat_response_preserves_timings() -> None:
    payload = {
        "choices": [{"message": {"role": "assistant", "content": "<think>hmm</think>42"}}],
        "timings": {"predicted_per_second": 31.4},
    }
    out = normalize_chat_response(payload)
    assert out["choices"][0]["message"]["content"] == "42"
    assert out["choices"][0]["message"]["reasoning_content"] == "hmm"
    assert out["timings"]["predicted_per_second"] == 31.4


def test_reasoning_stream_parser() -> None:
    p = ReasoningStreamParser()
    assert p.feed("<think>plan") == (None, "plan")
    assert p.feed("ning</think>Hi") == ("Hi", "ning")
    assert p.feed("!") == ("!", None)
