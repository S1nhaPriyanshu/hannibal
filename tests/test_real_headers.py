"""Offline tests against real-model GGUF header fixtures."""

from __future__ import annotations

from pathlib import Path

from hannibal.gguf.geometry import build_geometry
from hannibal.gguf.kv import kv_cache_bytes
from hannibal.gguf.reader import header_from_json

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "real_headers"


def test_real_header_gemma4() -> None:
    hdr = header_from_json((FIXTURES_DIR / "gemma4.json").read_text(encoding="utf-8"))
    geom = build_geometry(hdr)
    assert geom.arch == "gemma4"
    assert geom.is_moe is True
    assert geom.n_layers == 30
    assert geom.n_expert == 128
    assert geom.n_expert_used == 8
    assert any(layer.k_eq_v for layer in geom.layers)
    kv = kv_cache_bytes(geom, ctx=32768, cache_type_k="f16", cache_type_v="f16")
    assert kv.total_bytes == 620 * 1024 * 1024


def test_real_header_qwen3moe() -> None:
    hdr = header_from_json((FIXTURES_DIR / "qwen3moe.json").read_text(encoding="utf-8"))
    geom = build_geometry(hdr)
    assert geom.arch == "qwen3moe"
    assert geom.is_moe is True
    assert geom.n_layers == 48
    assert geom.n_expert == 128
    assert geom.n_expert_used == 8
    kv = kv_cache_bytes(geom, ctx=32768, cache_type_k="f16", cache_type_v="f16")
    assert kv.total_bytes == 3 * 1024 * 1024 * 1024


def test_real_header_gpt_oss() -> None:
    hdr = header_from_json((FIXTURES_DIR / "gpt-oss.json").read_text(encoding="utf-8"))
    geom = build_geometry(hdr)
    assert geom.arch == "gpt-oss"
    assert geom.is_moe is True
    assert geom.n_layers == 24
    assert geom.n_expert == 32
    assert geom.n_expert_used == 4
    assert sum(1 for layer in geom.layers if layer.kind == "attn_swa") == 12
    kv = kv_cache_bytes(geom, ctx=32768, cache_type_k="f16", cache_type_v="f16")
    assert kv.total_bytes == 783 * 1024 * 1024


def test_real_header_deepseek2() -> None:
    hdr = header_from_json((FIXTURES_DIR / "deepseek2.json").read_text(encoding="utf-8"))
    geom = build_geometry(hdr)
    assert geom.arch == "deepseek2"
    assert geom.is_moe is True
    assert geom.n_layers == 27
    assert geom.n_expert == 64
    assert geom.n_expert_used == 6
    assert geom.n_expert_shared == 2


def test_real_header_deepseek2_mla() -> None:
    hdr = header_from_json((FIXTURES_DIR / "deepseek2_mla.json").read_text(encoding="utf-8"))
    geom = build_geometry(hdr)
    assert geom.arch == "deepseek2"
    assert geom.is_moe is True
    assert geom.n_layers == 27
    assert all(layer.kind == "attn_mla" for layer in geom.layers)
    kv = kv_cache_bytes(geom, ctx=32768, cache_type_k="f16", cache_type_v="f16")
    assert kv.per_token_bytes_full == 31104
    assert kv.total_bytes == 972 * 1024 * 1024


def test_real_header_qwen3next() -> None:
    hdr = header_from_json((FIXTURES_DIR / "qwen3next.json").read_text(encoding="utf-8"))
    geom = build_geometry(hdr)
    assert geom.arch == "qwen3next"
    assert geom.is_moe is True
    assert geom.n_layers == 48
    assert geom.n_expert == 512
    assert geom.n_expert_used == 10
    assert any(layer.kind == "recurrent" for layer in geom.layers)
    kv = kv_cache_bytes(geom, ctx=32768, cache_type_k="f16", cache_type_v="f16")
    assert kv.recurrent_state_bytes > 0
