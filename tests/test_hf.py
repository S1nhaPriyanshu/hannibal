"""Offline unit tests for model reference parsing and quant grouping."""

from __future__ import annotations

from pathlib import Path

from hannibal.gguf.hf import group_gguf_files, parse_model_ref


def test_parse_model_ref_variants(tmp_path: Path) -> None:
    f = tmp_path / "model.gguf"
    f.write_bytes(b"GGUF")
    r_file = parse_model_ref(str(f))
    assert r_file.kind == "local_file"
    assert r_file.paths == [f]

    (tmp_path / "mmproj-BF16.gguf").write_bytes(b"GGUF")
    r_dir = parse_model_ref(str(tmp_path))
    assert r_dir.kind == "local_dir"
    assert r_dir.paths == [f]

    r_blob = parse_model_ref(
        "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/blob/main/Qwen3-30B-A3B-Q4_K_M.gguf"
    )
    assert r_blob.kind == "hf_url"
    assert (
        r_blob.url
        == "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf"
    )

    r_repo = parse_model_ref("hf://unsloth/Qwen3-30B-A3B-GGUF:UD-Q4_K_XL")
    assert r_repo.kind == "hf_repo"
    assert r_repo.repo_id == "unsloth/Qwen3-30B-A3B-GGUF"
    assert r_repo.quant == "UD-Q4_K_XL"


def test_group_gguf_files_merges_shards_and_separates_mmproj() -> None:
    entries = [
        ("Qwen3-30B-A3B-UD-Q4_K_XL.gguf", 16_000_000_000),
        ("Q4_K_M/model-00001-of-00002.gguf", 9_000_000_000),
        ("Q4_K_M/model-00002-of-00002.gguf", 8_500_000_000),
        ("mmproj-BF16.gguf", 800_000_000),
    ]
    quants, projs = group_gguf_files(entries)
    assert [q.label for q in quants] == ["UD-Q4_K_XL", "Q4_K_M"]
    assert quants[1].shards == 2
    assert quants[1].total_bytes == 17_500_000_000
    assert len(projs) == 1
    assert projs[0].label == "BF16"
