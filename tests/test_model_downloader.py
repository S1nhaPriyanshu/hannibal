"""Tests for Hugging Face GGUF model downloader and local model web endpoints."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from hannibal.config import load_user_config
from hannibal.gguf.downloader import ModelDownloadManager
from hannibal.web.app import create_web_app


def _wait_for_job(mgr: ModelDownloadManager, job_id: str, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = mgr.get_job(job_id)
        if job is not None and job.status in ("done", "error", "cancelled"):
            return job
        time.sleep(0.02)
    return mgr.get_job(job_id)


def test_single_file_download_and_register(tmp_path: Path) -> None:
    payload = b"GGUF" + b"\x00" * 1020

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=payload,
            headers={"Content-Length": str(len(payload))},
        )

    transport = httpx.MockTransport(handler)
    cfg_path = tmp_path / "config.json"
    mgr = ModelDownloadManager(
        models_dir=tmp_path / "models",
        config_path=cfg_path,
        client_factory=lambda: httpx.Client(transport=transport),
    )

    job = mgr.start_download(
        repo_id="org/demo-moe-gguf",
        quant="Q4_K_M",
        files=["demo-Q4_K_M.gguf"],
        total_bytes=len(payload),
    )
    done = _wait_for_job(mgr, job.job_id)
    assert done is not None
    assert done.status == "done"
    assert done.pct == 100.0
    assert done.saved_path is not None
    assert Path(done.saved_path).read_bytes() == payload

    cfg = load_user_config(cfg_path)
    assert done.alias in cfg.models
    assert cfg.models[done.alias].path == done.saved_path


def test_multishard_with_mmproj_and_resume(tmp_path: Path) -> None:
    shard1 = b"SHARD1" * 100
    shard2 = b"SHARD2" * 100
    mmproj = b"MMPROJ" * 50

    def handler(request: httpx.Request) -> httpx.Response:
        url_s = str(request.url)
        if url_s.endswith("00001-of-00002.gguf"):
            rng = request.headers.get("Range")
            if rng == "bytes=100-":
                return httpx.Response(
                    206,
                    content=shard1[100:],
                    headers={"Content-Length": str(len(shard1) - 100)},
                )
            return httpx.Response(200, content=shard1, headers={"Content-Length": str(len(shard1))})
        if url_s.endswith("00002-of-00002.gguf"):
            return httpx.Response(200, content=shard2, headers={"Content-Length": str(len(shard2))})
        return httpx.Response(200, content=mmproj, headers={"Content-Length": str(len(mmproj))})

    transport = httpx.MockTransport(handler)
    models_dir = tmp_path / "models"
    part_dir = models_dir / "org_vision-moe" / "Q3_K_M"
    part_dir.mkdir(parents=True)
    (part_dir / "model-00001-of-00002.gguf.part").write_bytes(shard1[:100])

    cfg_path = tmp_path / "config.json"
    mgr = ModelDownloadManager(
        models_dir=models_dir,
        config_path=cfg_path,
        client_factory=lambda: httpx.Client(transport=transport),
    )

    job = mgr.start_download(
        repo_id="org/vision-moe",
        quant="Q3_K_M",
        files=["model-00002-of-00002.gguf", "model-00001-of-00002.gguf"],
        mmproj_file="mmproj-f16.gguf",
    )
    done = _wait_for_job(mgr, job.job_id)
    assert done is not None
    assert done.status == "done"
    assert done.saved_path is not None
    assert done.saved_path.endswith("model-00001-of-00002.gguf")
    assert Path(done.saved_path).read_bytes() == shard1
    assert done.saved_mmproj is not None
    assert Path(done.saved_mmproj).read_bytes() == mmproj

    cfg = load_user_config(cfg_path)
    assert cfg.models[done.alias].mmproj == done.saved_mmproj


def test_cancel_download(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 1024, headers={"Content-Length": "1024"})

    transport = httpx.MockTransport(handler)
    mgr = ModelDownloadManager(
        models_dir=tmp_path / "models",
        config_path=tmp_path / "config.json",
        client_factory=lambda: httpx.Client(transport=transport),
    )
    job = mgr.start_download(
        repo_id="org/cancel-test",
        quant="Q4_K_M",
        files=["cancel.gguf"],
    )
    # Cancel immediately or verify terminal state is clean.
    mgr.cancel_job(job.job_id)
    final = _wait_for_job(mgr, job.job_id)
    assert final is not None
    assert final.status in ("cancelled", "done")


def test_web_local_models_and_open_url_validation(tmp_path: Path) -> None:
    model_dir = tmp_path / "ggufs"
    model_dir.mkdir()
    gguf = model_dir / "my-model.gguf"
    mmproj = model_dir / "mmproj-f16.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 16)
    mmproj.write_bytes(b"GGUF" + b"\x00" * 16)

    cfg_path = tmp_path / "config.json"
    app = create_web_app(config_path=cfg_path)
    client = TestClient(app)

    add_res = client.post(
        "/api/local-models/add",
        json={"path": str(gguf), "alias": "demo-local"},
    )
    assert add_res.status_code == 200
    data = add_res.json()
    assert data["alias"] == "demo-local"
    assert data["mmproj"] == str(mmproj)

    list_res = client.get("/api/local-models")
    assert list_res.status_code == 200
    aliases = [m["alias"] for m in list_res.json()["models"]]
    assert "demo-local" in aliases

    del_res = client.delete("/api/local-models/demo-local")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    bad_url = client.post("/api/open-url", json={"url": "javascript:alert(1)"})
    assert bad_url.status_code == 400
    bad_file = client.post("/api/open-url", json={"url": "file:///etc/passwd"})
    assert bad_file.status_code == 400
