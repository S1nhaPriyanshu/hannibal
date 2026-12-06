"""Background Hugging Face GGUF model downloader with resume and auto-registration."""

from __future__ import annotations

import re
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel

from hannibal.config import LocalModelEntry, load_user_config, save_user_config
from hannibal.gguf.hf import resolve_url
from hannibal.paths import get_models_dir


def _safe_slug(text: str) -> str:
    """Convert a repo or quant identifier into a safe filesystem directory name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "model"


class DownloadJob(BaseModel):
    """State and progress of a background GGUF model download."""

    job_id: str
    repo_id: str
    quant: str
    files: list[str]
    mmproj_file: str | None = None
    dest_dir: str
    saved_path: str | None = None
    saved_mmproj: str | None = None
    alias: str | None = None
    bytes_downloaded: int = 0
    total_bytes: int = 0
    pct: float = 0.0
    status: Literal["queued", "downloading", "done", "error", "cancelled"] = "queued"
    error: str | None = None


class ModelDownloadManager:
    """Thread-safe manager for downloading Hugging Face GGUF models."""

    def __init__(
        self,
        models_dir: Path | None = None,
        config_path: Path | None = None,
        client_factory: Callable[[], httpx.Client] | None = None,
    ) -> None:
        self._models_dir = models_dir or get_models_dir()
        self._config_path = config_path
        self._client_factory = client_factory or (
            lambda: httpx.Client(follow_redirects=True, timeout=120.0)
        )
        self._lock = threading.Lock()
        self._jobs: dict[str, DownloadJob] = {}
        self._cancels: dict[str, threading.Event] = {}

    def start_download(
        self,
        repo_id: str,
        quant: str,
        files: list[str],
        total_bytes: int = 0,
        revision: str = "main",
        mmproj_file: str | None = None,
        alias: str | None = None,
    ) -> DownloadJob:
        """Queue and start a background download for a GGUF quant (and optional mmproj)."""
        if not files:
            raise ValueError("At least one GGUF file is required to start a download.")

        job_id = uuid.uuid4().hex[:10]
        dest_dir = self._models_dir / _safe_slug(repo_id) / _safe_slug(quant)
        dest_dir.mkdir(parents=True, exist_ok=True)

        job = DownloadJob(
            job_id=job_id,
            repo_id=repo_id,
            quant=quant,
            files=sorted(files),
            mmproj_file=mmproj_file,
            dest_dir=str(dest_dir),
            alias=alias,
            total_bytes=max(0, int(total_bytes)),
            status="queued",
        )
        cancel_evt = threading.Event()
        with self._lock:
            self._jobs[job_id] = job
            self._cancels[job_id] = cancel_evt

        t = threading.Thread(
            target=self._run_job,
            args=(job_id, revision),
            daemon=True,
        )
        t.start()
        return job.model_copy()

    def list_jobs(self) -> list[DownloadJob]:
        """Return snapshots of all tracked download jobs (newest last)."""
        with self._lock:
            return [j.model_copy() for j in self._jobs.values()]

    def get_job(self, job_id: str) -> DownloadJob | None:
        """Return a snapshot of ``job_id`` if it exists."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy() if job is not None else None

    def cancel_job(self, job_id: str) -> bool:
        """Signal an active download job to cancel."""
        with self._lock:
            evt = self._cancels.get(job_id)
            job = self._jobs.get(job_id)
            if evt is None or job is None:
                return False
            if job.status in ("done", "error", "cancelled"):
                return False
            evt.set()
            job.status = "cancelled"
            return True

    def _update_progress(
        self,
        job_id: str,
        downloaded: int,
        total_bytes: int | None = None,
    ) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.bytes_downloaded = downloaded
            if total_bytes is not None and total_bytes > job.total_bytes:
                job.total_bytes = total_bytes
            if job.total_bytes > 0:
                job.pct = round(min(100.0, (downloaded / job.total_bytes) * 100.0), 1)

    def _run_job(self, job_id: str, revision: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if job.status == "cancelled":
                return
            job.status = "downloading"
            repo_id = job.repo_id
            quant = job.quant
            model_files = list(job.files)
            mmproj_file = job.mmproj_file
            dest_dir = Path(job.dest_dir)
            requested_alias = job.alias
            cancel_evt = self._cancels[job_id]

        all_files = list(model_files)
        if mmproj_file:
            all_files.append(mmproj_file)

        completed_bytes = 0
        saved_model_paths: list[Path] = []
        saved_mmproj_path: Path | None = None

        try:
            with self._client_factory() as client:
                for rel_file in all_files:
                    if cancel_evt.is_set():
                        return

                    target = dest_dir / Path(rel_file).name
                    part = target.with_name(f"{target.name}.part")

                    if target.is_file() and target.stat().st_size > 0:
                        completed_bytes += target.stat().st_size
                        self._update_progress(job_id, completed_bytes)
                        if rel_file == mmproj_file:
                            saved_mmproj_path = target
                        else:
                            saved_model_paths.append(target)
                        continue

                    existing = part.stat().st_size if part.is_file() else 0
                    headers: dict[str, str] = {}
                    if existing > 0:
                        headers["Range"] = f"bytes={existing}-"

                    url = resolve_url(repo_id, rel_file, revision)
                    with client.stream("GET", url, headers=headers) as resp:
                        resp.raise_for_status()
                        resumed = resp.status_code == 206 and existing > 0
                        if not resumed:
                            existing = 0

                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            expected_total = completed_bytes + existing + int(cl)
                            self._update_progress(
                                job_id,
                                completed_bytes + existing,
                                total_bytes=expected_total,
                            )

                        mode = "ab" if resumed else "wb"
                        file_bytes = existing
                        with part.open(mode) as fh:
                            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                                if cancel_evt.is_set():
                                    return
                                fh.write(chunk)
                                file_bytes += len(chunk)
                                self._update_progress(job_id, completed_bytes + file_bytes)

                    part.replace(target)
                    completed_bytes += file_bytes
                    if rel_file == mmproj_file:
                        saved_mmproj_path = target
                    else:
                        saved_model_paths.append(target)

            if cancel_evt.is_set():
                return

            primary_path = str(saved_model_paths[0])
            mmproj_str = str(saved_mmproj_path) if saved_mmproj_path else None

            base_alias = requested_alias or _safe_slug(f"{repo_id.split('/')[-1]}-{quant}").lower()
            cfg = load_user_config(self._config_path)
            alias = base_alias
            suffix = 2
            while alias in cfg.models and cfg.models[alias].path != primary_path:
                alias = f"{base_alias}-{suffix}"
                suffix += 1

            cfg.models[alias] = LocalModelEntry(
                alias=alias,
                path=primary_path,
                mmproj=mmproj_str,
            )
            save_user_config(cfg, self._config_path)

            with self._lock:
                job = self._jobs[job_id]
                job.saved_path = primary_path
                job.saved_mmproj = mmproj_str
                job.alias = alias
                job.pct = 100.0
                job.status = "done"
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job = self._jobs[job_id]
                if job.status != "cancelled":
                    job.status = "error"
                    job.error = str(exc)
