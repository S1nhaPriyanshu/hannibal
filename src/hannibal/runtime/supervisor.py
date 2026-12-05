"""Single-slot ``llama-server`` process supervisor with clean hot-swapping."""

from __future__ import annotations

import collections
import contextlib
import ctypes
import os
import platform
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from hannibal.config import load_user_config
from hannibal.runtime.thrash import ThrashMonitor


class SupervisorStatus(BaseModel):
    """Live status of the supervised ``llama-server`` process."""

    running: bool
    active_model: str | None = None
    pid: int | None = None
    backend_port: int | None = None
    healthy: bool = False
    majflt_per_sec: float = 0.0
    peak_majflt_per_sec: float = 0.0
    thrashing: bool = False
    uptime_s: float = 0.0
    cli_args: list[str] = []


def _linux_pdeathsig_preexec() -> None:
    """Ensure child process receives SIGTERM if the parent Python process dies."""
    if platform.system() != "Linux":
        return
    with contextlib.suppress(Exception):
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG = 1


def _default_health_check(port: int) -> bool:
    try:
        resp = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
        return resp.status_code == 200
    except Exception:  # noqa: BLE001
        return False


class LlamaSupervisor:
    """Manages a single active ``llama-server`` slot for zero-OOM model hot-swapping."""

    def __init__(
        self,
        server_path: Path | str | None = None,
        backend_port: int = 8081,
        pin_p_cores: bool = True,
        thrash_threshold: float = 50.0,
        lib_dirs: list[str] | None = None,
        process_factory: Callable[..., Any] | None = None,
        health_check_fn: Callable[[int], bool] | None = None,
    ) -> None:
        self.server_path = Path(server_path) if server_path else None
        self.backend_port = backend_port
        self.pin_p_cores = pin_p_cores
        self.lib_dirs = lib_dirs
        self._process_factory = process_factory or subprocess.Popen
        self._health_check_fn = health_check_fn or _default_health_check

        self._lock = threading.Lock()
        self._proc: Any | None = None
        self._active_model: str | None = None
        self._cli_args: list[str] = []
        self._start_ts: float | None = None
        self._logs: collections.deque[str] = collections.deque(maxlen=500)
        self._log_thread: threading.Thread | None = None
        self._thrash = ThrashMonitor(threshold_per_sec=thrash_threshold)

    def _drain_logs(self, stream: Any) -> None:
        if stream is None:
            return
        with contextlib.suppress(Exception):
            for raw in iter(stream.readline, ""):
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
                self._logs.append(line.rstrip("\r\n"))

    def start(
        self,
        model_id: str,
        gguf_path: Path | str,
        cli_args: list[str],
        p_cores: list[int] | None = None,
    ) -> SupervisorStatus:
        """Start ``llama-server`` for ``model_id``, stopping any existing process first."""
        with self._lock:
            self._stop_locked()
            if self.server_path is None:
                raise RuntimeError("llama-server path is not configured.")

            full_args = [
                str(self.server_path),
                "-m",
                str(gguf_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.backend_port),
                *cli_args,
            ]
            env = os.environ.copy()
            extra_libs = (
                self.lib_dirs if self.lib_dirs is not None else load_user_config().llama_lib_dirs
            )
            dirs = [str(self.server_path.parent), *extra_libs]
            lib_dir = os.pathsep.join(d for d in dirs if d)
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_dir}{os.pathsep}{prev_ld}" if prev_ld else lib_dir

            kwargs: dict[str, Any] = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "env": env,
            }
            if platform.system() == "Linux":
                kwargs["preexec_fn"] = _linux_pdeathsig_preexec

            self._proc = self._process_factory(full_args, **kwargs)
            self._active_model = model_id
            self._cli_args = list(cli_args)
            self._start_ts = time.monotonic()
            self._thrash.reset()
            self._logs.clear()

            if (
                self.pin_p_cores
                and p_cores
                and platform.system() == "Linux"
                and hasattr(os, "sched_setaffinity")
            ):
                with contextlib.suppress(OSError):
                    os.sched_setaffinity(self._proc.pid, set(p_cores))

            if getattr(self._proc, "stdout", None) is not None:
                self._log_thread = threading.Thread(
                    target=self._drain_logs,
                    args=(self._proc.stdout,),
                    daemon=True,
                )
                self._log_thread.start()

            return self._status_locked()

    def _stop_locked(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except Exception:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.wait(timeout=2.0)
        self._proc = None
        self._active_model = None
        self._cli_args = []
        self._start_ts = None
        self._thrash.reset()

    def stop(self) -> SupervisorStatus:
        """Gracefully stop the active ``llama-server`` process."""
        with self._lock:
            self._stop_locked()
            return self._status_locked()

    def ensure_model(
        self,
        model_id: str,
        gguf_path: Path | str,
        cli_args: list[str],
        p_cores: list[int] | None = None,
    ) -> SupervisorStatus:
        """Ensure ``model_id`` is running; hot-swap if a different model is active."""
        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._active_model == model_id
            ):
                return self._status_locked()
        return self.start(model_id, gguf_path, cli_args, p_cores=p_cores)

    def _status_locked(self) -> SupervisorStatus:
        running = self._proc is not None and self._proc.poll() is None
        pid = self._proc.pid if running and self._proc is not None else None
        if pid is not None:
            self._thrash.sample(pid)
        healthy = bool(running and self._health_check_fn(self.backend_port))
        uptime = (
            round(time.monotonic() - self._start_ts, 1) if (running and self._start_ts) else 0.0
        )
        return SupervisorStatus(
            running=running,
            active_model=self._active_model if running else None,
            pid=pid,
            backend_port=self.backend_port if running else None,
            healthy=healthy,
            majflt_per_sec=self._thrash.majflt_per_sec,
            peak_majflt_per_sec=self._thrash.peak_majflt_per_sec,
            thrashing=self._thrash.thrashing,
            uptime_s=uptime,
            cli_args=list(self._cli_args) if running else [],
        )

    def status(self) -> SupervisorStatus:
        """Return the current supervisor status."""
        with self._lock:
            return self._status_locked()

    def get_logs(self, tail: int = 50) -> list[str]:
        """Return the last ``tail`` lines from the ``llama-server`` log ring buffer."""
        if tail <= 0:
            return []
        lines = list(self._logs)
        return lines[-tail:]
