"""``llama.cpp`` runtime discovery and CLI flag feature detection."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from hannibal.config import load_user_config
from hannibal.paths import get_runtime_dir
from hannibal.probe.models import RuntimeInfo

_CAPABILITY_FLAGS: dict[str, tuple[str, ...]] = {
    "n_cpu_moe": ("--n-cpu-moe", "-ncmoe"),
    "cpu_moe": ("--cpu-moe", "-cmoe"),
    "override_tensor": ("--override-tensor", "-ot"),
    "moe_cache_mib": ("--moe-cache-mib",),
    "moe_cache_cpu_share": ("--moe-cache-cpu-share",),
    "fit": ("--fit", "-fit"),
    "fit_target": ("--fit-target", "-fitt"),
    "tensor_split": ("--tensor-split", "-ts"),
    "flash_attn": ("--flash-attn", "-fa"),
    "cache_type_k": ("--cache-type-k", "-ctk"),
    "swa_full": ("--swa-full",),
    "no_mmap": ("--no-mmap",),
    "no_mmproj_offload": ("--no-mmproj-offload",),
    "no_op_offload": ("--no-op-offload",),
    "mlock": ("--mlock",),
    "list_devices": ("--list-devices",),
}

_RUNTIME_CACHE: tuple[tuple[str, int], RuntimeInfo] | None = None


def _llama_env(server_path: Path, extra_lib_dirs: list[str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    dirs = [str(server_path.parent), *(extra_lib_dirs or [])]
    lib_dir = os.pathsep.join(d for d in dirs if d)
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}{os.pathsep}{prev}" if prev else lib_dir
    return env


def _discover_server(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_file() else None

    env_path = os.environ.get("HANNIBAL_LLAMA_SERVER")
    if env_path:
        p = Path(env_path).expanduser()
        return p if p.is_file() else None

    cfg = load_user_config()
    if cfg.llama_server_path:
        p = Path(cfg.llama_server_path).expanduser()
        if p.is_file():
            return p

    rt_dir = get_runtime_dir()
    if rt_dir.exists():
        found = next(rt_dir.rglob("llama-server"), None)
        if found and found.is_file():
            return found

    on_path = shutil.which("llama-server")
    if on_path:
        p = Path(on_path)
        # Never auto-pick Ollama's bundled llama-server.
        if ".local/lib/ollama" not in str(p):
            return p
    return None


def probe_runtime(llama_server: str | None = None) -> RuntimeInfo:
    """Locate ``llama-server`` and detect supported MoE/KV CLI flags."""
    global _RUNTIME_CACHE
    server = _discover_server(llama_server)
    if server is None or not server.is_file():
        return RuntimeInfo(found=False)

    cache_key = (str(server), server.stat().st_mtime_ns)
    if _RUNTIME_CACHE is not None and _RUNTIME_CACHE[0] == cache_key:
        return _RUNTIME_CACHE[1]

    cfg = load_user_config()
    env = _llama_env(server, cfg.llama_lib_dirs)
    raw_flags: list[str] = []
    version: str | None = None

    try:
        res = subprocess.run(
            [str(server), "--help"],
            capture_output=True,
            text=True,
            env=env,
            timeout=10,
            check=False,
        )
        text = res.stdout + "\n" + res.stderr
        raw_flags = sorted(set(re.findall(r"(?<![\w-])(--?[a-zA-Z0-9][a-zA-Z0-9-]*)", text)))
    except Exception:  # noqa: BLE001
        pass

    try:
        vres = subprocess.run(
            [str(server), "--version"],
            capture_output=True,
            text=True,
            env=env,
            timeout=10,
            check=False,
        )
        lines = [ln.strip() for ln in (vres.stdout + "\n" + vres.stderr).splitlines() if ln.strip()]
        if lines:
            version = lines[0]
    except Exception:  # noqa: BLE001
        pass

    flag_set = set(raw_flags)
    capabilities = {
        cap: any(alias in flag_set for alias in aliases)
        for cap, aliases in _CAPABILITY_FLAGS.items()
    }

    bench = server.parent / "llama-bench"
    info = RuntimeInfo(
        found=True,
        server_path=str(server),
        bench_path=str(bench) if bench.is_file() else None,
        version=version,
        capabilities=capabilities,
        raw_flags=raw_flags,
    )
    _RUNTIME_CACHE = (cache_key, info)
    return info
