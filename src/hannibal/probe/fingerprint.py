"""Hardware fingerprint generation (excludes volatile driver versions)."""

from __future__ import annotations

import hashlib
import json

from hannibal.probe.models import CpuInfo, GpuDevice, MemoryInfo


def compute_fingerprint(
    cpu: CpuInfo,
    memory: MemoryInfo,
    gpus: list[GpuDevice],
) -> str:
    """Return a 16-char hex SHA-256 fingerprint of the host hardware."""
    ram_gib = max(1, round(memory.total_mib / 1024))
    gpu_sig = sorted((g.name, g.total_mib or 0) for g in gpus)
    payload = {
        "cpu_model": cpu.model,
        "logical": cpu.logical,
        "ram_gib": ram_gib,
        "gpus": gpu_sig,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]
