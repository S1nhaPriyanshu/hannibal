"""Cross-platform CPU topology, hybrid P/E cores, ISA flags, and NUMA detection."""

from __future__ import annotations

import contextlib
import os
import platform
import subprocess
from pathlib import Path

import psutil

from hannibal.probe.models import CpuInfo

_WANTED_ISA = {
    "avx",
    "avx2",
    "fma",
    "f16c",
    "avx512f",
    "avx512bw",
    "avx512_vnni",
    "avx512_bf16",
    "avx_vnni",
    "amx_tile",
    "amx_int8",
    "amx_bf16",
    "sse4_2",
}


def parse_cpulist(text: str) -> list[int]:
    """Parse a Linux cpulist string such as ``'0-3,8-11'`` into sorted CPU IDs."""
    cpus: list[int] = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def _read_hybrid_sysfs() -> tuple[list[int], list[int]] | None:
    core_p = Path("/sys/devices/cpu_core/cpus")
    atom_p = Path("/sys/devices/cpu_atom/cpus")
    if core_p.is_file() and atom_p.is_file():
        try:
            p = parse_cpulist(core_p.read_text(encoding="utf-8"))
            e = parse_cpulist(atom_p.read_text(encoding="utf-8"))
            if p:
                return p, e
        except Exception:  # noqa: BLE001
            pass
    return None


def _read_isa_flags() -> list[str]:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return []
    try:
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("flags"):
                _, rest = line.split(":", 1)
                found = {f.strip() for f in rest.split()} & _WANTED_ISA
                return sorted(found)
    except Exception:  # noqa: BLE001
        pass
    return []


def _read_numa_nodes() -> dict[int, list[int]]:
    node_root = Path("/sys/devices/system/node")
    if not node_root.is_dir():
        return {}
    nodes: dict[int, list[int]] = {}
    for nd in sorted(node_root.glob("node*")):
        suffix = nd.name.removeprefix("node")
        if not suffix.isdigit():
            continue
        cpulist = nd / "cpulist"
        if cpulist.is_file():
            with contextlib.suppress(Exception):
                nodes[int(suffix)] = parse_cpulist(cpulist.read_text(encoding="utf-8"))
    return nodes


def probe_cpu() -> CpuInfo:
    """Detect CPU model, physical/logical cores, P/E cores, ISA flags, and NUMA."""
    logical = os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or logical
    model_name = platform.processor() or "Unknown CPU"

    try:
        out = subprocess.check_output(["lscpu"], text=True, timeout=5)
        for line in out.splitlines():
            if line.startswith("Model name:"):
                model_name = line.split(":", 1)[1].strip()
                break
    except Exception:  # noqa: BLE001
        pass

    p_cores: list[int] = []
    e_cores: list[int] = []

    hybrid = _read_hybrid_sysfs()
    if hybrid is not None:
        p_cores, e_cores = hybrid
    else:
        try:
            out = subprocess.check_output(["lscpu", "-e=CPU,MAXMHZ"], text=True, timeout=5)
            entries: list[tuple[int, float]] = []
            for line in out.splitlines()[1:]:
                cols = line.split()
                if len(cols) >= 2 and cols[0].isdigit():
                    with contextlib.suppress(ValueError):
                        entries.append((int(cols[0]), float(cols[1])))
            if entries:
                max_mhz = max(mhz for _, mhz in entries)
                threshold = max_mhz * 0.80
                p_cores = [c for c, mhz in entries if mhz >= threshold]
                e_cores = [c for c, mhz in entries if mhz < threshold]
        except Exception:  # noqa: BLE001
            pass

    if not p_cores:
        p_cores = list(range(logical))

    return CpuInfo(
        model=model_name,
        logical=logical,
        physical=physical,
        p_cores=p_cores,
        e_cores=e_cores,
        isa_flags=_read_isa_flags(),
        numa_nodes=_read_numa_nodes(),
    )
