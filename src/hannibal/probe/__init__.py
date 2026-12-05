"""Cross-platform hardware, bandwidth, and llama.cpp runtime probing."""

from __future__ import annotations

import platform
import shutil
from pathlib import Path

from hannibal.paths import get_cache_dir
from hannibal.probe.bandwidth import measure_ram_bandwidth
from hannibal.probe.cpu import probe_cpu
from hannibal.probe.fingerprint import compute_fingerprint
from hannibal.probe.gpu import probe_gpus
from hannibal.probe.memory import probe_memory
from hannibal.probe.models import DiskInfo, SystemProfile
from hannibal.probe.runtime import probe_runtime


def probe_disk(path: Path | None = None) -> DiskInfo:
    """Return free disk space in MiB for ``path`` (defaults to cache dir)."""
    target = path or get_cache_dir()
    usage = shutil.disk_usage(target)
    return DiskInfo(path=str(target), free_mib=usage.free // (1024 * 1024))


def probe_system(
    run_bench: bool = True,
    rebench: bool = False,
    llama_server: str | None = None,
) -> SystemProfile:
    """Collect a full hardware, bandwidth, and runtime snapshot."""
    gpus = probe_gpus()
    cpu = probe_cpu()
    memory = probe_memory()
    fp = compute_fingerprint(cpu, memory, gpus)
    bw = (
        measure_ram_bandwidth(
            available_mib=memory.available_mib,
            physical_cores=cpu.physical,
            fingerprint=fp,
            rebench=rebench,
        )
        if run_bench
        else None
    )
    rt = probe_runtime(llama_server=llama_server)
    disk = probe_disk()

    return SystemProfile(
        fingerprint=fp,
        platform=platform.system().lower(),
        gpus=gpus,
        cpu=cpu,
        memory=memory,
        bandwidth=bw,
        runtime=rt,
        disk=disk,
    )
