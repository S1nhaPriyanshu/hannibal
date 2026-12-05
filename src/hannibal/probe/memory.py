"""Cross-platform host memory probing via ``psutil``."""

from __future__ import annotations

import psutil

from hannibal.probe.models import MemoryInfo


def probe_memory() -> MemoryInfo:
    """Return host RAM and swap metrics in MiB."""
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    mib = 1024 * 1024
    return MemoryInfo(
        total_mib=vm.total // mib,
        available_mib=vm.available // mib,
        swap_total_mib=sw.total // mib,
        swap_free_mib=sw.free // mib,
    )
