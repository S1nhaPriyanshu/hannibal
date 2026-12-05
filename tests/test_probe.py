"""Offline unit tests for hardware probe parsers and fingerprint."""

from __future__ import annotations

from pathlib import Path

from hannibal.probe.cpu import parse_cpulist
from hannibal.probe.fingerprint import compute_fingerprint
from hannibal.probe.gpu import (
    parse_amd_sysfs,
    parse_nvidia_smi_csv,
    parse_vulkaninfo_summary,
)
from hannibal.probe.memory import probe_memory
from hannibal.probe.models import CpuInfo, GpuDevice, MemoryInfo


def test_parse_nvidia_smi_csv() -> None:
    csv_out = (
        "0, GPU-123, 00000000:01:00.0, NVIDIA GeForce RTX 4070 Laptop GPU, "
        "8188, 7900, 560.35.03, 8.9, 4, 8\n"
        "1, [N/A], 00000000:02:00.0, Tesla T4, 15360, [N/A], 560.35.03, 7.5, [N/A], 16\n"
    )
    gpus = parse_nvidia_smi_csv(csv_out)
    assert len(gpus) == 2
    assert gpus[0].name == "NVIDIA GeForce RTX 4070 Laptop GPU"
    assert gpus[0].total_mib == 8188
    assert gpus[0].free_mib == 7900
    assert gpus[1].free_mib is None
    assert gpus[1].pcie_gen_max is None


def test_parse_amd_sysfs(tmp_path: Path) -> None:
    dev = tmp_path / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text("0x1002\n")
    (dev / "mem_info_vram_total").write_text(str(16 * 1024 * 1024 * 1024))
    (dev / "mem_info_vram_used").write_text(str(2 * 1024 * 1024 * 1024))
    (dev / "product_name").write_text("Radeon RX 7800 XT\n")

    gpus = parse_amd_sysfs(tmp_path)
    assert len(gpus) == 1
    assert gpus[0].vendor == "amd"
    assert gpus[0].total_mib == 16384
    assert gpus[0].free_mib == 14336


def test_parse_vulkaninfo_summary() -> None:
    txt = """
    GPU0:
        deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
        deviceName = NVIDIA GeForce RTX 4070
    """
    gpus = parse_vulkaninfo_summary(txt)
    assert len(gpus) == 1
    assert gpus[0].backend == "vulkan"
    assert gpus[0].name == "NVIDIA GeForce RTX 4070"


def test_parse_cpulist() -> None:
    assert parse_cpulist("0-3,8-11") == [0, 1, 2, 3, 8, 9, 10, 11]
    assert parse_cpulist("0,2,4") == [0, 2, 4]


def test_fingerprint_excludes_driver() -> None:
    cpu = CpuInfo(
        model="i7-13700H",
        logical=20,
        physical=14,
        p_cores=list(range(12)),
        e_cores=list(range(12, 20)),
        isa_flags=["avx2"],
        numa_nodes={0: list(range(20))},
    )
    mem = MemoryInfo(total_mib=16000, available_mib=8000, swap_total_mib=0, swap_free_mib=0)
    g1 = [
        GpuDevice(
            index=0,
            vendor="nvidia",
            name="RTX 4070",
            backend="cuda",
            total_mib=8188,
            driver="550.0",
        )
    ]
    g2 = [
        GpuDevice(
            index=0,
            vendor="nvidia",
            name="RTX 4070",
            backend="cuda",
            total_mib=8188,
            driver="560.0",
        )
    ]
    assert compute_fingerprint(cpu, mem, g1) == compute_fingerprint(cpu, mem, g2)
    assert probe_memory().total_mib > 0
