"""Cross-platform GPU detection (NVIDIA, AMD sysfs, Vulkan, Apple Metal)."""

from __future__ import annotations

import platform
import re
import subprocess
from pathlib import Path

from hannibal.probe.models import GpuDevice


def _opt_int(val: str) -> int | None:
    s = val.strip()
    if not s or s.upper() in ("[N/A]", "N/A", "UNKNOWN"):
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _opt_str(val: str) -> str | None:
    s = val.strip()
    if not s or s.upper() in ("[N/A]", "N/A", "UNKNOWN"):
        return None
    return s


def parse_nvidia_smi_csv(text: str) -> list[GpuDevice]:
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits`` output."""
    devices: list[GpuDevice] = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 10:
            continue
        devices.append(
            GpuDevice(
                index=_opt_int(parts[0]) or len(devices),
                vendor="nvidia",
                name=parts[3],
                backend="cuda",
                total_mib=_opt_int(parts[4]),
                free_mib=_opt_int(parts[5]),
                uuid=_opt_str(parts[1]),
                pci_bus=_opt_str(parts[2]),
                driver=_opt_str(parts[6]),
                compute_cap=_opt_str(parts[7]),
                pcie_gen_max=_opt_int(parts[8]),
                pcie_width_max=_opt_int(parts[9]),
            )
        )
    return devices


def parse_amd_sysfs(drm_root: Path) -> list[GpuDevice]:
    """Scan ``/sys/class/drm``-style directory for AMD GPUs (vendor ``0x1002``)."""
    if not drm_root.exists():
        return []
    devices: list[GpuDevice] = []
    for card_dir in sorted(drm_root.glob("card*")):
        dev_dir = card_dir / "device"
        vendor_file = dev_dir / "vendor"
        if not vendor_file.is_file():
            continue
        if vendor_file.read_text(encoding="utf-8", errors="ignore").strip().lower() != "0x1002":
            continue

        total_file = dev_dir / "mem_info_vram_total"
        used_file = dev_dir / "mem_info_vram_used"
        total_mib: int | None = None
        free_mib: int | None = None
        if total_file.is_file():
            try:
                total_bytes = int(total_file.read_text(encoding="utf-8").strip())
                total_mib = total_bytes // (1024 * 1024)
                if used_file.is_file():
                    used_bytes = int(used_file.read_text(encoding="utf-8").strip())
                    free_mib = max(0, (total_bytes - used_bytes) // (1024 * 1024))
            except ValueError:
                pass

        name_file = dev_dir / "product_name"
        name = (
            name_file.read_text(encoding="utf-8", errors="ignore").strip()
            if name_file.is_file()
            else f"AMD GPU ({card_dir.name})"
        )
        devices.append(
            GpuDevice(
                index=len(devices),
                vendor="amd",
                name=name or f"AMD GPU ({card_dir.name})",
                backend="rocm",
                total_mib=total_mib,
                free_mib=free_mib,
            )
        )
    return devices


def parse_vulkaninfo_summary(text: str) -> list[GpuDevice]:
    """Parse ``vulkaninfo --summary`` output for GPU names and types."""
    devices: list[GpuDevice] = []
    cur_name: str | None = None
    cur_type: str | None = None
    for line in text.splitlines():
        m_name = re.search(r"deviceName\s*=\s*(.+)", line)
        if m_name:
            if cur_name:
                devices.append(
                    GpuDevice(
                        index=len(devices),
                        vendor="vulkan",
                        name=cur_name,
                        backend="vulkan",
                        note=f"deviceType={cur_type}" if cur_type else None,
                    )
                )
            cur_name = m_name.group(1).strip()
            cur_type = None
        m_type = re.search(r"deviceType\s*=\s*(.+)", line)
        if m_type:
            cur_type = m_type.group(1).strip()
    if cur_name:
        devices.append(
            GpuDevice(
                index=len(devices),
                vendor="vulkan",
                name=cur_name,
                backend="vulkan",
                note=f"deviceType={cur_type}" if cur_type else None,
            )
        )
    return devices


def probe_gpus() -> list[GpuDevice]:
    """Detect all available GPUs on the current host."""
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5)
            total_mib = int(out.strip()) // (1024 * 1024)
            rec_mib = int(total_mib * 0.75)
            return [
                GpuDevice(
                    index=0,
                    vendor="apple",
                    name="Apple Silicon Unified Memory",
                    backend="metal",
                    total_mib=total_mib,
                    free_mib=rec_mib,
                    note="Unified memory pool; ~75% recommended for GPU.",
                )
            ]
        except Exception:  # noqa: BLE001
            return []

    # 1. NVIDIA
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,pci.bus_id,name,memory.total,memory.free,"
                "driver_version,compute_cap,pcie.link.gen.max,pcie.link.width.max",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        nv = parse_nvidia_smi_csv(res.stdout)
        if nv:
            return nv
    except Exception:  # noqa: BLE001
        pass

    # 2. AMD sysfs
    amd = parse_amd_sysfs(Path("/sys/class/drm"))
    if amd:
        return amd

    # 3. Vulkan fallback
    try:
        res = subprocess.run(
            ["vulkaninfo", "--summary"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        vk = parse_vulkaninfo_summary(res.stdout)
        if vk:
            return vk
    except Exception:  # noqa: BLE001
        pass

    return []
