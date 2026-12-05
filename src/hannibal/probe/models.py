"""Pydantic models for hardware, bandwidth, and runtime probing."""

from __future__ import annotations

from pydantic import BaseModel


class GpuDevice(BaseModel):
    """Detected GPU device."""

    index: int
    vendor: str
    name: str
    backend: str
    total_mib: int | None = None
    free_mib: int | None = None
    uuid: str | None = None
    pci_bus: str | None = None
    compute_cap: str | None = None
    pcie_gen_max: int | None = None
    pcie_width_max: int | None = None
    driver: str | None = None
    note: str | None = None


class CpuInfo(BaseModel):
    """Host CPU topology and ISA capabilities."""

    model: str
    logical: int
    physical: int
    p_cores: list[int]
    e_cores: list[int]
    isa_flags: list[str]
    numa_nodes: dict[int, list[int]]


class MemoryInfo(BaseModel):
    """Host RAM and swap in MiB."""

    total_mib: int
    available_mib: int
    swap_total_mib: int
    swap_free_mib: int


class BandwidthResult(BaseModel):
    """Measured host RAM copy bandwidth."""

    single_thread_gbps: float
    multi_thread_gbps: float
    threads: int
    buffer_mib: int
    duration_ms: float


class RuntimeInfo(BaseModel):
    """Discovered ``llama.cpp`` runtime and feature flags."""

    found: bool
    server_path: str | None = None
    bench_path: str | None = None
    version: str | None = None
    capabilities: dict[str, bool] = {}
    raw_flags: list[str] = []


class DiskInfo(BaseModel):
    """Free disk space for the target/cache directory."""

    path: str
    free_mib: int


class SystemProfile(BaseModel):
    """Complete hardware, bandwidth, and runtime snapshot."""

    fingerprint: str
    platform: str
    gpus: list[GpuDevice]
    cpu: CpuInfo
    memory: MemoryInfo
    bandwidth: BandwidthResult | None = None
    runtime: RuntimeInfo
    disk: DiskInfo
