"""Host RAM copy bandwidth microbenchmark (~200 ms, cached by fingerprint)."""

from __future__ import annotations

import contextlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from hannibal.paths import get_cache_dir
from hannibal.probe.models import BandwidthResult


def _bench_single(
    src: np.ndarray, dst: np.ndarray, min_duration_s: float = 0.2
) -> tuple[float, float]:
    np.copyto(dst, src)  # warm-up
    iters = 0
    t0 = time.perf_counter()
    while True:
        np.copyto(dst, src)
        iters += 1
        elapsed = time.perf_counter() - t0
        if elapsed >= min_duration_s:
            break
    total_bytes = 2.0 * src.nbytes * iters  # read + write
    gbps = (total_bytes / 1e9) / elapsed
    return gbps, elapsed * 1000.0


def _bench_multi(
    src: np.ndarray, dst: np.ndarray, threads: int, min_duration_s: float = 0.2
) -> float:
    if threads <= 1:
        gbps, _ = _bench_single(src, dst, min_duration_s)
        return gbps

    src_chunks = np.array_split(src, threads)
    dst_chunks = np.array_split(dst, threads)

    def _worker(idx: int) -> None:
        np.copyto(dst_chunks[idx], src_chunks[idx])

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(_worker, range(threads)))  # warm-up
        iters = 0
        t0 = time.perf_counter()
        while True:
            list(pool.map(_worker, range(threads)))
            iters += 1
            elapsed = time.perf_counter() - t0
            if elapsed >= min_duration_s:
                break

    total_bytes = 2.0 * src.nbytes * iters
    return (total_bytes / 1e9) / elapsed


def measure_ram_bandwidth(
    available_mib: int,
    physical_cores: int,
    fingerprint: str,
    rebench: bool = False,
) -> BandwidthResult:
    """Measure or load cached single- and multi-thread host RAM bandwidth."""
    cache_path = get_cache_dir() / "bandwidth.json"
    if not rebench and cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("fingerprint") == fingerprint:
                return BandwidthResult.model_validate(data["result"])
        except Exception:  # noqa: BLE001
            pass

    buffer_mib = max(64, min(512, available_mib // 10))
    n_bytes = buffer_mib * 1024 * 1024
    src = np.ones(n_bytes, dtype=np.uint8)
    dst = np.empty(n_bytes, dtype=np.uint8)

    single_gbps, dur_ms = _bench_single(src, dst)
    threads = max(1, physical_cores)
    multi_gbps = _bench_multi(src, dst, threads)

    result = BandwidthResult(
        single_thread_gbps=round(single_gbps, 2),
        multi_thread_gbps=round(multi_gbps, 2),
        threads=threads,
        buffer_mib=buffer_mib,
        duration_ms=round(dur_ms, 1),
    )

    with contextlib.suppress(OSError):
        cache_path.write_text(
            json.dumps({"fingerprint": fingerprint, "result": result.model_dump()}, indent=2),
            encoding="utf-8",
        )

    return result
