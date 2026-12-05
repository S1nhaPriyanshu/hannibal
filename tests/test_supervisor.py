"""Unit tests for majflt thrash monitor and single-slot LlamaSupervisor."""

from __future__ import annotations

import io
from pathlib import Path

from hannibal.runtime.supervisor import LlamaSupervisor
from hannibal.runtime.thrash import ThrashMonitor, parse_proc_stat_majflt


def test_parse_proc_stat_majflt_with_spaces_and_parens() -> None:
    stat = "1234 (llama (server) v2) S 1 1234 1234 0 -1 4194304 100 0 42 0 10 5"
    assert parse_proc_stat_majflt(stat) == 42


def test_thrash_monitor_detects_high_majflt_rate() -> None:
    mon = ThrashMonitor(threshold_per_sec=50.0)
    assert mon.sample(1, now=10.0, majflt=100) == 0.0
    rate = mon.sample(1, now=11.0, majflt=200)
    assert rate == 100.0
    assert mon.thrashing is True
    assert mon.peak_majflt_per_sec == 100.0


class _FakeProc:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.terminated = False
        self.stdout = io.StringIO("server listening\nready\n")

    def poll(self) -> int | None:
        return 0 if self.terminated else None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float = 5.0) -> int:
        self.terminated = True
        return 0

    def kill(self) -> None:
        self.terminated = True


def test_supervisor_single_slot_hot_swap_and_logs(tmp_path: Path) -> None:
    procs: list[_FakeProc] = []

    def factory(args: list[str], **_kwargs) -> _FakeProc:
        p = _FakeProc(pid=1000 + len(procs))
        procs.append(p)
        return p

    sup = LlamaSupervisor(
        server_path=tmp_path / "llama-server",
        backend_port=8081,
        pin_p_cores=False,
        process_factory=factory,
        health_check_fn=lambda _port: True,
    )

    s1 = sup.ensure_model("model-a", tmp_path / "a.gguf", ["-c", "4096"])
    assert s1.running is True
    assert s1.active_model == "model-a"
    assert s1.healthy is True

    # Hot-swap to model-b must terminate model-a first.
    s2 = sup.ensure_model("model-b", tmp_path / "b.gguf", ["-c", "8192"])
    assert procs[0].terminated is True
    assert s2.running is True
    assert s2.active_model == "model-b"

    sup.stop()
    assert procs[1].terminated is True
    assert sup.status().running is False
