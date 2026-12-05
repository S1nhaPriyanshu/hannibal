"""OS major page-fault (``majflt/s``) thrash monitor for Linux."""

from __future__ import annotations

import time
from pathlib import Path


def parse_proc_stat_majflt(stat_text: str) -> int | None:
    """Parse ``majflt`` (field 12) from ``/proc/<pid>/stat`` content.

    Safely handles process names containing spaces or parentheses by locating
    the last ``')'``.
    """
    rparen = stat_text.rfind(")")
    if rparen == -1:
        return None
    rest = stat_text[rparen + 1 :].strip().split()
    # Field 1 is pid, field 2 is (comm), field 3 is state (rest[0]).
    # Field 12 (majflt) is therefore rest[9].
    if len(rest) <= 9:
        return None
    try:
        return int(rest[9])
    except ValueError:
        return None


def read_proc_majflt(pid: int) -> int | None:
    """Read cumulative major page faults for ``pid`` from ``/proc/<pid>/stat``."""
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.is_file():
        return None
    try:
        return parse_proc_stat_majflt(stat_path.read_text(encoding="utf-8", errors="ignore"))
    except OSError:
        return None


class ThrashMonitor:
    """Tracks major page-fault rate (``majflt/s``) to detect NVMe/swap thrashing."""

    def __init__(self, threshold_per_sec: float = 50.0) -> None:
        self.threshold_per_sec = threshold_per_sec
        self._last_ts: float | None = None
        self._last_majflt: int | None = None
        self.majflt_per_sec: float = 0.0
        self.peak_majflt_per_sec: float = 0.0
        self.thrashing: bool = False

    def reset(self) -> None:
        """Reset rate tracking state."""
        self._last_ts = None
        self._last_majflt = None
        self.majflt_per_sec = 0.0
        self.peak_majflt_per_sec = 0.0
        self.thrashing = False

    def sample(self, pid: int, now: float | None = None, majflt: int | None = None) -> float:
        """Sample ``majflt`` for ``pid`` and return current ``majflt/s``."""
        ts = now if now is not None else time.monotonic()
        cur = majflt if majflt is not None else read_proc_majflt(pid)
        if cur is None:
            return self.majflt_per_sec

        if self._last_ts is not None and self._last_majflt is not None:
            dt = ts - self._last_ts
            if dt > 0:
                rate = max(0.0, (cur - self._last_majflt) / dt)
                self.majflt_per_sec = round(rate, 2)
                self.peak_majflt_per_sec = max(self.peak_majflt_per_sec, self.majflt_per_sec)
                self.thrashing = self.majflt_per_sec >= self.threshold_per_sec

        self._last_ts = ts
        self._last_majflt = cur
        return self.majflt_per_sec
