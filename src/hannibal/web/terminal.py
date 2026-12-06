"""Linux PTY terminal session for the integrated Studio terminal."""

from __future__ import annotations

import collections
import contextlib
import os
import platform
import struct
import subprocess
from pathlib import Path


class PtySession:
    """Manages a single pseudo-terminal shell process with a rolling output buffer."""

    def __init__(self, cwd: Path | str | None = None, shell: str | None = None) -> None:
        self.cwd = str(Path(cwd).expanduser()) if cwd else str(Path.home())
        self.shell = shell or os.environ.get("SHELL", "/bin/bash")
        self.fd_master: int | None = None
        self.fd_slave: int | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self._recent: collections.deque[bytes] = collections.deque(maxlen=64)

    def start(self) -> None:
        """Spawn the shell attached to a new PTY."""
        if platform.system() != "Linux":
            raise RuntimeError("Integrated PTY terminal is currently supported on Linux.")
        import pty

        self.fd_master, self.fd_slave = pty.openpty()
        env = os.environ.copy()
        env.setdefault("TERM", "xterm-256color")
        self.process = subprocess.Popen(
            [self.shell],
            cwd=self.cwd,
            env=env,
            preexec_fn=os.setsid,
            stdin=self.fd_slave,
            stdout=self.fd_slave,
            stderr=self.fd_slave,
            close_fds=True,
        )
        os.close(self.fd_slave)
        self.fd_slave = None

    def resize(self, rows: int, cols: int) -> None:
        """Resize the PTY window dimensions."""
        if self.fd_master is None or platform.system() != "Linux":
            return
        import fcntl
        import termios

        winsize = struct.pack("HHHH", max(1, rows), max(1, cols), 0, 0)
        with contextlib.suppress(OSError):
            fcntl.ioctl(self.fd_master, termios.TIOCSWINSZ, winsize)

    def write(self, data: bytes) -> None:
        """Write input bytes to the PTY master."""
        if self.fd_master is not None:
            with contextlib.suppress(OSError):
                os.write(self.fd_master, data)

    def read_chunk(self, size: int = 4096) -> bytes:
        """Read available bytes from the PTY master and record in rolling buffer."""
        if self.fd_master is None:
            return b""
        data = os.read(self.fd_master, size)
        if data:
            self._recent.append(data)
        return data

    def recent_output(self) -> str:
        """Return the recent terminal output decoded as UTF-8."""
        return b"".join(self._recent).decode("utf-8", errors="replace")[-8192:]

    def close(self) -> None:
        """Terminate the shell process and close the PTY."""
        if self.process is not None and self.process.poll() is None:
            with contextlib.suppress(Exception):
                self.process.terminate()
                self.process.wait(timeout=2.0)
        if self.fd_master is not None:
            with contextlib.suppress(OSError):
                os.close(self.fd_master)
            self.fd_master = None
