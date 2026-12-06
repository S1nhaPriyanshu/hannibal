"""PyInstaller standalone executable entrypoint for Hannibal Studio."""

from __future__ import annotations

import sys

from hannibal.cli import main as cli_main
from hannibal.desktop import launch_desktop_window


def main() -> int:
    """Launch desktop Studio if invoked with no arguments, else run CLI."""
    if len(sys.argv) <= 1:
        launch_desktop_window()
        return 0
    return cli_main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
