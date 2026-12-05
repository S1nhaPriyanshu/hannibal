"""Standalone native desktop window launcher using ``pywebview``."""

from __future__ import annotations

import contextlib
import socket
import threading
import time

import httpx
import uvicorn

from hannibal.runtime.supervisor import LlamaSupervisor
from hannibal.web import create_web_app


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def launch_desktop_window(
    host: str = "127.0.0.1",
    port: int = 0,
    title: str = "Hannibal — Universal MoE Studio",
) -> None:
    """Start the FastAPI backend in a background thread and open a native desktop window."""
    import webview

    chosen_port = port if port > 0 else _find_free_port(host)
    supervisor = LlamaSupervisor()
    app = create_web_app(supervisor=supervisor)

    config = uvicorn.Config(app, host=host, port=chosen_port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    url = f"http://{host}:{chosen_port}"
    for _ in range(50):
        try:
            if httpx.get(f"{url}/api/status", timeout=0.5).status_code == 200:
                break
        except Exception:  # noqa: BLE001
            time.sleep(0.1)

    try:
        webview.create_window(title, url, width=1280, height=840, min_size=(960, 640))
        try:
            webview.start(gui="qt")
        except Exception:  # noqa: BLE001
            webview.start()
    finally:
        server.should_exit = True
        with contextlib.suppress(Exception):
            supervisor.stop()
