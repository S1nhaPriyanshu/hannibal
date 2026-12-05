"""Pytest configuration and custom markers for network and local-model tests."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register --run-network and --run-local CLI flags."""
    parser.addoption(
        "--run-network",
        action="store_true",
        default=False,
        help="Run tests marked with @pytest.mark.network",
    )
    parser.addoption(
        "--run-local",
        action="store_true",
        default=False,
        help="Run tests marked with @pytest.mark.local_models",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip network and local_models tests unless explicitly requested."""
    run_net = config.getoption("--run-network")
    run_local = config.getoption("--run-local")
    skip_net = pytest.mark.skip(reason="needs --run-network option to run")
    skip_local = pytest.mark.skip(reason="needs --run-local option to run")

    for item in items:
        if "network" in item.keywords and not run_net:
            item.add_marker(skip_net)
        if "local_models" in item.keywords and not run_local:
            item.add_marker(skip_local)
