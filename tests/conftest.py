"""
Root conftest.py for FabricEval Pro test suite.

Provides:
  - --run-integration CLI flag to opt-in to integration tests
  - Automatic skip of all @pytest.mark.integration tests unless the flag is supplied
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the --run-integration command-line option."""
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests that require a live Fabric/Spark connection.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers so pytest does not warn about unknown marks."""
    config.addinivalue_line(
        "markers",
        "integration: marks tests that require a live Fabric/Spark connection (deselected by default)",
    )
    config.addinivalue_line(
        "markers",
        "slow: marks tests that take more than 10 seconds",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """
    Skip any test marked with @pytest.mark.integration unless --run-integration
    was passed on the command line.
    """
    if config.getoption("--run-integration"):
        # Integration tests are explicitly requested — run everything.
        return

    skip_integration = pytest.mark.skip(
        reason="Integration test skipped. Pass --run-integration to enable."
    )
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)
