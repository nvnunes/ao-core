"""Options for the AO Core test suite."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-slow-dispatch",
        action="store_true",
        help="run tests marked slow_dispatch",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow-dispatch"):
        return
    skip_slow = pytest.mark.skip(reason="requires --run-slow-dispatch")
    for item in items:
        if item.get_closest_marker("slow_dispatch") is not None:
            item.add_marker(skip_slow)
