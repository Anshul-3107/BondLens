"""Fitting tests require an explicit owner opt-in."""

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-training", action="store_true", default=False)


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-training"):
        for item in items:
            if "training" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="PENDING MANUAL EXECUTION; owner must pass --run-training"))
