import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--weights", action="store_true", help="also run the tests that download model weights"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "weights: needs the real model weights (use --weights)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--weights"):
        return
    for item in items:
        if "weights" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="needs --weights"))
