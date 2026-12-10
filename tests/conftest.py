import pytest

from gesturecontrol.vision import isolation


def pytest_collection_modifyitems(items):
    if isolation.is_isolated():
        return
    skip = pytest.mark.skip(reason="needs the sandbox: python scripts/run_tests_isolated.py")
    for item in items:
        if "real_model" in item.keywords:
            item.add_marker(skip)
