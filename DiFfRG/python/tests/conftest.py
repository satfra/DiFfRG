import pytest

from DiFfRG.toolchain import check_toolchain


def pytest_collection_modifyitems(config, items):
    if any(item.get_closest_marker("needs_diffrg") for item in items):
        report = check_toolchain()
        if not report.ok:
            skip = pytest.mark.skip(reason=f"DiFfRG toolchain not available: {report.problems[0].splitlines()[0]}")
            for item in items:
                if item.get_closest_marker("needs_diffrg"):
                    item.add_marker(skip)
