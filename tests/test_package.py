"""Smoke tests for the installed package."""

from importlib.metadata import version

import comegs


def test_package_imports_and_has_distribution_version():
    """The package can be imported after installation and has metadata."""
    assert comegs.__name__ == "comegs"
    assert version("comegs")
