"""Smoke test: the packages import, so the project layout and install are wired correctly."""

import nepal_legal_ai
import nepal_legal_mcp


def test_packages_import() -> None:
    assert nepal_legal_ai.__version__
    assert nepal_legal_mcp.__doc__
