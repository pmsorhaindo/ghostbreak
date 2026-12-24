"""Suite-wide pytest configuration."""

from __future__ import annotations

import os

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_xdist_auto_num_workers() -> int | None:
    """Use every core on CI, and one ordinary process elsewhere.

    ``None`` leaves the count to pytest-xdist. Run ``pytest -n 4`` for local workers.
    """

    return None if os.environ.get("CI") else 0
