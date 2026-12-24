"""Suite-wide pytest configuration."""

from __future__ import annotations

import os

import pytest

# One BLAS thread per process. The suite's matrices are tiny, so OpenBLAS threads
# only spin, and with several workers they fight over the cores. This has to be
# set before NumPy is imported; workers and test subprocesses inherit it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


@pytest.hookimpl(tryfirst=True)
def pytest_xdist_auto_num_workers() -> int | None:
    """Use every core on CI, and one ordinary process elsewhere.

    ``None`` leaves the count to pytest-xdist. Run ``pytest -n 4`` for local workers.
    """

    return None if os.environ.get("CI") else 0
