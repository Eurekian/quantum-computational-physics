# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""pytest configuration for the benchmark suite test suite.

* puts the workspace root on sys.path so ``import src.xxx`` works regardless
  of how pytest is invoked;
* forces the Agg matplotlib backend (no GUI during tests);
* registers the ``slow`` marker used by the N=16 reference-value tests;
* provides ``call_mutant``: the single funnel through which every mutant
  injection is invoked.  If a src function has been delivered but does not
  accept the ``mutant`` keyword the test FAILS (the injection contract of
  PLAN 4.2 is not implemented); if the whole module is missing the test file
  has already been skipped via ``pytest.importorskip``.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
for p in (str(ROOT), str(TESTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib

matplotlib.use("Agg")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: N=16 / multi-sector runs (a few minutes total)")
    config.addinivalue_line("markers", "mutant: mutant-injection tests (M1-M12)")


# single source of truth for the injection funnel (importable from tests)
from helpers import call_mutant, inspec_fraction  # noqa: E402,F401


@pytest.fixture
def n4_sector():
    """(states, index) of the N=4 Sz=0 sector, the slide's running example."""
    from src.basis import build_index, sector_states

    states = sector_states(4, 2)
    return states, build_index(states)
