# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Shared non-pytest helpers for the test suite (importable from test files)."""

from __future__ import annotations

import numpy as np
import pytest


def call_mutant(func, *args, mutant=None, **kwargs):
    """Invoke ``func(..., mutant=mutant)``; fail loudly if unsupported.

    The mutant switches are keyword-only test-only hooks (PLAN 4.2).  A
    missing hook must be a failure, not a skip: otherwise the mutant suite
    would silently test the healthy code path.
    """
    try:
        return func(*args, mutant=mutant, **kwargs)
    except TypeError as exc:
        if "mutant" in str(exc):
            pytest.fail(
                f"{getattr(func, '__module__', '?')}.{getattr(func, '__name__', '?')} "
                f"does not accept the 'mutant' keyword -- injection contract "
                f"(tests/helpers.py::call_mutant, PLAN 4.2) not implemented"
            )
        raise


def inspec_fraction(eigs, ref_spectrum, tol=1e-7):
    """Fraction of block eigenvalues that fall inside the true sector spectrum
    (appendix E2's 'inSpec' column: correct normalisation -> 20/20)."""
    ref = np.asarray(ref_spectrum)
    return sum(1 for e in eigs if np.abs(ref - e).min() < tol) / len(eigs)
