# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Self-calibration of the independent reference implementation.

The reference code is trusted only after passing these hand-checkable tests.
"""
import math
import numpy as np
import pytest

import reference_impl as R
from src import exact


def test_1d_reference_matches_hand_N2():
    # N=2 periodic: Z = 2 e^{2b} + 2 e^{-2b}; E = -2 tanh(2b) per? compute directly
    beta = 0.37
    Z = 2 * math.exp(2 * beta) + 2 * math.exp(-2 * beta)
    E = -(2 * math.exp(2 * beta) - 2 * math.exp(-2 * beta)) * 2  # -dZ/db
    # dZ/db = 4 e^{2b} - 4 e^{-2b}; E = -dZ/db / Z ; per site E/N
    dZ = 4 * math.exp(2 * beta) - 4 * math.exp(-2 * beta)
    u = (-dZ / Z) / 2
    out = R.exact_1d_eig(2, beta)
    assert out["u"] == pytest.approx(u, rel=1e-8)
    assert out["Z"] == pytest.approx(Z, rel=1e-12)


def test_1d_reference_matches_analytic_and_src():
    for N in (2, 5, 10):
        for b in (0.2, 0.4407, 0.8814):
            ref = R.exact_1d_eig(N, b)
            src = exact.exact_1d(N, b)
            assert ref["u"] == pytest.approx(src["u"], abs=1e-8)
            assert ref["Cv"] == pytest.approx(src["Cv"], abs=1e-6, rel=1e-5)


def test_enumeration_reference_vs_src_L3():
    ref = R.enumerate_2d_itertools(3, exact.TC)
    src = exact.enumerate_2d(3, exact.TC)
    for q in ("u", "Cv", "absm", "chi", "U", "Z"):
        assert ref[q] == pytest.approx(src[q], rel=1e-10, abs=1e-10)


def test_transfer_reference_vs_enumeration_L4():
    ref = R.transfer_L(4, exact.TC, distribution=True)
    en = exact.enumerate_2d(4, exact.TC)
    for q in ("u", "Cv", "absm", "chi", "U"):
        assert ref[q] == pytest.approx(en[q], rel=1e-5, abs=1e-6)


def test_transfer_reference_vs_src_L8():
    ref = R.transfer_L(8, exact.TC, distribution=True)
    src = exact.transfer_matrix(8, exact.TC, distribution=True)
    for q in ("u", "Cv", "absm", "chi", "U"):
        assert ref[q] == pytest.approx(src[q], rel=1e-4, abs=1e-5)


def test_ar1_tau_reference():
    from src.errors import tau_int
    for phi in (0.5, 0.8):
        x = R.ar1(300000, phi, seed=1)
        got = tau_int(x)["tau"]
        want = R.ar1_tau(phi)
        assert abs(got - want) / want < 0.12
