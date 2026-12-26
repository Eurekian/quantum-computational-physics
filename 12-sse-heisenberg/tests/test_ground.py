# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Check C6/C5: ground-state limits (N=32 chain, 2D 4x4)."""
import numpy as np
import pytest

import bonds
import runner
import stats

BETHE = 0.25 - np.log(2.0)


def test_chain32_ground_state():
    N = 32
    beta = 16.0
    r = runner.run_point(N, bonds.chain(N), beta, nmeas=200000, nbin=20,
                         nequi=3000, seed=21, check_every=5000)
    an = stats.bin_means(r["bins"], N, beta, N)
    E, Ee = stats.mean_err(an["E"])
    n, ne = stats.mean_err(an["n"])
    assert abs(E / N - BETHE) / abs(BETHE) < 0.005, (E / N, BETHE, Ee / N)
    assert abs(n / (beta * N) - np.log(2.0)) < 0.005, (n / (beta * N), ne / (beta * N))
    assert r["check_failures"] == 0


@pytest.mark.parametrize("beta", [6.0, 8.0, 10.0])
def test_2d_4x4_converges_down(beta):
    L = 4
    b = bonds.square(L)
    N = L * L
    r = runner.run_point(N, b, beta, nmeas=120000, nbin=20, nequi=2000,
                         seed=22, check_every=5000)
    an = stats.bin_means(r["bins"], N, beta, r["nb"])
    E, Ee = stats.mean_err(an["E"])
    assert abs(E / N - (-0.701780)) / 0.701780 < 0.02, (beta, E / N)
    assert r["check_failures"] == 0
