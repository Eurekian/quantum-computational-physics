# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Check C2: high-temperature <n> against beta*Nb*(1/4 + 3 beta/16) and ED."""
import numpy as np
import pytest

import bonds
import ed
import runner
import stats


@pytest.mark.parametrize("T", [20.0, 8.0, 4.0])
def test_high_T_occupation(T):
    N = 8
    beta = 1.0 / T
    b = bonds.chain(N)
    r = runner.run_point(N, b, beta, nmeas=120000, nbin=20, nequi=1500,
                         seed=3, check_every=0)
    an = stats.bin_means(r["bins"], N, beta, N)
    n, ne = stats.mean_err(an["n"])
    expect = beta * N * (0.25 + 3.0 * beta / 16.0)     # Nb = N for the chain
    rel = abs(n - expect) / expect
    assert rel < 0.02, f"T={T}: <n>={n:.5f} expect={expect:.5f} rel={rel:.4f}"


@pytest.mark.parametrize("T", [20.0, 8.0, 4.0])
def test_high_T_ed_energy(T):
    N = 10
    beta = 1.0 / T
    b = bonds.chain(N)
    ev, _ = ed.full_spectrum(N, b)
    t = ed.thermo(ev, beta, N)
    r = runner.run_point(N, b, beta, nmeas=120000, nbin=20, nequi=1500,
                         seed=4, check_every=0)
    an = stats.bin_means(r["bins"], N, beta, N)
    E, Ee = stats.mean_err(an["E"])
    assert abs(E - t["E"]) < 4 * Ee + 0.005, (T, E, t["E"], Ee)
