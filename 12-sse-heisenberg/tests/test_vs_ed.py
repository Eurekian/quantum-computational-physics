# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Checks C2/C3/C8: N=8,10 SSE vs full-spectrum ED at the temperature grid."""
import numpy as np
import pytest

import bonds
import ed
import runner
import stats

GRID = [0.5, 1.0, 2.0, 4.0, 8.0]


def _point(N, beta, seed, nmeas=120000, want_corr=False):
    b = bonds.chain(N)
    r = runner.run_point(N, b, beta, nmeas=nmeas, nbin=20, nequi=1500,
                         seed=seed, want_corr=want_corr, corr_stride=2,
                         check_every=2000)
    assert r["check_failures"] == 0, r["check_msg"]
    assert r["err"] == 0
    return stats.bin_means(r["bins"], N, beta, N)


@pytest.mark.parametrize("N", [8, 10])
@pytest.mark.parametrize("beta", GRID)
def test_energy_vs_ed(N, beta):
    b = bonds.chain(N)
    ev, _ = ed.full_spectrum(N, b)
    t = ed.thermo(ev, beta, N)
    an = _point(N, beta, seed=11)
    E, Ee = stats.mean_err(an["E"])
    sig = max(Ee, 1e-6)
    assert abs(E - t["E"]) < 3.0 * sig + 2e-3, f"N={N} beta={beta}: {E} vs {t['E']} +- {Ee}"


@pytest.mark.parametrize("N", [8, 10])
@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
def test_specific_heat_vs_ed(N, beta):
    b = bonds.chain(N)
    ev, _ = ed.full_spectrum(N, b)
    t = ed.thermo(ev, beta, N)
    an = _point(N, beta, seed=12)
    cv, cve = stats.mean_err(an["cv"])
    assert abs(cv - t["cv"]) < 3.0 * max(cve, 1e-6) + 3e-3, (N, beta, cv, t["cv"], cve)


def test_corr_vs_ed():
    N = 8
    beta = 2.0
    b = bonds.chain(N)
    ev, V = ed.full_spectrum(N, b)
    C, S = ed.exact_corr(ev, V, beta, N)
    an = _point(N, beta, seed=13, nmeas=200000, want_corr=True)
    Cm = an["C"].mean(axis=0)
    Ce = an["C"].std(axis=0, ddof=1) / np.sqrt(an["C"].shape[0])
    Sm = an["S_phys"].mean(axis=0)
    Se = an["S_phys"].std(axis=0, ddof=1) / np.sqrt(an["S_phys"].shape[0])
    for r in range(N):
        assert abs(Cm[r] - C[r]) < 3.0 * max(Ce[r], 1e-6) + 2e-3, (r, Cm[r], C[r])
    for k in range(N):
        assert abs(Sm[k] - S[k]) < 3.0 * max(Se[k], 1e-6) + 2e-3, (k, Sm[k], S[k])
    assert abs(Sm.mean() - 0.25) < 0.005, "sum rule (1/N) sum_q S(q) = 1/4"


def test_sum_rule_at_low_T():
    N = 10
    an = _point(N, 4.0, seed=14, nmeas=120000, want_corr=True)
    assert abs(an["S_phys"].mean() - 0.25) < 0.005
