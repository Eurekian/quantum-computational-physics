# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Check C9: sampler vs exact enumeration of the fixed-M measure (N=4)."""
import numpy as np
import pytest

import bonds
import ref_enum
import sse_ctypes as sc
import stats

N = 4
M = 5
NMEAS = 300000


def _run(beta, seed=5):
    b = bonds.chain(N)
    eng = sc.SSEEngine(N, b, beta, M0=M, seed=seed)
    eng.set_adjust(False)               # keep M fixed = the enumerated ensemble
    for _ in range(300):
        eng.sweep()
    eng.reset_meas(20, NMEAS, want_corr=True, corr_stride=1)
    for _ in range(NMEAS):
        eng.sweep()
        eng.measure_thermo()
        eng.measure_corr()
    an = stats.bin_means(eng.bins(), N, beta, N)
    return an


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_enumeration_n(beta):
    ex = ref_enum.enumerate_measure(N, bonds.chain(N), beta, M)
    an = _run(beta)
    n_ex, n2_ex = ex["n"], ex["n2"]
    n, ne = stats.mean_err(an["n"])
    n2, n2e = stats.mean_err(an["n2"])
    assert abs(n - n_ex) < 4 * ne + 2e-3, (n, n_ex, ne)
    assert abs(n2 - n2_ex) < 4 * n2e + 5e-3, (n2, n2_ex, n2e)


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_enumeration_corr(beta):
    ex = ref_enum.enumerate_measure(N, bonds.chain(N), beta, M)
    an = _run(beta)
    Cm = an["C"].mean(axis=0)
    Ce = an["C"].std(axis=0, ddof=1) / np.sqrt(an["C"].shape[0])
    Sm = an["S_phys"].mean(axis=0)
    Se = an["S_phys"].std(axis=0, ddof=1) / np.sqrt(an["S_phys"].shape[0])
    for r in range(N):
        assert abs(Cm[r] - ex["C"][r]) < 4 * Ce[r] + 2e-3, (beta, r, Cm[r], ex["C"][r])
    for k in range(N):
        assert abs(Sm[k] - ex["S"][k]) < 4 * Se[k] + 2e-3, (beta, k, Sm[k], ex["S"][k])


def test_enumeration_sum_rule():
    ex = ref_enum.enumerate_measure(N, bonds.chain(N), 1.0, M)
    assert abs(ex["S"].mean() - 0.25) < 1e-12
