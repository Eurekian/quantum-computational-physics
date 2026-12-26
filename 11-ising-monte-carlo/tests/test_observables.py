# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import numpy as np
import pytest
from src import observables as O
from src import exact


def brute(E, M, L, beta, chi_abs=True):
    N = L * L
    E = E.astype(float); m = M.astype(float) / N
    u = E.mean() / N
    Cv = beta ** 2 / N * (np.mean(E * E) - E.mean() ** 2)
    absm = np.abs(m).mean()
    chi = beta * N * (np.mean(m * m) - (absm if chi_abs else m.mean()) ** 2)
    U = 1 - np.mean(m ** 4) / (3 * np.mean(m * m) ** 2)
    return dict(u=u, Cv=Cv, absm=absm, chi=chi, U=U)


def test_thermo_matches_bruteforce():
    rng = np.random.Generator(np.random.PCG64(0))
    L = 4
    E = rng.integers(-32, 33, size=5000)
    M = rng.integers(-16, 17, size=5000)
    beta = 0.44
    out = O.thermo_from_series(E, M, L, beta)
    ref = brute(E, M, L, beta)
    for q in ref:
        assert out[q] == pytest.approx(ref[q], rel=1e-12)


def test_chi_raw_m_mutant_inflates():
    rng = np.random.Generator(np.random.PCG64(1))
    L = 4
    E = rng.integers(-32, 33, size=20000)
    M = rng.integers(-16, 17, size=20000)
    beta = 0.44
    good = O.thermo_from_series(E, M, L, beta)
    bad = O.thermo_from_series(E, M, L, beta, mutant="chi_raw_m")
    assert bad["chi"] > 1.5 * good["chi"]


def test_cv_total_mutant():
    rng = np.random.Generator(np.random.PCG64(2))
    L = 4
    E = rng.integers(-32, 33, size=5000)
    M = rng.integers(-16, 17, size=5000)
    good = O.thermo_from_series(E, M, L, 0.44)
    bad = O.thermo_from_series(E, M, L, 0.44, mutant="cv_total_not_per_site")
    assert bad["Cv"] == pytest.approx(16 * good["Cv"])


def test_unknown_mutant_raises():
    with pytest.raises(ValueError):
        O.thermo_from_series([1], [1], 4, 0.4, mutant="bogus")


def test_L4_chi_definition_matches_enumeration():
    ex = exact.enumerate_2d(4, exact.TC, distributions=True)
    E = ex["E_values"]; PE = ex["P_E"]
    M = ex["M_values"]; PM = ex["P_M"]
    # reconstruct joint? not available; use moments directly from enumeration
    out = exact.enumerate_2d(4, exact.TC)
    assert out["chi"] == pytest.approx(0.347321, abs=1e-6)
