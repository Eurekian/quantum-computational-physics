# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Every injected defect must make its designated check fail.

This is the complementarity test: a check that passes with a wrong engine is
not a check.
"""
import numpy as np
import pytest
from scipy.signal import lfilter
from src import validation as V
from src import ising_core as C, observables as O, errors as E, exact


def test_mutant_unknown_raises_everywhere():
    with pytest.raises(ValueError):
        C.geometry_2d(4, mutant="x")
    with pytest.raises(ValueError):
        O.thermo_from_series([1], [1], 4, 0.4, mutant="x")
    with pytest.raises(ValueError):
        E.tau_int(np.arange(5.0), mutant="x")


def test_mutant_delta_e_no_factor2_fails_C1():
    c = V.check_1d(n_sweeps=8000, k=2, mutant="delta_e_no_factor2")
    assert not c["pass"]


def test_mutant_open_boundary_fails_C1():
    c = V.check_1d(n_sweeps=8000, k=2, mutant="open_boundary")
    assert not c["pass"]


def test_mutant_accept_exp_plus_fails_C4():
    c = V.check_acceptance(n_sweeps=3000, mutant="accept_exp_plus")
    assert not c["pass"]
    assert c["rel"] > 0.5


def test_mutant_accept_no_beta_fails_C4():
    c = V.check_acceptance(n_sweeps=3000, mutant="accept_no_beta")
    assert not c["pass"]
    assert c["rel"] > 0.5


def test_mutant_t_as_beta_fails_C4():
    c = V.check_acceptance(n_sweeps=3000, mutant="t_as_beta")
    assert not c["pass"]
    assert all(not r["pass"] for r in c["rows"] if r["dE"] > 0)


def test_mutant_checkerboard_odd_fails_C3():
    assert V.check_L3_distribution(n_sweeps=10000, k=2)["pass"]
    c = V.check_L3_distribution(n_sweeps=10000, k=2, mutant="checkerboard_odd")
    assert not c["pass"] and c["E"]["unexpected_count"] > 0


def test_mutant_no_equilibration_fails_equilibration():
    c = V.check_equilibration(mutant="no_equilibration")
    assert not c["pass"]


def test_mutant_chi_raw_m_fails_L4():
    ex = exact.enumerate_2d(4, exact.TC)
    r = C.run_chain(4, exact.TC_T, 12000, 99)
    good = O.thermo_from_series(r.E, r.M, 4, r.beta)
    bad = O.thermo_from_series(r.E, r.M, 4, r.beta, mutant="chi_raw_m")
    assert abs(good["chi"] - ex["chi"]) / ex["chi"] < 0.1
    assert abs(bad["chi"] - ex["chi"]) / ex["chi"] > 1.0


def test_mutant_cv_total_fails_L4():
    ex = exact.enumerate_2d(4, exact.TC)
    r = C.run_chain(4, exact.TC_T, 12000, 98)
    bad = O.thermo_from_series(r.E, r.M, 4, r.beta, mutant="cv_total_not_per_site")
    assert abs(bad["Cv"] - ex["Cv"]) / ex["Cv"] > 5.0


@pytest.mark.parametrize("mutant, verdict, field, detail", [
    ("ignore_tau", "fail", "correction_status", "fail"),
    ("no_block_plateau", "unresolved", "plateau_status", "insufficient_scales"),
])
def test_C5_implementation_self_test(mutant, verdict, field, detail):
    # Stationary after a negligible startup transient; M stays positive so
    # |m| has the same known AR(1) autocorrelation as M itself.
    rng = np.random.default_rng(43)
    energy = lfilter([1], [1, -0.85], rng.normal(size=400000))
    magnetization = 12 + lfilter([1], [1, -0.7], rng.normal(size=400000))
    good = V._blocking_rows(energy, magnetization, 8, 43)
    assert all(r["pass"] for r in good), good
    for row, phi in zip(good, (0.85, 0.7)):
        assert row["tau"] == pytest.approx((1 + phi) / (2 * (1 - phi)), rel=0.15)
    bad = V._blocking_rows(energy, magnetization, 8, 43, mutant=mutant)
    assert all(not r["pass"] and r["status"] == verdict and r[field] == detail for r in bad)
