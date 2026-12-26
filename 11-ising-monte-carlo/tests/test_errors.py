# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import numpy as np
import pytest
from src import errors
import reference_impl as R


def test_tau_ar1():
    for phi in (0.4, 0.7):
        x = R.ar1(400000, phi, seed=5)
        estimate = errors.tau_int(x)
        assert estimate["ok"]
        got = estimate["tau"]
        want = R.ar1_tau(phi)
        assert abs(got - want) / want < 0.15


def test_blocking_iid_matches_naive():
    rng = np.random.default_rng(3)
    x = rng.normal(size=200000)
    sizes, err = errors.blocking_error(x)
    naive = x.std(ddof=1) / np.sqrt(x.size)
    # for i.i.d. data every block size must give ~naive; average the last few
    plateau = errors.blocking_plateau(sizes, err, len(x), tau=0.5)
    assert plateau["ok"]
    assert plateau["estimate"] == pytest.approx(naive, rel=0.15)


def test_combine_chains_known():
    per = [{"u": v, "Cv": 0, "absm": 0, "chi": 0, "U": 0,
            "u_naive": 1, "u_corrected": 1, "u_blocking": 1} for v in (1, 2, 3, 4)]
    out = errors.combine_chains(per)
    assert out["u"] == pytest.approx(2.5)
    assert out["u_err"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1) / 2)


def test_ignore_tau_mutant():
    rng = np.random.default_rng(4)
    E = rng.integers(-32, 33, size=5000)
    M = rng.integers(-16, 17, size=5000)
    a = errors.chain_error(E, M, 4, 0.44)
    b = errors.chain_error(E, M, 4, 0.44, mutant="ignore_tau")
    for q in ("u", "Cv", "absm", "chi"):
        assert b[q + "_corrected"] == pytest.approx(b[q + "_naive"])
        assert a[q + "_corrected"] >= a[q + "_naive"]


def test_no_block_plateau_mutant():
    rng = np.random.default_rng(5)
    E = rng.integers(-32, 33, size=5000)
    M = rng.integers(-16, 17, size=5000)
    b = errors.chain_error(E, M, 4, 0.44, mutant="no_block_plateau")
    assert b["u_blocking"] == pytest.approx(b["u_naive"], rel=1e-12)
    assert not b["block"]["u"]["plateau"]["ok"]


def test_unknown_mutant_raises():
    with pytest.raises(ValueError):
        errors.tau_int(np.arange(10.0), mutant="bogus")


def test_window_rejects_single_apparent_stable_pair(monkeypatch):
    # W=3 and 5 agree, but the following windows do not.
    ac = np.zeros(256)
    ac[0], ac[8], ac[17], ac[24] = 1, .25, .25, .25
    monkeypatch.setattr(errors, "_acf", lambda x: ac)
    out = errors.tau_int(np.arange(256), max_frac=0.1)
    assert not out["ok"] and out["capped"] and out["W"] == 25


def test_degenerate_acf_never_validates():
    out = errors.tau_int(np.ones(1000))
    assert not out["ok"] and out["status"] == "degenerate"


def test_plateau_requires_more_than_final_pair_agreement():
    out = errors.blocking_plateau([32, 64, 128], [1, 2, 2.01], 4096, 1)
    assert not out["ok"] and out["status"] == "unstable"
    out = errors.blocking_plateau([32, 64, 128], [1, 1, 1], 4096, 5)
    assert not out["ok"] and out["status"] == "insufficient_scale_or_blocks"


def test_variance_observables_use_own_influence_series():
    x = R.ar1(10000, 0.9, 17)
    E, M = x, x + 10
    d = errors.chain_error(E, M, 4, 0.44)
    m = M / 16
    for q, influence in {"Cv": E**2 - 2 * E.mean() * E,
                         "chi": m**2 - 2 * np.abs(m).mean() * np.abs(m)}.items():
        estimate = errors.tau_int(influence)
        assert d[q + "_tau"] == pytest.approx(estimate["tau"])
        assert d[q + "_corrected"] == pytest.approx(d[q + "_naive"] * np.sqrt(2 * estimate["tau"]))
