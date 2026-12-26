# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Formal validation checks C1--C5 (moderate statistics; the production run
uses the full sizes).  Each assertion corresponds to a row of conventions summary.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from src import validation as V


def test_C1_1d_exact():
    c = V.check_1d(n_sweeps=200000, k=4)
    assert c["pass"], c
    for r in c["rows"]:
        assert r["u_rel"] < 0.005 if r["beta"] <= 0.4407 else True
        assert r["Cv_rel"] < 0.005


def test_C2a_L4_enumeration():
    c = V.check_L4_enumeration()
    assert c["pass"] and c["max_abs_diff"] < 1e-6


def test_C2b_L4_mc():
    c = V.check_L4_mc(n_sweeps=12000, k=4)
    assert c["pass"], c
    for r in c["rows"]:
        assert r["dev_sigma"] < 4


def test_C2c_L8_transfer():
    c = V.check_L8_exact_vs_table()
    assert c["pass"], c


def test_C3_L3_distribution():
    c = V.check_L3_distribution(n_sweeps=60000, k=4)
    assert c["pass"], c
    for q in ("E", "M"):
        assert c[q]["maxz"] < 5
        assert c[q]["n_blocks"][-1] >= 32
        assert "p" not in c[q]
        assert all(row["se"] > 0 for row in c[q]["rows"])


def test_C3_unobserved_bin_does_not_pass():
    c = V._distribution_bins([np.ones(32768)], [0, 1], [0.5, 0.5])
    assert c["status"] == "unresolved" and not c["pass"]
    absent = c["rows"][0]
    assert absent["p_mc"] == 0 and absent["se"] == 0 and absent["z"] is None


def test_C3aux_equilibration():
    c = V.check_equilibration()
    assert c["pass"] and c["cut_is_tail"]


def test_C4_acceptance():
    c = V.check_acceptance(n_sweeps=12000)
    assert c["pass"], c
    assert c["all_nonpositive_accept"]
    for dE, beta_est in c["per_point"].items():
        tol = 0.03 if dE == 4 else 0.08
        assert abs(beta_est - c["beta_set"]) / c["beta_set"] < tol


@pytest.mark.parametrize("changes, missing, unexpected, failed_bin", [
    ({4: (10000, 0)}, [], [], 4),
    ({8: None, 2: (10000, 4142)}, [8], [2], 8),
    ({-8: None}, [-8], [], -8),
    ({0: (10000, 9999)}, [], [], 0),
])
def test_C4_rejects_bad_bin(monkeypatch, changes, missing, unexpected, failed_bin):
    hist = {-8: (10000, 10000), -4: (10000, 10000), 0: (10000, 10000),
            4: (10000, 1716), 8: (10000, 294)}
    hist.update(changes)
    hist = {k: v for k, v in hist.items() if v is not None}
    monkeypatch.setattr(V.core, "run_chain_acceptance", lambda *a, **kw: SimpleNamespace(acceptance_hist=hist))
    c = V.check_acceptance()
    assert not c["pass"]
    assert c["missing_bins"] == missing and c["unexpected_bins"] == unexpected
    assert not next(r["pass"] for r in c["rows"] if r["dE"] == failed_bin)


def test_C4_rejects_offsetting_errors_despite_good_slope(monkeypatch):
    # Use unequal attempt counts to cancel the two log residuals in the fit.
    hist = {-8: (1000, 1000), -4: (1000, 1000), 0: (1000, 1000),
            4: (100000, 15000), 8: (100000, 4190)}
    monkeypatch.setattr(V.core, "run_chain_acceptance", lambda *a, **kw: SimpleNamespace(acceptance_hist=hist))
    c = V.check_acceptance()
    assert c["rel"] < 0.02 and not c["pass"]
    assert all(not r["pass"] for r in c["rows"] if r["dE"] > 0)


def test_C5_blocking_archive(monkeypatch):
    from pathlib import Path
    from src import production as P
    if not (Path(P.RESULTS) / "manifest.json").is_file():
        pytest.skip("production archive not present on fresh checkout")
    def no_simulation(*args, **kwargs):
        pytest.fail("archived C5 must not simulate substitute chains")

    monkeypatch.setattr(V.core, "run_chain", no_simulation)
    c = V.check_blocking()
    assert c["source"] == "production_archive" and c["sizes"] == [8, 12, 16]
    assert len(c["rows"]) == 24
    assert len({(r["L"], r["seed"]) for r in c["rows"]}) == 12
    assert {r["n"] for r in c["rows"]} == {90000}
    assert c["status"] == "unresolved" and not c["pass"]
    for r in c["rows"]:
        if r["pass"]:
            assert r["window_status"] == "stable" and r["plateau_ok"] and r["gap_status"] == "pass"
            assert r["gap_rel"] <= 0.25
    json.dumps(c, allow_nan=False)


def test_C5_missing_archive_is_unresolved(tmp_path):
    c = V.check_blocking(raw_dir=tmp_path)
    assert c["status"] == "unresolved" and not c["pass"]
    assert all(r["window_status"] == "unavailable" and r["naive"] is None for r in c["rows"])
    assert not list(tmp_path.iterdir())


def test_M3_enumeration_argument_is_beta(monkeypatch):
    def exact_stub(L, beta, *, distribution):
        assert L == 8 and distribution and beta == V.exact.TC
        return V.TABLE_B[L]

    def estimate_stub(*args):
        return {**V.TABLE_B[8], "U": 0}

    monkeypatch.setattr(V.exact, "transfer_matrix", exact_stub)
    monkeypatch.setattr(V.core, "run_chain", lambda *a: SimpleNamespace(E=[], M=[], beta=V.exact.TC,
                                                                 acceptance_rate=0.0))
    monkeypatch.setattr(V.errors, "chain_error", estimate_stub)
    assert V.check_L8_mc_at_Tc(k=2)["pass"]
