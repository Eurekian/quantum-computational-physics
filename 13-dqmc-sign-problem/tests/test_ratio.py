# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import numpy as np
import pytest

import independent_ref as ref
from src.checks import check_ratio_formula
from src.dqmc import DQMCParams, ratio_bruteforce, ratio_formula
from src.model import make_chain


def test_ratio_check_passes_and_is_discriminative():
    res = check_ratio_formula()
    assert res["passed"], res
    m = res["measured"]
    assert m["n_trials"] == 40
    assert m["selected_dev"] < 1e-8
    cand = m["candidate_max_dev"]
    assert cand["Gl_ii"] < 1e-8
    for name in ("G0_ii", "one_minus_Gl_ii", "one_minus_G0_ii"):
        assert cand[name] > 1e-2, (name, cand[name])


@pytest.mark.parametrize("mutant", ["ratio_one_minus_G", "ratio_missing_factor2", "ratio_wrong_slice_G0"])
def test_ratio_mutants_fail(mutant):
    res = check_ratio_formula(mutant=mutant)
    assert not res["passed"], mutant
    assert res["measured"]["selected_dev"] > 1e-2


def test_ratio_unknown_mutant_raises():
    with pytest.raises(ValueError):
        check_ratio_formula(mutant="bad")


def test_bruteforce_ratio_matches_independent_ref():
    lat = make_chain(4)
    L = 6
    params = DQMCParams(lat=lat, U=4.0, beta=L * 0.125, dtau=0.125, mu=0.3,
                        n_therm=0, n_meas=2, n_bins=2, seed=4)
    rng = np.random.default_rng(11)
    s = (rng.integers(0, 2, size=(L, 4)).astype(float) * 2.0 - 1.0)
    for _ in range(8):
        l = int(rng.integers(0, L))
        i = int(rng.integers(0, 4))
        got = ratio_bruteforce(params, s, l, i)
        rr = ref.ref_ratio_bruteforce(lat.K, 4.0, 0.3, 0.125, s, l, i)
        assert abs(got["R_up"] - rr["R_up"]) < 1e-10
        assert abs(got["R_dn"] - rr["R_dn"]) < 1e-10
        assert abs(got["R"] - rr["R"]) < 1e-10
        # formula with correct slice G
        lam = ref.ref_lambda(4.0, 0.125)
        s_old = float(s[l, i])
        Gu = ref.ref_green_slice(lat.K, 4.0, 0.3, 0.125, s, l, +1)
        Gd = ref.ref_green_slice(lat.K, 4.0, 0.3, 0.125, s, l, -1)
        Ru = ratio_formula(Gu[i, i], +1, lam, s_old)
        Rd = ratio_formula(Gd[i, i], -1, lam, s_old)
        assert abs(Ru - rr["R_up"]) < 1e-9
        assert abs(Rd - rr["R_dn"]) < 1e-9


def test_ratio_formula_unknown_mutant_raises():
    with pytest.raises(ValueError):
        ratio_formula(0.5, 1, 0.7, 1.0, mutant="bogus")
