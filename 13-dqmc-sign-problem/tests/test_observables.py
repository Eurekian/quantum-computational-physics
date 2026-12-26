# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import numpy as np
import pytest

import independent_ref as ref
from src.checks import check_u0_dqmc, check_half_filling
from src.dqmc import DQMCParams, analyze_reweighted, observable_from_G, run_dqmc
from src.model import make_chain


def test_observables_match_independent_ref():
    lat = make_chain(4)
    rng = np.random.default_rng(77)
    N = 4
    Gu = rng.normal(scale=0.2, size=(N, N))
    Gd = rng.normal(scale=0.2, size=(N, N))
    # make diagonals physical-ish
    Gu = 0.5 * np.eye(N) + 0.05 * (Gu + Gu.T)
    Gd = 0.5 * np.eye(N) + 0.05 * (Gd + Gd.T)
    got = observable_from_G(Gu, Gd, lat, mu=0.8, t=1.0, U=4.0)
    rr = ref.ref_observables(Gu, Gd, N, lat.bonds, 0.8, 1.0, 4.0)
    for k in ("K", "V", "N", "n", "d", "E"):
        assert abs(got[k] - rr[k]) < 1e-12, (k, got[k], rr[k])
    got_nomu = observable_from_G(Gu, Gd, lat, mu=0.8, t=1.0, U=4.0,
                                 mutant="missing_mu_in_energy")
    assert abs(got_nomu["E"] - got["E"]) > 1.0  # mu*N is O(1)


def test_reweighting_synthetic_and_mutation():
    # 20 bins of 100 samples; each bin: 75 positive-sign samples with O=2, 25 negative with O=0.
    # <sign>_|w| = 0.75 - 0.25 = 0.5 ; weighted mean = (0.75*2)/(0.5) = 3 ; naive mean = 1.5.
    n_bins = 20
    bin_size = 100
    signs = []
    obs = []
    for _ in range(n_bins):
        signs.extend([1.0] * 75 + [-1.0] * 25)
        obs.extend([2.0] * 75 + [0.0] * 25)
    signs = np.array(signs)
    obs = np.array(obs)
    res = analyze_reweighted({"O": obs}, signs, n_bins=n_bins)
    assert abs(res["observables"]["O"]["mean"] - 3.0) < 1e-12
    assert abs(res["sign"]["mean"] - 0.5) < 1e-12
    assert res["observables"]["O"]["err_bin"] < 1e-12
    res_naive = analyze_reweighted({"O": obs}, signs, n_bins=n_bins, mutant="no_reweight")
    assert abs(res_naive["observables"]["O"]["mean"] - 1.5) < 1e-12
    with pytest.raises(ValueError):
        analyze_reweighted({"O": obs}, signs, n_bins=n_bins, mutant="bogus")


def test_u0_dqmc_check():
    lat = make_chain(4)
    params = DQMCParams(lat=lat, U=0.0, beta=4.0, dtau=0.125, mu=0.0,
                        n_therm=3, n_meas=12, n_bins=4, seed=3)
    res = check_u0_dqmc(params)
    assert res["passed"], res
    assert res["max_dev"] < 1e-6


def test_half_filling_small_run():
    lat = make_chain(4)
    params = DQMCParams(lat=lat, U=4.0, beta=4.0, dtau=0.125, mu=0.0,
                        n_therm=5, n_meas=8, n_bins=4, seed=5)
    res = run_dqmc(params)
    hf = check_half_filling(res)
    assert hf["passed"], hf
    assert hf["measured"]["sign_mean"] == 1.0
    # missing_mu_in_energy mutant must be O(mu*N) ~ 4.8 away from the true ED energy at mu=1.2
    from src.ed import ed_thermo
    e_ref_12 = ed_thermo(lat, U=4.0, beta=4.0, mu=1.2)["E"]
    p_nomu = DQMCParams(lat=lat, U=4.0, beta=4.0, dtau=0.125, mu=1.2,
                        n_therm=2, n_meas=4, n_bins=2, seed=5)
    r_nomu = run_dqmc(p_nomu, mutant="missing_mu_in_energy")
    assert abs(r_nomu["dqmc"]["E"]["mean"] - e_ref_12) > 3.0
