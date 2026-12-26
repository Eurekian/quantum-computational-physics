# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import numpy as np
import pytest

import independent_ref as ref
from src.checks import check_u0_weight
from src.dqmc import DQMCParams, weight_and_sign
from src.model import B_slice, hs_lambda, make_chain, product_B, transfer_matrix


def _random_s(L, N, seed=5):
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2, size=(L, N)).astype(float) * 2.0 - 1.0)


def test_weight_matches_independent_ref():
    lat = make_chain(4)
    L = 6
    p = DQMCParams(lat=lat, U=4.0, beta=L * 0.125, dtau=0.125, mu=0.3,
                   n_therm=0, n_meas=2, n_bins=2, seed=1)
    s = _random_s(L, 4)
    got = weight_and_sign(p, s)
    rw = ref.ref_weight(lat.K, 4.0, 0.3, 0.125, s, t=1.0)
    assert got["sign"] == 1
    assert abs(got["abs_w"] - rw["abs_w"]) / rw["abs_w"] < 1e-12
    assert abs(got["det_up"] - rw["det_up"]) / abs(rw["det_up"]) < 1e-12
    assert abs(got["det_dn"] - rw["det_dn"]) / abs(rw["det_dn"]) < 1e-12
    assert np.allclose(got["M_up"], rw["M_up"], atol=1e-12)
    assert np.allclose(got["M_dn"], rw["M_dn"], atol=1e-12)


def test_attractive_weight_matches_independent_ref():
    lat = make_chain(4)
    L = 6
    U, mu, dt = -4.0, 0.5, 0.125
    p = DQMCParams(lat=lat, U=U, beta=L * dt, dtau=dt, mu=mu,
                   n_therm=0, n_meas=2, n_bins=2, seed=1)
    s = _random_s(L, 4, seed=9)
    got = weight_and_sign(p, s)
    rw = ref.ref_weight(lat.K, U, mu, dt, s, t=1.0)
    assert got["sign"] == 1
    assert np.allclose(got["M_up"], got["M_dn"], atol=0)
    assert abs(got["abs_w"] - rw["abs_w"]) / rw["abs_w"] < 1e-12
    assert abs(got["logabs"] - np.log(rw["abs_w"])) < 1e-10


def test_product_order_and_reverse_mutant():
    rng = np.random.default_rng(3)
    N, L = 4, 5
    Bs = [rng.normal(size=(N, N)) for _ in range(L)]
    M = product_B(Bs)
    M_explicit = Bs[-1]
    for b in Bs[-2::-1]:
        M_explicit = M_explicit @ b
    assert np.allclose(M, M_explicit, atol=1e-12)
    M_rev = product_B(Bs, mutant="b_product_reverse")
    M_rev_explicit = Bs[0]
    for b in Bs[1:]:
        M_rev_explicit = M_rev_explicit @ b
    assert np.allclose(M_rev, M_rev_explicit, atol=1e-12)
    assert not np.allclose(M, M_rev)


def test_B_slice_construction_and_flip_mutant():
    lat = make_chain(4)
    A = transfer_matrix(lat.K, 0.2, 0.125)
    lam = hs_lambda(4.0, 0.125)
    row = np.array([1.0, -1.0, 1.0, -1.0])
    B_up = B_slice(A, lam, row, +1)
    B_dn = B_slice(A, lam, row, -1)
    assert np.allclose(B_up, A @ np.diag(np.exp(lam * row)))
    assert np.allclose(B_dn, A @ np.diag(np.exp(-lam * row)))
    # mutant: down spin gets wrong +lambda
    B_dn_mut = B_slice(A, lam, row, -1, mutant="flip_spin_lam_sign")
    assert np.allclose(B_dn_mut, B_up)


def test_u0_weight_check_and_mutant():
    lat = make_chain(4)
    p0 = DQMCParams(lat=lat, U=0.0, beta=4.0, dtau=0.125, mu=0.0,
                    n_therm=0, n_meas=2, n_bins=2, seed=1)
    r0 = check_u0_weight(p0)
    assert r0["passed"], r0
    p08 = DQMCParams(lat=lat, U=0.0, beta=4.0, dtau=0.125, mu=0.8,
                     n_therm=0, n_meas=2, n_bins=2, seed=1)
    r08 = check_u0_weight(p08)
    assert r08["passed"], r08
    rmut = check_u0_weight(p08, mutant="drop_mu_from_B")
    assert not rmut["passed"]
    assert rmut["max_dev"] > 0.5
    # mu=0 is blind to the mutant (as expected complementarity)
    assert check_u0_weight(p0, mutant="drop_mu_from_B")["passed"]


def test_weight_unknown_mutant_raises():
    lat = make_chain(4)
    p = DQMCParams(lat=lat, U=4.0, beta=0.75, dtau=0.125, mu=0.3,
                   n_therm=0, n_meas=2, n_bins=2, seed=1)
    s = _random_s(6, 4)
    with pytest.raises(ValueError):
        weight_and_sign(p, s, mutant="nonsense")
    with pytest.raises(ValueError):
        hs_lambda(4.0, 0.125, mutant="nonsense")
    with pytest.raises(ValueError):
        transfer_matrix(lat.K, 0.0, 0.125, mutant="nonsense")
    with pytest.raises(ValueError):
        B_slice(np.eye(4), 0.7, np.ones(4), 1, mutant="nonsense")
    with pytest.raises(ValueError):
        product_B([np.eye(4)], mutant="nonsense")


def test_signed_exp_overflow_preserves_individual_sign():
    from src.dqmc import _signed_exp
    import math
    assert _signed_exp(+1, 800.0) == math.inf
    assert _signed_exp(-1, 800.0) == -math.inf
    assert abs(_signed_exp(-1, 2.0) - (-math.exp(2.0))) < 1e-15
