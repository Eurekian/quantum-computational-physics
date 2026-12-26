# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Cross-check src ED against the independent Kronecker JW implementation."""
import numpy as np
import pytest

import independent_ref as ref
from src.ed import ed_ground_energy, ed_thermo
from src.model import make_chain, make_square_2d


def test_dimer_ground_energy():
    lat = make_chain(2)
    assert len(lat.bonds) == 1
    e = ed_ground_energy(lat, U=4.0, mu=0.0)
    assert abs(e - (-2.8284271247461903)) < 1e-6


def test_chain_bonds_and_k_matrix():
    lat = make_chain(4)
    assert lat.bonds == ((0, 1), (1, 2), (2, 3), (0, 3))
    assert np.allclose(lat.K, lat.K.T)
    assert np.count_nonzero(lat.K) == 8
    lat2 = make_square_2d(4, 4)
    assert lat2.N == 16 and len(lat2.bonds) == 32


@pytest.mark.parametrize("mu", [0.0, 0.5, 0.8, 1.2])
def test_ed_vs_independent_ref(mu):
    lat = make_chain(4)
    res = ed_thermo(lat, U=4.0, beta=4.0, mu=mu)
    ref_res = ref.ref_ed_thermo(4, 4.0, mu, ref.ref_chain_bonds(4), 4.0, 1.0)
    for key in ("E", "K", "V", "N", "n", "d"):
        assert abs(res[key] - ref_res[key]) < 1e-10, (mu, key, res[key], ref_res[key])
    assert res["herm_err"] < 1e-12
    assert res["dim"] == 256
    assert abs(res["E"] - (res["K"] + res["V"] - mu * res["N"])) < 1e-9


def test_ed_u0_free_fermion():
    lat = make_chain(4)
    res = ed_thermo(lat, U=0.0, beta=4.0, mu=0.0)
    assert abs(res["E"] - (-3.997317198956268)) < 1e-6
    assert abs(res["n"] - 1.0) < 1e-12
    # free fermions: d = (1/N) sum_i G_ii^2 and G_ii = 0.5 at half filling
    assert abs(res["d"] - 0.25) < 1e-10


def test_ed_unknown_mutant_raises():
    lat = make_chain(2)
    with pytest.raises(ValueError):
        ed_thermo(lat, U=4.0, beta=4.0, mu=0.0, mutant="bogus")
