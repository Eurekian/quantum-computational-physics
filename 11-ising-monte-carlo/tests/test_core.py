# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import numpy as np
import pytest
from src import ising_core as C


def random_spins(L, seed=0):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L)).astype(np.int8)


def test_geometry_counts():
    for L in (3, 4, 8):
        g = C.geometry_2d(L)
        assert g.N == L * L
        assert g.bonds.shape[0] == 2 * L * L
        assert g.nn.shape == (L * L, 4)
    g = C.geometry_2d(5, pbc=False)
    # open 5x5: 2*5*4 = 40 bonds; corner degree 2
    assert g.bonds.shape[0] == 40
    assert (g.nn >= 0).sum(axis=1).min() == 2
    assert (g.nn >= 0).sum(axis=1).max() == 4
    g1 = C.geometry_chain1d(10)
    assert g1.bonds.shape[0] == 10


@pytest.mark.parametrize("L,pbc", [(4, True), (5, False), (6, True)])
def test_delta_equals_energy_difference(L, pbc):
    g = C.geometry_2d(L, pbc=pbc)
    s = random_spins(L)
    for j in range(L * L):
        d = C.delta_E(s, j, g)
        a, b = divmod(j, L)
        old = s.copy()
        new = s.copy()
        new[a, b] = -new[a, b]
        assert d == C.total_energy(new, g) - C.total_energy(old, g)


def test_delta_1d_equals_energy_difference():
    for N in (5, 10):
        g = C.geometry_chain1d(N)
        rng = np.random.Generator(np.random.PCG64(3))
        s = rng.choice(np.array([-1, 1], dtype=np.int8), size=N).astype(np.int8)
        for j in range(N):
            old = C.total_energy(s, g)
            s2 = s.copy()
            s2[j] = -s2[j]
            assert C.delta_E(s, j, g) == C.total_energy(s2, g) - old


def test_detailed_balance_ratio():
    beta = 0.43
    g = C.geometry_2d(4)
    s = random_spins(4, seed=7)
    for j in (0, 5, 15):
        dE = C.delta_E(s, j, g)
        s2 = s.copy().ravel()
        s2[j] = -s2[j]
        s2 = s2.reshape(4, 4)
        dE2 = C.delta_E(s2, j, g)
        assert dE2 == -dE
        # Metropolis acceptance ratio must equal exp(-beta dE)
        A1 = min(1.0, np.exp(-beta * dE))
        A2 = min(1.0, np.exp(-beta * dE2))
        assert A1 / A2 == pytest.approx(np.exp(-beta * dE), rel=1e-12)


def test_sweep_bookkeeping():
    rng = np.random.Generator(np.random.PCG64(11))
    for L, mode in ((4, "checkerboard"), (3, "random")):
        g = C.geometry_2d(L)
        s = rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L)).astype(np.int8)
        E = C.total_energy(s, g)
        M = int(s.sum())
        sw = C.sweep_checkerboard if mode == "checkerboard" else C.sweep_random
        for _ in range(30):
            s, a, at, dE, dM = sw(s, 0.44, rng, g)
            E += dE
            M += dM
            assert at == L * L
        assert E == C.total_energy(s, g)
        assert M == int(s.sum())


def test_checkerboard_rejects_odd_L():
    g = C.geometry_2d(3)
    rng = np.random.Generator(np.random.PCG64(1))
    s = np.ones((3, 3), dtype=np.int8)
    with pytest.raises(ValueError):
        C.sweep_checkerboard(s, 0.44, rng, g)


def test_unknown_mutants_raise():
    rng = np.random.Generator(np.random.PCG64(1))
    s = np.ones((4, 4), dtype=np.int8)
    g = C.geometry_2d(4)
    with pytest.raises(ValueError):
        C.geometry_2d(4, mutant="nope")
    with pytest.raises(ValueError):
        C.delta_E(s, 0, g, mutant="nope")
    with pytest.raises(ValueError):
        C.sweep_checkerboard(s, 0.5, rng, g, mutant="nope")
    with pytest.raises(ValueError):
        C.run_chain(4, 2.0, 10, 1, mutant="nope")


def test_run_chain_is_reproducible():
    a = C.run_chain(4, 2.269, 500, 12345)
    b = C.run_chain(4, 2.269, 500, 12345)
    assert np.array_equal(a.E, b.E) and np.array_equal(a.M, b.M)
    c = C.run_chain(4, 2.269, 500, 12346)
    assert not np.array_equal(a.E, c.E)
