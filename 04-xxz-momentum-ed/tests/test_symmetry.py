# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Unit tests for src/symmetry.py (conventions, stage A).

Golden data:
  * N=4 full-space Check table, slide page 8 (16 x 3, hardcoded);
  * N=4 per-k dimensions (6, 3, 4, 3), slide page 10;
  * N=6 Sz=0 sector: 4 orbits, R distribution {6: 3, 2: 1}, dims (4,3,3,4,3,3)
    (notes appendix E2);
  * src H_k against the naive triple-loop construction of reference_ed.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

pytest.importorskip("src.symmetry", reason="src/symmetry.py not delivered yet")
from src.basis import build_index, rot, sector_states
from src.hamiltonian import build_hamiltonian
from src.params import Params
from src.symmetry import (
    OrbitData,
    block_dims,
    build_A,
    build_Y,
    build_momentum_block,
    check_table,
    hermiticity_defect,
    momentum_reps,
    orbit_data,
)

from helpers import call_mutant
from reference_ed import naive_momentum_block, orbit_info, rot_ref

# Slide page 8, N=4: columns [is_rep, representative, shift]
CHECK_TABLE_N4 = np.array([
    [1, 0, 0], [1, 1, 0], [0, 1, 1], [1, 3, 0],
    [0, 1, 2], [1, 5, 0], [0, 3, 1], [1, 7, 0],
    [0, 1, 3], [0, 3, 3], [0, 5, 1], [0, 7, 3],
    [0, 3, 2], [0, 7, 2], [0, 7, 1], [1, 15, 0],
])


@pytest.fixture(scope="module")
def sector(N=6, n_up=3):
    st = sector_states(N, n_up)
    return N, st, build_index(st)


def orbit_of(states, N):
    return orbit_data(np.asarray(states, dtype=np.int64), N)


# ------------------------------------------------------------- Check table --
def test_check_table_N4_matches_slide():
    np.testing.assert_array_equal(check_table(4), CHECK_TABLE_N4)


def test_check_table_consistency_relation():
    """Check[i, 2] = j  <=>  i = rot(Check[i, 1], j)  (notes page 8)."""
    tab = check_table(4)
    for i in range(16):
        assert rot(int(tab[i, 1]), 4, int(tab[i, 2])) == i


# -------------------------------------------------------------- orbit_data --
@pytest.mark.parametrize("N", [4, 6, 8, 10])
def test_orbit_data_consistency(N):
    st = sector_states(N, N // 2)
    od = orbit_of(st, N)
    reps = od.reps
    assert np.all(np.diff(reps) > 0), "representatives must be ascending"
    for i, s in enumerate(st):
        r = reps[od.rep_index[i]]
        assert rot(int(r), N, int(od.shift[i])) == int(s), "state = rot(rep, shift)"
        assert int(r) <= int(s), "representative is the orbit minimum"
        assert N % od.period[i] == 0, "orbit length divides N"
    np.testing.assert_array_equal(od.R_reps, od.period[np.searchsorted(st, reps)])


def test_orbit_data_matches_independent_reference(sector):
    N, st, idx = sector
    od = orbit_of(st, N)
    reps_ref, rep_of, shift_of, period_of = orbit_info(st, N)
    np.testing.assert_array_equal(od.reps, reps_ref)
    np.testing.assert_array_equal(
        od.reps[od.rep_index], [rep_of[int(s)] for s in st])
    np.testing.assert_array_equal(od.shift, [shift_of[int(s)] for s in st])
    np.testing.assert_array_equal(od.period, [period_of[int(s)] for s in st])


def test_N6_Sz0_orbit_census(sector):
    """Appendix E2: dim 20, 4 orbits, R distribution {6: 3, 2: 1}."""
    N, st, idx = sector
    od = orbit_of(st, N)
    assert len(st) == 20
    assert len(od.reps) == 4
    assert Counter(od.R_reps.tolist()) == {6: 3, 2: 1}


def test_N6_Sz0_block_dims(sector):
    N, st, idx = sector
    np.testing.assert_array_equal(block_dims(orbit_of(st, N), N), [4, 3, 3, 4, 3, 3])
    assert block_dims(orbit_of(st, N), N).sum() == len(st) == 20  # C07


def test_N4_full_space_block_dims():
    st = np.arange(16, dtype=np.int64)
    np.testing.assert_array_equal(block_dims(orbit_of(st, 4), 4), [6, 3, 4, 3])
    assert block_dims(orbit_of(st, 4), 4).sum() == 16


@pytest.mark.parametrize("N", [4, 6, 8, 10, 12])
def test_block_dims_sum_equals_sector_dim(N):
    for n_up in {1, N // 2, N - 1}:
        st = sector_states(N, n_up)
        assert block_dims(orbit_of(st, N), N).sum() == len(st)


# --------------------------------------------------------- momentum_reps --
def test_momentum_reps_filter(sector):
    N, st, idx = sector
    od = orbit_of(st, N)
    for k in range(N):
        kept_idx, R_kept = momentum_reps(od, k, N)
        expect = [a for a in range(len(od.reps)) if (k * od.R_reps[a]) % N == 0]
        np.testing.assert_array_equal(kept_idx, expect)
        np.testing.assert_array_equal(R_kept, od.R_reps[expect])
        assert len(kept_idx) == int(block_dims(od, N)[k])


# --------------------------------------------------------------- build_A --
def test_build_A_direction_and_values(sector):
    N, st, idx = sector
    od = orbit_of(st, N)
    for k in (0, 2, 3):
        kept_idx, _ = momentum_reps(od, k, N)
        kept_reps = od.reps[kept_idx]
        A = build_A(kept_reps, N, idx)
        assert A.dtype == np.int32 and A.shape == (len(kept_reps), N)
        for a, r in enumerate(kept_reps):
            for j in range(N):
                assert A[a, j] == idx[rot_ref(int(r), N, -j)], "A[a,j] = index[rot(r_a, -j)]"


# --------------------------------------------------------------- build_Y --
@pytest.mark.parametrize("J2", [0.0, 0.5])
def test_build_Y_equals_H_on_representatives(sector, J2):
    N, st, idx = sector
    H = build_hamiltonian(Params(N=N, J2=J2), st, idx)
    od = orbit_of(st, N)
    kept_idx, _ = momentum_reps(od, 0, N)
    kept_reps = od.reps[kept_idx]
    Y = build_Y(H, kept_reps, idx)
    assert Y.dtype == np.float64, "Y must stay real (PLAN 6.1: halves the memory)"
    assert Y.shape == (len(st), len(kept_reps))
    Hd = H.toarray()
    for b, r in enumerate(kept_reps):
        np.testing.assert_allclose(Y[:, b], Hd[:, idx[int(r)]], atol=1e-15)


# ----------------------------------------------------- build H_k and compare --
@pytest.mark.parametrize("N,J2", [(4, 0.0), (4, 0.5), (6, 0.0), (6, 0.5), (8, 0.0), (8, 0.5)])
def test_build_momentum_block_vs_naive_reference(N, J2):
    """src H_k vs the independent triple-loop construction, every k."""
    p = Params(N=N, J2=J2)
    st = sector_states(N, N // 2)
    idx = build_index(st)
    H = build_hamiltonian(p, st, idx)
    od = orbit_of(st, N)
    Href = H.toarray()
    for k in range(N):
        kept_idx, R_kept = momentum_reps(od, k, N)
        kept_reps = od.reps[kept_idx]
        A = build_A(kept_reps, N, idx)
        Y = build_Y(H, kept_reps, idx)
        Hk = build_momentum_block(A, Y, R_kept, k, N)
        Hk_ref, kept_ref, R_ref = naive_momentum_block(Href, st, idx, k, N)
        assert Hk.dtype == np.complex128
        np.testing.assert_array_equal(kept_reps, kept_ref)
        np.testing.assert_array_equal(R_kept, R_ref)
        np.testing.assert_allclose(Hk, Hk_ref, atol=1e-12)
        assert hermiticity_defect(Hk) <= 1e-13


def test_hermiticity_defect_detects_asymmetry():
    M = np.array([[0.0, 1.0], [2.0, 0.0]], dtype=complex)
    assert hermiticity_defect(M) == pytest.approx(1.0)
    assert hermiticity_defect(np.eye(3)) == 0.0


# --------------------------------------------------------------- mutants ----
def test_mutant_unknown_names_raise():
    N = 4
    st = sector_states(N, 2)
    idx = build_index(st)
    od = orbit_of(st, N)
    kept_idx, R = momentum_reps(od, 0, N)
    reps = od.reps[kept_idx]
    A = build_A(reps, N, idx)
    with pytest.raises(ValueError, match="mutant"):
        call_mutant(momentum_reps, od, 0, N, mutant="nope")
    with pytest.raises(ValueError, match="mutant"):
        call_mutant(build_A, reps, N, idx, mutant="nope")
    Y = build_Y(build_hamiltonian(Params(N=N), st, idx), reps, idx)
    with pytest.raises(ValueError, match="mutant"):
        call_mutant(build_momentum_block, A, Y, R, 0, N, mutant="nope")


def test_rot_mutant_noncyclic_is_not_a_ring_translation():
    """M8 at unit level: the truncated shift breaks T^N = identity."""
    N = 8
    healthy = all(rot(s, N, N) == s for s in range(2**N))
    assert healthy
    broken = [call_mutant(rot, s, N, 1, mutant="noncyclic") for s in (1, 2, 4)]
    assert broken == [0, 1, 2], "s >> 1 truncation drops bit 0"
    # a full-space translation built from the mutant cannot satisfy T^N = 1
    mapping = {s: call_mutant(rot, s, N, 1, mutant="noncyclic") for s in range(2**N)}
    assert len(set(mapping.values())) < 2**N, "truncated shift is not injective"
