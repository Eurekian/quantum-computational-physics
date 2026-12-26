# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Unit tests for src/hamiltonian.py (conventions, stage A).

The heavy weapon is test_sector_spectrum_vs_independent_dense_ed: src's
sparse sector spectrum against the Pauli-kron dense construction of
tests/reference_ed.py for several (N, J2, Delta) -- an independent route for
every H-level defect (bond bookkeeping, signs, Delta, off-diagonal J/2).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("src.hamiltonian", reason="src/hamiltonian.py not delivered yet")
from src.basis import build_index, popcount, sector_states, translation_permutation
from src.hamiltonian import bonds, build_hamiltonian, zeeman_diagonal
from src.params import Params

from helpers import call_mutant
from reference_ed import dense_hamiltonian, sector_states_ref, sector_submatrix


def make_sector(N, n_up):
    st = sector_states(N, n_up)
    return st, build_index(st)


def sector_spectrum(p: Params, N: int, n_up: int, mutant=None):
    st, idx = make_sector(N, n_up)
    H = call_mutant(build_hamiltonian, p.with_(N=N), st, idx, mutant=mutant)
    return np.linalg.eigvalsh(H.toarray()), H, st, idx


# ---------------------------------------------------------------- bonds --
def test_bonds_counts():
    assert bonds(2, 1) == ((0, 1),)
    assert bonds(3, 1) == ((0, 1), (0, 2), (1, 2))
    assert bonds(4, 1) == ((0, 1), (0, 3), (1, 2), (2, 3))
    assert set(bonds(4, 2)) == {(0, 2), (1, 3)}
    assert len(bonds(4, 2)) == 2
    assert len(bonds(16, 1)) == 16
    assert len(bonds(16, 2)) == 16
    assert bonds(2, 2) == (), "dist-2 on N=2 is a self-pair and must vanish"
    for N in range(2, 17):
        for dist in (1, 2):
            for (i, j) in bonds(N, dist):
                assert i != j, "self pairs must be dropped"


# ------------------------------------------------------------ hermiticity --
@pytest.mark.parametrize("N", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("J2,delta", [(0.0, 1.0), (0.5, 1.0), (0.5, 0.5), (0.0, 0.0)])
def test_hermiticity_exact(N, J2, delta):
    p = Params(N=N, J1=1.0, J2=J2, delta=delta)
    st, idx = make_sector(N, N // 2)
    H = build_hamiltonian(p, st, idx)
    assert abs(H - H.T).max() == 0.0, "H real symmetric to the last bit"


# ------------------------------------------------------- analytic checks --
def test_N2_full_spectrum():
    """Benchmark check 1: N=2 spectrum {−3J1/4, +J1/4 ×3}; catches the double-bond trap."""
    p = Params(N=2)
    eigs = np.sort(np.concatenate([sector_spectrum(p, 2, n)[0] for n in (0, 1, 2)]))
    np.testing.assert_allclose(eigs, [-0.75, 0.25, 0.25, 0.25], atol=1e-12)


def test_N4_heisenberg_ground_state():
    p = Params(N=4, J2=0.0, delta=1.0)
    w, *_ = sector_spectrum(p, 4, 2)
    assert w[0] == pytest.approx(-2.0, abs=1e-12), "E0(N=4 Heisenberg ring) = -2 J1 exactly"


def test_N8_majumdar_ghosh_energy():
    p = Params(N=8, J2=0.5, delta=1.0)
    w, *_ = sector_spectrum(p, 8, 4)
    assert w[0] == pytest.approx(-3.0, abs=1e-10), "E0(MG, N=8) = -3N/8 = -3.0"


# --------------------------------------------------------------- U(1) ----
@pytest.mark.parametrize("N,J2", [(6, 0.0), (6, 0.5), (8, 0.5)])
def test_u1_sector_conservation(N, J2):
    p = Params(N=N, J2=J2)
    st, idx = make_sector(N, N // 2)
    H = build_hamiltonian(p, st, idx).tocoo()
    for r, c in zip(H.row, H.col):
        assert popcount(int(st[r])) == popcount(int(st[c])), "matrix element crosses Sz sectors"


# ------------------------------------------------ translation invariance --
@pytest.mark.parametrize("N,J2", [(4, 0.0), (4, 0.5), (6, 0.0), (6, 0.5), (8, 0.5)])
def test_commutator_HT_is_zero(N, J2):
    """C05: [H, T] = 0 by permutation conjugation (exact zeros expected)."""
    p = Params(N=N, J2=J2)
    st, idx = make_sector(N, N // 2)
    H = build_hamiltonian(p, st, idx)
    Tp = translation_permutation(st, idx, N)
    D = len(st)
    P = sp.csr_matrix((np.ones(D), (Tp, np.arange(D))), shape=(D, D))
    comm = (H @ P - P @ H).tocoo()
    assert comm.data.size == 0 or abs(comm).max() == 0.0


# --------------------------------------- independent dual-route spectrum --
@pytest.mark.parametrize(
    "N,J2,delta",
    [(4, 0.0, 1.0), (4, 0.5, 1.0), (6, 0.0, 1.0), (6, 0.5, 1.0),
     (6, 0.5, 0.5), (8, 0.0, 1.0), (8, 0.5, 1.0), (8, 0.0, 0.0), (8, 0.3, 0.7)],
)
def test_sector_spectrum_vs_independent_dense_ed(N, J2, delta):
    p = Params(N=N, J1=1.0, J2=J2, delta=delta)
    w_src, *_ = sector_spectrum(p, N, N // 2)
    w_ref = np.linalg.eigvalsh(
        sector_submatrix(dense_hamiltonian(N, 1.0, J2, delta), sector_states_ref(N, N // 2))
    )
    np.testing.assert_allclose(w_src, w_ref, atol=1e-12)


# --------------------------------------------------------------- Zeeman ----
def test_zeeman_diagonal():
    sz = np.array([-1.0, 0.0, 1.5])
    np.testing.assert_allclose(zeeman_diagonal(0.7, sz), -0.7 * sz, atol=1e-15)
    np.testing.assert_allclose(zeeman_diagonal(0.0, sz), 0.0, atol=0)


# ------------------------------------------------------------ mutants ----
def test_mutant_no_dedup_doubles_N2_spectrum():
    """M10 baseline: undeduplicated bond list doubles the N=2 coupling."""
    p = Params(N=2)
    eigs = np.sort(np.concatenate(
        [sector_spectrum(p, 2, n, mutant="no_dedup")[0] for n in (0, 1, 2)]))
    np.testing.assert_allclose(eigs, [-1.5, 0.5, 0.5, 0.5], atol=1e-12)
    # baseline (no mutant) stays healthy -- asserted in test_N2_full_spectrum


@pytest.mark.parametrize("func,args,kw", [
    ("build_hamiltonian", None, None),
])
def test_mutant_unknown_name_raises_valueerror(func, args, kw):
    """D1 contract: a typo'd mutant must raise, not silently run healthy code."""
    p = Params(N=4)
    st, idx = make_sector(4, 2)
    with pytest.raises(ValueError, match="mutant"):
        call_mutant(build_hamiltonian, p, st, idx, mutant="defininitely_a_typo")
    with pytest.raises(ValueError, match="mutant"):
        call_mutant(zeeman_diagonal, 1.0, np.array([0.0]), mutant="typo")
