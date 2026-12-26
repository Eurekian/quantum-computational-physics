# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Unit tests for src/solvers.py (conventions, stage A).

src/solvers.reconstruct_state is validated against the independent
reconstruction of reference_ed.reconstruct_ref (orbit data taken from the
reference module, not from src/symmetry) and against the exact T-eigenvalue
relation  T psi = exp(-2*pi*i*k/N) psi  (PLAN check C10).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("src.solvers", reason="src/solvers.py not delivered yet")
from src.basis import build_index, sector_states, translation_permutation
from src.hamiltonian import build_hamiltonian
from src.params import Params
from src.solvers import (
    apply_T,
    block_spectrum,
    ground_energy_vs_sz,
    ground_state_u1,
    reconstruct_state,
)

from reference_ed import (
    dense_hamiltonian,
    naive_momentum_block,
    orbit_info,
    reconstruct_ref,
    sector_states_ref,
    sector_submatrix,
)


@pytest.fixture(scope="module")
def sector6():
    N, n_up = 6, 3
    st = sector_states(N, n_up)
    idx = build_index(st)
    H = build_hamiltonian(Params(N=N), st, idx)
    return N, st, idx, H


# ------------------------------------------------------------- eigsh ----
@pytest.mark.parametrize("N,J2", [(4, 0.0), (4, 0.5), (6, 0.5), (8, 0.0), (8, 0.5)])
def test_ground_state_u1_matches_dense(N, J2):
    p = Params(N=N, J2=J2)
    st = sector_states(N, N // 2)
    idx = build_index(st)
    H = build_hamiltonian(p, st, idx)
    nev = 6
    evals, evecs, resid = ground_state_u1(p, st, idx, H, nev=nev, seed=0)
    dense = np.linalg.eigvalsh(H.toarray())
    np.testing.assert_allclose(evals, dense[:nev], atol=1e-12)
    assert np.all(resid <= 1e-9), f"Lanczos residuals too large: {resid.max():.2e}"
    assert np.allclose(np.linalg.norm(evecs, axis=0), 1.0)


def test_ground_state_u1_reproducible(sector6):
    N, st, idx, H = sector6
    p = Params(N=N)
    a = ground_state_u1(p, st, idx, H, nev=4, seed=0)
    b = ground_state_u1(p, st, idx, H, nev=4, seed=0)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1].shape == b[1].shape and np.allclose(a[1], b[1])
    # a different seed still gives the same eigenvalues (not necessarily vectors)
    c = ground_state_u1(p, st, idx, H, nev=4, seed=7)
    np.testing.assert_allclose(a[0], c[0], atol=1e-10)


# -------------------------------------------------------- block_spectrum --
def test_block_spectrum_ascending_and_matches_eigvalsh(sector6):
    N, st, idx, H = sector6
    Href = sector_submatrix(dense_hamiltonian(N), [int(s) for s in st])
    Hk, _, _ = naive_momentum_block(Href, st, idx, 2, N)
    w = block_spectrum(Hk)
    assert np.all(np.diff(w) >= -1e-14), "block_spectrum must be ascending"
    np.testing.assert_allclose(w, np.linalg.eigvalsh(Hk), atol=1e-13)


# ------------------------------------------------------ reconstruct_state --
@pytest.mark.parametrize("N", [4, 6, 8])
@pytest.mark.parametrize("J2", [0.0, 0.5])
def test_reconstruct_state_norm_and_T_eigenvalue(N, J2):
    """C10 at unit level: every block eigenvector reconstructs to a sector
    vector of norm 1 with T psi = exp(-2*pi*i*k/N) psi."""
    p = Params(N=N, J2=J2)
    st = sector_states(N, N // 2)
    idx = build_index(st)
    H = build_hamiltonian(p, st, idx).toarray()
    reps, _, _, period_of = orbit_info(st, N)
    Tp = translation_permutation(st, idx, N)
    for k in range(N):
        kept = [r for r in reps if (k * period_of[r]) % N == 0]
        R = [float(period_of[r]) for r in kept]
        Hk, _, _ = naive_momentum_block(H, st, idx, k, N)
        w, v = np.linalg.eigh(Hk)
        for col in (0, len(kept) - 1):  # lowest and highest eigenvector
            psi_src = reconstruct_state(v[:, col], np.array(kept), np.array(R),
                                        k, N, idx, len(st))
            psi_ref = reconstruct_ref(v[:, col], kept, R, k, N, idx, len(st))
            assert np.linalg.norm(psi_src) == pytest.approx(1.0, abs=1e-12)
            np.testing.assert_allclose(psi_src, psi_ref, atol=1e-12)
            Tpsi = apply_T(psi_src, Tp)
            expected = np.exp(-2j * np.pi * k / N) * psi_src
            assert np.linalg.norm(Tpsi - expected) <= 1e-10


def test_apply_T_convention(sector6):
    """(T psi)[T_perm[i]] = psi[i]: the unit vector of state i maps to that of
    its translated partner (N=6 example: 7 -> 14)."""
    N, st, idx, H = sector6
    Tp = translation_permutation(st, idx, N)
    e = np.zeros(len(st))
    e[idx[7]] = 1.0
    out = apply_T(e, Tp)
    assert out[idx[14]] == 1.0 and out.sum() == 1.0


# --------------------------------------------------- E0 vs Sz (m(h)) ----
def test_ground_energy_vs_sz_matches_dense():
    N = 6
    p = Params(N=N, J2=0.0)
    sz_list = [-3 + 0.5 * i for i in range(7)]  # -3 .. +3 in half steps
    got = ground_energy_vs_sz(p, N, sz_list)
    for sz in sz_list:
        n_up = int(round(sz + N / 2))
        ref = np.linalg.eigvalsh(
            sector_submatrix(dense_hamiltonian(N, 1, 0, 1), sector_states_ref(N, n_up))
        )[0]
        assert got[float(sz)] == pytest.approx(ref, abs=1e-10), f"Sz={sz}"


def test_ground_energy_vs_sz_N8_MG():
    N = 8
    p = Params(N=N, J2=0.5)
    got = ground_energy_vs_sz(p, N, [0.0, 1.0])
    assert got[0.0] == pytest.approx(-3.0, abs=1e-10)
    assert got[1.0] > -3.0, "Sz=1 sector must lie above the singlet ground state"
