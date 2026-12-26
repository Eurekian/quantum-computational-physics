# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Integration tests: two independent routes to the same spectrum (C09) and
the per-block translation eigenvalue (C10), conventions stage B.

Routes compared (all must agree to <= 1e-10):
  A. src momentum blocks  (orbit_data -> momentum_reps -> build_A/build_Y ->
     build_momentum_block -> block_spectrum), union over k;
  B. src sparse sector H, dense eigvalsh;
  C. tests/reference_ed.py dense Pauli-kron construction (fully independent
     implementation -- catches the case where routes A and B share a bug,
     e.g. mutant M2 drops the J2 bonds from the shared build_hamiltonian).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("src.symmetry", reason="src/symmetry.py not delivered yet")
from src.basis import build_index, sector_states, translation_permutation
from src.hamiltonian import build_hamiltonian
from src.params import Params
from src.solvers import apply_T, block_spectrum, reconstruct_state
from src.symmetry import (
    block_dims,
    build_A,
    build_Y,
    build_momentum_block,
    momentum_reps,
    orbit_data,
)

from reference_ed import block_dims_ref, dense_hamiltonian, sector_states_ref, sector_submatrix


def block_ensemble(N, J2, delta=1.0, n_up=None, p_mutant=None, blk_mutant=None):
    """Union over k of block spectra from the src pipeline.

    Returns (union, dims, blocks) where blocks[k] = (H_k, kept_reps, R_kept).
    """
    n_up = N // 2 if n_up is None else n_up
    p = Params(N=N, J1=1.0, J2=J2, delta=delta)
    st = sector_states(N, n_up)
    idx = build_index(st)
    H = build_hamiltonian(p, st, idx) if p_mutant is None else build_hamiltonian(
        p, st, idx, mutant=p_mutant)
    od = orbit_data(st, N)
    evals, dims, blocks = [], [], []
    for k in range(N):
        kept_idx, R_kept = momentum_reps(od, k, N)
        kept_reps = od.reps[kept_idx]
        A = build_A(kept_reps, N, idx)
        Y = build_Y(H, kept_reps, idx)
        Hk = build_momentum_block(A, Y, R_kept, k, N) if blk_mutant is None else \
            build_momentum_block(A, Y, R_kept, k, N, mutant=blk_mutant, self_check=False)
        evals.append(block_spectrum(Hk))
        dims.append(len(kept_reps))
        blocks.append((Hk, kept_reps, R_kept))
    return np.sort(np.concatenate(evals)), np.array(dims), blocks


# ---------------------------------------------------------------- C07/C09 --
@pytest.mark.parametrize("N,J2", [(4, 0.0), (4, 0.5), (6, 0.0), (6, 0.5), (8, 0.0), (8, 0.5)])
def test_block_union_vs_sector_ed_and_independent_dense(N, J2):
    union, dims, _ = block_ensemble(N, J2)
    st = sector_states(N, N // 2)
    idx = build_index(st)
    p = Params(N=N, J2=J2)
    sector_dense = np.linalg.eigvalsh(build_hamiltonian(p, st, idx).toarray())
    ref_dense = np.linalg.eigvalsh(
        sector_submatrix(dense_hamiltonian(N, 1.0, J2, 1.0), sector_states_ref(N, N // 2)))

    assert len(union) == len(st), "sum_k dim_k = dim (C07)"
    np.testing.assert_array_equal(dims, block_dims_ref(st, N))
    np.testing.assert_allclose(union, sector_dense, atol=1e-10,
                               err_msg="block union vs src sector ED (C09, shared-H route)")
    np.testing.assert_allclose(union, ref_dense, atol=1e-10,
                               err_msg="block union vs independent dense ED (C09, truly independent route)")


def test_N4_full_space_union():
    """Slide page 10 'three ways to count 16': blocks on the FULL space."""
    N = 4
    st = np.arange(16, dtype=np.int64)
    idx = build_index(st)
    H = build_hamiltonian(Params(N=N), st, idx)
    od = orbit_data(st, N)
    evals = []
    for k in range(N):
        kept_idx, R_kept = momentum_reps(od, k, N)
        A = build_A(od.reps[kept_idx], N, idx)
        Y = build_Y(H, od.reps[kept_idx], idx)
        evals.append(block_spectrum(build_momentum_block(A, Y, R_kept, k, N)))
    union = np.sort(np.concatenate(evals))
    np.testing.assert_allclose(union, np.linalg.eigvalsh(dense_hamiltonian(N)), atol=1e-10)


@pytest.mark.parametrize("N,J2", [(6, 0.0), (6, 0.5), (8, 0.5)])
def test_normalisation_regression_N6_inspect(N, J2):
    """Appendix E2 regression: correct normalisation puts EVERY block
    eigenvalue inside the true sector spectrum (20/20 for N=6)."""
    union, _, _ = block_ensemble(N, J2)
    st = sector_states(N, N // 2)
    ref = np.linalg.eigvalsh(build_hamiltonian(Params(N=N, J2=J2), st, build_index(st)).toarray())
    inside = sum(1 for e in union if np.abs(ref - e).min() < 1e-7)
    assert inside == len(ref), f"only {inside}/{len(ref)} block eigenvalues in true spectrum"


# ------------------------------------------------------------------- C10 --
@pytest.mark.parametrize("N,J2", [(4, 0.0), (4, 0.5), (6, 0.5), (8, 0.0), (8, 0.5)])
def test_C10_translation_eigenvalue_every_block(N, J2):
    """For every k: the reconstructed block states must satisfy
    || T psi - exp(-2*pi*i*k/N) psi || <= 1e-10.  This is the ONLY check
    that distinguishes k from -k (notes appendix B3)."""
    _, dims, blocks = block_ensemble(N, J2)
    st = sector_states(N, N // 2)
    idx = build_index(st)
    Tp = translation_permutation(st, idx, N)
    for k in range(N):
        Hk, kept_reps, R_kept = blocks[k]
        w, v = np.linalg.eigh(Hk)
        psi = reconstruct_state(v[:, 0], kept_reps, R_kept, k, N, idx, len(st))
        assert np.linalg.norm(psi) == pytest.approx(1.0, abs=1e-10)
        resid = np.linalg.norm(apply_T(psi, Tp) - np.exp(-2j * np.pi * k / N) * psi)
        assert resid <= 1e-10, f"k={k}: T-eigenvalue residual {resid:.2e}"


# -------------------------------------------------- known momentum labels --
def test_known_momentum_labels_N4():
    """B3 calibration states: |0101> (s=5, popcount 2) lives only in k = 0, 2;
    the fully polarised state only in k = 0."""
    N = 4
    st = sector_states(N, 2)
    idx = build_index(st)
    od = orbit_data(st, N)
    dims = block_dims(od, N)
    np.testing.assert_array_equal(dims, [2, 1, 2, 1])
    for k in range(N):
        kept_idx, _ = momentum_reps(od, k, N)
        kept = set(od.reps[kept_idx].tolist())
        if k in (0, 2):
            assert 5 in kept, "|0101> must appear in k=0 and k=2"
        else:
            assert 5 not in kept, "|0101> must NOT appear in odd k"
        assert 3 in kept, "generic rep 3 (|0011>) appears in every k"
    # fully polarised sector: single state 0, only k = 0
    st0 = sector_states(N, 0)
    od0 = orbit_data(st0, N)
    np.testing.assert_array_equal(block_dims(od0, N), [1, 0, 0, 0])


# ------------------------------------------------------- N=8 block table --
@pytest.mark.parametrize("J2,expected_ground_ks", [(0.0, (0,)), (0.5, (0, 4))])
def test_N8_block_ground_state_momentum(J2, expected_ground_ks):
    """N=8: Heisenberg ground state at k=0; MG point twofold-degenerate
    between k=0 and k=pi (k=4) with E0 = -3.0 exactly."""
    _, dims, blocks = block_ensemble(8, J2)
    e0k = np.array([np.linalg.eigvalsh(b[0])[0] for b in blocks])
    ground = float(e0k.min())
    ks = {k for k in range(8) if e0k[k] < ground + 1e-9}
    assert ks == set(expected_ground_ks)
    if J2 == 0.5:
        assert ground == pytest.approx(-3.0, abs=1e-10)
