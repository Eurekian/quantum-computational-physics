# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Mutant suite M1-M12 (conventions): each injected defect must turn at
least one *designated* check red while the healthy baseline stays green.

Injection contract (mutation test contract):
  build_hamiltonian(mutant='flip_sign'|'drop_j2'|'drop_delta'|'no_dedup')
  zeeman_diagonal(mutant='double_sz'|'flip_sign')
  rot(mutant='noncyclic')
  momentum_reps(mutant='keep_all')
  build_A(mutant='a_flip')
  build_momentum_block(mutant='no_norm'|'one_sided'|'no_1_over_N'|'phase_flip'|'rr_no_sqrt')
Unknown names must raise ValueError (defect D1).

Teaching points asserted alongside (which checks stay GREEN per mutant) are
the 'blind spot' columns of the PLAN 4.2 matrix -- they document WHY checks
must come in pairs (C08 hermiticity + C09 dual-route + C10 <T> label).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

pytest.importorskip("src.symmetry", reason="src/symmetry.py not delivered yet")
from src.basis import build_index, popcount, rot, sector_states, translation_permutation
from src.hamiltonian import build_hamiltonian, zeeman_diagonal
from src.params import Params
from src.solvers import apply_T, block_spectrum, reconstruct_state
from src.symmetry import (
    block_dims,
    build_A,
    build_Y,
    build_momentum_block,
    hermiticity_defect,
    momentum_reps,
    orbit_data,
)

from helpers import call_mutant, inspec_fraction
from reference_ed import dense_hamiltonian, hsat_from_E0sz, sector_states_ref, sector_submatrix

N6 = Params(N=6)
N8 = Params(N=8, J2=0.5)
N2 = Params(N=2)
N4 = Params(N=4)


def sector(N, n_up):
    st = sector_states(N, n_up)
    return st, build_index(st)


def full_spectrum_via_sectors(p: Params, mutant=None):
    out = []
    for n_up in range(p.N + 1):
        st, idx = sector(p.N, n_up)
        H = call_mutant(build_hamiltonian, p, st, idx, mutant=mutant)
        out.append(np.linalg.eigvalsh(H.toarray()))
    return np.sort(np.concatenate(out))


def sector_spectrum(p: Params, mutant=None, n_up=None):
    n_up = p.N // 2 if n_up is None else n_up
    st, idx = sector(p.N, n_up)
    H = call_mutant(build_hamiltonian, p, st, idx, mutant=mutant)
    return np.linalg.eigvalsh(H.toarray())


def build_blocks(N, J2, p_mutant=None, blk_mutant=None, reps_mutant=None, a_mutant=None,
                 delta=1.0):
    """Full momentum-block pipeline with optional injection points."""
    p = Params(N=N, J1=1.0, J2=J2, delta=delta)
    st, idx = sector(N, N // 2)
    H = call_mutant(build_hamiltonian, p, st, idx, mutant=p_mutant)
    od = orbit_data(st, N)
    blocks, dims, evals = [], [], []
    for k in range(N):
        kept_idx, R_kept = call_mutant(momentum_reps, od, k, N, mutant=reps_mutant)
        kept_reps = od.reps[kept_idx]
        A = call_mutant(build_A, kept_reps, N, idx, mutant=a_mutant)
        Y = build_Y(H, kept_reps, idx)
        Hk = call_mutant(build_momentum_block, A, Y, R_kept, k, N,
                         mutant=blk_mutant, self_check=(blk_mutant is None))
        blocks.append((Hk, kept_reps, R_kept))
        dims.append(len(kept_reps))
        evals.append(np.linalg.eigvalsh((Hk + Hk.conj().T) / 2))
    return np.sort(np.concatenate(evals)), np.array(dims), blocks, st, idx


# =====================================================================
# M1 - flip the sign of J1 on one bond
# =====================================================================
def test_M1_flip_sign():
    # designated red: C03 (N=2 spectrum) and C05 ([H,T] != 0)
    spec = full_spectrum_via_sectors(N2, mutant="flip_sign")
    assert not np.allclose(spec, [-0.75, 0.25, 0.25, 0.25], atol=1e-8)
    st, idx = sector(6, 3)
    H = call_mutant(build_hamiltonian, N6, st, idx, mutant="flip_sign")
    Tp = translation_permutation(st, idx, 6)
    import scipy.sparse as sp
    D = len(st)
    P = sp.csr_matrix((np.ones(D), (Tp, np.arange(D))), shape=(D, D))
    assert abs((H @ P - P @ H)).max() > 1e-6, "C05 must catch the local sign flip"
    # green: C01 hermiticity still holds (teaching point)
    assert abs(H - H.T).max() == 0.0
    # D2 regression: the flip touches EXACTLY one bond (0,1):
    # diff = H_healthy - H_mutant: diag +2*(b0-1/2)(b1-1/2); offdiag +1 per
    # s <-> s^3 pair (one direction per state; the partner adds the transpose)
    H_ok = build_hamiltonian(N6, st, idx).toarray()
    diff = H_ok - H.toarray()
    expect = np.zeros_like(H_ok)
    for i, s in enumerate(st):
        s = int(s)
        b0, b1 = s & 1, (s >> 1) & 1
        expect[i, i] += 2.0 * (b0 - 0.5) * (b1 - 0.5)
        if b0 != b1:
            expect[i, idx[s ^ 3]] += 1.0
    np.testing.assert_allclose(diff, expect, atol=1e-14)


# =====================================================================
# M2 - drop all J2 bonds (invisible to shared-H dual-route ED comparison)
# =====================================================================
def test_M2_drop_j2():
    # designated red: C11 MG energy
    mg = sector_spectrum(N8, mutant="drop_j2")[0]
    heisenberg8 = np.linalg.eigvalsh(
        sector_submatrix(dense_hamiltonian(8, 1, 0, 1), sector_states_ref(8, 4)))[0]
    assert mg == pytest.approx(heisenberg8, abs=1e-10)
    assert mg != pytest.approx(-3.0, abs=1e-6), "C11: MG energy must be wrong"

    # teaching point: the shared-H dual-route (C09 built on src H twice) stays
    # green -- only the INDEPENDENT dense route sees the difference
    union, dims, _, st, idx = build_blocks(4, 0.5, p_mutant="drop_j2")
    src_sector = sector_spectrum(Params(N=4, J2=0.5), mutant="drop_j2")
    assert np.allclose(union, src_sector, atol=1e-10), "same-H routes agree (blind spot)"
    ref = np.linalg.eigvalsh(
        sector_submatrix(dense_hamiltonian(4, 1, 0.5, 1), sector_states_ref(4, 2)))
    assert not np.allclose(union, ref, atol=1e-8), "independent route catches M2"
    assert dims.sum() == len(st), "C07 dimensions blind to M2"


# =====================================================================
# M3 - remove Delta (pure XX)
# =====================================================================
def test_M3_drop_delta():
    spec = full_spectrum_via_sectors(N2, mutant="drop_delta")
    np.testing.assert_allclose(spec, [-0.5, 0.0, 0.0, 0.5], atol=1e-12)  # XX dimer
    assert not np.allclose(spec, [-0.75, 0.25, 0.25, 0.25], atol=1e-8)
    # green: C01 + C05 (XX ring is still Hermitian and translation invariant)
    st, idx = sector(6, 3)
    H = call_mutant(build_hamiltonian, N6, st, idx, mutant="drop_delta")
    assert abs(H - H.T).max() == 0.0


# =====================================================================
# M4 - forget the sqrt(R_a R_b) normalisation entirely
# =====================================================================
def test_M4_no_norm():
    ref = sector_spectrum(N6)
    union, dims, blocks, st, idx = build_blocks(6, 0.0, blk_mutant="no_norm")
    # designated red: C09 -- only a couple of eigenvalues stay in the spectrum
    assert inspec_fraction(union, ref, tol=1e-7) <= 0.15, "inSpec must collapse (<= 3/20)"
    assert np.abs(union - ref).max() > 0.5
    # green: C07 dims + C08 hermiticity (the B1 blind spot!)
    assert dims.sum() == len(st)
    for Hk, _, _ in blocks:
        assert hermiticity_defect(Hk) <= 1e-12, "no_norm stays Hermitian (blind spot)"


# =====================================================================
# M5 - one-sided sqrt(R): the ONLY normalisation variant breaking hermiticity
# =====================================================================
def test_M5_one_sided():
    ref = sector_spectrum(N6)
    union, dims, blocks, st, idx = build_blocks(6, 0.0, blk_mutant="one_sided")
    # designated red: C08 on the mixed-R blocks (k = 0, 3 carry R = {6, 2})
    defect = {k: hermiticity_defect(blocks[k][0]) for k in range(6)}
    assert defect[0] > 1e-2 and defect[3] > 1e-2, "mixed-R blocks must break hermiticity"
    # teaching point (appendix E2): uniform-R blocks (k=1,2,4,5) stay Hermitian
    for k in (1, 2, 4, 5):
        assert defect[k] <= 1e-12, f"uniform-R block k={k} stays Hermitian"
    assert inspec_fraction(union, ref, tol=1e-7) <= 0.15  # C09 red as well


# =====================================================================
# M6 - forget the 1/N (block multiplied by N)
# =====================================================================
def test_M6_no_1_over_N():
    ref = sector_spectrum(N6)
    union, dims, blocks, st, idx = build_blocks(6, 0.0, blk_mutant="no_1_over_N")
    assert np.abs(union - ref).max() > 5.0, "spectra must be grossly wrong"
    assert inspec_fraction(union, ref, tol=1e-7) <= 0.15
    # green: C07 + C08 (blind spot -- hermitian under uniform scaling)
    assert dims.sum() == len(st)
    for Hk, _, _ in blocks:
        assert hermiticity_defect(Hk) <= 1e-12


def test_M6_rr_no_sqrt_variant():
    """E2 variant R_a*R_b instead of sqrt: hermitian, spectra wrong."""
    ref = sector_spectrum(N6)
    union, _, blocks, st, idx = build_blocks(6, 0.0, blk_mutant="rr_no_sqrt")
    assert inspec_fraction(union, ref, tol=1e-7) <= 0.15
    for Hk, _, _ in blocks:
        assert hermiticity_defect(Hk) <= 1e-12


# =====================================================================
# M7 - phase e^{+i...} -> e^{-i...}: ONLY the <T> label sees it
# =====================================================================
def _reconstruct_flipped_phase(coeffs, kept_reps, R_kept, k, N, index, D):
    """Reconstruction using the WRONG phase e^{-2*pi*i*k*j/N} -- what a
    consistently flipped implementation would build; C10 measures <T>=e^{+iK}
    on exactly such states."""
    psi = np.zeros(D, dtype=complex)
    for c, r, R in zip(coeffs, kept_reps, R_kept):
        for j in range(N):
            psi[index[rot(int(r), N, j)]] += (
                c * np.sqrt(R) / N * np.exp(-2j * np.pi * k * j / N))
    return psi


def _assert_relabel_k_to_minus_k(blk_list, healthy_list, st, idx):
    """Common detector for M7/M11: the block labelled k is exactly the
    healthy block of -k, and differs from the healthy block of k wherever
    the two momenta are distinct (complex blocks)."""
    N = len(blk_list)
    Tp = translation_permutation(st, idx, N)
    for k in range(N):
        mk = (N - k) % N
        np.testing.assert_allclose(blk_list[k][0], healthy_list[mk][0], atol=1e-12), \
            f"mutant block k={k} must equal healthy block of -k"
        if k not in (0, N // 2):
            assert not np.allclose(blk_list[k][0], healthy_list[k][0], atol=1e-12), \
                f"mutant block k={k} must differ from the healthy one"
        # the state built with the flipped phase carries <T> = e^{+iK}
        # (for k = 0 and k = N/2 the phase flip is a no-op: skip those)
        if k in (0, N // 2):
            continue
        Hk, kept_reps, R_kept = blk_list[k]
        w, v = np.linalg.eigh(Hk)
        psi = _reconstruct_flipped_phase(v[:, 0], kept_reps, R_kept, k, N, idx, len(st))
        resid_wrong = np.linalg.norm(apply_T(psi, Tp) - np.exp(+2j * np.pi * k / N) * psi)
        resid_right = np.linalg.norm(apply_T(psi, Tp) - np.exp(-2j * np.pi * k / N) * psi)
        assert resid_wrong <= 1e-10 and resid_right > 1e-6, "C10 sees e^{+iK}"


def test_M7_phase_flip():
    ref = sector_spectrum(N6)
    union, dims, blocks, st, idx = build_blocks(6, 0.0, blk_mutant="phase_flip")
    # everything except the k-label stays green (E(k) = E(-k)):
    assert np.allclose(union, ref, atol=1e-10), "energies are untouched (blind spot)"
    assert dims.sum() == len(st)
    for Hk, _, _ in blocks:
        assert hermiticity_defect(Hk) <= 1e-12
    # designated detector: block k IS the healthy block of -k; C10-style
    # <T> measurement on the flipped-phase state gives e^{+iK}
    _, _, healthy, st2, idx2 = build_blocks(6, 0.0)
    _assert_relabel_k_to_minus_k(blocks, healthy, st, idx)


# =====================================================================
# M8 - non-cyclic rotation (s >> 1)
# =====================================================================
def test_M8_noncyclic_rot():
    # designated red: C06, exact integer failure of T^N = 1 in full space
    N = 8
    mapping = {s: call_mutant(rot, s, N, 1, mutant="noncyclic") for s in range(2**N)}
    assert len(set(mapping.values())) < 2**N, "not injective => not a permutation"
    # healthy baseline
    assert all(rot(s, N, N) == s for s in range(2**N))


# =====================================================================
# M9 - keep representatives with P_k|r> = 0
# =====================================================================
def test_M9_keep_all():
    union, dims, blocks, st, idx = build_blocks(6, 0.0, reps_mutant="keep_all")
    # designated red: C07 -- dimension sum overshoots
    assert dims.sum() > len(st), f"sum dims {dims.sum()} must exceed sector dim {len(st)}"
    np.testing.assert_array_equal(dims, [4, 4, 4, 4, 4, 4])
    # zero rows appear in blocks that kept the R=2 representative
    # (phase sums cancel to ~1e-16, so compare with a tolerance)
    for k, (Hk, _, _) in enumerate(blocks):
        if k % 3 != 0:
            assert (np.abs(Hk).sum(axis=1) < 1e-12).any(), f"k={k} must contain zero rows"


# =====================================================================
# M10 - bond list not deduplicated
# =====================================================================
def test_M10_no_dedup():
    spec = full_spectrum_via_sectors(N2, mutant="no_dedup")
    np.testing.assert_allclose(spec, [-1.5, 0.5, 0.5, 0.5], atol=1e-12)
    # teaching point: invisible at N=16 (bonds() never duplicates for N > 4)
    st, idx = sector(6, 3)
    H = call_mutant(build_hamiltonian, N6, st, idx, mutant="no_dedup")
    H_ok = build_hamiltonian(N6, st, idx)
    assert abs(H - H_ok).max() == 0.0, "N=6 shows no symptom (only N=2/4 do)"


# =====================================================================
# M11 - A-direction flip: equivalent to k -> -k, only C10 sees it
# =====================================================================
def test_M11_a_flip():
    ref = sector_spectrum(N6)
    union, dims, blocks, st, idx = build_blocks(6, 0.0, a_mutant="a_flip")
    assert np.allclose(union, ref, atol=1e-10), "energies stay correct (blind spot)"
    assert dims.sum() == len(st)
    for Hk, _, _ in blocks:
        assert hermiticity_defect(Hk) <= 1e-12
    _, _, healthy, _, _ = build_blocks(6, 0.0)
    _assert_relabel_k_to_minus_k(blocks, healthy, st, idx)


# =====================================================================
# M12 - Zeeman unit error (2*Sz instead of Sz)
# =====================================================================
def test_M12_double_sz():
    # exact sector ground energies of the N=6 Heisenberg ring (dense route)
    E0 = {}
    for n_up in range(7):
        E0[n_up - 3.0] = float(np.linalg.eigvalsh(
            sector_submatrix(dense_hamiltonian(6), sector_states_ref(6, n_up)))[0])
    h_true = hsat_from_E0sz(E0)

    def hsat_with_diagonal(mutant):
        # sector energy under field: E0 + zeeman_diagonal(h, [sz])[0]
        # saturation crossing between consecutive sectors:
        #   E0(M+1) - h*z(M+1) = E0(M) - h*z(M)  =>  h = dE0 / (z(M+1)-z(M))
        items = sorted(E0.items())
        hmax = -np.inf
        for (m, e), (m2, e2) in zip(items, items[1:]):
            dz = (call_mutant(zeeman_diagonal, 1.0, [m2], mutant=mutant)[0]
                  - call_mutant(zeeman_diagonal, 1.0, [m], mutant=mutant)[0])
            hmax = max(hmax, (e2 - e) / dz)
        return hmax

    h_mut = hsat_with_diagonal("double_sz")
    assert h_mut == pytest.approx(h_true / 2, abs=1e-12), "C15: h_sat shifts by the unit error"
    assert h_mut != pytest.approx(h_true, abs=1e-9)
    # healthy baseline: N=6 one-magnon analytic h_sat = E0(top) - E0(top-1)
    # = 1.5 - (1.5 - 1 + min_k cos(2*pi*k/6)) = 1 + 1 = 2.0
    assert h_true == pytest.approx(2.0, abs=1e-12)


def test_M12_flip_sign_reverses_curve():
    diag = call_mutant(zeeman_diagonal, 1.0, [1.0], mutant="flip_sign")
    assert diag[0] > 0, "field term sign flipped: magnetisation curve reverses"
