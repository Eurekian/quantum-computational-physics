# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Unit tests for src/observables.py (conventions, stage A).

Golden physics:
  * D0 dimer state of the N=8 MG ring: C(1) = -3/8 (half the bonds are
    singlets with <S.S> = -3/4, the other half decouple), C(r>1) = 0,
    C(0) = 3/4, hence sum_r C(r) = 0 and S(pi) = (3/4 + 3/8)/8;
  * <D0|D1> = 2^{1-N/2} (0.125 at N=8), <D0|T|D0> = same (not a phase),
    (D0 +- D1)/sqrt2 have <T> = +-1;
  * observables themselves are checked against dense full-space Pauli
    algebra on random vectors (route independent of src formulas).
"""

from __future__ import annotations

import numpy as np
import pytest

obs = pytest.importorskip("src.observables", reason="src/observables.py not delivered yet")
from src.basis import build_index, sector_states, translation_permutation
from src.hamiltonian import build_hamiltonian
from src.params import Params
from src.solvers import reconstruct_state
from src.symmetry import momentum_reps, orbit_data

from reference_ed import _I2, _PAULI, dense_hamiltonian, sector_states_ref, sector_submatrix

RNG = np.random.default_rng(4321)


def kron_all(ops):
    out = np.array([[1.0 + 0j]])
    for m in ops:
        out = np.kron(out, m)
    return out


def site_operator(N, key, i):
    """Full-space operator (key in 'x','y','z') acting on site i (bit weight 2^i)."""
    ops = [_I2] * N
    ops[N - 1 - i] = _PAULI[key]
    return kron_all(ops)


@pytest.fixture(scope="module")
def sector8():
    N = 8
    st = sector_states(N, 4)
    return N, st, build_index(st)


def random_sector_vector(N, st):
    v = RNG.standard_normal(len(st)) + 1j * RNG.standard_normal(len(st))
    return v / np.linalg.norm(v)


def embed(N, st, psi):
    full = np.zeros(2**N, dtype=complex)
    full[np.asarray(st, dtype=int)] = psi
    return full


# ------------------------------------------------------------ magnetisation
def test_local_mag_z_random_vector(sector8):
    N, st, idx = sector8
    psi = random_sector_vector(N, st)
    got = obs.local_mag_z(psi, st, N)
    full = embed(N, st, psi)
    for i in range(N):
        sz_i = site_operator(N, "z", i)
        ref = np.vdot(full, sz_i @ full).real
        assert got[i] == pytest.approx(ref, abs=1e-12)


def test_local_mag_z_ferromagnetic_state():
    N = 6
    st = sector_states(N, 6)  # single all-up state
    psi = np.array([1.0])
    np.testing.assert_allclose(obs.local_mag_z(psi, st, N), np.full(N, 0.5), atol=1e-15)


def test_local_mag_x_random_vector(sector8):
    N, st, idx = sector8
    psi = random_sector_vector(N, st)
    got = obs.local_mag_x(psi, st, N)
    full = embed(N, st, psi)
    for i in range(N):
        sx_i = site_operator(N, "x", i)
        ref = np.vdot(full, sx_i @ full).real
        assert got[i] == pytest.approx(ref, abs=1e-12)


# -------------------------------------------------------------- correlators
def test_corr_szsz_random_vector(sector8):
    N, st, idx = sector8
    psi = random_sector_vector(N, st)
    got = obs.corr_szsz(psi, st, N)
    full = embed(N, st, psi)
    for r in range(N):
        ref = np.mean([np.vdot(full, site_operator(N, "z", i) @ site_operator(N, "z", (i + r) % N) @ full).real
                       for i in range(N)])
        assert got[r] == pytest.approx(ref, abs=1e-12)


def test_corr_C_random_real_vector(sector8):
    N, st, idx = sector8
    psi = RNG.standard_normal(len(st))
    psi /= np.linalg.norm(psi)
    got = obs.corr_C(psi, st, N)
    full = embed(N, st, psi)
    for r in range(N):
        ref = np.mean([
            np.vdot(full, sum(site_operator(N, k, i) @ site_operator(N, k, (i + r) % N)
                              for k in "xyz") @ full).real
            for i in range(N)])
        assert got[r] == pytest.approx(ref, abs=1e-10), f"r={r}"


def test_corr_C_dimer_state_analytic(sector8):
    """D0 in the N=8 MG ring: C(0)=3/4, C(1)=C(N-1)=-3/8 (r=N-1 is the same
    nearest-neighbour shell on the ring), everything else 0; sum = 0."""
    N, st, idx = sector8
    D0, D1 = obs.dimer_vectors(N, st, idx)
    C = obs.corr_C(np.real(D0), st, N)
    expected = np.zeros(N)
    expected[0] = 0.75
    expected[1] = expected[N - 1] = -0.375
    np.testing.assert_allclose(C, expected, atol=1e-12)
    assert abs(C.sum()) <= 1e-12


def test_structure_factor_values(sector8):
    N, st, idx = sector8
    D0, _ = obs.dimer_vectors(N, st, idx)
    C = obs.corr_C(np.real(D0), st, N)
    q, S = obs.structure_factor(C, N)
    np.testing.assert_allclose(q, 2 * np.pi * np.arange(N) / N)
    # S(0) = sum(C)/N = 0 (singlet); S(pi) = (3/4 + 3/8 + 3/8)/8 = 3/16
    assert S[0] == pytest.approx(0.0, abs=1e-12)
    assert S[4] == pytest.approx(0.1875, abs=1e-12)
    assert np.isrealobj(S)


# ------------------------------------------------------------------ dimers
def test_dimer_vectors_vs_independent_construction(sector8):
    N, st, idx = sector8
    D0, D1 = obs.dimer_vectors(N, st, idx)
    # independent: enumerate sign patterns explicitly
    from itertools import product as iproduct
    for offset, D in ((0, D0), (1, D1)):
        v = np.zeros(len(st), dtype=float)
        amp = 2.0 ** (-N / 4)
        for choice in iproduct((0, 1), repeat=N // 2):
            s, sign = 0, 1
            for m, c in enumerate(choice):
                i, j = (2 * m + offset) % N, (2 * m + 1 + offset) % N
                s |= 1 << (i if c == 0 else j)
                if c:
                    sign = -sign
            v[idx[s]] += sign * amp
        np.testing.assert_allclose(np.real(D), v / np.linalg.norm(v), atol=1e-14)
        assert np.linalg.norm(D) == pytest.approx(1.0, abs=1e-12)


def test_dimer_analysis_N8_MG(sector8):
    N, st, idx = sector8
    p = Params(N=N, J2=0.5)
    H = build_hamiltonian(p, st, idx)
    Tp = translation_permutation(st, idx, N)
    r = obs.dimer_analysis(p, H, st, idx, Tp)
    assert r["energies"][0] == pytest.approx(-3.0, abs=1e-12)
    assert max(r["residuals"]) <= 1e-12, "dimer states are exact MG eigenstates"
    assert abs(abs(r["overlap"]) - 0.125) <= 1e-12, "<D0|D1> = 2^{1-N/2} = 0.125"
    assert abs(abs(r["T_D0"]) - 0.125) <= 1e-12, "<D0|T|D0> = 0.125 (not a phase)"
    assert r["T_plus"] == pytest.approx(+1 + 0j, abs=1e-12)
    assert r["T_minus"] == pytest.approx(-1 + 0j, abs=1e-12)
    assert {r["k_plus"], r["k_minus"]} == {0, 4}, "momenta 0 and pi"


def test_momentum_expectation_on_block_states():
    N = 4
    st = sector_states(N, 2)
    idx = build_index(st)
    H = build_hamiltonian(Params(N=N), st, idx)
    od = orbit_data(st, N)
    Tp = translation_permutation(st, idx, N)
    for k in (0, 1, 2):
        kept_idx, R_kept = momentum_reps(od, k, N)
        reps = od.reps[kept_idx]
        from src.symmetry import build_A, build_Y, build_momentum_block
        A = build_A(reps, N, idx)
        Y = build_Y(H, reps, idx)
        w, v = np.linalg.eigh(build_momentum_block(A, Y, R_kept, k, N))
        psi = reconstruct_state(v[:, 0], reps, R_kept, k, N, idx, len(st))
        val = obs.momentum_expectation(psi, Tp)
        assert val == pytest.approx(np.exp(-2j * np.pi * k / N), abs=1e-12)
