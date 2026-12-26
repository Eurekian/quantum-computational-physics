# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""N=16 reference-value assertions (conventions / lecture notes appendix D).

Every number below is an *external* reference (reference implementation
or closed-form physics), never a value produced by src/ itself:

  sector/orbit census, per-k dimensions, E0 for J2 = 0 and 0.5, the full
  16-point E0(k) tables of both J2 columns, MG energies N = 8/10/12,
  saturation fields h_sat (cross-checked against the closed-form one-magnon
  dispersion), the spin gap vs singlet-triplet gap, dimer-state diagnostics
  (N=16, built here independently of src/observables), pointwise
  magnetisation of the k=0 block ground state, and the free-fermion (JW)
  limit.

Marked ``slow``: a few minutes total.  Run with  -m 'not slow'  to skip.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

pytest.importorskip("src.symmetry", reason="src/symmetry.py not delivered yet")
from src.basis import build_index, rot, sector_states, translation_permutation
from src.hamiltonian import build_hamiltonian
from src.params import Params
from src.solvers import ground_energy_vs_sz, ground_state_u1
from src.symmetry import build_A, build_Y, build_momentum_block, block_dims, momentum_reps, orbit_data

from reference_ed import free_fermion_E0, one_magnon_min_energy

pytestmark = pytest.mark.slow

# ---- standard conventions / appendix D (reference implementation) --------
DIMS_N16 = [810, 800, 808, 800, 809, 800, 808, 800,
            810, 800, 808, 800, 809, 800, 808, 800]
E0K_J2_0 = [-7.142296360617, -6.523407057381, -5.990986862925, -5.615175597943,
            -5.451965667672, -5.525353086774, -5.823231143333, -6.298652725459,
            -6.872106678366, -6.298652725459, -5.823231143333, -5.525353086774,
            -5.451965667672, -5.615175597943, -5.990986862925, -6.523407057381]
E0K_J2_05 = [-6.000000000000, -5.655208934635, -5.452760304100, -5.195284120118,
             -5.000000000000, -5.183968216594, -5.470824883826, -5.610665882775,
             -6.000000000000, -5.610665882774, -5.470824883826, -5.183968216594,
             -5.000000000000, -5.195284120118, -5.452760304100, -5.655208934635]


@pytest.fixture(scope="module")
def n16():
    N = 16
    st = sector_states(N, 8)
    idx = build_index(st)
    return N, st, idx, orbit_data(st, N)


@pytest.fixture(scope="module")
def e0k_tables(n16):
    """Per-k lowest eigenvalues for J2 = 0 and J2 = 0.5 (single Y per J2)."""
    N, st, idx, od = n16
    out = {}
    for J2 in (0.0, 0.5):
        H = build_hamiltonian(Params(N=N, J2=J2), st, idx)
        mins = np.empty(N)
        for k in range(N):
            kept_idx, R_kept = momentum_reps(od, k, N)
            reps = od.reps[kept_idx]
            A = build_A(reps, N, idx)
            Y = build_Y(H, reps, idx)
            mins[k] = np.linalg.eigvalsh(build_momentum_block(A, Y, R_kept, k, N))[0]
        out[J2] = mins
    return out


# ----------------------------------------------------------- census ----
def test_n16_sector_and_orbit_census(n16):
    N, st, idx, od = n16
    assert len(st) == 12870
    assert len(od.reps) == 810
    from collections import Counter
    assert Counter(od.R_reps.tolist()) == {16: 800, 8: 8, 4: 1, 2: 1}
    assert all(16 % r == 0 for r in od.R_reps)


def test_n16_block_dims_sequence(n16):
    N, st, idx, od = n16
    dims = block_dims(od, N)
    np.testing.assert_array_equal(dims, DIMS_N16)
    assert dims.sum() == 12870
    assert dims.mean() == pytest.approx(12870 / 16)


# --------------------------------------------------- ground energies ----
def test_n16_E0_J20_via_u1_eigsh(n16):
    N, st, idx, od = n16
    H = build_hamiltonian(Params(N=N, J2=0.0), st, idx)
    evals, evecs, resid = ground_state_u1(Params(N=N), st, idx, H, nev=6, seed=0)
    assert evals[0] == pytest.approx(-7.142296360617, abs=1e-9)
    assert evals[0] / N == pytest.approx(-0.446393522539, abs=1e-9)
    assert np.all(resid <= 1e-9)
    # thermodynamic-limit sanity: E0/N -> 1/4 - ln 2 = -0.4431 from above
    assert -0.4464 < evals[0] / N < -0.4432


def test_n16_E0_J205_via_u1_eigsh(n16):
    N, st, idx, od = n16
    H = build_hamiltonian(Params(N=N, J2=0.5), st, idx)
    evals, evecs, resid = ground_state_u1(Params(N=N, J2=0.5), st, idx, H, nev=6, seed=0)
    assert evals[0] == pytest.approx(-6.0, abs=1e-9), "E0(MG, N=16) = -3N/8 = -6"
    degen = int(np.sum(np.abs(evals - evals[0]) < 1e-8))
    assert degen == 2, f"Sz=0 ground-state degeneracy must be 2 (k=0 and k=pi), got {degen}"


# ------------------------------------------------------- E0(k) tables ----
def test_n16_E0k_J2_0_table(n16, e0k_tables):
    np.testing.assert_allclose(e0k_tables[0.0], E0K_J2_0, atol=1e-9)
    assert e0k_tables[0.0][0] == pytest.approx(-7.142296360617, abs=1e-9)   # k=0
    assert e0k_tables[0.0][8] == pytest.approx(-6.872106678366, abs=1e-9)   # k=pi
    assert e0k_tables[0.0][8] - e0k_tables[0.0][0] == pytest.approx(0.270189682250, abs=1e-9)


def test_n16_E0k_J2_05_table(n16, e0k_tables):
    t = e0k_tables[0.5]
    np.testing.assert_allclose(t, E0K_J2_05, atol=1e-9)
    assert t[0] == pytest.approx(-6.0, abs=1e-9) and t[8] == pytest.approx(-6.0, abs=1e-9)
    assert t[4] == pytest.approx(-5.0, abs=1e-9) and t[12] == pytest.approx(-5.0, abs=1e-9)
    assert t.argmin() in (0, 8) and t.min() == pytest.approx(-6.0, abs=1e-9)


def test_n16_ground_state_momentum_labels(e0k_tables):
    assert int(e0k_tables[0.0].argmin()) == 0, "J2=0: ground state at k=0"
    assert set(np.flatnonzero(e0k_tables[0.5] < e0k_tables[0.5].min() + 1e-9)) == {0, 8}


# ------------------------------------------------------------- MG ----
@pytest.mark.parametrize("N", [8, 10, 12])
def test_mg_energies(N):
    st = sector_states(N, N // 2)
    idx = build_index(st)
    H = build_hamiltonian(Params(N=N, J2=0.5), st, idx)
    evals, _, resid = ground_state_u1(Params(N=N, J2=0.5), st, idx, H, nev=2, seed=0)
    assert evals[0] == pytest.approx(-3.0 * N / 8, abs=1e-10)
    assert np.all(resid <= 1e-10)


# ---------------------------------------------------- saturation field ----
@pytest.mark.parametrize("J2,h_ref", [(0.0, 2.0), (0.5, 2.236236822958)])
def test_h_sat_from_top_sector_one_magnon(J2, h_ref):
    """h_sat = E0(N/2) - E0(N/2 - 1); the one-magnon dispersion is exact."""
    N = 16
    p = Params(N=N, J2=J2)
    st = sector_states(N, 15)
    idx = build_index(st)
    H = build_hamiltonian(p, st, idx)
    evals, _, _ = ground_state_u1(p, st, idx, H, nev=1, seed=0)
    e_magnon = one_magnon_min_energy(N, 1.0, J2, 1.0)          # closed form
    assert evals[0] == pytest.approx(e_magnon, abs=1e-10), "one-magnon analytic"
    e_top = N * (1.0 + J2) * 1.0 / 4                            # fully polarised
    assert e_top == pytest.approx(4.0 if J2 == 0 else 6.0, abs=1e-15)
    assert e_top - evals[0] == pytest.approx(h_ref, abs=1e-9)


def test_h_sat_full_envelope_J20():
    """Full 17-sector envelope for J2=0 must also saturate at h_sat = 2.0.

    (Sz takes INTEGER values n_up - N/2 = -8..8 on the N=16 ring.)"""
    N = 16
    p = Params(N=N, J2=0.0)
    E0 = ground_energy_vs_sz(p, N, [float(m) for m in range(-8, 9)])
    e_top = E0[8.0]
    h_sat = max((e_top - E0[m]) / (8.0 - m) for m in E0 if m < 8.0)
    assert h_sat == pytest.approx(2.0, abs=1e-9)
    assert E0[7.0] == pytest.approx(2.0, abs=1e-10), "one-magnon sector energy"


# --------------------------------------------------------------- gap ----
def test_spin_gap_J2_0():
    N = 16
    p = Params(N=N, J2=0.0)
    st, idx = sector_states(N, 8), build_index(sector_states(N, 8))
    H = build_hamiltonian(p, st, idx)
    evals, _, _ = ground_state_u1(p, st, idx, H, nev=6, seed=0)
    singlet_gap = evals[1] - evals[0]          # E1 - E0 within Sz = 0
    st1, idx1 = sector_states(N, 9), build_index(sector_states(N, 9))
    H1 = build_hamiltonian(p, st1, idx1)
    e1, _, _ = ground_state_u1(p, st1, idx1, H1, nev=1, seed=0)
    delta_s = e1[0] - evals[0]
    assert delta_s == pytest.approx(0.270189682250, abs=1e-8)
    assert singlet_gap == pytest.approx(0.270189682250, abs=1e-8)
    assert delta_s == pytest.approx(singlet_gap, abs=1e-9), "SU(2): same triplet"


def test_spin_gap_J2_05():
    N = 16
    p = Params(N=N, J2=0.5)
    st, idx = sector_states(N, 8), build_index(sector_states(N, 8))
    H = build_hamiltonian(p, st, idx)
    evals, _, _ = ground_state_u1(p, st, idx, H, nev=6, seed=0)
    st1, idx1 = sector_states(N, 9), build_index(sector_states(N, 9))
    H1 = build_hamiltonian(p, st1, idx1)
    e1, _, _ = ground_state_u1(p, st1, idx1, H1, nev=1, seed=0)
    assert evals[1] - evals[0] < 1e-8, "MG: E1 - E0 = 0 (twofold degeneracy)"
    assert e1[0] - evals[0] == pytest.approx(0.285717141070, abs=1e-8)


# ------------------------------------------------------------- dimers ----
def _dimer_vector(N, offset, states, index):
    """D0/D1 as Sz=0-sector vectors (independent construction, N even)."""
    v = np.zeros(len(states))
    amp = 2.0 ** (-N / 4)
    for choice in product((0, 1), repeat=N // 2):
        s, sign = 0, 1
        for m, c in enumerate(choice):
            i = (2 * m + offset) % N
            j = (2 * m + 1 + offset) % N
            up, dn = (i, j) if c == 0 else (j, i)
            s |= 1 << up
            if c == 1:
                sign = -sign
        v[index[s]] += sign * amp
    return v


@pytest.fixture(scope="module")
def dimer16(n16):
    N, st, idx, od = n16
    D0 = _dimer_vector(16, 0, st, idx)
    D1 = _dimer_vector(16, 1, st, idx)
    return N, st, idx, D0, D1


def test_dimer_norms_and_overlap(dimer16):
    N, st, idx, D0, D1 = dimer16
    assert np.linalg.norm(D0) == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.norm(D1) == pytest.approx(1.0, abs=1e-12)
    ov = abs(np.vdot(D0, D1))
    assert ov == pytest.approx(7.8125e-3, abs=1e-12), "<D0|D1> = 2^{1-N/2} = 1/128"


def test_dimer_exact_eigenstate_MG(dimer16):
    N, st, idx, D0, D1 = dimer16
    H = build_hamiltonian(Params(N=16, J2=0.5), st, idx)
    for D in (D0, D1):
        HD = H @ D
        E = np.vdot(D, HD).real
        assert E == pytest.approx(-6.0, abs=1e-10)
        assert np.linalg.norm(HD - E * D) <= 1e-12, "residual at machine precision"


def test_dimer_translation_expectations(dimer16):
    """<D0|T|D0> = 0.0078125 (NOT a phase); (D0+-D1)/sqrt2 give <T> = +-1."""
    N, st, idx, D0, D1 = dimer16
    Tp = translation_permutation(st, idx, N)
    TD0 = np.empty_like(D0)
    TD0[Tp] = D0
    tD0 = np.vdot(D0, TD0)
    assert abs(tD0) == pytest.approx(0.0078125, abs=1e-12)
    assert abs(tD0) < 0.99, "D0 is not a T eigenstate (appendix B9)"
    for sgn, D in ((+1, D0 + D1), (-1, D0 - D1)):
        Dn = D / np.linalg.norm(D)
        TDn = np.empty_like(Dn)
        TDn[Tp] = Dn
        val = np.vdot(Dn, TDn)
        assert val == pytest.approx(sgn + 0j, abs=1e-12), "momentum 0 / pi combination"


# ------------------------------------------------------ magnetisation ----
@pytest.mark.parametrize("J2", [0.0, 0.5])
def test_pointwise_magnetisation_zero_k0_block(n16, J2):
    """Singlet-sector symmetry note: the Sz=0 singlet has <Sz_i> = <Sx_i> = 0 pointwise,
    computed here on the k=0 block ground state (unique inside the block)."""
    N, st, idx, od = n16
    H = build_hamiltonian(Params(N=N, J2=J2), st, idx)
    kept_idx, R_kept = momentum_reps(od, 0, N)
    reps = od.reps[kept_idx]
    A = build_A(reps, N, idx)
    Y = build_Y(H, reps, idx)
    Hk = build_momentum_block(A, Y, R_kept, 0, N)
    w, v = np.linalg.eigh(Hk)
    psi = np.zeros(len(st), dtype=complex)
    for a, r in enumerate(reps):
        for j in range(N):
            psi[idx[rot(int(r), N, j)]] += v[a, 0] * np.sqrt(R_kept[a]) / N \
                * np.exp(2j * np.pi * 0.0 * j / N)
    assert np.linalg.norm(psi) == pytest.approx(1.0, abs=1e-10)
    bits = ((st[:, None] >> np.arange(N)[None, :]) & 1).astype(float)
    for i in range(N):
        sz_i = np.sum(np.abs(psi) ** 2 * (bits[:, i] - 0.5))
        assert abs(sz_i) <= 1e-10, f"<Sz_{i}> must vanish, got {sz_i:.2e}"
        flipped = st ^ (1 << i)
        col = np.array([idx.get(int(f), -1) for f in flipped])
        ok = col >= 0
        sx_i = 0.5 * np.sum(np.conj(psi[ok]) * psi[col[ok]])
        assert abs(sx_i) <= 1e-10, f"<Sx_{i}> must vanish, got {sx_i:.2e}"


# ---------------------------------------------------- free fermions ----
@pytest.mark.parametrize("N", [8, 10, 12])
def test_free_fermion_limit(N):
    """J2=0, Delta=0: ED ground energy vs the JW sum of lowest cos(k)."""
    p = Params(N=N, J2=0.0, delta=0.0)
    best = np.inf
    for n_up in (N // 2 - 1, N // 2, N // 2 + 1):
        st, idx = sector_states(N, n_up), build_index(sector_states(N, n_up))
        H = build_hamiltonian(p, st, idx)
        evals, _, _ = ground_state_u1(p, st, idx, H, nev=1, seed=0)
        best = min(best, evals[0])
    ff, M, bc = free_fermion_E0(N)
    assert best == pytest.approx(ff, abs=1e-10), f"JW mismatch (M={M}, {bc})"


# ------------------------------------------- J2 = 0.6 erratum (notes D(8)) ----
def test_J2_0p6_energy_and_momentum():
    """ERRATUM of lecture notes appendix D(8): the printed energy
    -6.097524026962 belongs to k = 0, NOT k = pi.

    Independently verified (this suite + U(1) eigsh without any momentum
    machinery): at J2 = 0.6 the ground state still sits at k = 0;
    E0(k = pi) = -6.088092950457 lies 9.4e-3 above it.  The k=0 -> k=pi
    level crossing happens at J2* ~ 0.6417529 (bracketed below), so the
    notes' 'J2 ~ 0.6 -> k = pi' is approximate; 0.7 and beyond do give pi."""
    N = 16
    st = sector_states(N, 8)
    idx = build_index(st)
    od = orbit_data(st, N)

    def e0k(J2, k):
        H = build_hamiltonian(Params(N=N, J2=J2), st, idx)
        kept_idx, R_kept = momentum_reps(od, k, N)
        reps = od.reps[kept_idx]
        A = build_A(reps, N, idx)
        Y = build_Y(H, reps, idx)
        return np.linalg.eigvalsh(build_momentum_block(A, Y, R_kept, k, N))[0]

    # U(1)-only route (no momentum labels) pins the global minimum
    H06 = build_hamiltonian(Params(N=N, J2=0.6), st, idx)
    evals, _, resid = ground_state_u1(Params(N=N, J2=0.6), st, idx, H06, nev=2, seed=0)
    assert evals[0] == pytest.approx(-6.097524026962, abs=1e-9)
    assert e0k(0.6, 0) == pytest.approx(-6.097524026962, abs=1e-9), "energy is k=0's"
    assert e0k(0.6, 8) == pytest.approx(-6.088092950457, abs=1e-9)
    assert e0k(0.6, 0) < e0k(0.6, 8), "ground state at J2=0.6 is k=0 (erratum)"
    # the crossing J2* is bracketed by 0.62 (k=0 wins) and 0.65 (k=pi wins)
    assert e0k(0.62, 0) < e0k(0.62, 8)
    assert e0k(0.65, 0) > e0k(0.65, 8)
    # and 0.7 is safely on the k=pi side (notes D(8) agrees there)
    assert e0k(0.7, 8) < e0k(0.7, 0)
