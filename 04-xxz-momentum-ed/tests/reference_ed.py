# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Independent reference implementation used to calibrate/verify ``src/``.

Deliberately shares NO code with ``src/``:

* ``dense_hamiltonian``  -- full-space dense matrix built from Pauli matrices
  via np.kron (the textbook route; feasible for N <= 10);
* ``naive_momentum_block`` -- the O(n_rep^2 * N) triple-loop construction of
  appendix E2 in the lecture notes (written from the PLAN formula
  H_k[a,b] = sqrt(R_a R_b)/N * sum_j e^{+2 pi i k j/N} <T^{-j} r_a|H|r_b>);
* ``rot_ref`` -- the loop-based cyclic rotation copied verbatim from the
  notes (page 5), independent of the bit-trick used in src.basis.rot;
* analytic references: one-magnon top-sector energy, free-fermion (JW)
  ground energy, dimer overlaps.

Everything here is the "second route" of conventions (stage B): if src/
and this module agree to ~1e-12 on spectra that both can compute, the
normalisation/phase conventions of the momentum blocks are correct.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np

__all__ = [
    "sector_submatrix",
    "rot_ref",
    "dense_hamiltonian",
    "sector_states_ref",
    "sector_dense_spectrum",
    "full_dense_spectrum",
    "orbit_info",
    "naive_momentum_block",
    "block_dims_ref",
    "union_block_spectrum",
    "reconstruct_ref",
    "T_full",
    "one_magnon_min_energy",
    "free_fermion_E0",
    "hsat_from_E0sz",
]

_PAULI = {
    # digit convention: bit 1 = up (Sz = +1/2), bit 0 = down (Sz = -1/2);
    # within a kron factor the digit is the matrix index, so z = diag(-1,+1)/2.
    # (Calibration lesson: with diag(+1,-1)/2 every H spectrum is still right --
    #  SzSz and SySy are even under the global flip -- but single-Sz observables
    #  come out with the wrong sign.)
    "x": np.array([[0, 1], [1, 0]], dtype=complex) / 2,
    "y": np.array([[0, -1j], [1j, 0]], dtype=complex) / 2,
    "z": np.array([[-1, 0], [0, 1]], dtype=complex) / 2,
}
_I2 = np.eye(2, dtype=complex)


# ---------------------------------------------------------------- rot ----
def rot_ref(s: int, N: int, m: int = 1) -> int:
    """Loop-based cyclic rotation, notes page 5 (verbatim)."""
    t = 0
    for j in range(N):
        if (s >> j) & 1:
            t |= 1 << ((j + m) % N)
    return t


# ------------------------------------------------- dense Hamiltonian ----
def dense_hamiltonian(N: int, J1: float = 1.0, J2: float = 0.0, delta: float = 1.0) -> np.ndarray:
    """Full 2^N x 2^N dense H from Pauli matrices (independent route).

    Bond pairs are generated as unordered deduplicated sets of distinct
    sites, mirroring standard ``sum_{j} S_i S_{i+d}`` with j = 0..N-1
    counted once per pair (the N=2 trap).
    """
    H = np.zeros((2**N, 2**N), dtype=complex)
    for dist, J in ((1, J1), (2, J2)):
        if J == 0.0:
            continue
        pairs = {(min(j, (j + dist) % N), max(j, (j + dist) % N)) for j in range(N)}
        for (i, j) in pairs:
            if i == j:
                continue
            for key in ("x", "y", "z"):
                factor = J * (delta if key == "z" else 1.0)
                # np.kron puts earlier factors on HIGH bits; the benchmark
                # convention is bit j (weight 2^j) <-> site j, so site i must
                # sit at tensor position N-1-i (calibrated: with the natural
                # order the matrix is the reflected ring -- same spectrum but
                # [H, T] fails and momentum blocks lose hermiticity).
                op = [ _I2 ] * N
                op[N - 1 - i] = _PAULI[key]
                op[N - 1 - j] = _PAULI[key]
                out = np.array([[1.0 + 0j]])
                for m in op:
                    out = np.kron(out, m)
                H += factor * out
    return H


# ------------------------------------------------------------ sector ----
def sector_states_ref(N: int, n_up: int) -> np.ndarray:
    return np.array(
        sorted(sum(1 << j for j in c) for c in combinations(range(N), n_up)),
        dtype=np.int64,
    )


def sector_submatrix(H: np.ndarray, states) -> np.ndarray:
    """H restricted to a sector.  The dense full-space matrix is indexed by
    STATE INTEGERS (not sector positions) -- always slice with the states
    themselves (calibration lesson: np.ix_(list(index.values()), ...) grabs
    rows/cols 0..D-1 of the full matrix and silently gives a wrong Hs)."""
    idx = [int(s) for s in states]
    return H[np.ix_(idx, idx)]


def sector_dense_spectrum(N: int, n_up: int, J1=1.0, J2=0.0, delta=1.0) -> np.ndarray:
    """Ascending eigenvalues of H inside one Sz sector (dense route)."""
    H = dense_hamiltonian(N, J1, J2, delta)
    states = sector_states_ref(N, n_up)
    Hs = sector_submatrix(H, states)
    return np.linalg.eigvalsh(Hs)


def full_dense_spectrum(N: int, J1=1.0, J2=0.0, delta=1.0) -> np.ndarray:
    return np.linalg.eigvalsh(dense_hamiltonian(N, J1, J2, delta))


# -------------------------------------------------------------- orbit ----
def orbit_info(states, N: int):
    """Return (reps_sorted, rep_of, shift_of, period_of) for a state list.

    rep is the orbit minimum; shift m satisfies  s = rot_ref(rep, N, m).
    """
    rep_of, shift_of, period_of = {}, {}, {}
    for s in states:
        s = int(s)
        orbit = [rot_ref(s, N, m) for m in range(N)]
        rep = min(orbit)
        rep_of[s] = rep
        # PLAN 2.4 / slide page 8: shift satisfies s = rot(rep, N, shift)
        # (steps FROM the representative TO the state: Check[8]=[0,1,3] as
        # 8 = T^3 |1>; NOT the index of rep within the orbit of s).
        m = 0
        while rot_ref(rep, N, m) != s:
            m += 1
        shift_of[s] = m
        period_of[s] = len(set(orbit))
    reps = sorted(set(rep_of.values()))
    return reps, rep_of, shift_of, period_of


def block_dims_ref(states, N: int) -> np.ndarray:
    """dim_k = number of representatives with (k*R) % N == 0."""
    reps, _, _, period_of = orbit_info(states, N)
    return np.array([sum(1 for r in reps if (k * period_of[r]) % N == 0) for k in range(N)])


def naive_momentum_block(Hs: np.ndarray, states, index: dict, k: int, N: int):
    """Momentum block H_k by the naive triple loop (appendix E2, PLAN formula).

    H_k[a, b] = sqrt(R_a R_b)/N * sum_j e^{+2 pi i k j/N} <T^{-j} r_a|H|r_b>
    (row a = bra representative, column b = ket representative).
    Returns (H_k, kept_reps, R_kept).
    """
    reps, _, _, period_of = orbit_info(states, N)
    kept = [r for r in reps if (k * period_of[r]) % N == 0]
    R = np.array([period_of[r] for r in kept], dtype=float)
    ph = np.exp(2j * np.pi * k * np.arange(N) / N)
    S = np.zeros((len(kept), len(kept)), dtype=complex)
    for a, ra in enumerate(kept):
        for b, rb in enumerate(kept):
            for j in range(N):
                S[a, b] += ph[j] * Hs[index[rot_ref(ra, N, -j)], index[rb]]
    Hk = S * np.sqrt(np.outer(R, R)) / N
    return Hk, np.array(kept, dtype=np.int64), R


def union_block_spectrum(Hs: np.ndarray, states, index: dict, N: int):
    """Sorted union of eigenvalues of all momentum blocks (reference route)."""
    allE = []
    for k in range(N):
        Hk, _, _ = naive_momentum_block(Hs, states, index, k, N)
        allE.append(np.linalg.eigvalsh((Hk + Hk.conj().T) / 2))
    return np.sort(np.concatenate(allE))


def reconstruct_ref(coeffs, kept_reps, R_kept, k: int, N: int, index: dict, D: int) -> np.ndarray:
    """psi = sum_a c_a sqrt(R_a) P_k|r_a> in the sector basis (reference)."""
    psi = np.zeros(D, dtype=complex)
    for c, r, R in zip(coeffs, kept_reps, R_kept):
        for j in range(N):
            psi[index[rot_ref(int(r), N, j)]] += c * np.sqrt(R) / N * np.exp(2j * np.pi * k * j / N)
    return psi


def T_full(states, index: dict, N: int) -> np.ndarray:
    """Dense permutation matrix of T inside a sector (reference route)."""
    D = len(states)
    T = np.zeros((D, D))
    for i, s in enumerate(states):
        T[index[rot_ref(int(s), N, 1)], i] = 1.0
    return T


# ---------------------------------------------------------- analytics ----
def one_magnon_min_energy(N: int, J1=1.0, J2=0.0, delta=1.0) -> float:
    """Exact E0 of the Sz = N/2 - 1 sector (one flipped spin, J1-J2 XXZ).

    E(K) = N*delta*(J1+J2)/4 - delta*(J1+J2) + J1*cos K + J2*cos 2K,
    minimised over the allowed ring momenta K = 2*pi*k/N.  For N=16, J2=0
    this gives 2.0 and J2=0.5 gives 3.763763177042, reproducing the
    reference saturation fields h_sat = 2.0 and 2.236236822958.
    """
    ks = 2 * np.pi * np.arange(N) / N
    E = N * delta * (J1 + J2) / 4 - delta * (J1 + J2) + J1 * np.cos(ks) + J2 * np.cos(2 * ks)
    return float(E.min())


def free_fermion_E0(N: int, J1: float = 1.0) -> tuple[float, int, str]:
    """JW ground energy of the XX ring (J2=0, Delta=0).

    Single-particle energies eps = J1*cos(k) with k = 2*pi*n/N; n integer
    (PBC) when particle number M is odd, half-integer (APBC) when M is even
    (notes page 16).  Candidates M in {N/2-1, N/2, N/2+1}; returns
    (E0, M, bc) with bc in {'PBC','APBC'}.
    """
    best = (np.inf, None, None)
    for M in (N // 2 - 1, N // 2, N // 2 + 1):
        if M % 2 == 1:  # odd M -> integer n (PBC)
            n = np.arange(N)
            bc = "PBC"
        else:           # even M -> half-integer n (APBC)
            n = np.arange(N) + 0.5
            bc = "APBC"
        k = 2 * np.pi * n / N
        eps = np.sort(J1 * np.cos(k))
        E = float(np.sum(eps[:M]))
        if E < best[0]:
            best = (E, M, bc)
    return best


def hsat_from_E0sz(E0_by_sz: dict) -> float:
    """h_sat = max_M (E0(N/2) - E0(M)) / (N/2 - M): first field where the
    fully polarised sector wins the lower envelope of E0(Sz) - h*Sz."""
    items = sorted(E0_by_sz.items())
    max_sz = max(s for s, _ in items)
    E_top = dict(items)[max_sz]
    cands = [(E_top - E) / (max_sz - s) for s, E in items if s < max_sz]
    return max(cands)
