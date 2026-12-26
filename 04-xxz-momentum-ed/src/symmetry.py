# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Translation orbits and momentum-block construction (module core).

Conventions (conventions, notes pages 5-10):

  T|s>        = |rot(s, +1)|>                       (cyclic, no signs)
  P_k         = (1/N) sum_j exp(+2*pi*i*k*j/N) T^j   (projector, standard conventions)
  T|r_k>      = exp(-2*pi*i*k/N) |r_k>              (eigenvalue e^{-iK})
  |r_k>       = sqrt(R_r) * P_k |r>                 (normalisation, standard conventions)
  H_k[a,b]    = sqrt(R_a*R_b)/N * sum_j exp(+2*pi*i*k*j/N) <T^{-j} r_a| H |r_b>

The pairing of ``T^{-j}`` (bra side) with ``exp(+2*pi*i*k*j/N)`` is fixed:
swapping either one alone relabels k -> -k, which leaves dimensions, the
Hermiticity test and even the eigenvalues untouched (E(k) = E(-k)) and is
caught only by the per-block <T> test (check C10, notes appendix B3).

The representative of an orbit is its integer minimum; orbit length R
divides N (Lagrange); a representative contributes to block k iff
(k*R) mod N == 0 (spin systems: necessary AND sufficient, standard conventions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .basis import rot, rot_array

__all__ = [
    "OrbitData",
    "orbit_data",
    "check_table",
    "block_dims",
    "momentum_reps",
    "build_A",
    "build_Y",
    "build_momentum_block",
    "hermiticity_defect",
]


@dataclass(frozen=True)
class OrbitData:
    """Precomputed orbit structure of one Sz sector.

    For state i (row of ``states``):
      * ``rep_index[i]``  - index (into ``reps``) of its orbit representative;
      * ``shift[i]``      - j with states[i] = rot(reps[rep_index[i]], j);
      * ``period[i]``     - orbit length R (divides N);
    ``R_reps`` is the orbit length of each representative (indexed like
    ``reps``).  This answers the three questions of notes page 8 for every
    configuration in O(D*N) precomputed lookups.
    """

    reps: np.ndarray        # ascending representative states, shape (n_orb,)
    rep_index: np.ndarray   # per-state index into reps, shape (D,)
    shift: np.ndarray       # per-state shift, shape (D,)
    period: np.ndarray      # per-state orbit length, shape (D,)
    R_reps: np.ndarray      # orbit length of each rep, shape (n_orb,)


def orbit_data(states: np.ndarray, N: int) -> OrbitData:
    """Build the orbit table of one sector in vectorised O(D*N) passes."""
    states = np.asarray(states, dtype=np.int64)
    D = len(states)

    # representative = min over the orbit; stabiliser count = #{j: T^j s = s}
    rep = states.copy()
    stab = np.zeros(D, dtype=np.int64)
    for j in range(N):
        rj = rot_array(states, N, j)
        np.minimum(rep, rj, out=rep)
        stab += (rj == states).astype(np.int64)
    period = N // stab                     # R = N / |stabiliser|, divides N

    # shift: first j with rot(rep_i, j) == states[i]  (j <= R_i - 1 exists)
    shift = np.full(D, -1, dtype=np.int64)
    todo = np.arange(D)
    for j in range(N):
        rj = rot_array(rep, N, j)
        hit = todo[shift[todo] < 0]
        sel = hit[rj[hit] == states[hit]]
        shift[sel] = j
        if (shift >= 0).all():
            break
    if (shift < 0).any():
        raise AssertionError("state not reachable from its representative")

    reps = np.unique(rep)                  # ascending orbit minima
    rep_index = np.searchsorted(reps, rep)
    # period of each representative: position of rep among states is found by
    # matching values (states are ascending as well)
    pos = np.searchsorted(states, reps)
    R_reps = period[pos]
    return OrbitData(reps=reps, rep_index=rep_index, shift=shift,
                     period=period, R_reps=R_reps)


def check_table(N: int) -> np.ndarray:
    """Notes page 8 'Check' table for the FULL Hilbert space: (2^N, 3).

    Columns: [is_representative (0/1), representative state, shift]
    e.g. N=4: row 8 = [0, 1, 3] because 8 = 0b1000 = T^3 |0b0001>.
    """
    states = np.arange(2**N, dtype=np.int64)
    od = orbit_data(states, N)
    rep_state = od.reps[od.rep_index]
    is_rep = (states == rep_state).astype(np.int64)
    return np.stack([is_rep, rep_state, od.shift], axis=1)


def block_dims(orbits: OrbitData, N: int) -> np.ndarray:
    """Dimension of every momentum block: dim_k = #{reps: (k*R) mod N == 0}.

    Sum_k dim_k must return the sector dimension (completeness sum_k P_k = 1,
    standard conventions) - check C07.  It is a NECESSARY condition only: normalisation
    or phase errors leave it untouched (PLAN risk R14).
    """
    R = orbits.R_reps
    ks = np.arange(N)
    keep = (ks[:, None] * R[None, :]) % N == 0
    return keep.sum(axis=1).astype(np.int64)


def momentum_reps(orbits: OrbitData, k: int, N: int, *, mutant: str | None = None):
    """Representatives kept in block k (those with P_k|r> != 0).

    Returns (kept_idx, R_kept): indices into ``orbits.reps`` and their orbit
    lengths.  Discarding the rest MUST happen before building the basis,
    otherwise H_k contains zero rows/columns with spurious zero eigenvalues
    (notes appendix B4).

    ``mutant`` (test-only, M9): ``'keep_all'`` skips the (k*R) % N == 0
    filter so the dimension sum overshoots (caught by C07).
    """
    if mutant == "keep_all":
        return np.arange(len(orbits.reps)), orbits.R_reps.astype(np.float64)
    if mutant is not None:
        raise ValueError(f"unknown mutant {mutant!r} for momentum_reps")
    keep = (k * orbits.R_reps) % N == 0
    kept_idx = np.nonzero(keep)[0]
    return kept_idx, orbits.R_reps[kept_idx].astype(np.float64)


def build_A(kept_reps: np.ndarray, N: int, index: dict[int, int],
            *, mutant: str | None = None) -> np.ndarray:
    """Integer table A[a, j] = index[rot(r_a, -j)], shape (n_k, N) int32.

    Direction is **-j** (bra side of the matrix-element formula).  ``mutant
    = 'a_flip'`` flips it to +j (M11): equivalent to k -> -k, energies and
    dimensions unchanged - only the per-block <T> label shows it.
    """
    if mutant is not None and mutant != "a_flip":
        raise ValueError(f"unknown mutant {mutant!r} for build_A")
    d = -1 if mutant != "a_flip" else +1
    n = len(kept_reps)
    A = np.empty((n, N), dtype=np.int32)
    for j in range(N):
        rj = rot_array(np.asarray(kept_reps, dtype=np.int64), N, d * j)
        A[:, j] = np.fromiter((index[int(x)] for x in rj), dtype=np.int32, count=n)
    return A


def build_Y(H, kept_reps: np.ndarray, index: dict[int, int]) -> np.ndarray:
    """Y = H @ B in float64, shape (D, n_k): H applied to representatives.

    B is the D x n_k matrix whose columns are the unit vectors of the kept
    representatives - so Y[:, b] = H|r_b> and the projector never has to be
    applied twice ("apply the projector only once", standard conventions / appendix E1).
    The XXZ Hamiltonian is real in the Sz basis, hence float64 halves the
    memory of the complex alternative (conventions).
    """
    cols = np.fromiter((index[int(r)] for r in kept_reps), dtype=np.int64,
                       count=len(kept_reps))
    return H.tocsc()[:, cols].toarray().astype(np.float64, copy=False)


def build_momentum_block(
    A: np.ndarray,
    Y: np.ndarray,
    R_kept: np.ndarray,
    k: int,
    N: int,
    *,
    mutant: str | None = None,
    self_check: bool = True,
) -> np.ndarray:
    """Momentum-block Hamiltonian H_k (complex128, n_k x n_k).

        ph[j]   = exp(+2*pi*i*k*j/N)
        Z[a,b]  = sum_j ph[j] * Y[A[a, j], b]
        H_k     = sqrt(R_a*R_b)/N * Z

    The j-loop accumulates (n_k, n_k) complex slices instead of forming the
    (n_k, N, n_k) temporary Y[A], keeping peak memory ~95 MB for N=16
    (conventions).

    ``mutant`` (test-only, PLAN 4.2): 'no_norm' drops sqrt(R_a R_b),
    'one_sided' multiplies sqrt(R_a) on rows only (the only variant that
    breaks Hermiticity on mixed-R blocks), 'no_1_over_N' multiplies by N
    instead of dividing, 'phase_flip' negates the phase exponent
    (k -> -k relabelling); 'rr_no_sqrt' uses R_a*R_b instead of the square
    roots (notes appendix E2 variant).  When a mutant is active the
    Hermiticity self-assert is skipped so the defect can be measured.
    """
    _VALID = ("no_norm", "one_sided", "no_1_over_N", "phase_flip", "rr_no_sqrt")
    if mutant is not None and mutant not in _VALID:
        raise ValueError(f"unknown mutant {mutant!r}; expected one of {_VALID}")
    n_k = A.shape[0]
    sign = -1.0 if mutant == "phase_flip" else +1.0
    Z = np.zeros((n_k, n_k), dtype=np.complex128)
    for j in range(N):
        ph = np.exp(sign * 2j * np.pi * k * j / N)
        Z += ph * Y[A[:, j], :]
    R = np.asarray(R_kept, dtype=np.float64)
    if mutant == "no_norm":
        Hk = Z / N
    elif mutant == "one_sided":
        Hk = np.sqrt(R)[:, None] * Z / N
    elif mutant == "rr_no_sqrt":
        Hk = np.outer(R, R) * Z / N
    elif mutant == "no_1_over_N":
        Hk = np.sqrt(np.outer(R, R)) * Z * N  # factor x N instead of / N (M6)
    else:
        Hk = np.sqrt(np.outer(R, R)) * Z / N
    if self_check and mutant is None:
        d = hermiticity_defect(Hk)
        if d > 1e-13:
            raise AssertionError(f"H_k not Hermitian: max|Hk-Hk^dag| = {d:.3e}")
    return Hk


def hermiticity_defect(H_k: np.ndarray) -> float:
    """max|H_k - H_k^dagger| - catches asymmetric normalisation only (B1)."""
    return float(np.abs(H_k - H_k.conj().T).max())
