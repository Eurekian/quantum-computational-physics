# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Basis-state representation for the spin-1/2 ring (module conventions).

Bit conventions (model definition, standard conventions):
  * integer basis state  s = sum_j b_j * 2^j,  bit j <-> lattice site j,
    b_j = 1 means spin up (Sz_j = +1/2), b_j = 0 means down;
  * translation  T|s> = |rot(s, +1)|>: the spin on site j moves to (j+1) mod N.
    This is a *cyclic* bit rotation; a truncated shift (``s >> 1``) is NOT a
    ring translation and is caught exactly by check C06 (T^N = identity on
    integer permutations, not merely to 1e-15);
  * spin system => no fermion translation sign (notes page 11).

The Sz^tot = n_up - N/2 sector is the U(1) block of module; its dimension
is C(N, n_up) (12870 for N=16, n_up=8).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "rot",
    "rot_array",
    "popcount",
    "popcount_array",
    "sector_states",
    "build_index",
    "translation_permutation",
    "sz_totals",
]


def rot(s: int, N: int, m: int = 1, *, mutant: str | None = None) -> int:
    """Cyclic bit rotation: bit j moves to bit (j+m) mod N.

    Equivalent to the loop ``t |= 1 << ((j+m) % N)`` over set bits (notes
    page 5) but written with the O(1) bit trick

        rot(s, m) = ((s << m) | (s >> (N-m))) & ((1 << N) - 1)

    which is correct for 0 <= m < N and also handles m = 0 (then s >> N = 0
    for s < 2^N) and negative m via Python's floored modulo.

    ``mutant`` (test-only, M8): ``'noncyclic'`` degrades to the truncated
    shift ``s >> 1`` applied m times - the classic B5 error that violates
    T^N = identity and is caught exactly by check C06.
    """
    if mutant == "noncyclic":
        return (s >> m) & ((1 << N) - 1)
    if mutant is not None:
        raise ValueError(f"unknown mutant {mutant!r} for rot")
    m %= N
    mask = (1 << N) - 1
    if m == 0:
        return s & mask
    return ((s << m) | (s >> (N - m))) & mask


def rot_array(s: np.ndarray, N: int, m: int = 1) -> np.ndarray:
    """Vectorised :func:`rot` for an integer array of basis states.

    Requires N <= 62 so that ``s << m`` stays inside int64.  Used to build
    orbit data in O(D*N) vectorised passes instead of Python-level loops.
    """
    if N > 62:
        raise ValueError("rot_array requires N <= 62 (int64 shifts)")
    m %= N
    mask = (1 << N) - 1
    return (((s.astype(np.int64) << m) | (s.astype(np.int64) >> (N - m))) & mask).astype(
        s.dtype
    )


def popcount(s: int) -> int:
    """Number of set bits (= number of up spins)."""
    return s.bit_count()


def popcount_array(s: np.ndarray) -> np.ndarray:
    """Vectorised popcount (numpy >= 2.0)."""
    return np.bitwise_count(s)


def sector_states(N: int, n_up: int) -> np.ndarray:
    """All basis states of the U(1) sector with exactly ``n_up`` up spins.

    Returns an ascending int64 array of length C(N, n_up); ascending order is
    part of the convention (representatives are the orbit minima).
    """
    if not 0 <= n_up <= N:
        raise ValueError("n_up out of range")
    # Enumerate combinations via numpy: iterate bit patterns with fixed
    # popcount using a simple recursive-free approach - generate all states
    # below 2^N is 65536 for N=16 which is cheap, but for larger N use
    # itertools.combinations on bit positions.
    from itertools import combinations

    out = np.fromiter(
        (sum(1 << j for j in cmb) for cmb in combinations(range(N), n_up)),
        dtype=np.int64,
        count=int(math_comb(N, n_up)),
    )
    out.sort()  # combinations are already ascending, sort() is a no-op guard
    return out


def math_comb(n: int, k: int) -> int:
    from math import comb

    return comb(n, k)


def build_index(states: np.ndarray) -> dict[int, int]:
    """O(1) lookup table state-integer -> position in the sector list.

    Plays the role of the Lin table of module: turning a state integer
    into a matrix index without searching.
    """
    return {int(s): i for i, s in enumerate(states)}


def translation_permutation(states: np.ndarray, index: dict[int, int], N: int) -> np.ndarray:
    """Permutation action of T inside one Sz sector.

    ``T_perm[i] = index[rot(states[i], N, 1)]``.  Because T conserves Sz^tot
    this is a genuine permutation of 0..D-1 (no fermion signs for spins), so
    * T^N = identity holds EXACTLY in integer arithmetic (check C06);
    * [H, T] = 0 can be tested by sparse conjugation with the permutation
      matrix (check C05);
    * <psi|T|psi> diagnostics use it directly (check C12 / C10).
    """
    rotated = rot_array(states, N, 1)
    return np.fromiter((index[int(r)] for r in rotated), dtype=np.int64, count=len(states))


def sz_totals(N: int, states: np.ndarray) -> np.ndarray:
    """Sz^tot = n_up - N/2 for every state (Zeeman post-processing)."""
    return popcount_array(states).astype(np.float64) - N / 2.0
