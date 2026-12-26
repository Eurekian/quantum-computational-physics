# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Sparse Hamiltonian of the J1-J2 XXZ ring + Zeeman diagonal.

Matrix elements (module conventions, model definition):

H = J1 * sum_{<i,j> dist1} [ Sx_i Sx_j + Sy_i Sy_j + Delta*Sz_i Sz_j ]
  + J2 * sum_{<i,j> dist2} [ Sx_i Sx_j + Sy_i Sy_j + Delta*Sz_i Sz_j ]

In the Sz (computational) basis:

* diagonal (SzSz):  J * Delta * (b_i - 1/2)(b_j - 1/2)  summed over bonds;
* off-diagonal: using SxSx + SySy = (1/2)(S+_i S-_j + S-_i S+_j), a bond with
  *different* bits connects |s> to |s ^ mask> with matrix element J/2 (real).
  Bonds with equal bits give zero (S+S+ and S-S- annihilate).

The matrix is therefore REAL SYMMETRIC and sparse (each row has ~1 diagonal
entry plus <= (#bonds) off-diagonal entries) - stored as scipy CSR float64.

Bond bookkeeping is the classic N=2/N=4 trap (Benchmark check 1): on a small
ring the naive list j=0..N-1 counts the same pair twice, doubling the
coupling.  ``bonds`` therefore deduplicates *unordered* pairs and drops
self-pairs (j, j), which only occur for dist >= N.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .params import Params

__all__ = ["bonds", "build_hamiltonian", "zeeman_diagonal"]


def bonds(N: int, dist: int) -> tuple[tuple[int, int], ...]:
    """Deduplicated unordered bond table for distance-``dist`` neighbours.

    dist=1: bonds (j, (j+1) mod N);  dist=2: bonds (j, (j+2) mod N).
    Counted after dedup:  N=2 -> 1 nearest-neighbour bond (standard
    doubling trap);  N=4 -> 4 J1 bonds + 2 J2 bonds {(0,2),(1,3)};
    N=16 -> 16 + 16.  Self pairs (j == j+dist mod N, e.g. dist=2 on N=2)
    are dropped: a site does not couple to itself.
    """
    if dist < 1:
        raise ValueError("dist must be >= 1")
    if dist >= N:
        return ()
    seen: set[tuple[int, int]] = set()
    for j in range(N):
        i = (j + dist) % N
        if i == j:
            continue  # self pair (only possible when dist | N)
        seen.add((min(i, j), max(i, j)))
    return tuple(sorted(seen))


def _bond_table(N: int, J1: float, J2: float, *, no_dedup: bool = False):
    """Combined (coupling, bond) list.  ``no_dedup`` is the M10 mutant hook."""
    if no_dedup:
        b1 = tuple(sorted({(j, (j + 1) % N) for j in range(N)}))
        b2 = tuple(sorted({(j, (j + 2) % N) for j in range(N)})) if N > 2 else ()
        b2 = tuple(bp for bp in b2 if bp[0] != bp[1])
    else:
        b1, b2 = bonds(N, 1), bonds(N, 2)
    table = [(J1, bp) for bp in b1] + [(J2, bp) for bp in b2]
    return table


def build_hamiltonian(
    p: Params,
    states: np.ndarray,
    index: dict[int, int],
    *,
    mutant: str | None = None,
) -> csr_matrix:
    """Sparse real-symmetric H in one Sz sector.

    Parameters
    ----------
    p : Params        N, J1, J2, Delta (never hard-coded).
    states, index :   sector basis and its lookup table (src.basis).
    mutant : str|None **test-only** defect switches (conventions); None
             is the production path.  One of
             'flip_sign'  - M1: J1 -> -J1 on the bond containing site 0
                            (breaks [H,T], caught by C03/C04/C05),
             'drop_j2'    - M2: all J2 bonds removed (caught by C11/C12/C17),
             'drop_delta' - M3: Delta -> 0 in the diagonal (pure XX),
             'no_dedup'   - M10: bond list not deduplicated (N=2 doubles).
    """
    N, J1, J2, delta = p.N, p.J1, p.J2, p.delta
    _VALID = ("flip_sign", "drop_j2", "drop_delta", "no_dedup")
    if mutant is not None and mutant not in _VALID:
        raise ValueError(f"unknown mutant {mutant!r}; expected one of {_VALID}")
    table = _bond_table(N, J1, J2, no_dedup=(mutant == "no_dedup"))
    if mutant == "drop_j2":
        table = [(J1, bp) for bp in bonds(N, 1)]  # keep only the J1 ring
    diag_factor = delta if mutant != "drop_delta" else 0.0
    # M1 flips the sign of J1 on exactly ONE bond, the first ring bond
    # (0, 1) - flipping both bonds touching site 0 would also be caught by
    # the checks but the PLAN mutant is a single-bond defect.
    m1_target = bonds(N, 1)[0]

    def mutated(J: float, bond: tuple[int, int]) -> float:
        if mutant == "flip_sign" and bond == m1_target and J == J1:
            return -J1
        return J

    D = len(states)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    bits = ((states[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)  # (D, N)

    # ---- diagonal: sum_bonds J*Delta*(b_i-1/2)(b_j-1/2) -------------------
    diag = np.zeros(D)
    for J, (i, j) in table:
        J = mutated(J, (i, j))
        diag += J * diag_factor * (bits[:, i] - 0.5) * (bits[:, j] - 0.5)
    rows.extend(range(D))
    cols.extend(range(D))
    data.extend(diag.tolist())

    # ---- off-diagonal: J/2 * |s ^ mask><s| on bonds with different bits ----
    for J, (i, j) in table:
        J = mutated(J, (i, j))
        mask = (1 << i) | (1 << j)
        sel = bits[:, i] != bits[:, j]           # only antiparallel bonds act
        s_flip = states[sel] ^ mask
        tgt = np.fromiter((index[int(t)] for t in s_flip), dtype=np.int64, count=sel.sum())
        src = np.nonzero(sel)[0]
        rows.extend(tgt.tolist())
        cols.extend(src.tolist())
        data.extend([0.5 * J] * len(src))

    H = csr_matrix((data, (rows, cols)), shape=(D, D))
    H.sum_duplicates()
    return H


def zeeman_diagonal(h: float, sz_vals: np.ndarray, *, mutant: str | None = None) -> np.ndarray:
    """Diagonal of the Zeeman term  -h * sum_j Sz_j  (H(h) = H - h sum Sz).

    ``sz_vals`` comes from :func:`src.basis.sz_totals` (already Sz^tot in
    units of hbar, i.e. n_up - N/2).  Because the term is diagonal, the m(h)
    curve is synthesised from sector ground energies as
    E0(Sz; h) = E0(Sz) - h*Sz without rebuilding any matrix.

    mutant (test-only, M12): 'double_sz' uses 2*Sz (forgets the 1/2 of
    spin-1/2), 'flip_sign' uses +h*Sz.
    """
    _VALID = ("double_sz", "flip_sign")
    if mutant is not None and mutant not in _VALID:
        raise ValueError(f"unknown mutant {mutant!r}; expected one of {_VALID}")
    z = np.asarray(sz_vals, dtype=np.float64)
    if mutant == "double_sz":
        z = 2.0 * z
    if mutant == "flip_sign":
        return +h * z
    return -h * z
