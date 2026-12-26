# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Bond tables (0-based sites). Independent of the C++ core."""
from __future__ import annotations

import numpy as np


def chain(N: int) -> np.ndarray:
    """Periodic 1D chain: N bonds (i, i+1 mod N)."""
    if N < 2:
        raise ValueError("N must be >= 2")
    return np.array([[i, (i + 1) % N] for i in range(N)], dtype=np.intc)


def square(L: int) -> np.ndarray:
    """L x L square lattice, PBC, site id = x + y*L. 2*L^2 bonds.

    Ordering: all x-bonds (site s -> s+1) for s = 0..N-1, then all y-bonds
    (site s -> s+L), matching the reference ssebasic layout.  L >= 3 is
    required so that no bond is generated twice (L=2 would double count).
    """
    if L < 3:
        raise ValueError("L must be >= 3 (L=2 double counts bonds)")
    N = L * L
    bonds = []
    for s in range(N):
        x, y = s % L, s // L
        bonds.append((s, (x + 1) % L + y * L))
    for s in range(N):
        x, y = s % L, s // L
        bonds.append((s, x + ((y + 1) % L) * L))
    return np.array(bonds, dtype=np.intc)


def validate(N: int, bonds) -> None:
    b = np.asarray(bonds)
    assert b.ndim == 2 and b.shape[1] == 2, "bonds shape"
    assert b.min() >= 0 and b.max() < N, "bond site out of range"
    assert (b[:, 0] != b[:, 1]).all(), "self bond"
    seen = set()
    for i, j in b:
        key = (min(int(i), int(j)), max(int(i), int(j)))
        assert key not in seen, f"duplicate bond {key}"
        seen.add(key)
