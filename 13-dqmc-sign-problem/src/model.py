# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Lattice / Hubbard-Stratonovich model utilities.

Conventions locked in model conventions.
All functions accepting ``mutant`` validate it and raise ValueError for unknown names.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.linalg import expm

MUTANT_ALLOWED_HS = {None, "hs_exp_lambda"}
MUTANT_ALLOWED_TRANSFER = {None, "drop_mu_from_B"}
MUTANT_ALLOWED_BSLICE = {None, "flip_spin_lam_sign"}
MUTANT_ALLOWED_PRODUCT = {None, "b_product_reverse"}


def validate_mutant(mutant: str | None, allowed: set[str | None]) -> None:
    if mutant not in allowed:
        raise ValueError(
            f"unknown/unsupported mutant {mutant!r}; allowed={sorted(x for x in allowed if x is not None)}"
        )


@dataclass(frozen=True)
class Lattice:
    """Lattice metadata and hopping matrix K (no chemical potential)."""

    name: str
    N: int
    shape: tuple[int, ...]
    bonds: tuple[tuple[int, int], ...]
    K: np.ndarray

    def __post_init__(self) -> None:
        if self.K.shape != (self.N, self.N):
            raise ValueError("K shape mismatch")
        if len(self.bonds) == 0:
            raise ValueError("empty bond list")


def hopping_matrix(N: int, bonds: Sequence[tuple[int, int]], t: float = 1.0) -> np.ndarray:
    """Return N x N hopping matrix K with K_ij = -t for each unordered neighbour bond."""
    K = np.zeros((N, N), dtype=float)
    seen: set[tuple[int, int]] = set()
    for i, j in bonds:
        if not (0 <= i < N and 0 <= j < N):
            raise ValueError(f"bond index out of range: {(i, j)}")
        if i == j:
            raise ValueError(f"self bond not allowed: {(i, j)}")
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in seen:
            raise ValueError(f"duplicate bond: {(a, b)}")
        seen.add((a, b))
        K[a, b] = -t
        K[b, a] = -t
    return K


def make_chain(N: int, t: float = 1.0, periodic: bool = True) -> Lattice:
    """1D chain. N == 2 is the single-bond dimer (never double counted)."""
    if N < 2:
        raise ValueError("N must be >= 2")
    if N == 2:
        bonds = ((0, 1),)
    elif periodic:
        raw = [tuple(sorted((i, (i + 1) % N))) for i in range(N)]
        # deduplicate while preserving order
        bonds = tuple(dict.fromkeys(raw))
    else:
        bonds = tuple((i, i + 1) for i in range(N - 1))
    if len(bonds) != (N if (periodic and N > 2) else N - 1):
        # sanity guard for unexpected duplicates / missing bonds
        raise RuntimeError(f"unexpected bond count {len(bonds)} for N={N}, periodic={periodic}")
    K = hopping_matrix(N, bonds, t)
    return Lattice(name=f"chain1d_N{N}", N=N, shape=(N,), bonds=bonds, K=K)


def make_square_2d(Lx: int, Ly: int, t: float = 1.0, periodic: bool = True) -> Lattice:
    """2D square lattice; 4x4 periodic gives N=16 sites and 32 unique bonds."""
    N = Lx * Ly
    if N < 2:
        raise ValueError("N must be >= 2")

    def idx(x: int, y: int) -> int:
        return x * Ly + y

    bonds_list: list[tuple[int, int]] = []
    for x in range(Lx):
        for y in range(Ly):
            i = idx(x, y)
            if periodic:
                xp = (x + 1) % Lx
                yp = (y + 1) % Ly
                cand = [(i, idx(xp, y)), (i, idx(x, yp))]
            else:
                cand = []
                if x + 1 < Lx:
                    cand.append((i, idx(x + 1, y)))
                if y + 1 < Ly:
                    cand.append((i, idx(x, y + 1)))
            for pair in cand:
                a, b = (pair[0], pair[1]) if pair[0] < pair[1] else (pair[1], pair[0])
                if a != b and (a, b) not in bonds_list:
                    bonds_list.append((a, b))
    bonds = tuple(bonds_list)
    expected = N * 2 if (periodic and Lx > 2 and Ly > 2) else len(bonds)
    if periodic and Lx > 2 and Ly > 2 and len(bonds) != expected:
        raise RuntimeError(f"unexpected 2D bond count {len(bonds)} != {expected}")
    K = hopping_matrix(N, bonds, t)
    return Lattice(name=f"square2d_{Lx}x{Ly}", N=N, shape=(Lx, Ly), bonds=bonds, K=K)


def hs_lambda(U: float, dtau: float, mutant: str | None = None) -> float:
    """HS parameter lambda: cosh(lambda) = exp(|U|*dtau/2)."""
    validate_mutant(mutant, MUTANT_ALLOWED_HS)
    a = dtau * abs(U)
    if mutant == "hs_exp_lambda":
        # wrong: solving exp(lambda)=exp(a/2) -> lambda=a/2
        return 0.5 * a
    if a == 0.0:
        return 0.0
    return float(np.arccosh(np.exp(0.5 * a)))


def transfer_matrix(
    K: np.ndarray, mu: float, dtau: float, mutant: str | None = None
) -> np.ndarray:
    """A = exp(-dtau*(K - mu I)) = exp(-dtau K) exp(+dtau mu)."""
    validate_mutant(mutant, MUTANT_ALLOWED_TRANSFER)
    mu_eff = 0.0 if mutant == "drop_mu_from_B" else mu
    return expm(-dtau * (K - mu_eff * np.eye(K.shape[0])))


def B_slice(
    A: np.ndarray,
    lam: float,
    s_row: np.ndarray,
    sigma: int,
    mutant: str | None = None,
) -> np.ndarray:
    """B_l^sigma = A diag(exp(sigma * lam * s_row))."""
    validate_mutant(mutant, MUTANT_ALLOWED_BSLICE)
    sigma_eff = sigma
    if mutant == "flip_spin_lam_sign" and sigma == -1:
        sigma_eff = +1
    d = np.exp(sigma_eff * lam * np.asarray(s_row, dtype=float))
    return A * d[None, :]


def B_list(
    A: np.ndarray,
    lam: float,
    s: np.ndarray,
    sigma: int,
    U: float,
    mutant: str | None = None,
) -> list[np.ndarray]:
    """List of B_l matrices for l=0..L-1, with spin handling for U>0 and U<0."""
    validate_mutant(mutant, MUTANT_ALLOWED_BSLICE)
    sig = sigma if U > 0 else +1
    return [B_slice(A, lam, s[l], sig, mutant=mutant) for l in range(s.shape[0])]


def attractive_scalar(lam: float, s: np.ndarray, U: float) -> float:
    """For attractive U<0 return prod_{l,i} exp(-lam*s[l,i]); else 1.0.

    This s-dependent scalar comes from exp(lambda*s*(n_up+n_down-1)) and must not be dropped.
    """
    if U < 0:
        return float(np.exp(-lam * float(np.sum(s))))
    return 1.0


def product_B(Bs: Sequence[np.ndarray], mutant: str | None = None) -> np.ndarray:
    """Return M = B_{L-1} B_{L-2} ... B_0 (leftmost latest slice)."""
    validate_mutant(mutant, MUTANT_ALLOWED_PRODUCT)
    L = len(Bs)
    if L == 0:
        raise ValueError("empty B list")
    N = Bs[0].shape[0]
    M = np.eye(N, dtype=float)
    if mutant == "b_product_reverse":
        for l in range(L):  # B_0 B_1 ... B_{L-1}
            M = M @ Bs[l]
    else:
        for l in range(L - 1, -1, -1):  # B_{L-1} ... B_1 B_0
            M = M @ Bs[l]
    return M
