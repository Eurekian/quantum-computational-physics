# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Diagonalisation helpers: Lanczos (eigsh) in U(1) sectors, dense spectra of
momentum blocks, and reconstruction of sector vectors from block eigenvectors.

The benchmark *requires an iterative method* for the U(1)-only ground state
(mandatory task 2); dense diagonalisation of the full 2^N space is forbidden
(34 GB for N=16, conventions) and sector-dense is capped at N <= 12.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import eigsh

from .basis import build_index, rot, sector_states
from .hamiltonian import build_hamiltonian
from .params import Params

__all__ = [
    "ground_state_u1",
    "block_spectrum",
    "reconstruct_state",
    "apply_T",
    "ground_energy_vs_sz",
]

# Dense diagonalisation is only allowed for tiny sectors (PLAN risk R12).
_DENSE_LIMIT = 4096


def ground_state_u1(
    p: Params,
    states: np.ndarray,
    index: dict[int, int],
    H,
    nev: int = 6,
    seed: int = 0,
):
    """Lowest ``nev`` eigenpairs of a sector Hamiltonian by Lanczos/ARPACK.

    Uses ``scipy.sparse.linalg.eigsh(H, k=nev, which='SA')`` with a fixed
    seeded starting vector ``v0`` so runs are bit-reproducible (PLAN risk
    R11).  Residuals ||H v - E v|| are returned so degenerate eigenpairs can
    be trusted at the eigenvalue level even when ARPACK mixes the
    eigenvectors (J2=0.5 has E0=E1; observables then come from the unique
    momentum-block ground state instead, notes appendix B9).

    Falls back to dense ``eigh`` for very small sectors where ARPACK cannot
    run (k must be < D) - still far below the dense-size guard.
    """
    D = H.shape[0]
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(D)
    if D <= max(nev + 2, 24):
        w, v = np.linalg.eigh(H.toarray())
        sl = slice(0, min(nev, D))
        evals, evecs = w[sl], v[:, sl]
    else:
        evals, evecs = eigsh(H, k=nev, which="SA", v0=v0)
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
    residuals = np.linalg.norm(H @ evecs - evecs * evals[None, :], axis=0)
    return evals, evecs, residuals


def block_spectrum(H_k: np.ndarray) -> np.ndarray:
    """All eigenvalues of one momentum block, ascending (dense eigvalsh).

    Blocks are <= ~810 x 810 complex Hermitian for N=16, so dense
    ``eigvalsh`` is both cheap and immune to the degenerate-block convergence
    issues of iterative solvers (conventions).
    """
    return np.linalg.eigvalsh(H_k)


def reconstruct_state(
    coeffs: np.ndarray,
    kept_reps: np.ndarray,
    R_kept: np.ndarray,
    k: int,
    N: int,
    index: dict[int, int],
    D: int,
) -> np.ndarray:
    """Embed a block eigenvector into the full Sz-sector vector.

    The normalised momentum basis is (notes page 9)

        |r_k> = sqrt(R_r) * P_k |r>
             = sqrt(R_r)/N * sum_j exp(+2*pi*i*k*j/N) |rot(r, j)> ,

    so psi = sum_a c_a |(r_a)_k> accumulates

        psi[index[rot(r_a, j)]] += c_a * sqrt(R_a)/N * exp(+2*pi*i*k*j/N).

    The ``+=`` matters for short orbits (R < N): the N rotations revisit the
    same basis state and their phases add up to exactly the right amplitude
    (kept reps satisfy exp(+2*pi*i*k*R/N) = 1, so the sum is coherent).
    The norm of the result must be 1 - that itself is a check point.
    """
    coeffs = np.asarray(coeffs)
    R_kept = np.asarray(R_kept, dtype=np.float64)
    amp = coeffs * np.sqrt(R_kept) / N
    ph = np.exp(2j * np.pi * k * np.arange(N) / N)
    psi = np.zeros(D, dtype=np.complex128)
    for j in range(N):
        tgt = np.fromiter(
            (index[int(rot(int(r), N, j))] for r in kept_reps),
            dtype=np.int64,
            count=len(kept_reps),
        )
        psi[tgt] += amp * ph[j]
    return psi


def apply_T(psi: np.ndarray, T_perm: np.ndarray) -> np.ndarray:
    """T|psi> inside one Sz sector by permutation rearrangement.

    (T psi)[T_perm[i]] = psi[i]  because  T|states[i]> = |states[T_perm[i]]>.
    """
    out = np.empty_like(psi)
    out[T_perm] = psi
    return out


def ground_energy_vs_sz(p_base: Params, N: int, sz_list) -> dict[float, float]:
    """Ground energy of every requested Sz sector (U(1) blocks only).

    Used for the m(h) curve and the saturation field: the Zeeman term is
    diagonal, so E0(Sz; h) = E0(Sz) - h*Sz is assembled afterwards without
    ever rebuilding a Hamiltonian (conventions, task 6).
    """
    out: dict[float, float] = {}
    for sz in sz_list:
        n_up = int(round(sz + N / 2))
        states = sector_states(N, n_up)
        index = build_index(states)
        H = build_hamiltonian(p_base.with_(N=N), states, index)
        if H.shape[0] == 1:
            out[float(sz)] = float(H.toarray()[0, 0])
        else:
            evals, _, _ = ground_state_u1(p_base.with_(N=N), states, index, H, nev=1)
            out[float(sz)] = float(evals[0])
    return out
