# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Exact diagonalization in the grand-canonical Fock space.

Mode ordering: spin-block, modes p=0..N-1 are spin up on sites 0..N-1,
modes p=N..2N-1 are spin down on sites 0..N-1.
Jordan-Wigner sign: annihilating/creating mode p contributes
(-1)^(number of occupied modes k < p).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import eigh

from .model import Lattice


def _popcount_array(x: np.ndarray) -> np.ndarray:
    # x is int array; use numpy bit_count if available else Python fallback
    try:
        return np.bitwise_count(x.astype(np.uint64)).astype(np.int64)
    except AttributeError:
        return np.array([bin(int(v)).count("1") for v in x], dtype=np.int64)


def _apply_cdag_c(states: np.ndarray, p: int, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (out_state, phase) for c^dag_p c_q |state>; phase 0 if zero."""
    M = max(p, q) + 1
    nstates = len(states)
    occ_q = ((states >> q) & 1).astype(bool)
    low_q = states & ((1 << q) - 1)
    pc_q = _popcount_array(low_q)
    phase_q = np.where(pc_q % 2 == 0, 1.0, -1.0)
    mid = states & ~(1 << q)
    occ_p = ((mid >> p) & 1).astype(bool)
    valid = occ_q & (~occ_p)
    low_p = mid & ((1 << p) - 1)
    pc_p = _popcount_array(low_p)
    phase_p = np.where(pc_p % 2 == 0, 1.0, -1.0)
    out = np.where(valid, mid | (1 << p), 0).astype(np.int64)
    phase = np.where(valid, phase_q * phase_p, 0.0)
    return out, phase


def build_fock_hamiltonian(
    lat: Lattice, U: float, mu: float, t: float = 1.0
) -> dict[str, Any]:
    """Build full grand-canonical H = K + V - mu N in the 2^(2N) Fock basis."""
    N = lat.N
    nmodes = 2 * N
    dim = 1 << nmodes
    states = np.arange(dim, dtype=np.int64)

    def pidx(i: int, spin: int) -> int:
        # spin 0 = up, spin 1 = down
        return i if spin == 0 else N + i

    n_up = np.array([((states >> pidx(i, 0)) & 1) for i in range(N)], dtype=np.int64)
    n_dn = np.array([((states >> pidx(i, 1)) & 1) for i in range(N)], dtype=np.int64)

    V_diag = U * np.sum((n_up - 0.5) * (n_dn - 0.5), axis=0)
    N_diag = np.sum(n_up + n_dn, axis=0).astype(float)
    Dsum_diag = np.sum(n_up * n_dn, axis=0).astype(float)

    H_K = np.zeros((dim, dim), dtype=float)
    for i, j in lat.bonds:
        for spin in (0, 1):
            p = pidx(i, spin)
            q = pidx(j, spin)
            for a, b in ((p, q), (q, p)):
                out, ph = _apply_cdag_c(states, a, b)
                mask = ph != 0.0
                np.add.at(H_K, (out[mask], states[mask]), -t * ph[mask])

    H_V = np.diag(V_diag)
    H = H_K + H_V - mu * np.diag(N_diag)
    # Hermiticity assertion (floating point should be exact)
    herm_err = float(np.max(np.abs(H - H.T)))
    if herm_err > 1e-10:
        raise RuntimeError(f"ED Hamiltonian not Hermitian: {herm_err}")
    return {
        "H": H,
        "H_K": H_K,
        "H_V": H_V,
        "Nop": N_diag,
        "Dsum": Dsum_diag,
        "Dop": Dsum_diag / N,
        "dim": dim,
    }


def ed_thermo(
    lat: Lattice,
    U: float,
    beta: float,
    mu: float,
    t: float = 1.0,
    mutant: str | None = None,
) -> dict[str, Any]:
    """Finite-temperature grand-canonical ED observables."""
    if mutant is not None:
        raise ValueError(f"unknown/unsupported mutant {mutant!r} for ed_thermo")
    data = build_fock_hamiltonian(lat, U, mu, t)
    H = data["H"]
    evals, evecs = eigh(H)
    emin = float(evals[0])
    boltz = np.exp(-beta * (evals - emin))
    Z_shift = float(np.sum(boltz))
    probs = boltz / Z_shift
    logZ = -beta * emin + float(np.log(Z_shift))
    E = float(np.dot(probs, evals))
    # expectations of K and V in each eigenstate
    # v^T H_K v: use evecs columnwise
    K_exp = np.einsum("in,ij,jn->n", evecs, data["H_K"], evecs)
    V_exp = np.einsum("in,ij,jn->n", evecs, data["H_V"], evecs)
    K = float(np.dot(probs, K_exp.real))
    V = float(np.dot(probs, V_exp.real))
    rho_diag = (np.abs(evecs) ** 2) @ probs
    Ntot = float(np.dot(rho_diag, data["Nop"]))
    Dsum = float(np.dot(rho_diag, data["Dsum"]))
    n = Ntot / lat.N
    d = Dsum / lat.N
    # consistency: E == K + V - mu*N
    E_check = K + V - mu * Ntot
    if abs(E - E_check) > 1e-8 * max(1.0, abs(E)):
        raise RuntimeError(f"ED energy consistency failed: {E} vs {E_check}")
    return {
        "E": E,
        "E0": emin,
        "K": K,
        "V": V,
        "N": Ntot,
        "n": n,
        "d": d,
        "Z": float(np.exp(logZ)) if logZ < 700 else np.inf,
        "logZ": logZ,
        "herm_err": float(np.max(np.abs(H - H.T))),
        "dim": data["dim"],
        "eigvals": evals,
    }


def ed_ground_energy(
    lat: Lattice, U: float, mu: float, t: float = 1.0
) -> float:
    data = build_fock_hamiltonian(lat, U, mu, t)
    return float(eigh(data["H"], eigvals_only=True)[0])
