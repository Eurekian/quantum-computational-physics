# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Exact diagonalisation (production side).

Conventions: bit i of the basis index is site i, sigma_i = +1 - 2*bit_i,
so S^z_i = sigma_i/2.  H = sum_b S_i . S_j with J = 1.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def _bond_data(N, bonds, states):
    """Diagonal part and off-diagonal (dst, src) lists for a set of bonds."""
    diag = np.zeros(len(states))
    srcs = []
    dsts = []
    for (i, j) in bonds:
        bi = (states >> i) & 1
        bj = (states >> j) & 1
        si = 1 - 2 * bi
        sj = 1 - 2 * bj
        diag += 0.25 * si * sj
        anti = bi != bj
        src = states[anti]
        dst = src ^ ((1 << int(i)) | (1 << int(j)))
        srcs.append(src)
        dsts.append(dst)
    return diag, srcs, dsts


def hamiltonian_dense(N, bonds):
    dim = 1 << N
    states = np.arange(dim, dtype=np.int64)
    diag, srcs, dsts = _bond_data(N, bonds, states)
    H = np.zeros((dim, dim), dtype=np.float64)
    H[np.arange(dim), np.arange(dim)] = diag
    for dst, src in zip(dsts, srcs):
        H[dst, src] += 0.5
    return H


def hamiltonian_sparse(N, bonds):
    dim = 1 << N
    states = np.arange(dim, dtype=np.int64)
    diag, srcs, dsts = _bond_data(N, bonds, states)
    rows = [np.arange(dim)]
    cols = [np.arange(dim)]
    vals = [diag]
    for dst, src in zip(dsts, srcs):
        rows.append(dst)
        cols.append(src)
        vals.append(np.full(len(dst), 0.5))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(dim, dim))


def full_spectrum(N, bonds):
    H = hamiltonian_dense(N, bonds)
    ev, V = np.linalg.eigh(H)
    return ev, V


def thermo(ev, beta, N):
    """E, cv, Z from a full spectrum (shifted Boltzmann weights)."""
    ev = np.asarray(ev)
    e0 = ev.min()
    p = np.exp(-beta * (ev - e0))
    Z = p.sum()
    p /= Z
    E = float((p * ev).sum())
    E2 = float((p * ev * ev).sum())
    cv = beta * beta * (E2 - E * E) / N
    return {"E": E, "cv": cv, "Z": float(Z * np.exp(-beta * e0))}


def exact_corr(ev, V, beta, N):
    """C(r) = <S^z_0 S^z_r> and S(q), exact at temperature 1/beta.

    sigma_i sigma_j is diagonal, so with rho_diag(s) = sum_k p_k |V[s,k]|^2:
    C(r) = (1/4) sum_s rho_diag(s) sigma_0(s) sigma_r(s).
    """
    e0 = ev.min()
    p = np.exp(-beta * (ev - e0))
    p /= p.sum()
    rho = (V * V) @ p                       # probability of each basis state
    dim = 1 << N
    states = np.arange(dim)
    sig = np.empty((N, dim))
    for i in range(N):
        sig[i] = 1 - 2 * ((states >> i) & 1)
    C = np.empty(N)
    for r in range(N):
        C[r] = 0.25 * float((rho * sig[0] * sig[r]).sum())
    q = 2 * np.pi * np.arange(N) / N
    Sq = np.empty(N)
    for k, qk in enumerate(q):
        Sq[k] = 0.25 / N * float((rho * np.abs(np.exp(1j * qk * np.arange(N)) @ sig) ** 2).sum())
    return C, Sq


def ground_square_sparse(L, bonds, k=1, tol=1e-12):
    """Lowest k eigenvalues of the 2D Heisenberg model (sparse Lanczos)."""
    N = L * L
    H = hamiltonian_sparse(N, bonds)
    ev, V = sla.eigsh(H, k=k, which="SA", tol=tol, maxiter=100000)
    order = np.argsort(ev)
    return ev[order], V[:, order]
