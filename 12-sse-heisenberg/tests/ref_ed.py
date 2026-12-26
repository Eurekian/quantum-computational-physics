# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Independent exact diagonalisation: explicit Kronecker products.

Site 0 is the LEFTMOST Kronecker factor (opposite convention to src/ed.py),
so the two implementations share no indexing code.
"""
from __future__ import annotations

from functools import reduce

import numpy as np

I2 = np.eye(2)
SZ = np.array([[0.5, 0.0], [0.0, -0.5]])
SP = np.array([[0.0, 1.0], [0.0, 0.0]])   # S+ = |up><down|
SM = SP.T


def _onsite(N, site, op2):
    return reduce(np.kron, [op2 if i == site else I2 for i in range(N)])


def hamiltonian(N, bonds):
    dim = 2 ** N
    H = np.zeros((dim, dim))
    for (i, j) in bonds:
        H += _onsite(N, int(i), SZ) @ _onsite(N, int(j), SZ)
        H += 0.5 * (_onsite(N, int(i), SP) @ _onsite(N, int(j), SM)
                    + _onsite(N, int(i), SM) @ _onsite(N, int(j), SP))
    return H


def spectrum(N, bonds):
    ev, V = np.linalg.eigh(hamiltonian(N, bonds))
    return ev, V


def corr_and_sq(N, bonds, beta):
    ev, V = spectrum(N, bonds)
    p = np.exp(-beta * (ev - ev.min()))
    p /= p.sum()
    rho = (V * V) @ p
    # sz[i][s] = 2 * <s|Sz_i|s>  (site 0 leftmost => bit N-1-i)
    dim = 2 ** N
    states = np.arange(dim)
    sz = np.array([2 * SZ.diagonal()[((states >> (N - 1 - i)) & 1)] for i in range(N)])
    C = np.array([0.25 * float((rho * sz[0] * sz[r]).sum()) for r in range(N)])
    q = 2 * np.pi * np.arange(N) / N
    S = np.empty(N)
    for k, qk in enumerate(q):
        m = np.exp(1j * qk * np.arange(N)) @ sz
        S[k] = 0.25 / N * float((rho * (m.real ** 2 + m.imag ** 2)).sum())
    return C, S
