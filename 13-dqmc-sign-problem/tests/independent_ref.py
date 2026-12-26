# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Independent reference implementation for tests.

ZERO imports from src. Uses dense Kronecker-product Jordan-Wigner ED
(opposite basis ordering / code path from src's bit manipulation) and
separate weight/Green/observable implementations.
"""
from __future__ import annotations

import itertools
import math
from functools import reduce

import numpy as np
from scipy.linalg import expm

# 2x2 local operators in basis |0>=(1,0), |1>=(0,1)
I2 = np.eye(2, dtype=complex)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
N_LOCAL = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
C_LOCAL = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)  # c |1> = |0>
CD_LOCAL = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)  # c^dag |0> = |1>


def _kron(ops):
    return reduce(np.kron, ops)


def _jw_op(M: int, p: int, local: np.ndarray) -> np.ndarray:
    ops = []
    for k in range(M):
        if k < p:
            ops.append(Z2)
        elif k == p:
            ops.append(local)
        else:
            ops.append(I2)
    return _kron(ops)


def ref_chain_bonds(N: int):
    if N == 2:
        return [(0, 1)]
    return [tuple(sorted((i, (i + 1) % N))) for i in range(N)]


def ref_square_bonds(Lx: int, Ly: int):
    bonds = []
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            j = ((x + 1) % Lx) * Ly + y
            k = x * Ly + (y + 1) % Ly
            for a, b in ((i, j), (i, k)):
                pair = (min(a, b), max(a, b))
                if a != b and pair not in bonds:
                    bonds.append(pair)
    return bonds


def ref_hopping_matrix(N: int, bonds, t: float = 1.0):
    K = np.zeros((N, N), dtype=float)
    for i, j in bonds:
        K[i, j] = K[j, i] = -t
    return K


def ref_build_operators(N: int, bonds, t: float = 1.0):
    """Build dense Fock operators using Kronecker JW with site-major mode order."""
    M = 2 * N
    dim = 1 << M
    # Number operators are diagonal: NO Jordan-Wigner Z string.
    n_ops = []
    for p in range(M):
        ops = [I2] * M
        ops[p] = N_LOCAL
        n_ops.append(_kron(ops))
    cd_ops = [_jw_op(M, p, CD_LOCAL) for p in range(M)]
    c_ops = [op.conj().T for op in cd_ops]

    def pidx(site, spin):
        return 2 * site + spin  # site-major: 2i (up), 2i+1 (down)

    Nop = reduce(np.add, n_ops)
    H_K = np.zeros((dim, dim), dtype=complex)
    for i, j in bonds:
        for spin in (0, 1):
            p, q = pidx(i, spin), pidx(j, spin)
            H_K = H_K + (-t) * (cd_ops[p] @ c_ops[q] + cd_ops[q] @ c_ops[p])
    V0 = np.zeros((dim, dim), dtype=complex)
    for i in range(N):
        pu, pd = pidx(i, 0), pidx(i, 1)
        nu = n_ops[pu]
        nd = n_ops[pd]
        V0 = V0 + (nu - 0.5 * np.eye(dim)) @ (nd - 0.5 * np.eye(dim))
    Dsum = np.zeros((dim, dim), dtype=complex)
    for i in range(N):
        pu, pd = pidx(i, 0), pidx(i, 1)
        Dsum = Dsum + n_ops[pu] @ n_ops[pd]
    return {"H_K": H_K, "V0": V0, "Nop": Nop, "Dsum": Dsum, "dim": dim}


def ref_hubbard_hamiltonian(N: int, U: float, mu: float, bonds, t: float = 1.0):
    ops = ref_build_operators(N, bonds, t)
    dim = ops["dim"]
    H = ops["H_K"] + U * ops["V0"] - mu * ops["Nop"]
    return H, ops


def ref_ed_thermo(N: int, U: float, mu: float, bonds, beta: float, t: float = 1.0):
    H, ops = ref_hubbard_hamiltonian(N, U, mu, bonds, t)
    herm = float(np.max(np.abs(H - H.conj().T)))
    evals, evecs = np.linalg.eigh(H)
    emin = float(evals[0])
    w = np.exp(-beta * (evals - emin))
    Zs = float(np.sum(w))
    probs = w / Zs
    E = float(np.dot(probs, evals))
    # diagonal expectations via state probabilities
    rho_diag = (np.abs(evecs) ** 2) @ probs
    Ntot = float(np.dot(rho_diag, np.diag(ops["Nop"]).real))
    Dsum = float(np.dot(rho_diag, np.diag(ops["Dsum"]).real))
    # K expectation: sum_n p_n <n|H_K|n>, use real part
    K_exp = np.einsum("in,ij,jn->n", evecs.conj(), ops["H_K"], evecs)
    K = float(np.dot(probs, K_exp.real))
    V = E - K + mu * Ntot  # check against direct V later
    V_exp = np.einsum("in,ij,jn->n", evecs.conj(), U * ops["V0"], evecs)
    V_direct = float(np.dot(probs, V_exp.real))
    return {
        "E": E,
        "E0": emin,
        "K": K,
        "V": V_direct,
        "N": Ntot,
        "n": Ntot / N,
        "d": Dsum / N,
        "herm_err": herm,
    }


def ref_ground_energy(N: int, U: float, mu: float, bonds, t: float = 1.0) -> float:
    H, _ = ref_hubbard_hamiltonian(N, U, mu, bonds, t)
    return float(np.linalg.eigvalsh(H)[0])


# ---------- Independent DQMC weight / Green / observables ----------

def ref_lambda(U: float, dtau: float) -> float:
    a = abs(U) * dtau
    if a == 0.0:
        return 0.0
    return math.acosh(math.exp(0.5 * a))


def ref_A(K: np.ndarray, mu: float, dtau: float) -> np.ndarray:
    return expm(-dtau * (K - mu * np.eye(K.shape[0])))


def ref_M(A, lam, s, sigma, U):
    L = s.shape[0]
    sig = sigma if U > 0 else +1
    Bs = []
    for l in range(L):
        B = A @ np.diag(np.exp(sig * lam * s[l]))
        Bs.append(B)
    # explicit leftmost-latest product B_{L-1} ... B_0
    M = Bs[-1]
    for b in Bs[-2::-1]:
        M = M @ b
    return M


def ref_weight(K, U, mu, dtau, s, t=1.0):
    lam = ref_lambda(U, dtau)
    A = ref_A(K, mu, dtau)
    Mup = ref_M(A, lam, s, +1, U)
    Mdn = ref_M(A, lam, s, -1, U)
    I = np.eye(K.shape[0])
    dup = np.linalg.det(I + Mup)
    ddn = np.linalg.det(I + Mdn)
    scalar = math.exp(-lam * float(np.sum(s))) if U < 0 else 1.0
    return {
        "M_up": Mup,
        "M_dn": Mdn,
        "det_up": dup,
        "det_dn": ddn,
        "scalar": scalar,
        "w": scalar * dup * ddn,
        "abs_w": abs(scalar * dup * ddn),
    }


def ref_green(M):
    I = np.eye(M.shape[0])
    return I - np.linalg.inv(I + M)


def ref_observables(G_up, G_dn, N, bonds, mu, t, U):
    K = 0.0
    for i, j in bonds:
        K += -t * ((G_up[i, j] + G_up[j, i]) + (G_dn[i, j] + G_dn[j, i]))
    V = 0.0
    Ntot = 0.0
    Dsum = 0.0
    for i in range(N):
        nu = G_up[i, i]
        nd = G_dn[i, i]
        V += U * (nu * nd - 0.5 * (nu + nd) + 0.25)
        Ntot += nu + nd
        Dsum += nu * nd
    E = K + V - mu * Ntot
    return {"K": K, "V": V, "N": Ntot, "n": Ntot / N, "d": Dsum / N, "E": E}


def ref_ratio_bruteforce(K, U, mu, dtau, s, l, i):
    s_old = s.copy()
    s_new = s.copy()
    s_new[l, i] = -s_new[l, i]
    w_old = ref_weight(K, U, mu, dtau, s_old)
    w_new = ref_weight(K, U, mu, dtau, s_new)
    R_up = w_new["det_up"] / w_old["det_up"]
    R_dn = w_new["det_dn"] / w_old["det_dn"]
    return {"R_up": R_up, "R_dn": R_dn, "R": R_up * R_dn, "w_old": w_old, "w_new": w_new}


def ref_green_slice(K, U, mu, dtau, s, l, sigma):
    lam = ref_lambda(U, dtau)
    A = ref_A(K, mu, dtau)
    L, N = s.shape
    sig = sigma if U > 0 else +1
    Bs = [A @ np.diag(np.exp(sig * lam * s[ll])) for ll in range(L)]
    # C_l = B_{l-1}...B_0 B_{L-1}...B_l
    first = np.eye(N)
    for ll in range(0, l):  # B_0 ... B_{l-1} left-multiplied
        first = Bs[ll] @ first
    second = np.eye(N)
    for ll in range(l, L):
        second = Bs[ll] @ second
    C = first @ second
    return ref_green(C)


def exact_enumeration(K, U, mu, dtau, L, N, bonds, t=1.0):
    """Enumerate all 2^(L*N) configurations; return states, normalized |w| probabilities."""
    states = []
    probs = []
    for bits in itertools.product([-1, 1], repeat=L * N):
        s = np.array(bits, dtype=float).reshape(L, N)
        w = ref_weight(K, U, mu, dtau, s, t=t)["abs_w"]
        states.append(s)
        probs.append(w)
    probs = np.array(probs, dtype=float)
    probs = probs / probs.sum()
    return states, probs
