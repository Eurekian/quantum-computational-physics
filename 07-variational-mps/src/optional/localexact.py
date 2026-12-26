# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""精确局域空间工具（拓展模块共用）。

给定 MPS 与一个块（1-site 或 2-site），把"该块张量"到"整条链矢量"的线性映射
U 显式构造出来：ψ = U · vec(X)。于是局域问题精确地写成

    H_eff = U† H U,   N_eff = U† U,
    H_eff X = E N_eff X        （广义本征；OBC 正则形式下 N_eff = I）

- OBC：其余张量若是等距（正则形式），则 U†U = I，退化为普通本征问题；
- PBC：环上环境无法同时等距，U†U ≠ I，正是文献的广义本征问题。

物理多重指标（K2）：site 0 = 最低位，flat = Σ_j s_j 2^j。
"""
from __future__ import annotations

import numpy as np

from ..mps import mps_to_vec


def isometry_obc(T: list[np.ndarray], center: int, block: int = 1) -> np.ndarray:
    """OBC 的 U：(2^N, n)。用基张量枚举，直观且不易错（n ≤ 512 时足够快）。

    block=2 时用 SVD 把两格块精确拆成两个三腿张量（不截断）。
    T 应已正则化到 center（此时 U†U = I）。
    """
    N = len(T)
    d = 2
    if block == 1:
        Dl, _, Dr = T[center].shape
        n = Dl * d * Dr
    else:
        Dl = T[center].shape[0]
        Dr = T[center + 1].shape[2]
        n = Dl * d * d * Dr
    U = np.zeros((2**N, n), dtype=complex)
    for k in range(n):
        Ts = [t.copy() for t in T]
        X = np.zeros(n, dtype=complex)
        X[k] = 1.0
        if block == 1:
            Ts[center] = X.reshape(Dl, d, Dr)
        else:
            P, S, Q = np.linalg.svd(X.reshape(Dl * d, d * Dr), full_matrices=False)
            keep = S > 1e-14
            Ts[center] = (P[:, keep] * S[keep]).reshape(Dl, d, -1)
            Ts[center + 1] = Q[keep].reshape(-1, d, Dr)
        U[:, k] = mps_to_vec(Ts)
    return U


def isometry_ring(T: list[np.ndarray], j: int) -> np.ndarray:
    """PBC 的 U：(2^N, χ²d)。把环在格点 j 处切开：其余 N-1 格收缩成 open chain，
    两端键分别是 r=键(j,j+1)（左端）与 l=键(j-1,j)（右端），于是

        ψ[(s_j, ordered)] = Σ_{l,r} M[r, ordered, l] · X[l, s_j, r].

    T 为环上 MPS（所有键维 χ），**不做正则化**（PBC 下不存在全局等距）。
    """
    N = len(T)
    d = 2
    Dl, _, Dr = T[j].shape
    assert Dl == Dr, "环上 MPS 的两端键维应相同"
    chi = Dl
    order = [(j + 1 + k) % N for k in range(N - 1)]
    cur = T[order[0]]                                # (r, s_0, a1)
    for k in range(1, N - 1):
        cur = np.tensordot(cur, T[order[k]], axes=([-1], [0]))
    # cur: (r, s_0, ..., s_{N-2}, l) —— s 轴连续
    Mrest = cur.reshape(chi, 2 ** (N - 1), chi)      # (r, idx_ordered, l)
    n = chi * d * chi
    U = np.zeros((2**N, n), dtype=complex)
    # tensordot 依次把 order[k] 的物理轴追加到末尾 → 最后收缩者是最快轴：
    # idx 的第 k 位（权重 2^k）对应 order[N-2-k]，即 order[0] 是最高位。
    base = np.zeros(2 ** (N - 1), dtype=np.int64)
    idx_all = np.arange(2 ** (N - 1))
    for k, site in enumerate(order):
        bitpos = (N - 2) - k
        base += (((idx_all >> bitpos) & 1) * (1 << site))
    for l in range(chi):
        for s in range(d):
            for r in range(chi):
                col = (l * d + s) * chi + r
                U[base + s * (1 << j), col] = Mrest[r, :, l]
    return U


def heff_neff(U: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """H_eff = U†HU，N_eff = U†U。"""
    HU = H @ U
    return U.conj().T @ HU, U.conj().T @ U


def local_energy(U: np.ndarray, H: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """⟨x|H_eff|x⟩ 与 ⟨x|N_eff|x⟩。"""
    He, Ne = heff_neff(U, H)
    return float(np.real(x.conj() @ He @ x)), float(np.real(x.conj() @ Ne @ x))
