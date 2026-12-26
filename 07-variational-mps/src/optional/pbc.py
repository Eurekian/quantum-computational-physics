# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""拓展实验 1：周期边界（PBC）变分 MPS —— 广义本征问题 H_eff X = E N_eff X。

要点（文献 + 基准实验拓展实验 1）：
1. PBC 下左右环境无法同时等距，正则形式只用于稳定化；N_eff ≠ I。
2. 环上项须去重：N=2 时唯一的键会被计两次；N=3 时三元组换起点是同一组。
3. N=6 的 PBC 在 Sz=0 扇区三体算符恒为零（偶然对称性，不是代码错）——必须用 N≥8 对照。

实现：用 localexact.isometry_ring 把环在待优化格点处切开，得到精确的
ψ = U·vec(T[j])，于是 H_eff = U†HU、N_eff = U†U，解广义本征问题即可。
这既是"真正的变分优化"（每步只解 χ²d 维局域问题），又让 N_eff≠I 精确可见。
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from ..lattops import I2, SZ
from .localexact import heff_neff, isometry_ring

_SP = np.array([[0.0, 0.0], [1.0, 0.0]])
_SM = _SP.T
_SZ = SZ / 2.0


# ---------------------------------------------------------------- 模型
def pbc_terms(N: int, g: float, delta: float = 1.0, *, dedup: bool = True):
    """PBC 项。dedup=False 用于复现"不去重"的错误（N=2/3 测试）。"""
    terms: list[tuple[float, dict[int, np.ndarray]]] = []
    seen2: set = set()
    seen3: set = set()
    for j in range(N):
        k = (j + 1) % N
        key = tuple(sorted((j, k)))
        if dedup and (key in seen2 or j == k):
            continue
        seen2.add(key)
        terms.append((0.5, {j: _SP, k: _SM}))
        terms.append((0.5, {j: _SM, k: _SP}))
        terms.append((delta, {j: _SZ, k: _SZ}))
    for j in range(N):
        trip = (j, (j + 1) % N, (j + 2) % N)
        if dedup:
            rot = min(tuple(trip[i:] + trip[:i]) for i in range(3))
            if rot in seen3:
                continue
            seen3.add(rot)
        terms.append((g, {trip[0]: _SZ, trip[1]: _SZ, trip[2]: _SZ}))
    return terms


def _kron_chain(N: int, ops: dict[int, np.ndarray], sparse: bool = False):
    from functools import reduce
    mats = [ops.get(j, I2) for j in range(N)][::-1]
    if sparse:
        mats = [sp.csr_matrix(m) for m in mats]
        return reduce(lambda a, b: sp.kron(a, b, format="csr"), mats)
    return reduce(np.kron, mats)


def pbc_h_dense(N: int, g: float, delta: float = 1.0, *, dedup: bool = True) -> np.ndarray:
    H = np.zeros((2**N, 2**N))
    for c, fac in pbc_terms(N, g, delta, dedup=dedup):
        H += c * _kron_chain(N, fac)
    return H


def pbc_ground_ed(N: int, g: float, delta: float = 1.0, *, n_up: int | None = None,
                  dedup: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """PBC ED。n_up=None 全空间（稠密）；否则 Sz 扇区（逐比特构造）。"""
    if n_up is None:
        H = pbc_h_dense(N, g, delta, dedup=dedup)
        return sla.eigh(H)
    basis = [s for s in range(2**N) if bin(s).count("1") == n_up]
    idx = {s: i for i, s in enumerate(basis)}
    D = len(basis)
    H = np.zeros((D, D))
    # 用与 pbc_terms 相同的（去重）项，逐比特作用
    for c, fac in pbc_terms(N, g, delta, dedup=dedup):
        sites = sorted(fac)
        # 这些项都是"对角(SzSz,ZZZ) + 两体 XY(S+S-/S-S+)"两类
        if len(sites) == 2 and not np.allclose(fac[sites[0]], _SZ):
            j, k = sites
            for i, s in enumerate(basis):
                bj, bk = (s >> j) & 1, (s >> k) & 1
                if bj == 0 and bk == 1:
                    t = (s | (1 << j)) & ~(1 << k)
                    H[idx[t], i] += c
                elif bj == 1 and bk == 0:
                    t = (s & ~(1 << j)) | (1 << k)
                    H[idx[t], i] += c
        else:
            for i, s in enumerate(basis):
                b = [(s >> q) & 1 for q in sites]
                H[i, i] += c * np.prod([x - 0.5 for x in b])
    w, v = sla.eigh(H)
    return w, v


def pbc_zzz_diag_zero_in_sector(N: int, n_up: int) -> bool:
    """Σ S^zS^zS^z 在给定 Sz 扇区内的全部对角元是否为 0（N=6 的偶然对称性）。"""
    for s in range(2**N):
        if bin(s).count("1") != n_up:
            continue
        b = [(s >> j) & 1 for j in range(N)]
        val = 0.0
        seen3: set = set()
        for j in range(N):
            trip = (j, (j + 1) % N, (j + 2) % N)
            rot = min(tuple(trip[i:] + trip[:i]) for i in range(3))
            if rot in seen3:
                continue
            seen3.add(rot)
            val += np.prod([b[t] - 0.5 for t in trip])
        if abs(val) > 1e-14:
            return False
    return True


# ---------------------------------------------------------------- 环上 MPS
def pbc_random_mps(N: int, chi: int, *, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((chi, 2, chi)) for _ in range(N)]


def ring_to_vec(T: list[np.ndarray]) -> np.ndarray:
    """环上 MPS 展开为 2^N 矢量：Tr(Π_j T^{s_j})，flat = Σ s_j 2^j。"""
    N = len(T)
    chi = T[0].shape[0]
    v = np.zeros(2**N, dtype=complex)
    for s in range(2**N):
        bits = [(s >> j) & 1 for j in range(N)]
        M = np.eye(chi, dtype=complex)
        for j in range(N):
            M = M @ T[j][:, bits[j], :]
        v[s] = np.trace(M)
    return v


def pbc_energy(T: list[np.ndarray], H: np.ndarray) -> float:
    v = ring_to_vec(T)
    return float(np.real(np.vdot(v, H @ v)) / np.real(np.vdot(v, v)))


def _solve_generalized(He: np.ndarray, Ne: np.ndarray, rcond: float = 1e-10):
    """稳定的广义厄米本征问题 He X = E Ne X。

    做法：Ne = U s U†，丢掉 s < rcond·s_max 的数值零空间（PBC 环上的规范模式），
    再在白化基下解标准本征问题。返回 (E, X, rank, cond)。
    Cholesky（scipy.linalg.eigh(H, N)）在 cond(Ne)~1e8 以上会失败——这正是
    PBC 比 OBC 难得多的定量原因（文献）。
    """
    s, U = np.linalg.eigh(Ne)
    smax = s[-1]
    keep = s > rcond * smax
    s, U = s[keep], U[:, keep]
    inv_sqrt = 1.0 / np.sqrt(s)
    A = (U.conj().T @ He @ U) * np.outer(inv_sqrt, inv_sqrt)
    w, y = sla.eigh(A)
    X = U @ (inv_sqrt[:, None] * y)
    return w, X, int(keep.sum()), float(smax / s[0])


def pbc_sweep(T: list[np.ndarray], H: np.ndarray, *, nsweep: int = 10,
              tol: float = 1e-12, use_neff: bool = True, rcond: float = 1e-10) -> dict:
    """PBC 1-site 变分扫描（每次解局域广义/普通本征问题）。

    use_neff=False 时故意忽略 N_eff（解 H_eff X = E X），用于量化基准实验要求的影响。
    """
    N = len(T)
    T = [t.copy() for t in T]
    hist, conds, ranks = [], [], []
    E_prev = pbc_energy(T, H)
    hist.append(E_prev)
    it = 0
    for it in range(1, nsweep + 1):
        for j in range(N):
            U = isometry_ring(T, j)
            He, Ne = heff_neff(U, H)
            if use_neff:
                w, V, rk, cond = _solve_generalized(He, Ne, rcond=rcond)
                conds.append(cond)
                ranks.append(rk)
            else:
                w, V = sla.eigh(He)
                conds.append(float(np.linalg.cond(Ne)))
                ranks.append(Ne.shape[0])
            T[j] = V[:, 0].reshape(T[j].shape)
        E = pbc_energy(T, H)
        hist.append(E)
        if abs(E - E_prev) < tol * max(1.0, abs(E)):
            E_prev = E
            break
        E_prev = E
    return {"T": T, "E": E_prev, "E_hist": hist, "cond_Neff": conds,
            "rank_Neff": ranks, "iters": it,
            "norm_ring": float(np.real(np.vdot(ring_to_vec(T), ring_to_vec(T))))}
