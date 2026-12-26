# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立精确对角化（ED）模块。

基矢约定（K1/K2）：整数 s = sum_j b_j 2^j，b_j=1 为向上；kron 链以格点 N-1 为
最左因子（site 0 = 最低位 = 展平指标的最快轴）。

本模块的数值已对拍 conventions 表 A 的锚点（Heisenberg E0 全表、三体 E0、⟨X⟩、⟨ZZZ⟩、
Schmidt 谱 g=0 行等），见 _ref/benchmark_check.txt。
"""
from __future__ import annotations

from functools import reduce

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .lattops import I2, SX, SZ

_SP = np.array([[0.0, 0.0], [1.0, 0.0]])   # ⟨↑|Sp|↓⟩=1
_SM = _SP.T
_SZ = SZ / 2.0


# ---------------------------------------------------------------- 构造 H
def _kron_embed(N: int, factors: dict[int, np.ndarray], sparse: bool):
    """在 N 格链上嵌入逐格算符乘积；site 0 为最低位（K2）。"""
    mats = [factors.get(j, I2) for j in range(N)][::-1]
    if sparse:
        mats = [sp.csr_matrix(m) for m in mats]
        return reduce(lambda a, b: sp.kron(a, b, format="csr"), mats)
    return reduce(np.kron, mats)


def _terms(N: int, g: float, delta: float) -> list[tuple[float, dict[int, np.ndarray]]]:
    """逐项 (系数, 逐格算符表)。式(1)：SxSx+SySy = 1/2(S+S- + S-S+)。"""
    out: list[tuple[float, dict[int, np.ndarray]]] = []
    for j in range(N - 1):
        out.append((0.5, {j: _SP, j + 1: _SM}))
        out.append((0.5, {j: _SM, j + 1: _SP}))
        out.append((delta, {j: _SZ, j + 1: _SZ}))
    for j in range(N - 2):                       # Σ_{j=0}^{N-3}：共 N-2 个三体组
        out.append((g, {j: _SZ, j + 1: _SZ, j + 2: _SZ}))
    return out


def build_h_dense(N: int, g: float, delta: float = 1.0) -> np.ndarray:
    """稠密 H，形状 (2^N, 2^N)，实对称。"""
    H = np.zeros((2**N, 2**N))
    for coeff, fac in _terms(N, g, delta):
        H += coeff * _kron_embed(N, fac, False)
    return H


def build_h_sparse(N: int, g: float, delta: float = 1.0) -> sp.csr_matrix:
    """稀疏 H（用于 N>=11）。"""
    H = sp.csr_matrix((2**N, 2**N), dtype=float)
    for coeff, fac in _terms(N, g, delta):
        H = H + coeff * _kron_embed(N, fac, True)
    return sp.csr_matrix(H)


# ---------------------------------------------------------------- 扇区 ED
def sector_basis(N: int, n_up: int) -> np.ndarray:
    """Sz 扇区基矢（整数标签数组）。"""
    return np.array([s for s in range(2**N) if bin(s).count("1") == n_up], dtype=np.int64)


def build_h_sector(N: int, n_up: int, g: float, delta: float = 1.0) -> np.ndarray:
    """Sz 扇区内的稠密 H（与全空间构造相互独立的代码路径）。"""
    basis = sector_basis(N, n_up)
    index = {int(s): i for i, s in enumerate(basis)}
    D = len(basis)
    H = np.zeros((D, D))
    for i, s in enumerate(basis):
        bj = [(int(s) >> j) & 1 for j in range(N)]
        for j in range(N - 1):
            H[i, i] += delta * (bj[j] - 0.5) * (bj[j + 1] - 0.5)
        for j in range(N - 2):                       # Σ_{j=0}^{N-3}：共 N-2 项
            H[i, i] += g * (bj[j] - 0.5) * (bj[j + 1] - 0.5) * (bj[j + 2] - 0.5)
        for j in range(N - 1):
            if bj[j] == 0 and bj[j + 1] == 1:      # |↓↑> -> |↑↓>，系数 1/2
                t = (s | (1 << j)) & ~(1 << (j + 1))
                H[index[int(t)], i] += 0.5
            elif bj[j] == 1 and bj[j + 1] == 0:    # |↑↓> -> |↓↑>，系数 1/2
                t = (s & ~(1 << j)) | (1 << (j + 1))
                H[index[int(t)], i] += 0.5
    return H


def ed_ground(N: int, g: float, delta: float = 1.0, *, n_up: int | None = None,
              k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """最低 k 个能量与本征矢。

    n_up=None -> 全空间；否则 Sz 扇区。确定性策略（K14）：
    dim <= 1024 稠密 scipy.linalg.eigh；否则稀疏 eigsh(v0 固定, tol=0)。
    返回 (E 升序, V 对应列)。
    """
    if n_up is None:
        dim = 2**N
        if dim <= 1024:
            H = build_h_dense(N, g, delta)
            w, v = sla.eigh(H)
            return w[:k], v[:, :k]
        Hs = build_h_sparse(N, g, delta)
        v0 = np.ones(dim) / np.sqrt(dim)
        w, v = spla.eigsh(Hs, k=k, which="SA", v0=v0, tol=0)
        order = np.argsort(w)
        return w[order], v[:, order]
    H = build_h_sector(N, n_up, g, delta)
    w, v = sla.eigh(H)
    return w[:k], v[:, :k]


# ---------------------------------------------------------------- 观测量
def obs_X(N: int) -> sp.csr_matrix:
    """自旋翻转 X = prod_j (2 S^x_j) = prod sigma^x（K4）。"""
    return sp.csr_matrix(_kron_embed(N, {j: SX for j in range(N)}, sparse=True))


def obs_ZZZ(N: int) -> np.ndarray:
    """sum_{j=0}^{N-3} S^z_j S^z_{j+1} S^z_{j+2} 的稠密矩阵（实对角）。"""
    H = np.zeros((2**N, 2**N))
    for j in range(N - 2):
        H += _kron_embed(N, {j: _SZ, j + 1: _SZ, j + 2: _SZ}, False)
    return H


def schmidt_spectrum(vec: np.ndarray, N: int, k: int) -> np.ndarray:
    """切口 k（左侧 = 格点 0..k-1 = 低位）的 Schmidt 奇异值（降序）。"""
    M = vec.reshape(2 ** (N - k), 2**k)   # 行=右块（高位），列=左块
    return sla.svdvals(M)


def dimer_vec(N: int) -> np.ndarray:
    """二聚体覆盖态：(0,1),(2,3),... 各单态 (|↑↓>-|↓↑>)/sqrt(2)。"""
    if N % 2 != 0:
        raise ValueError("二聚体态要求偶数 N")
    v = np.zeros(2**N)
    for s in range(2**N):
        amp = 1.0
        for j in range(0, N - 1, 2):
            b0, b1 = (s >> j) & 1, (s >> (j + 1)) & 1
            if (b0, b1) == (1, 0):
                amp *= 1 / np.sqrt(2)
            elif (b0, b1) == (0, 1):
                amp *= -1 / np.sqrt(2)
            else:
                amp = 0.0
                break
        if amp != 0.0:
            v[s] = amp
    return v


def sector_crossing(N: int, glo: float, ghi: float, step: float = 0.01) -> float | None:
    """Sz=0 与 Sz=+1 最低能级交叉点（线性插值）。"""
    gs = np.arange(glo, ghi + 1e-9, step)
    prev = None
    for gg in gs:
        w0, _ = ed_ground(N, float(gg), n_up=N // 2)
        w1, _ = ed_ground(N, float(gg), n_up=N // 2 + 1)
        cur = w1[0] - w0[0]
        if prev is not None and prev * cur < 0:
            g1, g2 = gg - step, float(gg)
            return float(g1 + (g2 - g1) * (-prev) / (cur - prev))
        prev = cur
    return None
