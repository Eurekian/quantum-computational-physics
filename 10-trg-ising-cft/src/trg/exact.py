# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""精确参考量：暴力配分函数、小环面精确收缩、Onsager 自由能（约定 P1, P11）"""
from __future__ import annotations
import math
import numpy as np


def brute_force_partition(L: int, beta: float) -> float:
    """Z = sum_{sigma} exp(beta * sum_<ij> sigma_i sigma_j)，2N 条键约定（含 L=2 重复对）。"""
    n = L * L
    # 位编码自旋构型：bit(x + L*y) = +1，否则 -1
    configs = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)
    s = 2 * configs - 1                                    # (2^n, n)
    S = s.reshape(-1, L, L)
    E = np.zeros(len(S))
    for ax in (1, 2):                                       # y 与 x 方向的右/下邻居 => 2N 条键
        E += (S * np.roll(S, -1, axis=ax)).sum(axis=(1, 2))
    return float(np.exp(beta * E).sum())


def contract_torus_exact(L: int, beta: float, T: np.ndarray | None = None) -> float:
    """L x L 环面上张量网络的精确收缩（无截断）。

    行张量 R[(u_1..u_L),(d_1..d_L)] = sum_{h_1..h_L} prod_x T[u_x, h_x, d_x, h_{x+1}]，
    水平腿 h 在行内自行环缩；Z = tr(R^L)。
    """
    if T is None:
        from .model import initial_tensor
        T = initial_tensor(beta)
    dim = T.shape[0]
    idx = list(np.ndindex(*(dim,) * L))
    # R[iu, id] = sum_h prod_x T[u_x, h_x, d_x, h_{x+1}]（L<=4, dim=2 => 循环量 <= 4^4*16）
    R = np.zeros((dim ** L, dim ** L))
    for iu, u in enumerate(idx):
        for id_, d in enumerate(idx):
            vsum = 0.0
            for h in np.ndindex(*(dim,) * L):
                v = 1.0
                for x in range(L):
                    v *= T[u[x], h[x], d[x], h[(x + 1) % L]]
                vsum += v
            R[iu, id_] = vsum
    return float(np.trace(np.linalg.matrix_power(R, L)))


def onsager_free_energy(beta: float, *, n_grid: int = 4096) -> float:
    """Onsager 精解式(4)：lnZ/N = ln2 + (1/8pi^2) ∫∫ ln[cosh^2(2b) - sinh(2b)(c1+c2)]。

    中点网格避开 beta_c 处 (0,0) 的可积对数奇点（已验证 beta_c -> 0.929695）。
    """
    th = (np.arange(n_grid) + 0.5) * (2 * math.pi / n_grid)
    c = np.cos(th)
    A = math.cosh(2 * beta) ** 2
    B = math.sinh(2 * beta)
    C1, C2 = np.meshgrid(c, c, indexing="ij")
    val = np.log(A - B * (C1 + C2))
    if not np.all(np.isfinite(val)):
        raise FloatingPointError("onsager integrand non-finite")
    integ = val.mean() * (2 * math.pi) ** 2
    return math.log(2) + integ / (8 * math.pi ** 2)


def contract_torus_exact_w(W: int, L: int, beta: float) -> float:
    """W x L 环面（W 宽、L 长）张量网络精确收缩；行沿 W 方向堆 L 行。"""
    from .model import initial_tensor
    T = initial_tensor(beta)
    dim = T.shape[0]
    idx = list(np.ndindex(*(dim,) * W))
    R = np.zeros((dim ** W, dim ** W))
    for iu, u in enumerate(idx):
        for id_, d in enumerate(idx):
            vsum = 0.0
            for h in np.ndindex(*(dim,) * W):
                v = 1.0
                for x in range(W):
                    v *= T[u[x], h[x], d[x], h[(x + 1) % W]]
                vsum += v
            R[iu, id_] = vsum
    return float(np.trace(np.linalg.matrix_power(R, L)))
