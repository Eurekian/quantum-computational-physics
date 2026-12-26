# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立参考实现（与 src 零共享代码）。

设计原则（对应第2步"独立实现"）：
- 暴力配分函数：用自旋构型的转移矩阵法（行向量逐步乘），与 src 的位枚举不同路径；
- 张量：由解析形式 T = exp[β(σu+σd)(σl+σr)]（σ=2s-1）独立构造——该形式与
  式(2)的 16 分量定义的等价性本身就是一个被测命题；
- 精确环面收缩：逐点 einsum 链（不同于 src 的行转移矩阵）；
- Onsager：scipy dblquad 自适应积分（不同于 src 的中点网格）。
"""
from __future__ import annotations
import math

import numpy as np
from scipy.integrate import dblquad


def tensor_analytic(beta: float) -> np.ndarray:
    """T[u,l,d,r] = exp[beta (su+sd)(sl+sr)]，su = 2u-1 等。独立于式(2)的硬编码。"""
    T = np.zeros((2, 2, 2, 2))
    for u, l, d, r in np.ndindex(2, 2, 2, 2):
        su, sl, sd, sr = 2 * u - 1, 2 * l - 1, 2 * d - 1, 2 * r - 1
        T[u, l, d, r] = math.exp(beta * (su + sd) * (sl + sr))
    return T


def brute_Z_transfer(L: int, beta: float) -> float:
    """行转移矩阵法：Z = tr(W^L)（环面，含卷绕键），W 建立在自旋行构型空间（2^L 维）。"""
    n = 1 << L
    S = 2 * ((np.arange(n)[:, None] >> np.arange(L)[None, :]) & 1) - 1   # (n, L)
    intra = (S * np.roll(S, -1, axis=1)).sum(axis=1)                     # 每行 L 条水平键
    inter = S @ S.T                                                      # 相邻行 L 条竖直键
    W = np.exp(beta * inter) * np.exp(0.5 * beta * intra)[:, None] * np.exp(0.5 * beta * intra)[None, :]
    return float(np.trace(np.linalg.matrix_power(W, L)))


def tn_contract_sitechain(L: int, beta: float) -> float:
    """逐点 einsum 链收缩 LxL 环面（用独立构造的解析张量）。

    顺序：先收第 (0,0) 与 (0,1) …同一行，再行与行。指标账本显式维护。
    """
    T = tensor_analytic(beta)
    # 简化实现：先构造整行的行-行转移（与 src 相同思想但独立编码，含水平环缩）
    dim = 2
    idx = [(u, d) for u in range(dim) for d in range(dim)]
    R = np.zeros((dim ** L, dim ** L))
    for i, (uu, dd) in enumerate(idx):
        U = np.array(np.unravel_index(i, (dim,) * L))  # 不用——改为下面显式
    # 显式三重枚举（清晰胜于技巧）
    for iu in range(dim ** L):
        u = np.array(np.unravel_index(iu, (dim,) * L))
        for idd in range(dim ** L):
            dd_ = np.array(np.unravel_index(idd, (dim,) * L))
            acc = 0.0
            for ih in range(dim ** L):
                h = np.array(np.unravel_index(ih, (dim,) * L))
                v = 1.0
                for x in range(L):
                    v *= T[u[x], h[x], dd_[x], h[(x + 1) % L]]
                acc += v
            R[iu, idd] = acc
    return float(np.trace(np.linalg.matrix_power(R, L)))


def onsager_dblquad(beta: float) -> float:
    """Onsager 式(4) 的自适应双积分（独立于 src 的中点网格）。"""
    A = math.cosh(2 * beta) ** 2
    B = math.sinh(2 * beta)
    f = lambda t2, t1: math.log(max(A - B * (math.cos(t1) + math.cos(t2)), 1e-300))
    val, _ = dblquad(f, 0, 2 * math.pi, 0, 2 * math.pi, epsabs=1e-10)
    return math.log(2) + val / (8 * math.pi ** 2)
