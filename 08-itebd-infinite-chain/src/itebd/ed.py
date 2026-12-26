# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""OBC 有限链精确对角化（ED）—— 核心步骤 的独立对照方法 / 校检 6。

基矢约定（约定）：整数 s 的第 j 位 b_j = (s >> j) & 1，
σz 本征值 z_j = 1 - 2*b_j（bit=0 ↔ z=+1）。

哈密顿量（式(1)，OBC）：
    H = Σ_{j<N-1} (-σz_j σz_{j+1})
      + Σ_j        (-σx_j)
      + Σ_j        g·σx_j σz_{j+1} σz_{j+2}   (j+2 < N)
      + Σ_j        g·σz_j σz_{j+1} σx_{j+2}   (j+2 < N)

矩阵元（bitmask 直接构造，无需显式 kron）：
    对角元     = -Σ_{j<N-1} z_j z_{j+1}
    翻转位 j   = -1                        [来自 -σx_j]
               + g·z_{j+1}·z_{j+2}         (若 j+2 < N)
               + g·z_{j-2}·z_{j-1}         (若 j-2 >= 0)
（σz 因子在未翻转的 |s> 上取值；翻转只涉及 σx，故 σz 部分 ket/bra 相同，矩阵厄米。）

稀疏对角化：scipy.sparse COO -> csr，eigsh(which="SA")，v0 固定为均匀叠加态
（保证确定性重跑，约定；与 GS 非正交）。
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

__all__ = ["ed_ground_state", "ed_energy_density", "ed_extrapolate"]


def ed_ground_state(g: float, N: int, k: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """OBC 有限链基态（及前 k 个低能态）。

    返回 (本征值数组（升序），本征矢矩阵（列与本征值对应））。
    """
    if N < 3:
        raise ValueError(f"N 至少为 3（三体项需要邻位），收到 N={N}")
    dim = 1 << N
    bits = np.arange(N)

    rows: list = []
    cols: list = []
    vals: list = []
    for s in range(dim):
        z = 1.0 - 2.0 * ((s >> bits) & 1)  # z_j（bit=0 ↔ z=+1）
        # 对角元：-Σ_{j<N-1} z_j z_{j+1}
        diag_s = -float(np.dot(z[:N - 1], z[1:]))
        rows.append(s)
        cols.append(s)
        vals.append(diag_s)
        # 非对角元：翻转位 j
        for j in range(N):
            v = -1.0  # 来自 -σx_j
            if j + 2 < N:
                v += g * z[j + 1] * z[j + 2]  # 来自 g·σx_j σz_{j+1} σz_{j+2}
            if j - 2 >= 0:
                v += g * z[j - 2] * z[j - 1]  # 来自 g·σz_{j-2} σz_{j-1} σx_j
            rows.append(s ^ (1 << j))  # 行 = 翻转后的基矢
            cols.append(s)             # 列 = 被作用的基矢
            vals.append(float(v))

    H = coo_matrix((vals, (rows, cols)), shape=(dim, dim)).tocsr()
    v0 = np.full(dim, 1.0 / np.sqrt(dim))  # 固定初向量 -> 确定性
    ew, ev = eigsh(H, k=k, which="SA", v0=v0)
    order = np.argsort(ew)  # 保证升序
    return ew[order], ev[:, order]


def ed_energy_density(g: float, N: int) -> float:
    """E0 / N（OBC 基态能量密度）。"""
    ew, _ = ed_ground_state(g, N, k=1)
    return float(ew[0] / N)


def ed_extrapolate(g: float, Ns=(8, 10, 12)) -> Dict:
    """多点外推（校检 6）：E0/N = e_inf + e_b/N + a/N² 的 3 参数最小二乘拟合。

    返回 {"E_over_N": {N: E0/N}, "e_inf", "e_b", "a"}。
    """
    Ns = sorted(Ns)
    e_over_n = {int(N): ed_energy_density(g, int(N)) for N in Ns}
    x = np.array([1.0 / float(N) for N in Ns])
    y = np.array([e_over_n[int(N)] for N in Ns])
    A = np.stack([np.ones_like(x), x, x * x], axis=1)  # [1, 1/N, 1/N²]
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return {"E_over_N": e_over_n,
            "e_inf": float(coef[0]), "e_b": float(coef[1]), "a": float(coef[2])}
