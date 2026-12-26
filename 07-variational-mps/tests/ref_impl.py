# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立实现（与 src 零共享代码——不 import src 任何模块）。

设计差异（确保与 src 的错误不相关）：
- 不用 kron、不用 einsum 做 H：显式按基矢比特循环构造矩阵元；
- MPO 稠密化用逐 (bra,ket) 的 FSM 动态规划（src 用逐张量 einsum 链）；
- 路径计数用显式 DFS 枚举（src 用邻接矩阵幂）；
- 本征解用 numpy.linalg.eigh（src 用 scipy）。

自校准（tests/test_ref_calibration.py）：N=2 解析 E0=-3/4、二聚体能量 -3.0、
Heisenberg N=4/6/8 锚点，通过后方可用于对拍。
"""
from __future__ import annotations

import numpy as np

# ---------------- Pauli（独立构造） ----------------
SX = np.array([[0, 1], [1, 0]], dtype=float)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.array([[1, 0], [0, -1]], dtype=float)


def bits(s: int, N: int) -> list[int]:
    """s = sum b_j 2^j（b=1 为向上）——K1/K2 同一约定。"""
    return [(s >> j) & 1 for j in range(N)]


def bits_to_int(bk: list[int]) -> int:
    return sum(b << j for j, b in enumerate(bk))


def ref_build_h_dense(N: int, g: float, delta: float = 1.0) -> np.ndarray:
    """全空间 H：逐基矢比特循环直接写矩阵元（无 kron、无 einsum）。"""
    dim = 1 << N
    H = np.zeros((dim, dim))
    for sk in range(dim):
        bk = bits(sk, N)
        z = [b - 0.5 for b in bk]
        for j in range(N - 1):
            H[sk, sk] += delta * z[j] * z[j + 1]                     # S^z S^z
            if bk[j] == 1 and bk[j + 1] == 0:                        # |↑↓> -> |↓↑>
                H[sk ^ (3 << j), sk] += 0.5                          # 1/2 S^-S^+
            elif bk[j] == 0 and bk[j + 1] == 1:                      # |↓↑> -> |↑↓>
                H[sk ^ (3 << j), sk] += 0.5                          # 1/2 S^+S^-
        for j in range(N - 2):                       # Σ_{j=0}^{N-3}：共 N-2 项
            H[sk, sk] += g * z[j] * z[j + 1] * z[j + 2]              # S^z S^z S^z
    return H


def ref_ground(H: np.ndarray, k: int = 1):
    w, v = np.linalg.eigh(H)
    return w[:k], v[:, :k]


def ref_probe_matrix(N: int, ops: dict[int, np.ndarray]) -> np.ndarray:
    """逐格算符乘积 O = prod_j o_j 的稠密矩阵（比特循环实现；其他格为单位）。

    仅支持每列至多一个非零元的算符（探针 Sp/Sm/Sx/Sy 均满足）。
    """
    dim = 1 << N
    M = np.zeros((dim, dim), dtype=complex)
    for sk in range(dim):
        bk = bits(sk, N)
        amp = 1.0 + 0.0j
        ok = True
        for j in sorted(ops):
            col = bk[j]
            rows = np.where(np.abs(ops[j][:, col]) > 1e-14)[0]
            if len(rows) != 1:
                ok = False
                break
            r = int(rows[0])
            bk[j] = r
            amp *= ops[j][r, col]          # 乘积（不是求和）
        if ok:
            M[bits_to_int(bk), sk] += amp
    return M


def ref_mpo_dense(Ws: list[np.ndarray]) -> np.ndarray:
    """MPO 稠密化：逐 (bra,ket) 沿 FSM 做动态规划，dp[a]=部分积。

    与 src.mpo.mpo_to_dense（逐张量 einsum 链）完全不同的代码路径。
    """
    N = len(Ws)
    D = Ws[0].shape[0]
    dim = 1 << N
    H = np.zeros((dim, dim), dtype=complex)
    for sb in range(dim):
        bsb = bits(sb, N)
        for sk in range(dim):
            bsk = bits(sk, N)
            dp = np.zeros(D, dtype=complex)
            dp[0] = 1.0
            for j in range(N):
                dp = dp @ Ws[j][:, bsb[j], :, bsk[j]]
            H[sb, sk] = dp[D - 1]
    return H


def ref_count_paths(Ws: list[np.ndarray]) -> int:
    """显式 DFS 枚举状态序列：N 步从 0 到 D-1（src 用邻接矩阵连乘）。"""
    N = len(Ws)
    D = Ws[0].shape[0]
    adj = [[[q for q in range(D) if np.any(np.abs(Ws[j][p, :, q, :]) > 0)]
            for p in range(D)] for j in range(N)]
    count = 0

    def dfs(site: int, state: int):
        nonlocal count
        if site == N:
            if state == D - 1:
                count += 1
            return
        for q in adj[site][state]:
            dfs(site + 1, q)

    dfs(0, 0)
    return count
