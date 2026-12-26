# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""态 Schmidt 分解（密度矩阵口径=mps 的第二独立口径）与算符 Schmidt 秩（D_mpo 下界）。
"""
from __future__ import annotations

import numpy as np

from .basis import _check_N

__all__ = ["state_schmidt", "operator_schmidt_rank"]


def state_schmidt(psi_int: np.ndarray, N: int, cut: int):
    """整数基向量在切口 cut（左块=格点 0..cut-1=低位）的 Schmidt 值与熵。

    返回 (svals, S)。整数基下左块=低 cut 位 -> reshape(2^{N-cut}, 2^cut) 后转置
    （本模块 D005 勘误后的口径；随机态哨兵已覆盖）。
    """
    _check_N(N, 2, 16, "N")
    if not 1 <= cut <= N - 1:
        raise ValueError(f"cut 需要 1 <= cut <= N-1={N-1}，得到 {cut}")
    psi_int = np.asarray(psi_int)
    if psi_int.shape != (2**N,):
        raise ValueError(f"psi_int 形状应为 ({2**N},)，得到 {psi_int.shape}")
    M = psi_int.reshape(2 ** (N - cut), 2**cut).T          # 行=左块
    s = np.linalg.svd(M, compute_uv=False)
    p = s**2
    p = p[p > 0]
    S = float(-(p * np.log(p)).sum())
    return s, S


def operator_schmidt_rank(H: np.ndarray, N: int, cut: int, tol: float = 1e-10) -> int:
    """H 在切口 cut 的算符 Schmidt 秩（D_mpo 的构造无关下界，核心实验 2）。

    H 为 2^N×2^N（张量平铺序）。重排成 M[(σ'_A,σ_A), (σ'_B,σ_B)] 后数奇异值。
    """
    _check_N(N, 2, 12, "N")
    if not 1 <= cut <= N - 1:
        raise ValueError(f"cut 需要 1 <= cut <= N-1={N-1}，得到 {cut}")
    H = np.asarray(H)
    if H.shape != (2**N, 2**N):
        raise ValueError(f"H 形状应为 ({2**N},{2**N})，得到 {H.shape}")
    T = H.reshape([2] * (2 * N))                          # 腿 (σ'_0..σ'_{N-1}, σ_0..σ_{N-1})
    bra_A = list(range(0, cut))
    ket_A = list(range(N, N + cut))
    bra_B = list(range(cut, N))
    ket_B = list(range(N + cut, 2 * N))
    M = T.transpose(bra_A + ket_A + bra_B + ket_B).reshape(4**cut, 4 ** (N - cut))
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > tol * s[0]))
