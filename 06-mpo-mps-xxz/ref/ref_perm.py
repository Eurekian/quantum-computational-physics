# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立实现：整数基 ↔ 张量平铺序置换（与 src/basis.py 零共享、路径不同）。

约定（conventions 0.3 锁定 L1–L3，此处仅引用文字约定、不引用 src 代码）：
- 张量平铺指标 f = Σ_j σ_j · 2^{N-1-j}（C-order 展平，格点 0=最慢轴），
  局域指标 σ_j ∈ {0,1}，0=↑(S^z=+1/2)；
- 整数基 s = Σ_j b_j · 2^j（比特 j=格点 j，最低位=格点 0），b_j=1=↑；
- 两者关系：b_j = 1 − σ_j（互补）且位序反转。

实现路径（与 src 的向量化列拆位不同）：对每个 f 做逐比特 Python 循环，
直接从 f 的第 (N-1-j) 位取出 σ_j、取补得 b_j、按 2^j 累加成 s。
等效恒等式：s = bitrev_N(f) XOR (2^N − 1)（N 位反转+整体取反），
本模块不使用该向量化捷径，以保证与 src 的实现路径独立。
"""

from __future__ import annotations

import numpy as np

__all__ = ["int_of_flat", "flat_of_int", "to_int", "to_tensor"]

_MAX_N = 20  # 2^20 表长上限（实际基准实验用 N<=12）


def _check_N(N: int) -> None:
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)):
        raise ValueError(f"N 必须为 int，得到 {type(N).__name__}: {N!r}")
    if not 1 <= N <= _MAX_N:
        raise ValueError(f"N 需要 1 <= N <= {_MAX_N}，得到 {N}")


def int_of_flat(N: int) -> np.ndarray:
    """置换表 perm，长度 2^N：perm[f] = 平铺指标 f 对应的整数基指标 s。

    对每个 f 逐比特循环装配（非向量化、非 src 路径）。
    """
    _check_N(N)
    dim = 1 << N
    perm = np.empty(dim, dtype=np.int64)
    for f in range(dim):
        s = 0
        for j in range(N):
            sigma_j = (f >> (N - 1 - j)) & 1   # 格点 j = f 的第 (N-1-j) 位（最慢轴）
            s |= (1 - sigma_j) << j            # 互补 + 反位序
        perm[f] = s
    return perm


def flat_of_int(N: int) -> np.ndarray:
    """int_of_flat 的逆表 inv：inv[s] = 整数 s 对应的张量平铺指标 f。

    同样逐比特循环（对 s 而非 f 循环），独立装配、不由 perm 求逆。
    """
    _check_N(N)
    dim = 1 << N
    inv = np.empty(dim, dtype=np.int64)
    for s in range(dim):
        f = 0
        rest = s
        for j in range(N):                     # f 的位 (N-1-j) = 1 − b_j
            b_j = rest & 1                     # 从 s 的最低位（格点 0）读起
            rest >>= 1
            f |= (1 - b_j) << (N - 1 - j)
        inv[s] = f
    return inv


def to_int(psi: np.ndarray, N: int) -> np.ndarray:
    """张量平铺序态矢 -> 整数基序态矢（psi_int[perm[f]] = psi[f]）。"""
    _check_N(N)
    psi = np.asarray(psi)
    dim = 1 << N
    if psi.shape != (dim,):
        raise ValueError(f"psi 形状应为 ({dim},)，得到 {psi.shape}")
    out = np.empty_like(psi)
    out[int_of_flat(N)] = psi
    return out


def to_tensor(psi_int: np.ndarray, N: int) -> np.ndarray:
    """整数基序态矢 -> 张量平铺序态矢（to_int 的逆）。"""
    _check_N(N)
    psi_int = np.asarray(psi_int)
    dim = 1 << N
    if psi_int.shape != (dim,):
        raise ValueError(f"psi_int 形状应为 ({dim},)，得到 {psi_int.shape}")
    out = np.empty_like(psi_int)
    out[flat_of_int(N)] = psi_int              # 独立逆表直接散布
    return out
