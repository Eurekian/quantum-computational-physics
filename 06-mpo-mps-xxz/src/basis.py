# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""基矢、自旋算符与 L3 整数基↔张量平铺序转换（约定锁定见 conventions_交付物.md 0.3）。

两套表示（互补+位序反转，全基准实验最大的坑）：
- 局域指标（张量侧）: sigma ∈ {0,1}，0=↑(S^z=+1/2)，1=↓。算符矩阵用标准原式。
- 多体整数基（报告/存储侧）: s = Σ_j b_j 2^j，比特 j=格点 j（格点 0=最低位），
  b_j=1 表示自旋向上。映射 sigma_j = 1 - b_j。
- 张量平铺序: 向量 reshape 为 (d,)*N 的 C-order 展平，轴 a=格点 a，
  即格点 0=最慢（最高位）。

所有转换只经本模块的置换函数；src 与 ref/ 各自独立实现并互查（校检 C-P）。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "spin_half_ops",
    "int_to_sigma",
    "sigma_to_int",
    "s_array",
    "tensor_flat_to_int_array",
    "int_array_to_tensor_flat",
    "sector_basis",
]

_D = 2


def _check_N(N: int, lower: int, upper: int, what: str = "N") -> None:
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)):
        raise ValueError(f"{what} 必须为 int，得到 {type(N).__name__}: {N!r}")
    if not lower <= N <= upper:
        raise ValueError(f"{what} 需要 {lower} <= {what} <= {upper}，得到 {N}")


def spin_half_ops() -> dict:
    """自旋 1/2 局域算符（局域指标 0=↑, 1=↓；每次返回新数组）。

    S^z = diag(1/2, -1/2), S^+ = [[0,1],[0,0]]（标准构造 原式），
    S^± = S^x ± i S^y。
    """
    sz = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=np.complex128)
    sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    sm = sp.conj().T
    return {
        "I": np.eye(2, dtype=np.complex128),
        "Sz": sz,
        "Sp": sp,
        "Sm": sm,
        "Sx": 0.5 * (sp + sm),
        "Sy": -0.5j * (sp - sm),
    }


def int_to_sigma(s: int, N: int) -> tuple:
    """整数 s -> (sigma_0, ..., sigma_{N-1})，sigma_j = 1 - b_j（互补）。"""
    _check_N(N, 1, 30)
    if isinstance(s, bool) or not isinstance(s, (int, np.integer)):
        raise ValueError(f"s 必须为 int，得到 {type(s).__name__}: {s!r}")
    if not 0 <= s < 2**N:
        raise ValueError(f"s 需要 0 <= s < 2^{N}，得到 {s}")
    out = []
    for j in range(N):
        b_j = (s >> j) & 1          # 格点 j = 比特 j（最低位）
        out.append(1 - b_j)         # 互补: b=1(↑) -> sigma=0
    return tuple(out)


def sigma_to_int(sigma) -> int:
    """(sigma_0, ..., sigma_{N-1}) -> 整数 s。int_to_sigma 的逆。"""
    sigma = tuple(int(x) for x in sigma)
    N = len(sigma)
    if any(x not in (0, 1) for x in sigma):
        raise ValueError(f"sigma 分量必须为 0/1，得到 {sigma}")
    s = 0
    for j, sig in enumerate(sigma):
        s |= (1 - sig) << j
    return s


def s_array(N: int) -> np.ndarray:
    """长度 2^N 的置换表：s_array[f] = 张量平铺指标 f 对应的整数基指标 s。

    f = Σ_j sigma_j 2^{N-1-j}（格点 0=最慢），s = Σ_j (1-sigma_j) 2^j。
    """
    _check_N(N, 1, 20)
    f = np.arange(2**N, dtype=np.int64)
    bits = np.zeros((2**N, N), dtype=np.int64)
    for j in range(N):                       # 张量轴 a=j 是 f 的第 (N-1-j) 位
        bits[:, j] = (f >> (N - 1 - j)) & 1  # bits[:, j] = sigma_j
    weights = 1 << np.arange(N, dtype=np.int64)
    return ((1 - bits) * weights[None, :]).sum(axis=1)


def tensor_flat_to_int_array(psi: np.ndarray, N: int) -> np.ndarray:
    """张量平铺序向量 -> 整数基序向量。"""
    _check_N(N, 1, 20)
    psi = np.asarray(psi)
    if psi.shape != (2**N,):
        raise ValueError(f"psi 形状应为 ({2**N},)，得到 {psi.shape}")
    out = np.empty_like(psi)
    out[s_array(N)] = psi
    return out


def int_array_to_tensor_flat(psi_int: np.ndarray, N: int) -> np.ndarray:
    """整数基序向量 -> 张量平铺序向量（tensor_flat_to_int_array 的逆）。"""
    _check_N(N, 1, 20)
    psi_int = np.asarray(psi_int)
    if psi_int.shape != (2**N,):
        raise ValueError(f"psi_int 形状应为 ({2**N},)，得到 {psi_int.shape}")
    return psi_int[s_array(N)]


def sector_basis(N: int, nup: int) -> np.ndarray:
    """S^z 扇区基：popcount(s) == nup 的整数 s 升序数组（b_j=1=↑，L2 约定）。"""
    _check_N(N, 1, 24)
    if isinstance(nup, bool) or not isinstance(nup, (int, np.integer)):
        raise ValueError(f"nup 必须为 int，得到 {type(nup).__name__}: {nup!r}")
    if not 0 <= nup <= N:
        raise ValueError(f"nup 需要 0 <= nup <= N={N}，得到 {nup}")
    idx = np.arange(2**N, dtype=np.int64)
    pc = np.zeros(2**N, dtype=np.int64)
    for j in range(N):
        pc += (idx >> j) & 1
    return idx[pc == nup]
