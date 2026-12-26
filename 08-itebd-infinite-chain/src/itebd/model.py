# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""窗口哈密顿量与虚时演化门 —— 对应核心步骤–(d)。

模型（式(1)，约定）：
    H = Σ_j [ -(σx_j + σz_j σz_{j+1}) + g(σx_j σz_{j+1} σz_{j+2} + σz_j σz_{j+1} σx_{j+2}) ]

本模块提供作用于三格点窗口 (j, j+1, j+2) 的 8x8 算符 ĥ 及其变体：
  - "divided"   主线（约定）：按重数 mx=3, mz=2, mc=1 除以系数；
  - "firstsite" 备选 h̃（约定，核心步骤 精度对比用）；
  - "mut_*"     三个"故意改错"变体（基准实验要求 4 的 mutant 注入口）。

约定（约定、#3、#8）：
  - 局域基 index 0 ↔ σz=+1，index 1 ↔ σz=-1；Pauli 矩阵本身（非 ½σ）；
  - Kronecker 顺序 左⊗中⊗右（A 作用于窗口最左格点 j）；
  - 虚时门 U = exp(-τ·ĥ)（无 i），用 eigh 谱分解实现。
"""

from __future__ import annotations

import numpy as np

__all__ = ["SIGMA_X", "SIGMA_Z", "local_h", "gate"]

# 约定：基矢 index0 ↔ σz=+1（矩阵定义为唯一权威，标准箭头记号弃用）
SIGMA_X = np.array([[0, 1],
                    [1, 0]], dtype=float)
SIGMA_Z = np.array([[1, 0],
                    [0, -1]], dtype=float)

_I2 = np.eye(2, dtype=float)  # 2x2 单位算符

# local_h 允许的 variant 枚举（未知值一律 ValueError）
_VARIANTS = frozenset({"divided", "firstsite", "mut_no3body", "mut_g_moved", "mut_div2"})


def _kron3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """三算符 Kronecker 积 a⊗b⊗c（约定：a 作用于窗口最左格点）。"""
    return np.kron(np.kron(a, b), c)


def local_h(g: float, variant: str = "divided") -> np.ndarray:
    """8x8 窗口算符 ĥ，作用于窗口 (j, j+1, j+2)，Kronecker 顺序 左⊗中⊗右。

    variant 取值：
      "divided"      主线（约定）:
                     -(sxII+IsxI+IIsx)/3 - (szszI+Iszsz)/2 + g*(sxszsz+szszsx)
                     [重数 mx=3, mz=2, mc=1 —— 核心步骤]
      "firstsite"    h̃（核心步骤，约定）:
                     -sxII - szszI + g*(sxszsz+szszsx)
      "mut_no3body"  "divided" 去掉 g*(...) 三体项（mutant：校检1 应抓住）
      "mut_g_moved"  g 乘到两体项上:
                     -(sxII+IsxI+IIsx)/3 - g*(szszI+Iszsz)/2 + (sxszsz+szszsx)
      "mut_div2"     sigma_x 项除以 2 而非 3:
                     -(sxII+IsxI+IIsx)/2 - (szszI+Iszsz)/2 + g*(sxszsz+szszsx)

    其它 variant 值 -> raise ValueError。返回厄米（实对称）8x8 float64。
    """
    if variant not in _VARIANTS:
        raise ValueError(f"未知 variant: {variant!r}；合法值: {sorted(_VARIANTS)}")

    sx, sz = SIGMA_X, SIGMA_Z
    # 各算符项（左⊗中⊗右）
    sxII = _kron3(sx, _I2, _I2)     # σx 作用于窗口第 1 格
    IsxI = _kron3(_I2, sx, _I2)     # σx 作用于窗口第 2 格
    IIsx = _kron3(_I2, _I2, sx)     # σx 作用于窗口第 3 格
    szszI = _kron3(sz, sz, _I2)     # σz σz 作用于窗口 (1,2) 键
    Iszsz = _kron3(_I2, sz, sz)     # σz σz 作用于窗口 (2,3) 键
    sxszsz = _kron3(sx, sz, sz)     # 三体 σx σz σz
    szszsx = _kron3(sz, sz, sx)     # 三体 σz σz σx
    three_body = sxszsz + szszsx    # g 加权的三体部分（两 mutant 也复用）

    if variant == "divided":
        h = -(sxII + IsxI + IIsx) / 3.0 - (szszI + Iszsz) / 2.0 + g * three_body
    elif variant == "firstsite":
        h = -sxII - szszI + g * three_body
    elif variant == "mut_no3body":
        h = -(sxII + IsxI + IIsx) / 3.0 - (szszI + Iszsz) / 2.0
    elif variant == "mut_g_moved":
        h = -(sxII + IsxI + IIsx) / 3.0 - g * (szszI + Iszsz) / 2.0 + three_body
    else:  # variant == "mut_div2"
        h = -(sxII + IsxI + IIsx) / 2.0 - (szszI + Iszsz) / 2.0 + g * three_body

    return np.asarray(h, dtype=np.float64)


def gate(h8: np.ndarray, tau: float) -> np.ndarray:
    """虚时演化门 U = exp(-tau*h8)（虚时间，无 i；约定）。

    实现（确定性优于 expm-Padé）：
        w, V = np.linalg.eigh(h8)
        U = (V * np.exp(-tau*w)) @ V.T
    """
    w, V = np.linalg.eigh(np.asarray(h8, dtype=float))
    return (V * np.exp(-tau * w)) @ V.T
