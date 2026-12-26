# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""转移矩阵与 CFT 数据（核心步骤，约定 P8-P10）。

两个对象（严格区分，均有机器精度级验证）：
- R = Ã_{(1,2)|(3,4)}：单行（宽 2）转移矩阵，行=(uB,uA) 上边界、列=(dB,dA) 下边界。
  满足 tr(R^L) = Z_TN(2×L)（L=1..4 已核）。谱提取用 R 的平方（= 双行推进）：
      Δ_α = -(1/2π) ln(|λ_α(R²)|/λ_0)      （λ_0 = 偶块最大本征值）
  注意粗粒化后张量一般不再 u↔d 对称，Ã·Ãᵀ（奇异值平方）≠ R²（本征值平方），
  故谱必须从 R²（或等价地 eig(R) 的平方）提取。
- M = Ã_{(1,3)|(2,4)}·Ãᵀ（rg.build_M_uniform）：式(5)字面对象，其迹
  tr M = 2×2 小块配分函数（机器精度验证），用于重整化除数 (trM)^{1/4} 与
  自由能记账（式(3) 已对 Onsager 验证）。

宇称分块：边界 (uB,uA) 的组合宇称 = g_uB·g_uA（Gauss 型选择定则保证块对角，
RG 的 SVD 宇称纯化见 rg.svd_split）。
"""
from __future__ import annotations
import math
import numpy as np


def row_transfer(T: np.ndarray) -> np.ndarray:
    """R[(uB,uA),(dB,dA)] = Σ_{x,y} T[uB,x,dB,y]·T[uA,y,dA,x]（宽 2 单行转移）。"""
    D = T.shape[0]
    A = np.einsum("aibj,cjdi->abcd", T, T, optimize=True)   # 腿序 (uB,dB,uA,dA)
    return A.transpose(0, 2, 1, 3).reshape(D * D, D * D)    # -> (uB,uA,dB,dA)


def parity_blocks(mat: np.ndarray, grades_u: np.ndarray) -> dict:
    """按边界宇称 g_uB·g_uA 把方阵（R 或 R²）分成偶/奇块。

    返回 A_even, A_odd（方阵）、维数与泄漏量（非块对角部分的相对范数，
    用于校检 5 与宇称纯化的正确性监控）。
    """
    s2 = np.kron(np.asarray(grades_u), np.asarray(grades_u))
    even = s2 > 0
    odd = ~even
    Me = mat[np.ix_(even, even)]
    Mo = mat[np.ix_(odd, odd)]
    off_eo = mat[np.ix_(even, odd)]
    off_oe = mat[np.ix_(odd, even)]
    leak = max(np.abs(off_eo).max() if off_eo.size else 0.0,
               np.abs(off_oe).max() if off_oe.size else 0.0)
    scale = np.abs(mat).max() if mat.size else 1.0
    return {"A_even": Me, "A_odd": Mo, "dim_even": int(even.sum()),
            "dim_odd": int(odd.sum()), "leakage": leak / max(scale, 1e-300)}


def _eig_sorted(A: np.ndarray) -> np.ndarray:
    """一般实方阵的本征值按 |λ| 降序（R 可能非对称，用 eig 而非 eigh）。"""
    ev = np.linalg.eigvals(A)
    return ev[np.argsort(-np.abs(ev))]


def scaling_dims(eigs: np.ndarray) -> np.ndarray:
    """Δ_α = -(1/2π) ln(|λ_α|/λ_0)，式(7)。eigs 按 |λ| 降序、以偶块 λ_0 为参考。"""
    lam0 = np.abs(eigs[0])
    return -np.log(np.abs(eigs) / lam0) / (2 * math.pi)


def cft_data(T: np.ndarray, grades, *, n_eig: int = 30, ln_trM_raw: float | None = None) -> dict:
    """从一轮（已重整化）张量提取 CFT 数据。

    返回 dict:
      Delta_even/Delta_odd: 标度维数谱（前 n_eig 个，公共参考 = 偶块 λ_0）
      n_even/n_odd: 实际本征值个数 = min(块维数, n_eig)   （校检 5）
      leakage: 宇称块泄漏（应 ~1e-13 量级）
      lam0_even: 偶块 R² 最大本征值
      ln_trM_R2: R² 的对数迹（c 公式消歧用）
      c_variants: 若给出 ln_trM_raw（同轮 RG 步骤返回的除法前 ln tr M），
        给出 c 的若干口径候选（M2 闸门经验性选定，见 docs）。
    """
    gu = np.asarray(grades[0]) if isinstance(grades, tuple) else np.asarray(grades)
    R = row_transfer(T)
    blocks = parity_blocks(R, gu)
    out = {"leakage": blocks["leakage"],
           "dim_even": blocks["dim_even"], "dim_odd": blocks["dim_odd"]}
    ev2_all = {}
    for sector in ("even", "odd"):
        A = blocks[f"A_{sector}"]
        dim = A.shape[0]
        if dim == 0:
            out[f"Delta_{sector}"] = np.array([])
            out[f"n_{sector}"] = 0
            ev2_all[sector] = np.array([])
            continue
        evR = _eig_sorted(A)                # R 块的本征值（可复数）
        ev2 = evR ** 2                      # 双行推进口径（实部为主）
        ev2 = ev2[np.argsort(-np.abs(ev2))]
        k = min(n_eig, dim)
        out[f"n_{sector}"] = k
        ev2_all[sector] = ev2[:k]
    lam0 = abs(ev2_all["even"][0]) if len(ev2_all["even"]) else float("nan")
    for sector in ("even", "odd"):
        e = ev2_all[sector]
        out[f"Delta_{sector}"] = (-np.log(np.abs(e) / lam0) / (2 * math.pi)
                                  if len(e) else np.array([]))
    out["lam0_even"] = float(lam0)
    out["ln_trM_R2"] = float(np.log(np.trace(blocks["A_even"] @ blocks["A_even"])
                                    + np.trace(blocks["A_odd"] @ blocks["A_odd"])))
    if ln_trM_raw is not None:
        # 候选口径（风险 R1 的消歧实验，最终采用哪个由对拍 c=0.4995 决定并写入文档）
        out["c_variants"] = {
            "cA_post": (6 / math.pi) * math.log(lam0),
            "cB_half": (6 / math.pi) * (math.log(lam0) - 0.5 * ln_trM_raw),
            "cC_full": (6 / math.pi) * (math.log(lam0) - ln_trM_raw),
            "cD_quar": (6 / math.pi) * (math.log(lam0) - 0.25 * ln_trM_raw),
        }
    return out
