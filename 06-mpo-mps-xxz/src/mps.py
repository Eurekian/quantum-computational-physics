# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""MPS 左正则形式：逐次 SVD 扫描（核心实验 4，标准构造 方法）。

要点（conventions M3 锁定）：
- 扫描中"当场截断"（先截断后传 SV†，标准构造 警告）；
- 第 j 步的奇异值 = 切口 l=j+1（左块 {0..j} | 右块 {j+1..N-1}）的 Schmidt 值；
- 输入/输出均为张量平铺序（格点 0 最慢）；整数基请先经 basis 转换。
- 键维数谱 {D_0..D_N}：D_0=D_N=1；报告"精确"键维数时丢 s<zero_tol。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .basis import _check_N

__all__ = ["CanonicalMPS", "left_canonicalize", "reconstruct",
           "left_isometry_residual", "entropy_from_svals", "truncate_fidelity"]


@dataclass
class CanonicalMPS:
    As: list                              # A[j]: (χ_{j-1}, d, χ_j)
    bond_dims: list                       # {D_0,...,D_N}
    cut_sv: dict = field(default_factory=dict)    # cut l -> 奇异值数组（降序）
    discarded: dict = field(default_factory=dict) # cut l -> ε=1-Σ_kept s²（未截断为 0）


def left_canonicalize(psi: np.ndarray, N: int, *, chi_max: int | None = None,
                      zero_tol: float = 1e-12) -> CanonicalMPS:
    """态矢 -> 左正则 MPS。chi_max 给定时每切口保留最大 χ 个奇异值。"""
    _check_N(N, 2, 16, "N")
    psi = np.asarray(psi)
    if psi.shape != (2**N,):
        raise ValueError(f"psi 形状应为 ({2**N},)，得到 {psi.shape}")
    if chi_max is not None and (isinstance(chi_max, bool) or chi_max < 1):
        raise ValueError(f"chi_max 必须为正整数，得到 {chi_max!r}")

    d = 2
    T = psi.astype(np.complex128, copy=True).reshape(1, *([d] * N))
    As, bond_dims = [], [1]
    cut_sv, discarded = {}, {}
    for j in range(N):
        chi_left = T.shape[0]
        rest = int(np.prod(T.shape[2:]))                # 除首个物理腿外的全部腿
        M = T.reshape(chi_left * d, rest)
        if j == N - 1:
            As.append(M.reshape(chi_left, d, 1))
            bond_dims.append(1)
            T = None
            break
        U, S, Vh = np.linalg.svd(M, full_matrices=False)
        keep = int(np.sum(S > zero_tol))
        if chi_max is not None:
            keep = min(keep, chi_max)
        keep = max(keep, 1)
        s_cut = S[:keep]
        cut_sv[j + 1] = s_cut.copy()
        discarded[j + 1] = float(max(0.0, 1.0 - np.sum(S[:keep] ** 2)))
        As.append(U[:, :keep].reshape(chi_left, d, keep))
        bond_dims.append(keep)
        T = (S[:keep, None] * Vh[:keep, :]).reshape(keep, *T.shape[2:])
    return CanonicalMPS(As=As, bond_dims=bond_dims, cut_sv=cut_sv, discarded=discarded)


def reconstruct(As) -> np.ndarray:
    """MPS 张量 -> 张量平铺序态矢。"""
    T = As[0]
    for A in As[1:]:
        T = np.tensordot(T, A, axes=([-1], [0]))
    return T.reshape(-1)


def left_isometry_residual(As) -> float:
    """max_j ‖Σ_s A[j][s]†A[j][s] − 1‖（j = 0..N-2；末张量带范数不作等距）。

    A[j]: (χ_{j-1}, d, χ_j)；Σ_s A†A 为 χ_j×χ_j（conventions M1 锁定）。
    """
    r = 0.0
    for A in As[:-1]:
        M = np.einsum("asb,asc->bc", A.conj(), A)
        r = max(r, float(np.abs(M - np.eye(M.shape[0])).max()))
    return r


def entropy_from_svals(s: np.ndarray) -> float:
    """S = -Σ s² ln s²（自然对数；0·ln0=0）。"""
    p = np.asarray(s, dtype=float) ** 2
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def truncate_fidelity(psi: np.ndarray, N: int, chi: int) -> dict:
    """每切口截断到 χ：返回 1-|⟨ψ|ψ_χ⟩|（ψ_χ 归一化口径，N5）与各切口 ε。"""
    _check_N(N, 2, 16, "N")
    if isinstance(chi, bool) or not isinstance(chi, (int, np.integer)) or chi < 1:
        raise ValueError(f"chi 必须为正整数，得到 {chi!r}")
    cm = left_canonicalize(psi, N, chi_max=int(chi))
    psi_chi = reconstruct(cm.As)
    psi_chi = psi_chi / np.linalg.norm(psi_chi)
    return {"chi": int(chi),
            "one_minus_overlap": float(1.0 - abs(np.vdot(psi, psi_chi))),
            "discarded_by_cut": {str(k): float(v) for k, v in cm.discarded.items()},
            "bond_dims": list(map(int, cm.bond_dims))}
