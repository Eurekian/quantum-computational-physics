# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立实现 ED（整数基直装，与 src/ed.py 零共享、实现路径不同）。

基矢约定（conventions 0.3 L2）：整数 s = Σ_j b_j 2^j，比特 j=格点 j（格点 0=最低位），
b_j=1 表示 ↑（S^z=+1/2）。因此无需任何 kron/置换：格点 j 的 S^z 本征值直接是
((s >> j) & 1) − 1/2，升降算符 S^±_j 就是翻转比特 j。

与 src 路径的差异：
- src dense: np.kron 链在张量平铺序装配，再经置换进整数基；
  本模块在整数基下按"键 × 全体基矢位运算"直接装配（对角 sz·sz + 相异比特翻转）。
- src 扇区: dict 存位置 + 逐行 Python 循环 + 实对称 float64；
  本模块扇区为复 Hermitian complex128，全体基矢 numpy 位运算向量化 +
  np.searchsorted 定位翻转目标，键表按"距离 r"统一枚举（含 PBC 回绕）。

物理：H = Σ_bonds J_b (SxSx + SySy + Δ SzSz)，每键 = JΔ·sz_a sz_b（对角）
      + (J/2)(S^a+S^b− + S^a−S^b+)（比特 a、b 相异时翻两比特，矩阵元 J/2）。
"""

from __future__ import annotations

import numpy as np

__all__ = ["ref_dense_h_int", "ref_ground_state_int"]

_DENSE_MAX_N = 10    # 2^10 × 2^10 复矩阵 16 MB，预算内
_SECTOR_MAX_N = 12   # C(12,6)=924 扇区，预算内


def _check(N, J1, J2, delta, upper, pbc):
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)):
        raise ValueError(f"N 必须为 int，得到 {type(N).__name__}: {N!r}")
    if not 2 <= N <= upper:
        raise ValueError(f"N 需要 2 <= N <= {upper}，得到 {N}")
    for name, val in (("J1", J1), ("J2", J2), ("delta", delta)):
        if isinstance(val, bool) or not isinstance(
                val, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} 必须为实数，得到 {type(val).__name__}: {val!r}")
    J1, J2, delta = float(J1), float(J2), float(delta)
    if pbc and J2 != 0.0 and N < 4:
        # 锁定约定与 src 一致：PBC 双回绕次近邻键 (N-2,0),(N-1,1) 需要 N>=4；
        # OBC 的 range(N-2) 次近邻段在 N<4 时自然为空，不视为非法。
        raise ValueError("PBC 且 J2 != 0 需要 N >= 4")
    return J1, J2, delta


def _bonds_by_distance(N, J1, J2, pbc):
    """按相互作用距离 r 枚举键 (a, b, J)：OBC 段 (j, j+r)；PBC 段 (N-r+i, i)。

    r=1 带系数 J1；r=2 仅当 J2 != 0（与 OBC/回绕锁定约定一致，
    包含 N=4 PBC 时次近邻对 (0,2)/(1,3) 各计两次的项目约定）。
    """
    out = []
    for r, J in ((1, J1), (2, J2)):
        if r == 2 and J == 0.0:
            continue
        for j in range(N - r):
            out.append((j, j + r, J))
        if pbc:
            for i in range(r):
                out.append((N - r + i, i, J))
    return out


def ref_dense_h_int(N, J1=1.0, J2=0.0, delta=1.0, pbc=False) -> np.ndarray:
    """整数基下全空间稠密 H（2^N × 2^N，complex128）。仅校检用，N<=10。"""
    J1, J2, delta = _check(N, J1, J2, delta, _DENSE_MAX_N, pbc)
    dim = 1 << N
    states = np.arange(dim, dtype=np.int64)
    H = np.zeros((dim, dim), dtype=np.complex128)
    for a, b, J in _bonds_by_distance(N, J1, J2, pbc):
        Jz = J * delta
        ba = (states >> a) & 1
        bb = (states >> b) & 1
        # 对角: J*Δ*sz_a*sz_b,  b=1(↑)->+1/2
        H[states, states] += Jz * (ba - 0.5) * (bb - 0.5)
        # 翻转: 比特 a、b 相异时 (J/2)(S+S- + S-S+) -> 目标列 = s XOR (2^a|2^b)
        flip_rows = states[ba != bb]
        H[flip_rows ^ ((1 << a) | (1 << b)), flip_rows] += 0.5 * J
    return H


def _sz0_basis(N):
    """Sz=0 扇区基：popcount(s)==N/2 的整数升序（bin().count 自实现，非 src 路径）。"""
    half = N // 2
    return np.array([s for s in range(1 << N) if bin(s).count("1") == half],
                    dtype=np.int64)


def ref_ground_state_int(N, J1=1.0, J2=0.0, delta=1.0, pbc=False):
    """Sz=0 扇区 ED 基态。返回 (E0, psi_int_full)：整数基全空间复向量。

    实现路径：扇区基矢上的复 Hermitian 矩阵（向量化位运算 + searchsorted 定位），
    与 src 的 dict+逐行实矩阵装配不同。N<=12。
    """
    J1, J2, delta = _check(N, J1, J2, delta, _SECTOR_MAX_N, pbc)
    if N % 2 != 0:
        raise ValueError("Sz=0 扇区要求偶数 N")
    basis = _sz0_basis(N)
    n = basis.shape[0]
    H = np.zeros((n, n), dtype=np.complex128)
    rows = np.arange(n)
    for a, b, J in _bonds_by_distance(N, J1, J2, pbc):
        ba = (basis >> a) & 1
        bb = (basis >> b) & 1
        H[rows, rows] += J * delta * (ba - 0.5) * (bb - 0.5)
        sel = np.nonzero(ba != bb)[0]
        tgt = basis[sel] ^ ((1 << a) | (1 << b))
        H[np.searchsorted(basis, tgt), sel] += 0.5 * J
    w, v = np.linalg.eigh(H)
    psi_int_full = np.zeros(1 << N, dtype=np.complex128)
    psi_int_full[basis] = v[:, 0]
    return float(w[0]), psi_int_full
