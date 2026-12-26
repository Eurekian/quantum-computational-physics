# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""src 侧 ED：稠密 H（张量平铺序，用于与 MPO 逐元素对拍）与扇区 ED（基态）。

两条互相独立的 src 内部实现（再加 ref/ 的第三条，构成三源）：
- dense_h: np.kron 链，格点 0=最慢（张量平铺序），N<=10；
- ground_state: 整数基（b_j=1=↑，格点 j=比特 j）显式翻转装配的 Sz 扇区 ED，
  N<=12（dim=C(12,6)=924），不构造全空间稠密矩阵（预算不变式）。
"""

from __future__ import annotations

import numpy as np

from .basis import spin_half_ops, sector_basis, int_array_to_tensor_flat, _check_N

__all__ = ["dense_h", "ground_state", "dense_h_int_order"]

_DENSE_MAX_N = 10
_SECTOR_MAX_N = 12


def _bond_list(N, J1, J2, pbc):
    bonds = [(j, j + 1, J1) for j in range(N - 1)]
    if J2 != 0.0:
        bonds += [(j, j + 2, J2) for j in range(N - 2)]
    if pbc:
        bonds.append((N - 1, 0, J1))
        if J2 != 0.0:
            if N < 4:
                raise ValueError("PBC 且 J2!=0 需要 N>=4")
            bonds += [(N - 2, 0, J2), (N - 1, 1, J2)]
    return bonds


def _check(N, J1, J2, delta, upper):
    _check_N(N, 2, upper, "N")
    for name, val in (("J1", J1), ("J2", J2), ("delta", delta)):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} 必须为实数，得到 {val!r}")
    return float(J1), float(J2), float(delta)


def _op_at(O, j, N):
    """格点 j 的算符（张量平铺序：格点 0=最慢=kron 最左因子）。"""
    out = np.array([[1.0 + 0j]])
    eye = np.eye(2, dtype=np.complex128)
    for k in range(N):
        out = np.kron(out, O if k == j else eye)
    return out


def dense_h(N, J1=1.0, J2=0.0, delta=1.0, pbc=False) -> np.ndarray:
    """全空间稠密 H（张量平铺序，complex128），仅校检用。N<=10。"""
    J1, J2, delta = _check(N, J1, J2, delta, _DENSE_MAX_N)
    ops = spin_half_ops()
    H = np.zeros((2**N, 2**N), dtype=np.complex128)
    for (a, b, J) in _bond_list(N, J1, J2, pbc):
        for name in ("Sx", "Sy", "Sz"):
            c = J * (delta if name == "Sz" else 1.0)
            H += c * (_op_at(ops[name], a, N) @ _op_at(ops[name], b, N))
    return H


def dense_h_int_order(N, J1=1.0, J2=0.0, delta=1.0, pbc=False) -> np.ndarray:
    """整数基序的稠密 H（= P·dense_h·P^T，P 为 L3 置换）。独立构造，供对拍。"""
    H = dense_h(N, J1, J2, delta, pbc)
    from .basis import s_array
    perm = s_array(N)
    return H[np.ix_(perm, perm)]


# ---------------- 扇区 ED（整数基，显式翻转装配） ----------------

def _sector_hamiltonian(N, J1, J2, delta, pbc, basis):
    """Sz 扇区内 H 的实对称矩阵（整数基；b_j=1=↑）。

    XXZ 在 σ^z 基下矩阵元为实：对角 SzSz + 翻转 (Jxy/2)(S+S- + S-S+)。
    """
    pos = {int(s): i for i, s in enumerate(basis)}
    n = len(basis)
    bits = np.array([[(int(s) >> j) & 1 for j in range(N)] for s in basis])
    sz = bits - 0.5                                    # b=1(↑) -> +1/2
    H = np.zeros((n, n), dtype=np.float64)
    diag_idx = np.arange(n)
    for (a, b, J) in _bond_list(N, J1, J2, pbc):
        Jz = J * delta          # z 分量带 Δ
        Jxy = J                 # (Jxy/2)(S+S-+S-S+) = SxSx+SySy
        # 对角项只加在对角线上（D-T01：曾误写 H += vec 广播到每列，致非对称）
        H[diag_idx, diag_idx] += Jz * (sz[:, a] * sz[:, b])
        for i in range(n):
            si, sj = bits[i, a], bits[i, b]
            # S+a S-b: a=↓(0) b=↑(1) -> a=↑ b=↓
            if si == 0 and sj == 1:
                t = int(basis[i]) | (1 << a)
                t &= ~(1 << b)
                H[pos[t], i] += 0.5 * Jxy
            # S-a S+b: a=↑(1) b=↓(0) -> a=↓ b=↑
            if si == 1 and sj == 0:
                t = int(basis[i]) & ~(1 << a)
                t |= (1 << b)
                H[pos[t], i] += 0.5 * Jxy
    return H


def ground_state(N, J1=1.0, J2=0.0, delta=1.0, pbc=False):
    """Sz_tot=0 扇区 ED 基态。返回 (E0, psi_int)：整数基全空间向量。

    前提（基准实验约定）：反铁磁 XXZ 的基态在 Sz=0 扇区（测试用全空间 eigh 复核 N<=10）。
    """
    J1, J2, delta = _check(N, J1, J2, delta, _SECTOR_MAX_N)
    if N % 2 != 0:
        raise ValueError("Sz=0 扇区要求偶数 N")
    basis = sector_basis(N, N // 2)
    H = _sector_hamiltonian(N, J1, J2, delta, pbc, basis)
    w, v = np.linalg.eigh(H)
    psi_int = np.zeros(2**N, dtype=np.complex128)
    psi_int[basis] = v[:, 0]
    return float(w[0]), psi_int


def dense_h_bonds(N, bonds) -> np.ndarray:
    """一般键列表的稠密 H（张量平铺序）：bonds = [(a, b, J), ...]。

    附加①（一般 r_max 构造验证）用：每条键贡献 J·[SxSx+SySy+Δ? 注意：此处 J 已
    含各向异性系数，直接对三分量同乘 J（调用方负责 Δ）。
    """
    _check_N(N, 2, _DENSE_MAX_N, "N")
    ops = spin_half_ops()
    H = np.zeros((2**N, 2**N), dtype=np.complex128)
    for (a, b, J) in bonds:
        if not (0 <= a < N and 0 <= b < N and a != b):
            raise ValueError(f"非法键 {(a, b)}（N={N}）")
        for name in ("Sx", "Sy", "Sz"):
            H += J * (_op_at(ops[name], a, N) @ _op_at(ops[name], b, N))
    return H
