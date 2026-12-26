# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""ref_ed.py —— 独立实现 的独立参考实现（ED，逐比特构造矩阵元）。

独立性声明（对拍仲裁的前提）
----------------------------
本模块不 import src，也不用 np.kron / scipy.sparse.kron 以张量积链拼 H。
哈密顿量的每一个矩阵元都由基矢整数的**位运算**直接生成：

    基矢约定（standard conventions）：整数 s = Σ_{j=0}^{N-1} b_j 2^j，
    比特 j ↔ 格点 j（格点 0 = 最低位），b_j = 1 ⇔ 自旋向上（S^z = +1/2）。

    键算符  h_{ab} = (Jxy/2)(Sp_a Sm_b + Sm_a Sp_b) + Jz Sz_a Sz_b  作用在 |s⟩ 上：
      * 对角元    Jz * (b_a - 1/2) * (b_b - 1/2)            （Sz_a Sz_b 项）
      * 非对角元  当且仅当 b_a ≠ b_b 时，翻两个比特得到 s' = s ^ (2^a | 2^b)，
                  矩阵元 = Jxy / 2。
        推导：Sp_a Sm_b 仅当 b_a=0, b_b=1 时给出 |s + 2^a - 2^b⟩ 振幅 1；
              Sm_a Sp_b 仅当 b_a=1, b_b=0 时给出 |s - 2^a + 2^b⟩ 振幅 1。
              两种情况合并即"两比特相异则同时翻转、振幅 Jxy/2"；由于逐键遍历
              s 与 s' 两方向各出现一次，矩阵自动厄米（数值上精确对称）。

    位运算对整个基矢数组按 numpy int64 向量化执行（每键一趟），语义与逐态
    Python 循环完全等价——这是与 kron 链彻底不同的第二条构造路径。

键集合（与 public API specification 一致）
-------------------------------
    OBC: NN  j = 0..N-2；NNN j = 0..N-3
    PBC: NN 与 NNN 均 j = 0..N-1，格点取 mod N（字面定义；N=4 的 J2 重复
         计数是已声明约定。N=2 PBC 的 NNN 键 (j,j) 按"比特必相异才翻转"规则
         不产生非对角元，仅贡献对角 Jz*(b_j-1/2)^2——同样按字面实现）。

_mutant（与 src 同名同义）
-------------------------
    "drop_J2"   去掉全部 NNN 键；
    "flip_sign" 仅键 (0,1) 的 J1 系数取负（三分量同取负，即 Jxy、Jz 都变号）；
    "add_wrap"  在 OBC 之上额外加回绕键 (0, N-1) 的 J1 项；
    其它取值一律 raise ValueError。

全部数值为 float64；无全局可变状态。
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

__all__ = [
    "ref_ground_state_full",
    "ref_ground_state_sector",
    "ref_dimer_state_full",
    "ref_entropy_cut",
    "ref_spectrum_full",
    "ref_hamiltonian_dense",
]

_VALID_MUTANTS = ("drop_J2", "flip_sign", "add_wrap")


# ----------------------------------------------------------------------
# 内部工具
# ----------------------------------------------------------------------
def _check_mutant(_mutant):
    """校验 _mutant 取值；未知值 raise ValueError。"""
    if _mutant is not None and _mutant not in _VALID_MUTANTS:
        raise ValueError(
            f"未知 _mutant={_mutant!r}，合法取值为 {_VALID_MUTANTS} 或 None"
        )
    return _mutant


def _bond_list(N, J1, J2, delta, pbc=False, _mutant=None):
    """生成键列表 [(a, b, Jxy, Jz), ...]（位运算构造矩阵元的唯一输入）。

    NN 键 (Jxy, Jz) = (J1, J1*delta)；NNN 键 = (J2, J2*delta)。
    pbc=True 时两组键均取 j = 0..N-1（mod N，字面定义，含已声明的重复计数）。
    _mutant 语义见模块 docstring。
    """
    _check_mutant(_mutant)
    if pbc:
        nn = [(j, (j + 1) % N) for j in range(N)]
        nnn = [(j, (j + 2) % N) for j in range(N)]
    else:
        nn = [(j, j + 1) for j in range(N - 1)]    # j = 0..N-2（含端点）
        nnn = [(j, j + 2) for j in range(N - 2)]   # j = 0..N-3（含端点，共 N-2 条）

    bonds = []
    for (a, b) in nn:
        jxy, jz = float(J1), float(J1) * float(delta)
        if _mutant == "flip_sign" and (a, b) == (0, 1):
            jxy, jz = -jxy, -jz
        bonds.append((a, b, jxy, jz))
    if _mutant != "drop_J2":
        for (a, b) in nnn:
            bonds.append((a, b, float(J2), float(J2) * float(delta)))
    if _mutant == "add_wrap":
        # 字面语义：在（OBC 的）键集合上追加回绕键 (0, N-1) 的 J1 项
        bonds.append((0, N - 1, float(J1), float(J1) * float(delta)))
    return bonds


def _apply_bonds_dense(N, bonds) -> np.ndarray:
    """在 2^N 维全空间上按位运算逐键生成稠密 H（float64）。

    每条键一趟向量化：对角 Sz Sz 直接累加；非对角在 b_a≠b_b 的子集上
    翻转两比特散射（每键内 (行,列) 两两唯一，fancy += 安全）。
    """
    dim = 1 << N
    s = np.arange(dim, dtype=np.int64)
    H = np.zeros((dim, dim), dtype=np.float64)
    for (a, b, jxy, jz) in bonds:
        ba = (s >> a) & 1
        bb = (s >> b) & 1
        # Sz_a Sz_b 对角项
        H[s, s] += jz * (ba - 0.5) * (bb - 0.5)
        # 翻转项：b_a ≠ b_b ⇔ 非零矩阵元 Jxy/2，目标态 = 源态翻两个比特
        flip = (ba ^ bb).astype(bool)
        if flip.any():
            src = s[flip]
            dst = src ^ ((1 << a) | (1 << b))
            H[dst, src] += jxy / 2.0
    return H


def _sector_basis(N, nup) -> np.ndarray:
    """popcount(s) == nup 的整数集合（升序），作为 Sz_tot 守恒扇区的基。"""
    s = np.arange(1 << N, dtype=np.int64)
    c = np.zeros_like(s)
    for j in range(N):
        c += (s >> j) & 1
    return s[c == nup]


def _apply_bonds_sector(basis, bonds) -> sp.csr_matrix:
    """在扇区基（升序整数数组）上按位运算逐键生成稀疏 H（COO → csr）。

    翻转保持 popcount 不变，目标整数仍在扇区内；用 searchsorted（基升序）
    把目标整数映回扇区列下标。跨键的重复 (行,列) 由 tocsr 求和解决。
    """
    d = basis.size
    rows, cols, vals = [], [], []
    idx = np.arange(d, dtype=np.int64)
    for (a, b, jxy, jz) in bonds:
        ba = (basis >> a) & 1
        bb = (basis >> b) & 1
        rows.append(idx)
        cols.append(idx)
        vals.append(jz * (ba - 0.5) * (bb - 0.5))
        flip = (ba ^ bb).astype(bool)
        if flip.any():
            src = idx[flip]
            dst_s = basis[src] ^ ((1 << a) | (1 << b))
            dst = np.searchsorted(basis, dst_s)  # 基升序 → 下标唯一
            rows.append(dst)
            cols.append(src)
            vals.append(np.full(src.size, jxy / 2.0, dtype=np.float64))
    data = np.concatenate(vals)
    H = sp.coo_matrix(
        (data, (np.concatenate(rows), np.concatenate(cols))),
        shape=(d, d),
        dtype=np.float64,
    )
    return H.tocsr()


# ----------------------------------------------------------------------
# 公开接口（签名冻结自 conventions API specification）
# ----------------------------------------------------------------------
def ref_hamiltonian_dense(N, J1, J2, delta, pbc=False, _mutant=None) -> np.ndarray:
    """全空间稠密哈密顿量（2^N × 2^N，float64），N ≤ 12（接口约定）。

    与 ref_ground_state_full 用同一套逐比特构造（_bond_list + _apply_bonds_dense
    的公开封装），供 tests 做 src↔ref 矩阵元级双源对拍。
    退化角落声明：N=2 且 pbc=True、J2≠0 时，NNN 自键 (j,(j+2) mod 2)=(j,j)
    按"比特相异才翻转"的字面规则只贡献对角项 Jz·(b_j−1/2)^2（本模块照算）；
    src 的同名函数对非零 J2 的该情形 raise ValueError 拒绝构造。两种处理都与
    接口约定"字面定义"相容，且不被任何锚点/对拍组合触及，特此声明。
    """
    if not (isinstance(N, (int, np.integer)) and 2 <= int(N) <= 12):
        raise ValueError(f"ref_hamiltonian_dense 仅支持 2 ≤ N ≤ 12，收到 N={N!r}")
    _check_mutant(_mutant)
    N = int(N)
    bonds = _bond_list(N, J1, J2, delta, pbc=pbc, _mutant=_mutant)
    return _apply_bonds_dense(N, bonds)


def ref_ground_state_full(N, J1, J2, delta, pbc=False, _mutant=None):
    """全空间（2^N 维）稠密 ED 基态（N ≤ 12）。

    逐比特生成稠密 H 后用 np.linalg.eigh 求最低本征对。
    返回 (E0, psi)：E0 为 float，psi 为长度 2^N 的 float64 本征矢
    （简并时 eigh 给出该子空间的一个确定代表，比较须用 |⟨a|b⟩|）。
    """
    if not (isinstance(N, (int, np.integer)) and 2 <= int(N) <= 12):
        raise ValueError(f"全空间稠密 ED 仅支持 2 ≤ N ≤ 12，收到 N={N!r}")
    _check_mutant(_mutant)
    bonds = _bond_list(int(N), J1, J2, delta, pbc=pbc, _mutant=_mutant)
    H = _apply_bonds_dense(int(N), bonds)
    w, v = np.linalg.eigh(H)
    return float(w[0]), v[:, 0].copy()


def ref_ground_state_sector(N, J1, J2, delta, nup=None, pbc=False, _mutant=None):
    """Sz_tot 守恒扇区（popcount == nup，默认 N//2）的稀疏 ED 基态（N ≤ 20）。

    逐比特生成 COO → csr，再 scipy.sparse.linalg.eigsh(k=1, which="SA")，
    v0 显式取全 1 向量 / √dim（C5 确定性约定，不依赖全局随机态）。
    返回 (E0, psi_sector)：psi_sector 按"升序扇区整数基"排序。
    """
    if not (isinstance(N, (int, np.integer)) and 2 <= int(N) <= 20):
        raise ValueError(f"扇区稀疏 ED 仅支持 2 ≤ N ≤ 20，收到 N={N!r}")
    _check_mutant(_mutant)
    N = int(N)
    if nup is None:
        nup = N // 2
    nup = int(nup)
    if not (0 <= nup <= N):
        raise ValueError(f"nup={nup} 超出 [0, N]={0, N}")
    basis = _sector_basis(N, nup)
    d = basis.size
    if d == 0:
        raise ValueError(f"N={N}, nup={nup} 的扇区为空")
    bonds = _bond_list(N, J1, J2, delta, pbc=pbc, _mutant=_mutant)
    H = _apply_bonds_sector(basis, bonds)
    if d == 1:
        # 一维扇区没有翻转自由度，eigsh 无法工作（要求 k < n），直接取对角元
        return float(H.toarray()[0, 0]), np.ones(1, dtype=np.float64)
    v0 = np.ones(d, dtype=np.float64) / np.sqrt(d)
    w, v = eigsh(H, k=1, which="SA", v0=v0)
    return float(w[0]), v[:, 0].copy()


def ref_dimer_state_full(N) -> np.ndarray:
    """MG 二聚体乘积态 |D0⟩（全空间 2^N 向量，N 为偶数，否则 ValueError）。

        |D0⟩ = ∏_{m=0}^{N/2-1} (|↑⟩_{2m}|↓⟩_{2m+1} - |↓⟩_{2m}|↑⟩_{2m+1}) / √2

    归一化推导：每个比特对 (b_{2m}, b_{2m+1}) 相异时该对贡献 ±1/√2、相同时
    振幅为 0；N/2 个对相乘得 ±(1/√2)^{N/2} = ±2^{-N/4}。非零分量共 2^{N/2}
    个（每对两种取法），每个模方 2^{-N/2}，故 ‖D0‖² = 2^{N/2}·2^{-N/2} = 1。
    符号规则：因子 (1 - 2·b_{2m+1})，即 (↑↓)→+1、(↓↑)→-1（与定义式一致）。
    """
    if not (isinstance(N, (int, np.integer)) and int(N) >= 2 and int(N) % 2 == 0):
        raise ValueError(f"二聚体态要求 N 为正偶数，收到 N={N!r}")
    N = int(N)
    dim = 1 << N
    s = np.arange(dim, dtype=np.int64)
    amp = np.ones(dim, dtype=np.float64)
    zero = np.zeros(dim, dtype=bool)
    for m in range(N // 2):
        b0 = (s >> (2 * m)) & 1
        b1 = (s >> (2 * m + 1)) & 1
        same = (b0 ^ b1) == 0
        zero |= same
        # 比特相异时的对因子：↑↓ 给 +1、↓↑ 给 -1（same 的位置稍后整体置零）
        amp *= np.where(same, 1.0, 1.0 - 2.0 * b1)
    amp[zero] = 0.0
    amp *= 2.0 ** (-N / 4.0)
    return amp


def ref_entropy_cut(psi_full, N, cut) -> float:
    """全空间波函数在切口 cut 处的纠缠熵 S = -Σ s² ln s²（自然对数，nat）。

    分组：整数 s = Σ b_j 2^j 中，A = 前 cut 个格点 = 低 cut 位 → 行下标
    s mod 2^cut；B = 其余 N-cut 位 → 列下标 s >> cut。s → (行, 列) 是双射，
    与 psi.reshape(2^cut, -1)（C 序）完全一致（conventions C2）。

    说明：任何把 A（或 B）的格点重排的分组只是对矩阵左（右）乘一个置换矩阵，
    M → P·M·Q，奇异值不变，因此熵与 A/B 内部的比特顺序无关——本函数用显式
    整数→(行,列) 映射数组实现，不做 reshape。

    0 自动为 0：奇异值平方 p < 1e-300 视为 0，不参与求和。
    """
    psi = np.asarray(psi_full, dtype=np.float64).ravel()
    N = int(N)
    cut = int(cut)
    dim = 1 << N
    if psi.size != dim:
        raise ValueError(f"psi 长度 {psi.size} != 2^N = {dim}")
    if not (0 <= cut <= N):
        raise ValueError(f"cut={cut} 超出 [0, N]=[{0}, {N}]")
    s = np.arange(dim, dtype=np.int64)
    rows = s & ((1 << cut) - 1)  # A：格点 0..cut-1（低位）
    cols = s >> cut              # B：格点 cut..N-1（高位）
    M = np.zeros((1 << cut, 1 << (N - cut)), dtype=np.float64)
    M[rows, cols] = psi          # 双射散射，无重复下标
    sv = np.linalg.svd(M, compute_uv=False)
    p = sv * sv
    p = p[p > 1e-300]
    return float(-np.sum(p * np.log(p)))


def ref_spectrum_full(N, J1, J2, delta, pbc=False) -> np.ndarray:
    """全空间完整能谱（升序 ndarray，float64；仅小 N 自检用，无 _mutant）。"""
    if not (isinstance(N, (int, np.integer)) and 2 <= int(N) <= 12):
        raise ValueError(f"全谱仅支持 2 ≤ N ≤ 12，收到 N={N!r}")
    bonds = _bond_list(int(N), J1, J2, delta, pbc=pbc)
    H = _apply_bonds_dense(int(N), bonds)
    return np.linalg.eigvalsh(H)
