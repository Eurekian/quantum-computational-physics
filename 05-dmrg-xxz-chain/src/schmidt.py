# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Schmidt 分解、纠缠熵与两种截断（密度矩阵 vs 能量/NRG）的对比层。

覆盖基准实验核心实验 2（两种截断对比的核心计算）、校检 2 的 S(l) 剖面部分、
拓展实验 1 的计算内核。约定见 standard conventions 与标准第 15/18/19/20 页：
    Schmidt 分解  |ψ⟩ = Σ_α s_α |u_α⟩_A |v_α⟩_B（s_α 降序非负，Σ s_α² = 1）
    纠缠熵        S = −Σ_α s_α² ln s_α²（自然对数 nat，0·ln0 ≡ 0）
    截断弃权      ε = 1 − Σ_{α≤m} s_α²
    SVD 与 EVD 截断等价（ρ_A = M M† 的本征值 = s_α²，Eckart–Young 最优性）

指标序的关键推导（为什么是 reshape(2^(N−cut), 2^cut).T）
--------
整数基矢 s = Σ_j b_j 2^j 中格点 0 = 最低位 = 最快指标（约定 C2；与
src.xxz_chain 的 kron 链一致：最左/最慢因子对应最大格点编号）。因此
    psi.reshape(2^(N−cut), 2^cut, order="C")
的行 = 高位比特 = 格点 cut..N−1（右侧 B），列 = 低位比特 = 格点 0..cut−1
（左侧 A）。转置后得到的切口矩阵
    M[A, B] = psi.reshape(2^(N−cut), 2^cut).T，即 M[iA, iB] = psi[(iB << cut) | iA]
恰以"前 cut 个格点（左侧 A）为行、其余（右侧 B）为列"——与 ref.ref_ed.
ref_entropy_cut 的显式整数分组逐元素相同。奇异值对转置不变，Schmidt 值
只依赖二分方式本身；本模块统一持有 M[A, B]，使 SVD 的 U 列恰为 A 侧
Schmidt 矢量 |u_α⟩（truncation_comparison 直接可用）。

注意：若直接 reshape(2^cut, 2^(N−cut)) 而不转置，行将变成"最后 cut 个
格点"，算出的是镜像切口 N−cut 处的 Schmidt 值——对反射对称态两者相同，
对一般态（如随机态）不同。本模块按"cut = 左侧格点数"的字面语义实现；
tests/test_schmidt.py 的随机态对拍可甄别镜像错误。
"""

from __future__ import annotations

import numpy as np

from .xxz_chain import hamiltonian_dense

__all__ = [
    "schmidt_values",
    "entropy_from_weights",
    "entanglement_entropy",
    "entropy_profile",
    "half_chain_hamiltonian",
    "truncation_comparison",
]

_MAX_N = 20          # 全空间向量 2^N 的实际上限（与 sector ED 一致）
_WEIGHT_TOL = 1e-10  # entropy_from_weights 的 Σw = 1 容差（接口约定）
_TINY = 1e-300       # w < 1e-300 视为 0（0·ln0≡0，文献）
_HERM_TOL = 1e-10    # H_A 厄米性检查容差


# ---------------------------------------------------------------- 内部工具

def _check_N(N, upper: int = _MAX_N) -> int:
    """校验 N 为 int 且 2 <= N <= upper，否则 raise ValueError。"""
    if not isinstance(N, (int, np.integer)) or isinstance(N, bool):
        raise ValueError(f"N 必须为 int，得到 {type(N).__name__}: {N!r}")
    if not 2 <= int(N) <= upper:
        raise ValueError(f"N 必须满足 2 <= N <= {upper}，得到 N={N}")
    return int(N)


def _check_cut(cut, N: int) -> int:
    """校验 cut 为 int 且 0 <= cut <= N，否则 raise ValueError。"""
    if not isinstance(cut, (int, np.integer)) or isinstance(cut, bool):
        raise ValueError(f"cut 必须为 int，得到 {type(cut).__name__}: {cut!r}")
    if not 0 <= int(cut) <= N:
        raise ValueError(f"cut 必须满足 0 <= cut <= N={N}，得到 cut={cut}")
    return int(cut)


def _as_psi(psi_full, N: int) -> np.ndarray:
    """规整波函数为一维 float64/complex128 数组，校验长度 == 2^N。"""
    psi = np.asarray(psi_full)
    if psi.ndim != 1:
        psi = psi.ravel()
    if psi.size != 1 << N:
        raise ValueError(
            f"psi_full 应为长度 2^N={1 << N} 的一维数组，"
            f"得到 size={psi.size}"
        )
    if np.iscomplexobj(psi):
        return psi.astype(np.complex128, copy=False)
    return psi.astype(np.float64)


def _cut_matrix(psi: np.ndarray, N: int, cut: int) -> np.ndarray:
    """切口矩阵 M[A, B]（A=前 cut 个格点=低位比特=行；B=其余=高位=列）。

    M[iA, iB] = psi[(iB << cut) | iA]（推导见模块 docstring）。返回连续
    存储的副本，供 SVD/投影直接使用。
    """
    return np.ascontiguousarray(
        psi.reshape(1 << (N - cut), 1 << cut).T
    )


# ---------------------------------------------------------------- 公开接口

def schmidt_values(psi_full: np.ndarray, N: int, cut: int) -> np.ndarray:
    """全空间波函数在切口 cut（=左侧格点数）处的 Schmidt 值（降序，float64）。

    参数
    ----
    psi_full : 长度 2^N 的波函数（整数基矢 s = Σ b_j 2^j，格点 0 = 最低位）。
        归一化时返回值满足 Σ s_α² = 1（未归一化输入按比例缩放，不自欺）。
    N : 链长（2 <= N <= 20）。
    cut : 左侧格点数 l（0 <= cut <= N；cut=0/N 为平凡切口，返回单值）。

    实现
    ----
    切口矩阵 M[A, B]（见模块 docstring，A=前 cut 个格点为行）后取
    np.linalg.svd 的奇异值（numpy 保证降序）。
    """
    N = _check_N(N)
    cut = _check_cut(cut, N)
    psi = _as_psi(psi_full, N)
    M = _cut_matrix(psi, N, cut)
    return np.linalg.svd(M, compute_uv=False)


def entropy_from_weights(w: np.ndarray) -> float:
    """概率权重 w（如 s² 或 ρ 本征值，任意次序）的熵 S = −Σ w ln w（nat）。

    0·ln0 ≡ 0：w < 1e-300（含数值零、下溢与微小负数）视为 0，不参与求和，
    不会产生 nan/inf（文献）。断言 |Σw − 1| <= 1e-10 且每个
    w ∈ [0, 1+容差]，违规 raise ValueError（信息含实测值）。
    """
    if np.iscomplexobj(np.asarray(w)):
        raise ValueError("w 必须为实数概率权重，不接受复数")
    w = np.asarray(w, dtype=np.float64).ravel()
    total = float(w.sum())
    if not np.isfinite(total) or abs(total - 1.0) > _WEIGHT_TOL:
        raise ValueError(
            f"权重和必须为 1（±{_WEIGHT_TOL:g}），实测 Σw={total!r}"
        )
    if np.any(w < -_WEIGHT_TOL) or np.any(w > 1.0 + _WEIGHT_TOL):
        raise ValueError(
            f"概率权重必须落在 [0, 1]（±{_WEIGHT_TOL:g}），"
            f"实测 min={float(w.min())!r}, max={float(w.max())!r}"
        )
    pos = w[w > _TINY]
    if pos.size == 0:
        return 0.0  # Σw=1 已通过检查，此分支仅为防御
    return float(-np.sum(pos * np.log(pos)))


def entanglement_entropy(psi_full, N: int, cut: int) -> float:
    """psi 在切口 cut（左侧格点数）处的纠缠熵 S = −Σ s² ln s²（nat）。

    等价于 ρ_A = Tr_B|ψ⟩⟨ψ| 的冯·诺依曼熵；要求 psi 归一化（经
    entropy_from_weights 的 Σw=1 断言强制）。cut=0/N 返回 0。
    """
    return entropy_from_weights(schmidt_values(psi_full, N, cut) ** 2)


def entropy_profile(psi_full, N: int) -> np.ndarray:
    """纠缠熵剖面 [S(1), S(2), ..., S(N−1)]（长度 N−1 的 float64 数组）。"""
    N = _check_N(N)
    psi = _as_psi(psi_full, N)
    return np.array(
        [entanglement_entropy(psi, N, l) for l in range(1, N)],
        dtype=np.float64,
    )


def half_chain_hamiltonian(N, J1, J2, delta, cut) -> np.ndarray:
    """左半链（前 cut 个格点 0..cut−1）自身的哈密顿量 H_A（2^cut 阶方阵）。

    NN 键 j = 0..cut−2、NNN 键 j = 0..cut−3，每键
    (Jxy/2)(Sp_a Sm_b + Sm_a Sp_b) + Jz·Sz_a Sz_b（NN: Jz = J1·delta；
    NNN: Jz = J2·delta）——恰为整链哈密顿量限制在左侧 cut 个格点上的开边界
    链，与 xxz_chain 的 OBC 键规则逐键相同，故 2 <= cut <= 12 直接复用
    hamiltonian_dense(cut, J1, J2, delta)（同键序同算术）。cut=1 无键 →
    2×2 零矩阵；cut=0 → 1×1 零矩阵。N 仅用于校验 cut <= N（不设上限，
    与块哈密顿量的实际尺寸由 cut 决定一致）。
    """
    if not isinstance(N, (int, np.integer)) or isinstance(N, bool):
        raise ValueError(f"N 必须为 int，得到 {type(N).__name__}: {N!r}")
    if int(N) < 2:
        raise ValueError(f"N 必须 >= 2，得到 N={N}")
    cut = _check_cut(cut, int(N))
    if cut == 0:
        return np.zeros((1, 1), dtype=np.float64)
    if cut == 1:
        return np.zeros((2, 2), dtype=np.float64)
    return hamiltonian_dense(cut, J1, J2, delta, pbc=False)


def truncation_comparison(psi_full, N, cut, H_full, H_A, m_list) -> list:
    """核心实验 2 核心：同一精确态在切口 cut 处的两种 rank-m 截断对比。

    参数
    ----
    psi_full : (2^N,) 归一化波函数（如 ED 精确基态）。
    H_full : (2^N, 2^N) 全链哈密顿量（稠密 ndarray 或稀疏矩阵，需支持
        ``H @ psi``）。
    H_A : (2^cut, 2^cut) 左半链块哈密顿量（half_chain_hamiltonian 输出，
        需厄米，缺陷 <= 1e-10）。
    m_list : 截断维数列表，每个 m 为 >= 1 的 int。

    每种截断（对每个 m）
    --------------------
    密度矩阵截断（= 保留前 m 大 Schmidt 值，Eckart–Young 最优）：
        |ψ_m⟩ = Σ_{α<=m} s_α |u_α⟩_A |v_α⟩_B（再归一化）
    能量截断（NRG 式）：
        P = H_A 最低 m 个本征矢按列组成；|ψ_m⟩ = (P⊗I_B) P† |ψ⟩（再归一化）
    两者能量同为 E = ⟨ψ_m|H_full|ψ_m⟩ / ⟨ψ_m|ψ_m⟩。

    返回（list[dict]，键固定）
    ------------------------
    "m"             截断维数（int）
    "E_dm"          密度矩阵截断能量
    "err_dm"        |E_dm − E0|，其中 E0 = ⟨ψ|H_full|ψ⟩
    "E_nrg"         能量截断能量
    "err_nrg"       |E_nrg − E0|
    "discarded_dm"  1 − Σ_{α<=m} s_α²（密度矩阵口径弃权重量）
    "overlap_dm"    |⟨ψ_m^{dm}|ψ⟩|（取模，符号/简并子空间自由度无关，约定 C4）
    "overlap_nrg"   |⟨ψ_m^{nrg}|ψ⟩|

    说明
    ----
    Eckart–Young（文献）保证密度矩阵截断在一切 rank-m A 侧投影中
    同时最小化态误差、最大化与 |ψ⟩ 的重叠，故恒有 err_dm <= err_nrg、
    overlap_dm >= overlap_nrg 且恒等式 overlap_dm = sqrt(1 − discarded_dm)
    ——这些属于测试断言的物理内容，本函数不做任何人为强制。m 超过可用
    维数时按满秩处理（k = min(m, 维数)）。
    """
    N = _check_N(N)
    cut = _check_cut(cut, N)
    psi = _as_psi(psi_full, N)

    H_A = np.asarray(H_A)
    dA = 1 << cut
    if H_A.shape != (dA, dA):
        raise ValueError(f"H_A 形状应为 ({dA}, {dA})，得到 {H_A.shape}")
    H_A = H_A.astype(np.complex128 if np.iscomplexobj(H_A) else np.float64)
    defect = float(np.max(np.abs(H_A - H_A.conj().T)))
    if defect > _HERM_TOL:
        raise ValueError(f"H_A 厄米性缺陷 {defect!r} 超过 {_HERM_TOL:g}，拒绝 eigh")

    try:
        ms = list(m_list)
    except TypeError:
        raise ValueError(
            f"m_list 必须可迭代，得到 {type(m_list).__name__}: {m_list!r}"
        )
    for m in ms:
        if not isinstance(m, (int, np.integer)) or isinstance(m, bool) or int(m) < 1:
            raise ValueError(f"m 必须为 >= 1 的 int，得到 {m!r}")

    # 切口 SVD（一次）：U 列 = A 侧 Schmidt 矢量 |u_α⟩，Vt 行 = B 侧 |v_α⟩
    M = _cut_matrix(psi, N, cut)
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    # H_A 本征分解（一次）：eigh 升序返回，最低 m 个在前
    _, V_A = np.linalg.eigh(H_A)
    # 参考能量 E0 = ⟨ψ|H_full|ψ⟩（精确基态时即基态能量）
    E0 = float(np.vdot(psi, H_full @ psi).real)

    out = []
    for m in ms:
        m = int(m)
        # ---- 密度矩阵截断：保留前 m 大 Schmidt 分量 ----
        k_dm = min(m, s.size)
        M_dm = (U[:, :k_dm] * s[:k_dm]) @ Vt[:k_dm]
        kept = float(np.sum(s[:k_dm] ** 2))  # = ‖ψ_m‖²（截断前）
        if kept <= _TINY:
            raise ValueError(f"m={m}: 保留 Schmidt 权重 {kept!r} 过小，无法归一化")
        psi_dm = M_dm.T.ravel() / np.sqrt(kept)
        E_dm = float(np.vdot(psi_dm, H_full @ psi_dm).real)

        # ---- 能量截断（NRG 式）：H_A 最低 m 个本征态张成的 A 侧子空间 ----
        k_nrg = min(m, V_A.shape[1])
        P = V_A[:, :k_nrg]
        C = P.conj().T @ M            # (k_nrg, 2^(N-cut))：A 侧系数
        nrm_nrg2 = float(np.sum(np.abs(C) ** 2))  # = ‖(P⊗I)P†ψ‖²
        if nrm_nrg2 <= _TINY:
            raise ValueError(
                f"m={m}: ψ 与 H_A 低能子空间近正交（投影范数²={nrm_nrg2!r}），截断无意义"
            )
        psi_nrg = (P @ C).T.ravel() / np.sqrt(nrm_nrg2)
        E_nrg = float(np.vdot(psi_nrg, H_full @ psi_nrg).real)

        out.append({
            "m": m,
            "E_dm": E_dm,
            "err_dm": abs(E_dm - E0),
            "E_nrg": E_nrg,
            "err_nrg": abs(E_nrg - E0),
            "discarded_dm": 1.0 - kept,
            "overlap_dm": float(abs(np.vdot(psi_dm, psi))),
            "overlap_nrg": float(abs(np.vdot(psi_nrg, psi))),
        })
    return out
