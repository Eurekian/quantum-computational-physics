# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""MPO 的作用与期望值（核心实验 3）：逐格点收缩，禁止拼大矩阵。

收缩顺序（报告与 apply_cost 实测依据）：
  中间量 T 腿序 = (虚拟键 a_j, 已处理出腿 σ'_0..σ'_j, 未处理入腿 σ_{j+1}..σ_{N-1})，
  出腿/入腿内部均为"格点 0 最慢"的张量平铺序（新腿每次追加为最快位）。
  分量数 = D_j · d^{j+1} · d^{N-j-1} = D·2^N（与 j 无关，这正是核心实验 3-4 的要点）。
  单格点乘法量 ≈ 输出分量数 × (D·d) = D²·d·2^N；全程 N·D²·d·2^N。
"""

from __future__ import annotations

import numpy as np

from .mpo import MPO

__all__ = ["mpo_apply", "mpo_expectation", "expectation_network",
           "contract_dense", "hermiticity_violation", "apply_cost"]


def _check_psi(psi, N: int) -> np.ndarray:
    psi = np.asarray(psi)
    if psi.shape != (2**N,):
        raise ValueError(f"psi 形状应为 ({2**N},)，得到 {psi.shape}")
    return psi.astype(np.complex128, copy=False)


def mpo_apply(mpo: MPO, psi: np.ndarray) -> np.ndarray:
    """H|ψ⟩：逐格点收缩（首格点折入 e_start，末格点折入 e_end）。"""
    N, d = mpo.N, 2
    psi = _check_psi(psi, N)
    t = psi.reshape([d] * N)

    W0 = mpo.Ws[0][0]                                  # (d_out, d_in, D1)
    T = np.tensordot(W0, t, axes=([1], [0]))           # (d_out, D1, σ_1..σ_{N-1})
    T = np.moveaxis(T, 1, 0)                           # (D1, σ'_0, σ_1..σ_{N-1})
    for j in range(1, N):
        Wj = mpo.Ws[j]                                 # (D_{j-1}, d, d, D_j)
        Dl, Dnew = Wj.shape[0], Wj.shape[3]
        B, Rrest = T.shape[1], 2 ** (N - j - 1)        # B = d^j（出腿积）
        T4 = T.reshape(Dl, B, d, Rrest)                # 拆出 ket 腿 σ_j（最快）
        X = np.tensordot(T4, Wj, axes=([0, 2], [0, 2]))    # (B, Rrest, σ'_j, D_j)
        T = np.transpose(X, (3, 0, 2, 1)).reshape(Dnew, B * d, Rrest)  # σ'_j 追加为最快
    vR = np.zeros(mpo.D, dtype=np.complex128)
    vR[-1] = 1.0
    out = np.tensordot(vR, T, axes=([0], [0]))         # (d^N,)
    return out.reshape(2**N)


def mpo_expectation(mpo: MPO, psi: np.ndarray) -> complex:
    """⟨ψ|H|ψ⟩ = ⟨ψ|（MPO 逐格点作用后的态）⟩（无大矩阵）。"""
    psi = _check_psi(psi, mpo.N)
    return complex(np.vdot(psi, mpo_apply(mpo, psi)))


def expectation_network(mpo: MPO, psi: np.ndarray) -> complex:
    """⟨ψ|H|ψ⟩ 的第二条独立路径：bra/ket 双缩并网络。

    中间量 T 腿序 (a_j, bra 已处理腿 σ'_0..σ'_{j-1}, ket 已处理腿 σ_0..σ_{j-1})，
    分量数 D·4^j（比 apply 贵一个 2^N 因子——报告的代价对比用）。
    """
    N, d = mpo.N, 2
    psi = _check_psi(psi, N)

    T = mpo.Ws[0][0].transpose(2, 0, 1)                # (D1, σ'_0, σ_0)
    for j in range(1, N):
        Wj = mpo.Ws[j]
        Dl, Dnew = Wj.shape[0], Wj.shape[3]
        B = T.shape[1]                                 # bra 积 d^j
        K = T.shape[2]                                 # ket 积 d^j
        T3 = T.reshape(Dl, B, K)
        X = np.tensordot(T3, Wj, axes=([0], [0]))      # (B, K, σ'_j, σ_j, D_j)
        T = np.transpose(X, (4, 0, 2, 1, 3)).reshape(Dnew, B * d, K * d)
    vR = np.zeros(mpo.D, dtype=np.complex128)
    vR[-1] = 1.0
    core = np.tensordot(vR, T, axes=([0], [0]))        # (d^N bra, d^N ket)
    return complex(np.tensordot(np.tensordot(core, psi.conj(), axes=([0], [0])),
                                psi, axes=([0], [0])))


def contract_dense(mpo: MPO) -> np.ndarray:
    """把 MPO 收缩成 2^N×2^N 稠密矩阵（张量平铺序）。

    ⚠ 仅校检/演示用（核心实验 1 的逐元素对照、能量对拍）。构造路径不经过本函数。
    内存不变式：N<=10（2^12 的稠密矩阵 268MB，禁）。
    """
    N, d = mpo.N, 2
    if N > 10:
        raise ValueError(f"contract_dense 仅允许 N<=10（稠密 2^N×2^N 内存不变式），得到 N={N}；"
                         "逐格点作用请用 mpo_apply/mpo_expectation")
    M = mpo.Ws[0][0]                                   # (d_out, d_in, D1)，e_start 选行 0
    for j in range(1, N):
        Wj = mpo.Ws[j]
        X = np.tensordot(M, Wj, axes=([2], [0]))       # (O, I, σ'_j, σ_j, D')
        O, I = M.shape[0], M.shape[1]
        M = np.transpose(X, (0, 2, 1, 3, 4)).reshape(O * d, I * d, Wj.shape[3])
    vR = np.zeros(mpo.D, dtype=np.complex128)
    vR[-1] = 1.0
    return np.tensordot(M, vR, axes=([2], [0])).reshape(2**N, 2**N)


def hermiticity_violation(H: np.ndarray) -> float:
    """max |H - H^†|（校检1 第一条）。"""
    H = np.asarray(H)
    return float(np.abs(H - H.conj().T).max())


def apply_cost(mpo: MPO) -> dict:
    """核心实验 3-4 的代价实测：中间量形状/分量数、逐格点乘法量、对照稠密乘法。

    FLOPs 口径：一步 tensordot 的代价 ≈ 输出分量数 × 收缩指标积（下界估计）。
    """
    N, d = mpo.N, 2
    intermediates, flops = [], 0
    # 模拟 mpo_apply 的形状轨迹（不搬数据）
    D1 = mpo.Ws[0].shape[3]
    shapes = [(D1, d, 2 ** (N - 1))]
    for j in range(1, N):
        Wj = mpo.Ws[j]
        Dl, Dnew = Wj.shape[0], Wj.shape[3]
        B, Rrest = shapes[-1][1], shapes[-1][2]
        # 输出分量 × 收缩积 (D_{j-1} · d)
        flops += (Dnew * B * d * Rrest) * (Dl * d)
        shapes.append((Dnew, B * d, Rrest))
    intermediates = [{"site_j": j, "shape": s, "components": int(np.prod(s))}
                     for j, s in enumerate(shapes)]
    return {
        "N": N, "D_mpo": mpo.D, "d": d,
        "intermediate_T": intermediates,
        "max_intermediate_components": int(max(x["components"] for x in intermediates)),
        "flops_apply_total_est": int(flops),
        "flops_dense_matvec_est": int((2**N) * (2**N) * 2),   # 逐元素乘加
        "note_mps_input": "若输入是键维 χ 的 MPS：逐格点收缩代价 O(N·D²·χ²·d²)，"
                          "输出键维 D·χ（多项式、与 2^N 无关）",
    }
