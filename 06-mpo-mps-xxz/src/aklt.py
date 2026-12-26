# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""AKLT 态与母哈密顿量（拓展实验 3 + 附加问）。

约定：自旋1 局域基 (|+1>,|0>,|-1>) = (0,1,2)；ε 与 A 张量用规格原式（不归一化，
态最后统一除范数）；开边界，链上 N-1 个 ε 插在格点之间，两端不插（标准构造）。
N<=8 时用稠密/稀疏混合（3^8=6561：母哈密顿量走稀疏，其余稠密向量）。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .basis import _check_N

__all__ = ["spin1_ops", "aklt_tensors", "aklt_state", "sdot_matrix",
           "projector_S", "parent_hamiltonian_sparse", "bond_weights",
           "ground_space_and_s2", "local_bond_expectation"]

_MAX_N = 8


def spin1_ops() -> dict:
    """自旋1 算符（局域基 0,1,2 = +1,0,-1）。"""
    Sz = np.diag([1.0, 0.0, -1.0]).astype(np.complex128)
    Sp = np.sqrt(2.0) * np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.complex128)
    Sm = Sp.conj().T
    return {"I": np.eye(3, dtype=np.complex128), "Sz": Sz, "Sp": Sp, "Sm": Sm,
            "Sx": 0.5 * (Sp + Sm), "Sy": -0.5j * (Sp - Sm)}


def aklt_tensors() -> dict:
    """A[+1], A[0], A[-1]（2x2）与 ε（规格/标准构造 原式）。"""
    return {
        1: np.array([[1, 0], [0, 0]], dtype=np.complex128),
        0: np.array([[0, 1], [1, 0]], dtype=np.complex128) / np.sqrt(2.0),
        -1: np.array([[0, 0], [0, 1]], dtype=np.complex128),
        "eps": np.array([[0, 1], [-1, 0]], dtype=np.complex128),
    }


def aklt_state(N: int) -> np.ndarray:
    """|ψ> = Σ (A[i1] ε A[i2] ε ... ε A[iN])_{00} |i1...iN>，归一化（张量平铺序）。"""
    from itertools import product
    _check_N(N, 2, _MAX_N, "N")
    T = aklt_tensors()
    psi = np.zeros((3,) * N, dtype=np.complex128)
    for digs in product(range(3), repeat=N):      # digs[j]∈{0,1,2} = 投影+1
        M = T[digs[0] - 1]
        for j in range(1, N):
            M = M @ T["eps"] @ T[digs[j] - 1]
        psi[digs] = M[0, 0]
    psi = psi.reshape(-1)
    return psi / np.linalg.norm(psi)


def _two_site_chain(N: int, O2: np.ndarray, j: int):
    """把两格点算符 O2 (9x9, 作用在相邻 (j,j+1)) 嵌入 N 格点（稀疏）。

    局域序：O2 的基 = (i_j, i_{j+1})，i=0,1,2 对应 +1,0,-1；格点 0=最慢。
    """
    if not 0 <= j <= N - 2:
        raise ValueError(f"键 {(j, j+1)} 越界（N={N}）")
    dim = 3**N
    eye = sp.identity(3, dtype=np.complex128, format="csr")
    left = sp.identity(3**j, dtype=np.complex128, format="csr")
    right = sp.identity(3 ** (N - j - 2), dtype=np.complex128, format="csr")
    return sp.kron(sp.kron(left, sp.csr_matrix(O2), format="csr"), right, format="csr")


def sdot_matrix() -> np.ndarray:
    """两自旋1 的 S_i·S_j（9x9 稠密；本征值 -2,-1,+1 对应 S_ij=0,1,2）。"""
    o = spin1_ops()
    return (np.kron(o["Sx"], o["Sx"]) + np.kron(o["Sy"], o["Sy"])
            + np.kron(o["Sz"], o["Sz"]))


def projector_S(S: int) -> np.ndarray:
    """Π^{S_ij=S}，S∈{0,1,2}：x=S·S 的拉格朗日插值多项式（精确，无简并对角化）。"""
    x = sdot_matrix()
    eig = {0: -2.0, 1: -1.0, 2: 1.0}
    out = np.eye(9, dtype=np.complex128)
    for S0, x0 in eig.items():
        if S0 == S:
            continue
        out = out @ (x - x0 * np.eye(9)) / (eig[S] - x0)
    return out


def parent_hamiltonian_sparse(N: int):
    """H = Σ_j Π^{S=2}_{j,j+1}（稀疏，拓展实验 3）。"""
    _check_N(N, 2, _MAX_N, "N")
    P2 = projector_S(2)
    H = sp.csr_matrix((3**N, 3**N), dtype=np.complex128)
    for j in range(N - 1):
        H = H + _two_site_chain(N, P2, j)
    return H.tocsr()


def bond_weights(psi: np.ndarray, N: int, j: int) -> dict:
    """键 (j,j+1) 的 ⟨Π^{S}⟩ 三权重（psi 归一化，张量平铺序）。"""
    w = {}
    for S in (0, 1, 2):
        P = _two_site_chain(N, projector_S(S), j)
        w[S] = float(np.real(psi.conj() @ (P @ psi)))
    return w


def local_bond_expectation(psi: np.ndarray, N: int, j: int) -> float:
    """⟨S_j·S_{j+1}⟩（附加问）。"""
    Sd = _two_site_chain(N, sdot_matrix(), j)
    return float(np.real(psi.conj() @ (Sd @ psi)))


def ground_space_and_s2(N: int):
    """母哈密顿量零空间（简并度）与该子空间内 S²_tot 的本征值。

    返回 (degeneracy, s2_eigenvalues, ground_vectors)。
    """
    import scipy.sparse.linalg as spla
    _check_N(N, 2, _MAX_N, "N")
    H = parent_hamiltonian_sparse(N)
    dim = 3**N
    # 最小本征值模式（无 LU 分解，仅稀疏 matvec；移位反演版本会因复稀疏 LU 的
    # fill-in 吃 >1.3GB 内存）。v0 固定（确定性）；ARPACK 对简并本征值可能返回
    # 非正交矢 -> 用 SVD 正交归一化。
    vals, vecs = spla.eigsh(H, k=6, which="SA", v0=np.ones(dim) / np.sqrt(dim),
                            maxiter=20000, tol=0)
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    mask = np.abs(vals) < 1e-9
    deg = int(mask.sum())
    # 精简 SVD（full_matrices=False）：默认全 SVD 会返回 6561x6561 的 U（~688MB）
    U, sv, _ = np.linalg.svd(vecs[:, mask], full_matrices=False)
    V = U[:, : int(np.sum(sv > 1e-10))]
    # S²_tot = Sx²+Sy²+Sz²（全链）
    o = spin1_ops()
    dim = 3**N
    S2 = sp.csr_matrix((dim, dim), dtype=np.complex128)
    for comp in ("Sx", "Sy", "Sz"):
        Stot = sp.csr_matrix((dim, dim), dtype=np.complex128)
        for j in range(N):
            left = sp.identity(3**j, dtype=np.complex128, format="csr")
            right = sp.identity(3 ** (N - j - 1), dtype=np.complex128, format="csr")
            Stot = Stot + sp.kron(sp.kron(left, sp.csr_matrix(o[comp]), format="csr"),
                                  right, format="csr")
        S2 = S2 + Stot @ Stot
    M = np.asarray(V.conj().T @ (S2 @ V))               # 稀疏@稠密 -> ndarray
    return deg, np.linalg.eigvalsh(M), V
