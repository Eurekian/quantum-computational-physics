# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""精确对角化（ED）工具：基态求解、能量方差、厄米性缺陷。

约定（standard conventions）：稀疏/LinearOperator 求基态一律
eigsh(k=1, which="SA") 且显式给定 v0（缺省用全 1 向量归一化），保证确定性、
可复现；稠密矩阵用 eigh 取最低本征对。
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# LinearOperator 求厄米性缺陷时逐基矢稠密装配的维数上限（防内存失控）
_DENSE_ASSEMBLY_LIMIT = 4096


def ground_state(H, v0=None):
    """求 H 的基态，返回 (E0, psi)。

    参数
    ----
    H : np.ndarray（稠密）| scipy 稀疏矩阵 | scipy.sparse.linalg.LinearOperator
        厄米哈密顿量。
    v0 : ndarray 或 None
        eigsh 初值（仅稀疏/LinearOperator 路径使用）；None 时取全 1 向量
        归一化（确定性要求，不依赖全局随机态）。

    说明
    ----
    稠密走 np.linalg.eigh 取最低本征对；稀疏/LinearOperator 走
    eigsh(k=1, which="SA")。返回的本征矢归一化；符号/简并子空间取向有自由
    度，比较时请用 |<a|b>|、能量或不变量（约定 C4）。
    """
    if isinstance(H, np.ndarray):
        w, v = np.linalg.eigh(H)
        return float(w[0]), v[:, 0].copy()
    if not (sp.issparse(H) or isinstance(H, spla.LinearOperator)):
        raise TypeError(
            f"H 必须为 ndarray/稀疏矩阵/LinearOperator，得到 {type(H).__name__}"
        )
    n = H.shape[0]
    if n == 1:
        # eigsh 要求 k < n；1 维情形直接给出唯一解
        e = float((H @ np.ones(1, dtype=np.float64))[0])
        return e, np.ones(1, dtype=np.float64)
    if v0 is None:
        v0 = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
    w, v = spla.eigsh(H, k=1, which="SA", v0=v0)
    return float(w[0]), v[:, 0].copy()


def energy_variance(H, psi) -> float:
    """能量方差 <psi|H^2|psi> - <psi|H|psi>^2（H 需厄米）。

    对厄米 H 与 e=<psi|H|psi> 有 <(H-e)^2> = <H^2> - e^2，故用残差模方
    ||H psi - e psi||^2 计算（避免 <H^2> 与 e^2 相减的灾难性消去，本征态
    可达 ~1e-28 而非 ~1e-15）；只需一次 matvec，H 可为稠密/稀疏矩阵或
    LinearOperator。
    """
    psi = np.asarray(psi)
    w = H @ psi
    e = float(np.vdot(psi, w).real)
    r = w - e * psi
    return float(np.vdot(r, r).real)


def hermiticity_defect(H) -> float:
    """厄米性缺陷 max|H - H^†|。

    稠密/稀疏矩阵直接计算；LinearOperator 在维数 <= 4096 时逐基矢装配稠密
    后计算（更大维数 raise ValueError，防内存失控）。
    """
    if isinstance(H, np.ndarray):
        return float(np.max(np.abs(H - H.conj().T)))
    if sp.issparse(H):
        D = H - H.conj().T
        if D.nnz == 0:
            return 0.0
        return float(np.max(np.abs(D.data)))
    if isinstance(H, spla.LinearOperator):
        n = H.shape[0]
        if n > _DENSE_ASSEMBLY_LIMIT:
            raise ValueError(
                f"LinearOperator 维数 {n} 超过稠密装配上限 {_DENSE_ASSEMBLY_LIMIT}，"
                "无法计算厄米性缺陷"
            )
        Hd = H @ np.eye(n, dtype=np.float64)
        return float(np.max(np.abs(Hd - Hd.conj().T)))
    raise TypeError(
        f"H 必须为 ndarray/稀疏矩阵/LinearOperator，得到 {type(H).__name__}"
    )
