# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Lanczos 三对角化引擎（带全重正交化）。

递推顺序：
    w = H|phi_m>  ->  a_m = <phi_m|w>  ->  w -= a_m*phi_m + b_{m-1}*phi_{m-1}
    ->  （全重正交化：两遍 w -= V V^T w，"twice is enough"） ->  b_m = ||w||
b_m < tol 时提前终止（起始向量张成的不变子空间已穷尽，如严格基态起点 b_0=0）。

记号：alphas = [a_0..a_M]（M+1 个），betas = [b_0..b_{M-1}]（M 个）；
T = tridiag(b_{m-1}, a_m, b_m)；V 按行存（V[m] = |phi_m>）。
校检 ‖H V^T - V^T T‖ 只取前 len(alphas)-1 列（最后一列需要尚未构造的 |phi_{M+1}>，
）。
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class LanczosResult:
    """一次 Lanczos 运行的输出（系数 + 可选基矢组）。"""

    alphas: np.ndarray               # a_0..a_M，长 M+1
    betas: np.ndarray                # b_0..b_{M-1}，长 M（可为空 = 第一步即终止）
    basis_vectors: np.ndarray = None  # V（按行存），shape (M+1, dim)；可能为 None
    converged_by_breakdown: bool = False  # True = b_m < tol 提前终止（不变子空间）
    breakdown_residual: float = None  # 触发提前终止时的残差范数 b_m（< tol）

    def tridiagonal_matrix(self) -> np.ndarray:
        """重构三对角矩阵 T = tridiag(b_{m-1}, a_m, b_m)。"""
        m = len(self.alphas)
        t_mat = np.diag(self.alphas)
        if len(self.betas) > 0:
            off = np.diag(self.betas, 1)
            t_mat = t_mat + off + off.T
        return t_mat

    def ritz_values(self) -> np.ndarray:
        """T 的本征值（升序）；最低 Ritz 值 = ritz_values()[0]。"""
        return np.linalg.eigvalsh(self.tridiagonal_matrix())

    def lowest_ritz_value(self) -> float:
        return float(self.ritz_values()[0])

    def ground_ritz_vector(self) -> np.ndarray:
        """最低 Ritz 值对应的原空间波函数 = V^T y_min（需要保存基矢）。"""
        if self.basis_vectors is None:
            raise RuntimeError("未保存 Lanczos 基矢（store_basis=False）")
        _, eigvecs = np.linalg.eigh(self.tridiagonal_matrix())
        return self.basis_vectors.T @ eigvecs[:, 0]


class LanczosEngine:
    """三项递推 + 全重正交化（防正交性丢失与鬼本征值）。"""

    def __init__(self, apply_H: Callable, dim: int, max_steps: int,
                 reorthogonalize: bool = True, tol: float = 1e-12,
                 store_basis: bool = True):
        self.apply_H = apply_H
        self.dim = int(dim)
        self.max_steps = int(max_steps)
        self.reorthogonalize = bool(reorthogonalize)
        self.tol = float(tol)
        self.store_basis = bool(store_basis)

    def run(self, start_vector: np.ndarray) -> LanczosResult:
        start = np.asarray(start_vector, dtype=np.float64)
        if start.shape != (self.dim,):
            raise ValueError("起始向量维度不匹配")
        norm = np.linalg.norm(start)
        if norm == 0.0:
            raise ValueError("起始向量为零")

        phi = start / norm
        alphas, betas = [], []
        # 预分配基矢矩阵（按行写），重正交化直接用 V[:n_vec] 视图做矩阵运算：
        # 消除"每步把 Python 列表 np.asarray 拼成矩阵"的 O(M^2*dim) 纯拷贝开销
        # （数值上与列表版逐位一致：同样的 (m+1, dim) C 连续内存与同一 gemv 调用序）。
        if self.store_basis:
            v_arr = np.empty((self.max_steps + 1, self.dim), dtype=np.float64)
            v_arr[0] = phi
            n_vec = 1
        v_prev = np.zeros_like(phi)
        b_prev = 0.0
        breakdown = False

        for step in range(self.max_steps):
            w = self.apply_H(phi)
            a_m = float(phi @ w)          # a_m 必须在减法之前用原始 H|phi_m> 算
            alphas.append(a_m)
            w -= a_m * phi + b_prev * v_prev   # 三项递推（漏掉 b_prev 项 => 残差 O(1)）

            if self.reorthogonalize and self.store_basis:
                for _pass in range(2):    # 两遍重正交化（twice is enough）
                    v_mat = v_arr[:n_vec]  # 视图，零拷贝
                    w -= v_mat.T @ (v_mat @ w)
            b_m = float(np.linalg.norm(w))
            if b_m < self.tol:            # 不变子空间已穷尽（如基态起点 b_0 = 0）
                breakdown = True
                break
            if step == self.max_steps - 1:
                break                     # 最后一步：b_M 属于尚未构造的列，不再需要
            betas.append(b_m)
            v_prev, phi = phi, w / b_m
            b_prev = b_m
            if self.store_basis:
                v_arr[n_vec] = phi
                n_vec += 1

        basis = v_arr[:n_vec].copy() if self.store_basis else None
        return LanczosResult(
            alphas=np.asarray(alphas, dtype=np.float64),
            betas=np.asarray(betas, dtype=np.float64),
            basis_vectors=basis,
            converged_by_breakdown=breakdown,
            breakdown_residual=(b_m if breakdown else None),
        )


def residual_check(H_apply: Callable, V: np.ndarray, alphas: np.ndarray,
                   betas: np.ndarray) -> float:
    """‖H V^T - V^T T‖_inf，只取前 len(alphas)-1 列（）。

    若把最后一列也计入，会得到 O(b_M) 的"假残差"（那一列需要尚未构造的
    |phi_{M+1}>），看起来像实现错误，其实是检验本身写错了。
    """
    result = LanczosResult(alphas=np.asarray(alphas), betas=np.asarray(betas))
    t_mat = result.tridiagonal_matrix()
    hv_cols = np.column_stack([H_apply(V[m]) for m in range(V.shape[0])])
    error = hv_cols - V.T @ t_mat
    n_complete_cols = len(alphas) - 1
    if n_complete_cols <= 0:
        return 0.0
    return float(np.abs(error[:, :n_complete_cols]).max())


def orthogonality_defect(V: np.ndarray) -> float:
    """‖V V^T - I‖_inf：直接量化正交性（针对鬼本征值/正交性丢失 B11）。"""
    gram = V @ V.T
    return float(np.abs(gram - np.eye(V.shape[0])).max())


def find_ground_state(model, max_steps: int = 100, seed: int = 0):
    """对给定 HubbardModel 用（种子化随机起点的）Lanczos 求基态。

    返回 (LanczosResult, E0, ground_vector)。随机起点保证一般不与基态正交；
    全重正交化保证无鬼本征值污染。
    """
    rng = np.random.default_rng(seed)
    start = rng.standard_normal(model.dim)
    engine = LanczosEngine(model.apply, model.dim, max_steps=max_steps,
                           reorthogonalize=True, tol=1e-12, store_basis=True)
    result = engine.run(start)
    e0 = result.lowest_ritz_value()
    vec = result.ground_ritz_vector()
    return result, e0, vec
