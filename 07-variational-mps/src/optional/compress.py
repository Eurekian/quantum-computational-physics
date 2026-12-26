# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""拓展实验 2：MPS 压缩 —— SVD 截断 vs 变分压缩。

- SVD 截断：逐步（左→右）做 SVD 并截到 χ'，每刀局部最优（Eckart–Young）。
- 变分压缩：最小化 ‖|ψ_A⟩ − |ψ_B⟩‖²，局域问题为正则形式下的线性方程
  N_eff X = W_eff，正则形式给 N_eff = I，于是 X = W_eff = U†ψ_A（一步精确投影）。
  两格块解出来后再 SVD 拆开并截到 χ'，来回扫描至收敛（凸问题，通常 2–3 轮）。

同时给出 ρ_A = CC† = U S² U† 的数值检验（MPS 的 SVD 截断 vs DMRG 的 EVD 截断等价）。
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .. import mps as mpsmod
from ..mps import vec_to_mps
from .localexact import isometry_obc


def svd_compress(T: list[np.ndarray], chimax: int) -> list[np.ndarray]:
    """顺序 SVD 截断（一步到位，非变分）：从矢量重新分解。"""
    N = len(T)
    vec = mpsmod.mps_to_vec(T)
    return vec_to_mps(vec, N, chimax)


def variational_compress(vec_A: np.ndarray, T_init: list[np.ndarray], chimax: int,
                         *, nsweep: int = 6, tol: float = 1e-14) -> dict:
    """变分压缩：逐两格块解 N_eff X = W_eff（正则形式下 N_eff=I），SVD 拆分截断。"""
    N = len(T_init)
    T = [t.copy() for t in T_init]
    mpsmod.canonicalize(T, 0)
    hist = []
    for it in range(1, nsweep + 1):
        for j in range(N - 1):
            mpsmod.canonicalize(T, j)
            U = isometry_obc(T, j, block=2)
            X = U.conj().T @ vec_A            # N_eff = I ⇒ X = W_eff
            Dl, Dr = T[j].shape[0], T[j + 1].shape[2]
            Theta = X.reshape(Dl, 2, 2, Dr)
            P, S, Q = np.linalg.svd(Theta.reshape(Dl * 2, 2 * Dr), full_matrices=False)
            r = min(chimax, S.shape[0])
            nrm = np.linalg.norm(S[:r])
            T[j] = (P[:, :r] * S[None, :r]).reshape(Dl, 2, r) / nrm
            T[j + 1] = Q[:r].reshape(r, 2, Dr)
            mpsmod.canonicalize(T, j + 1)
        for j in range(N - 2, -1, -1):
            mpsmod.canonicalize(T, j)
            U = isometry_obc(T, j, block=2)
            X = U.conj().T @ vec_A
            Dl, Dr = T[j].shape[0], T[j + 1].shape[2]
            Theta = X.reshape(Dl, 2, 2, Dr)
            P, S, Q = np.linalg.svd(Theta.reshape(Dl * 2, 2 * Dr), full_matrices=False)
            r = min(chimax, S.shape[0])
            nrm = np.linalg.norm(S[:r])
            T[j] = (P[:, :r] * S[None, :r]).reshape(Dl, 2, r) / nrm
            T[j + 1] = Q[:r].reshape(r, 2, Dr)
            mpsmod.canonicalize(T, j)
        vB = mpsmod.mps_to_vec(T)
        # 保真度损失 1-F：F = |⟨ψA|ψB⟩|²/(‖ψA‖²‖ψB‖²)
        F = abs(np.vdot(vec_A, vB)) ** 2 / (np.vdot(vec_A, vec_A).real * np.vdot(vB, vB).real)
        hist.append(1.0 - F)
        if len(hist) > 1 and abs(hist[-1] - hist[-2]) < tol:
            break
    return {"T": T, "1-F": hist[-1], "hist": hist, "iters": it}


def evd_equivalence_check(T: list[np.ndarray], cut: int) -> dict:
    """检验 ρ_A = CC† = U S² U†（SVD 截断 ≡ 密度矩阵 EVD 截断）。"""
    mpsmod.canonicalize(T, cut)
    Dl, d, Dr = T[cut].shape
    C = T[cut].reshape(Dl * d, Dr)
    U, S, Vh = np.linalg.svd(C, full_matrices=False)
    rho_svd = C @ C.conj().T
    rho_evd = (U * S**2) @ U.conj().T
    ev_svd = np.sort(np.linalg.eigvalsh(rho_svd))[::-1]
    ev_target = np.zeros_like(ev_svd)
    ev_target[: len(S)] = np.sort(S**2)[::-1]
    return {"max_abs_diff": float(np.abs(rho_svd - rho_evd).max()),
            "S2_max_abs_diff": float(np.abs(ev_svd - ev_target).max()),
            "trace_rho": float(np.real(np.trace(rho_svd)))}
