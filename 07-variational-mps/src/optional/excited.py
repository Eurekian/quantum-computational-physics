# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""拓展实验 3：第一激发态（正交投影）。

约束 ⟨X|ψ0⟩ = 0 的正确实现（基准实验拓展实验 3 的要点）：
在局域问题里，ψ0 必须投影到"同一个切口、同一对左右环境"下 X 所在的那个
χ²d² 维空间里——即 w0 = U† ψ0。因为正则形式下 U†U = I，
    ⟨ψ0|U X⟩ = ⟨U†ψ0|X⟩ = ⟨w0|X⟩,
所以把 w0 投影掉就等价于全局正交，且不需要依赖"存下来的旧环境"是否匹配。

求解：在 w0 的正交补（null_space 给出的正交基 Q）里解标准本征问题
Q†H_eff Q y = E y，X = Q y。比"加惩罚项 + 广义本征"更稳定。
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .. import mps as mpsmod
from .localexact import heff_neff, isometry_obc


def _projected_solve(U: np.ndarray, H: np.ndarray, vec0: np.ndarray) -> np.ndarray:
    """在 U 张成的局域空间里、与 ψ0 正交的子空间中求 H_eff 的最低本征矢。"""
    He, _ = heff_neff(U, H)
    He = 0.5 * (He + He.conj().T)
    w0 = U.conj().T @ vec0
    n0 = np.linalg.norm(w0)
    if n0 < 1e-12:
        Q = np.eye(He.shape[0], dtype=complex)
    else:
        Q = sla.null_space((w0 / n0)[None, :])
    Hq = Q.conj().T @ He @ Q
    Hq = 0.5 * (Hq + Hq.conj().T)
    w, y = sla.eigh(Hq)
    return Q @ y[:, 0]


def _split_and_store(T: list[np.ndarray], j: int, X: np.ndarray, chimax: int) -> None:
    """把两格块 X 用 SVD 拆开并存回 T[j], T[j+1]，截断到 chimax。"""
    d = 2
    Dl, Dr = T[j].shape[0], T[j + 1].shape[2]
    Theta = X.reshape(Dl, d, d, Dr)
    P, S, Qh = np.linalg.svd(Theta.reshape(Dl * d, d * Dr), full_matrices=False)
    r = min(chimax, S.shape[0])
    nrm = np.linalg.norm(S[:r])
    T[j] = (P[:, :r] * S[None, :r]).reshape(Dl, d, r) / nrm
    T[j + 1] = Qh[:r].reshape(r, d, Dr)


def first_excited(vec0: np.ndarray, T_init: list[np.ndarray], H: np.ndarray,
                  *, chimax: int, nsweep: int = 8, tol: float = 1e-10) -> dict:
    """用正交投影求第一激发态。返回 {'T','E','overlap0','E_hist','iters'}。"""
    N = len(T_init)
    T = [t.copy() for t in T_init]
    mpsmod.canonicalize(T, 0)

    def energy_of(TT):
        v = mpsmod.mps_to_vec(TT)
        nrm = np.linalg.norm(v)
        return float(np.real(np.vdot(v, H @ v)) / nrm**2), v / nrm

    E_prev, _ = energy_of(T)
    hist = [E_prev]
    it = 0
    for it in range(1, nsweep + 1):
        for j in range(N - 1):
            mpsmod.canonicalize(T, j)
            X = _projected_solve(isometry_obc(T, j, block=2), H, vec0)
            _split_and_store(T, j, X, chimax)
            mpsmod.canonicalize(T, j + 1)
        for j in range(N - 2, -1, -1):
            mpsmod.canonicalize(T, j)
            X = _projected_solve(isometry_obc(T, j, block=2), H, vec0)
            _split_and_store(T, j, X, chimax)
            mpsmod.canonicalize(T, j)
        E, v = energy_of(T)
        hist.append(E)
        if abs(E - E_prev) < tol * max(1.0, abs(E)):
            E_prev = E
            break
        E_prev = E
    E, v = energy_of(T)
    return {"T": T, "E": E, "overlap0": float(abs(np.vdot(vec0, v))),
            "E_hist": hist, "iters": it}
