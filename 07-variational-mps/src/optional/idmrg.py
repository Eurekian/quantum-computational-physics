# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""拓展实验 4：iDMRG（2-site 单元，无限均匀 MPS）。

做法（标准第 20–21 页）：
1. 环境取"不动点"：HL ← grow(HL, A) 再 grow(·, B)（单元 2 格），幂迭代至收敛；
   同时维护范数环境（单位 MPO）并**用同一因子**定标（广义本征值对公共标度不变）。
2. 每次把 2 格块 Θ 解广义本征问题 H_eff X = E N_eff X，SVD 拆成 T_L Λ T_R 并截断到 χ。
3. 每格点能量用**转移矩阵法**独立计算（对均匀无限 MPS 精确）：
   E/N = (1/L) Σ_{j=0}^{L-1} [Σ_{2体分量} w⟨O⟩ + g⟨ZZZ⟩]，L=6（= lcm(2,3)）。

与有限 N 的 E0/N 对照：iDMRG 直接给热力学极限，无有限尺寸误差。
g=0 有精确值 1/4−ln2 = −0.443147181 作硬校检。
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from ..lattops import SZ

_SP = np.array([[0.0, 0.0], [1.0, 0.0]])
_SM = _SP.T
_SZ = SZ / 2.0
_I2 = np.eye(2)


# ---------------------------------------------------------------- 转移矩阵
def _transfer(T: np.ndarray, op: np.ndarray | None = None) -> np.ndarray:
    """E[(l,l'),(r,r')] = Σ_{s,s'} T[l,s,r] op[s,s'] conj(T[l',s',r'])；op=None 为平凡。"""
    chi = T.shape[0]
    if op is None:
        return np.einsum("lsr,LSR->lLrR", T, T.conj()).reshape(chi * chi, chi * chi)
    return np.einsum("lsr,st,LtR->lLrR", T, op, T.conj()).reshape(chi * chi, chi * chi)


def _apply(Tm: np.ndarray, v: np.ndarray, chi: int, *, left: bool) -> np.ndarray:
    M = Tm.reshape(chi, chi, chi, chi)          # (l,l',r,r')
    if left:
        return np.einsum("abAB,ab->AB", M, v.reshape(chi, chi)).reshape(-1)
    return np.einsum("abAB,AB->ab", M, v.reshape(chi, chi)).reshape(-1)


def _dominant(Tm: np.ndarray, chi: int, niter: int = 400, tol: float = 1e-13):
    """主左/右本征矢（幂迭代，确定性初值）。返回 (left, right)。"""
    def power(apply, size):
        v = np.ones(size) / size
        for _ in range(niter):
            w = apply(v)
            w = w / np.linalg.norm(w)
            if np.linalg.norm(w - v) < tol:
                return w
            v = w
        return v
    right = power(lambda v: _apply(Tm, v, chi, left=False), chi * chi)
    left = power(lambda v: _apply(Tm, v, chi, left=True), chi * chi)
    return left, right


def _cycle_term(cell, Tm, j: int, m: int, ops: dict[int, np.ndarray], L: int, chi: int):
    """含算符的整周期转移矩阵积：在 (j..j+m-1) mod L 处插入 ops。"""
    prod = np.eye(chi * chi)
    for k in range(L):
        kk = k % L
        if kk in ops:
            prod = prod @ _transfer(cell[kk], ops[kk])
        else:
            prod = prod @ Tm[kk]
    return prod


def energy_per_site(cell: list[np.ndarray], g: float) -> dict:
    """均匀无限 MPS 的每格点能量（转移矩阵法；L=len(cell) 须为 6 的倍数）。"""
    L = len(cell)
    chi = cell[0].shape[0]
    Tm = [_transfer(T) for T in cell]
    P = np.eye(chi * chi)
    for Tmj in Tm:
        P = P @ Tmj
    lvec, rvec = _dominant(P, chi)
    denom = float(np.real(np.vdot(lvec, P @ rvec)))
    total = 0.0
    for j in range(L):
        for (o1, o2, w) in ((_SP, _SM, 0.5), (_SM, _SP, 0.5), (_SZ, _SZ, 1.0)):
            prod = _cycle_term(cell, Tm, j, 2, {j % L: o1, (j + 1) % L: o2}, L, chi)
            total += w * float(np.real(np.vdot(lvec, prod @ rvec))) / denom
        if abs(g) > 1e-15:
            prod = _cycle_term(cell, Tm, j, 3,
                               {j % L: _SZ, (j + 1) % L: _SZ, (j + 2) % L: _SZ}, L, chi)
            total += g * float(np.real(np.vdot(lvec, prod @ rvec))) / denom
    return {"E_per_site": total / L, "E_cell": total, "L": L}


# ---------------------------------------------------------------- 环境与迭代
def _grow(env: np.ndarray, T: np.ndarray, W: np.ndarray) -> np.ndarray:
    from ..mps import grow_HL
    return grow_HL(env, T, W)


def _fixed_point_envs(A, B, WA, WB, chi, D, *, envs=None, niter=40):
    """(HL_H, HR_H, HL_N, HR_N)：哈密顿量与范数环境的不动点（暖启动）。

    H 与 N 环境用同一因子定标（广义本征值对公共标度不变），只防溢出。
    envs=(HLh, HRh, HLn, HRn) 可传入上一轮结果继续幂迭代（临界态收敛很慢，
    暖启动是必需的）。
    """
    I1 = np.eye(2).reshape(1, 2, 1, 2)
    if envs is None:
        HLh = np.ones((chi, D, chi), dtype=complex) / chi
        HLn = np.ones((chi, 1, chi), dtype=complex) / chi
        HRh = np.ones((chi, D, chi), dtype=complex) / chi
        HRn = np.ones((chi, 1, chi), dtype=complex) / chi
    else:
        HLh, HRh, HLn, HRn = [e.copy() for e in envs]
    for _ in range(niter):
        # HL 在 A 左边：先追加 B（紧邻 A 左侧的格点），再追加 A
        HLh = _grow(_grow(HLh, B, WB), A, WA)
        HLn = _grow(_grow(HLn, B, I1), A, I1)
        s = float(np.max(np.abs(HLn)))
        HLh /= s
        HLn /= s
        # HR 在 B 右边：先追加 A，再追加 B
        HRh = _grow(_grow(HRh, A, WA), B, WB)
        HRn = _grow(_grow(HRn, A, I1), B, I1)
        s = float(np.max(np.abs(HRn)))
        HRh /= s
        HRn /= s
    return HLh, HRh, HLn, HRn


def idmrg(g: float, chi: int, *, nsweep: int = 40, seed: int = 20261102,
          tol: float = 1e-11, env_iters: int = 40, dump: bool = False) -> dict:
    """2-site iDMRG（暖启动环境 + 单调保护）。返回每格点能量、Λ 谱、E_hist。"""
    from ..mpo import build_mpo
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((chi, 2, chi)) / np.sqrt(chi)
    B = rng.standard_normal((chi, 2, chi)) / np.sqrt(chi)
    Ws = build_mpo(2, g)
    WA, WB = Ws[0], Ws[1]
    D = WA.shape[0]
    envs = None
    hist, Lam = [], np.ones(chi) / np.sqrt(chi)
    best = None
    E_best = np.inf
    it = 0
    for it in range(1, nsweep + 1):
        envs = _fixed_point_envs(A, B, WA, WB, chi, D, envs=envs, niter=env_iters)
        HLh, HRh, HLn, HRn = envs
        He = np.einsum("lap,asbm,bucn,rcq->lsurpmnq", HLh, WA, WB, HRh, optimize="greedy")
        Ne = np.einsum("lap,asbm,bucn,rcq->lsurpmnq", HLn, np.eye(2).reshape(1, 2, 1, 2),
                       np.eye(2).reshape(1, 2, 1, 2), HRn, optimize="greedy")
        nl, nr = HLn.shape[0], HRn.shape[0]
        n = nl * 4 * nr
        He, Ne = He.reshape(n, n), Ne.reshape(n, n)
        He = 0.5 * (He + He.conj().T)
        Ne = 0.5 * (Ne + Ne.conj().T)
        s, U = np.linalg.eigh(Ne)
        keep = s > 1e-10 * s[-1]
        s, U = s[keep], U[:, keep]
        inv = 1.0 / np.sqrt(s)
        An = (U.conj().T @ He @ U) * np.outer(inv, inv)
        wv, y = sla.eigh(An)
        Theta = (U @ (inv * y[:, 0])).reshape(nl, 2, 2, nr)
        P, S, Q = np.linalg.svd(Theta.reshape(nl * 2, 2 * nr), full_matrices=False)
        r = min(chi, S.shape[0])
        nrmS = np.linalg.norm(S[:r])
        Lam = S[:r] / nrmS
        A_new = (P[:, :r] * S[None, :r]).reshape(nl, 2, r) / nrmS
        B_new = Q[:r].reshape(r, 2, nr)
        E_new = energy_per_site([A_new, B_new] * 3, g)["E_per_site"]
        if E_new <= E_best + 1e-12:
            A, B, E_best = A_new, B_new, E_new
            best = (A_new.copy(), B_new.copy(), Lam.copy())
        hist.append(E_best)
        if len(hist) > 3 and abs(hist[-1] - hist[-4]) < tol:
            break
    if best is not None:
        A, B, Lam = best
    e = energy_per_site([A, B] * 3, g)["E_per_site"]
    xi = float(-1.0 / np.log(Lam[1] / Lam[0])) if Lam[0] > 0 and Lam[1] > 0 else np.inf
    ent = float(-np.sum(Lam**2 * np.log(Lam**2 + 1e-300)))
    return {"E_per_site": e, "E_hist": hist, "Lambda": Lam, "xi": xi, "S": ent,
            "A": A, "B": B, "iters": it}
