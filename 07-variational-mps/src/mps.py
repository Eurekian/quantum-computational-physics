# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""MPS 核心：初态、正则形式（QR/LQ）、环境、有效哈密顿量、1-site/2-site 变分扫描。

锁定约定（conventions §0.3）：
- T[j] 形状 (χ_{j-1}, d, χ_j)；Θ 形状 (χ_{j-1}, d, d, χ_{j+1})；
- HL[j] 形状 (χ_{j-1}, D, χ_{j-1})，轴序 (bra键, a, ket键)；HR[j] 形状 (χ_j, D, χ_j) 同序；
- W[j] 形状 (D, d, D, d)，指标 (a, s_bra, b, s_ket)，W[a,s,b,s'] = ⟨s|ô|s'⟩；
- H_eff 行 = bra 指标组 (l,s,r)，列 = ket 指标组 (p,t,q)（K8）：
    (H_eff)[(l,s,r),(p,t,q)] = Σ_{a,b} HL[a]_{lp} W_ab[s,t] HR[b]_{rq}
- 能量 E = ⟨ψ|H|ψ⟩/⟨ψ|ψ⟩ 永远是上界；正则中心处 H_eff 最低本征值 = 归一化能量。
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .mpo import _bit_reverse_perm

_VALID_MUTANTS = ("nocanon", "notrunc")


# ---------------------------------------------------------------- 初态
def random_mps(N: int, chi: int, *, seed: int) -> list[np.ndarray]:
    """随机 MPS：键维 min(d^i, d^{N-i}, χ)；右正则化（中心在 0，随机态被 LQ 压缩）。"""
    rng = np.random.default_rng(seed)
    T = []
    for i in range(N):
        Dl = min(2**i, 2 ** (N - i), chi)
        Dr = min(2 ** (i + 1), 2 ** (N - 1 - i), chi)
        T.append(rng.standard_normal((Dl, 2, Dr)))
    U = np.eye(T[-1].shape[-1])
    for i in range(N - 1, 0, -1):
        U, T[i] = _lq_absorb_right(T[i], U)
    T[0] = np.tensordot(T[0], U, axes=([2], [0]))
    T[0] /= np.linalg.norm(T[0])
    return T


def vec_to_mps(vec: np.ndarray, N: int, chimax: int | None = None) -> list[np.ndarray]:
    """把 2^N 矢量逐步 SVD 分解为 MPS（左正则），每步键维截到 chimax。

    位序（K2）：flat = Σ_j s_j 2^j。C-order reshape([2]*N) 的轴序是
    (s_{N-1},...,s_0)，故先 transpose 成 (s_0,...,s_{N-1})，之后 psi 的轴始终是
    (bond, s_j, s_{j+1}, ...)，每步 reshape(bond*2, -1) 正好把 (bond, s_j) 并成行。
    """
    t = np.asarray(vec).reshape([2] * N).transpose(list(range(N - 1, -1, -1)))
    psi = t.reshape(1, *([2] * N))
    T: list[np.ndarray] = []
    r_prev = 1
    for j in range(N - 1):
        M = psi.reshape(r_prev * 2, -1)
        U, S, Vh = np.linalg.svd(M, full_matrices=False)
        r = S.shape[0] if chimax is None else min(chimax, S.shape[0])
        T.append(U[:, :r].reshape(r_prev, 2, r))
        psi = (S[:r, None] * Vh[:r]).reshape((r,) + tuple([2] * (N - 1 - j)))
        r_prev = r
    T.append(psi.reshape(r_prev, 2, 1))
    return T


def _dimer_vec(N: int) -> np.ndarray:
    """二聚体覆盖态：(0,1),(2,3),... 各单态 (|↑↓⟩−|↓↑⟩)/√2。"""
    v = np.zeros(2**N, dtype=complex)
    for s in range(2**N):
        amp = 1.0
        for j in range(0, N - 1, 2):
            b0, b1 = (s >> j) & 1, (s >> (j + 1)) & 1
            if (b0, b1) == (1, 0):
                amp *= 1 / np.sqrt(2)
            elif (b0, b1) == (0, 1):
                amp *= -1 / np.sqrt(2)
            else:
                amp = 0.0
                break
        v[s] = amp
    return v


def dimer_mps(N: int, *, gauge: str = "canonical") -> list[np.ndarray]:
    """二聚体覆盖态，χ=2。

    gauge='canonical'（默认）：把该态经逐步 SVD 写成规范形式。这是"通用"代表，
        1-site 扫描落到 χ=2 流形的一般局部极小（N=8,g=0.3 → −3.2102），
        与标准构造 / 教师参考解（−3.211）同族。
    gauge='hand'：手写的逐对张量（每对共享一个 2 维虚键）。同一物理态，但 1-site
        扫描会落进对称鞍点（−3.0034）——保留用于演示"结果依赖张量代表"。
    """
    if N % 2 != 0:
        raise ValueError("二聚体态要求偶数 N")
    if gauge not in ("canonical", "hand"):
        raise ValueError(f"未知 gauge={gauge!r}，允许 'canonical'/'hand'")
    if gauge == "canonical":
        return vec_to_mps(_dimer_vec(N), N, 2)
    T: list[np.ndarray] = []
    for k in range(0, N, 2):
        A = np.zeros((1, 2, 2))
        A[0, 1, 0] = 1 / np.sqrt(2)   # b=1(↑), α=0
        A[0, 0, 1] = -1 / np.sqrt(2)  # b=0(↓), α=1
        B = np.zeros((2, 2, 1))
        B[0, 0, 0] = 1.0              # α=0 → 第二格 ↓
        B[1, 1, 0] = 1.0              # α=1 → 第二格 ↑
        T.append(A)
        T.append(B)
    return T


# ---------------------------------------------------------------- 正则形式
def _qr_push_right(T: list[np.ndarray], j: int):
    """对 T[j] 做 QR：Q 留原地（左正则），R 乘给 T[j+1]。返回 (Q, R)。"""
    Dl, d, Dr = T[j].shape
    Q, R = np.linalg.qr(T[j].reshape(Dl * d, Dr))
    r = Q.shape[1]
    T[j] = Q.reshape(Dl, d, r)
    T[j + 1] = np.tensordot(R, T[j + 1], axes=([1], [0]))
    return Q, R


def _lq_push_left(T: list[np.ndarray], j: int):
    """对 T[j] 做 LQ：Q̃ 留原地（右正则），L 乘给 T[j-1]。"""
    Dl, d, Dr = T[j].shape
    Q, R = np.linalg.qr(T[j].reshape(Dl, d * Dr).T.conj())
    L = R.T.conj()                     # (Dl, r)
    r = Q.shape[1]
    T[j] = Q.T.conj().reshape(r, d, Dr)
    T[j - 1] = np.tensordot(T[j - 1], L, axes=([2], [0]))
    return L


def _lq_absorb_right(t: np.ndarray, U: np.ndarray):
    """InitMps 用：把累积 U 乘进 t 右键后做 LQ，返回 (新U, 右正则 t)。"""
    t = np.tensordot(t, U, axes=([2], [0]))
    Dl, d, Dr = t.shape
    Q, R = np.linalg.qr(t.reshape(Dl, d * Dr).T.conj())
    t_new = Q.T.conj().reshape(Q.shape[1], d, Dr)
    return R.T.conj(), t_new


def canonicalize(T: list[np.ndarray], center: int, *, mutant: str | None = None,
                 normalize: bool = True) -> list[np.ndarray]:
    """把正交中心搬到 center：QR 扫 0..center-1，LQ 扫 N-1..center+1。

    mutant='nocanon'：跳过全部正则化（测试 C5/C7 用）。
    """
    if mutant is not None and mutant not in _VALID_MUTANTS:
        raise ValueError(f"未知 mutant={mutant!r}，允许值：{None} + {_VALID_MUTANTS}")
    N = len(T)
    if mutant == "nocanon":
        return T
    for j in range(center):
        _qr_push_right(T, j)
    for j in range(N - 1, center, -1):
        _lq_push_left(T, j)
    if normalize:
        nrm = np.linalg.norm(T[center])
        if nrm > 0:
            T[center] /= nrm
    return T


def canonical_residuals(T: list[np.ndarray], center: int) -> tuple[float, float]:
    """(左残差, 右残差)。

    左正则（j<center）：Σ_s A_s†A_s = I_r，即 Σ_{l,s} t[l,s,r]·t*[l,s,q]（自由指标 r,q）；
    右正则（j>center）：Σ_s A_sA_s† = I_l，即 Σ_{s,r} t[l,s,r]·t*[t,s,r]（自由指标 l,t）。
    """
    left = right = 0.0
    for j, t in enumerate(T):
        if j < center:
            M = np.einsum("lsr,lsq->rq", t, t.conj())
            left = max(left, np.abs(M - np.eye(M.shape[0])).max())
        elif j > center:
            M = np.einsum("lsr,tsr->lt", t, t.conj())
            right = max(right, np.abs(M - np.eye(M.shape[0])).max())
    return left, right


def bond_dims(T: list[np.ndarray]) -> list[int]:
    return [t.shape[2] for t in T[:-1]]


# ---------------------------------------------------------------- 环境
def _vacuum_left(D: int) -> np.ndarray:
    HL = np.zeros((1, D, 1))
    HL[0, 0, 0] = 1.0
    return HL


def _vacuum_right(D: int) -> np.ndarray:
    HR = np.zeros((1, D, 1))
    HR[0, D - 1, 0] = 1.0
    return HR


def grow_HL(HL: np.ndarray, Tj: np.ndarray, Wj: np.ndarray) -> np.ndarray:
    """HL_{j+1}[bra', b, ket'] = Σ HL[bra,a,ket] conj(T)[bra,s,bra'] W[a,s,b,t] T[ket,t,ket']。"""
    return np.einsum("xay,xsX,asbt,ytY->XbY", HL, Tj.conj(), Wj, Tj,
                     optimize="greedy")


def grow_HR(HR_next: np.ndarray, T_next: np.ndarray, W_next: np.ndarray) -> np.ndarray:
    """HR_j[bra', a, ket'] = Σ T[ket',t,Z] W[a,s,b,t] conj(T)[bra',s,W2] HR_next[W2,b,Z]。"""
    return np.einsum("YtZ,asbt,XsW,WbZ->XaY", T_next, W_next, T_next.conj(), HR_next,
                     optimize="greedy")


def init_environments(Ws: list[np.ndarray], T: list[np.ndarray]):
    """完整初始化两条环境链（规范无关的纯收缩）。返回 (HL, HR)。

    HL[j] 收缩格点 0..j-1，HL[0]=真空；HR[j] 收缩格点 j+1..N-1，HR[N-1]=真空。
    """
    N = len(T)
    D = Ws[0].shape[0]
    HL: list[np.ndarray | None] = [None] * N
    HR: list[np.ndarray | None] = [None] * N
    HL[0] = _vacuum_left(D)
    HR[N - 1] = _vacuum_right(D)
    for i in range(N - 1, 0, -1):
        HR[i - 1] = grow_HR(HR[i], T[i], Ws[i])
    for j in range(N - 1):
        HL[j + 1] = grow_HL(HL[j], T[j], Ws[j])
    return HL, HR


# ---------------------------------------------------------------- H_eff
def heff_dense(HL: np.ndarray, Ws_j: list[np.ndarray], HR: np.ndarray, *, two_site: bool) -> np.ndarray:
    """组装 H_eff 方阵（K8）。

    one-site: Ws_j=[W[j]]；two-site: Ws_j=[W[j], W[j+1]]。
    返回矩阵，行/列已按 (χ d χ) 或 (χ d² χ) 复合。
    """
    if not two_site:
        A = np.einsum("lap,asbt,rbq->lsrptq", HL, Ws_j[0], HR, optimize="greedy")
        χdχ_l = A.shape[0] * A.shape[1] * A.shape[2]
        return A.reshape(χdχ_l, χdχ_l)
    A = np.einsum("lap,asbm,bucn,rcq->lsurpmnq", HL, Ws_j[0], Ws_j[1], HR, optimize="greedy")
    n = 1
    for s in A.shape[:4]:
        n *= s
    return A.reshape(n, n)


def heff_matvec(HL: np.ndarray, Ws_j: list[np.ndarray], HR: np.ndarray, *, two_site: bool):
    """迭代法：返回 LinearOperator（matvec 按 K8 指标式直接收缩，不组装矩阵）。"""
    from scipy.sparse.linalg import LinearOperator
    if not two_site:
        shape = (HL.shape[0], 2, HR.shape[0])

        def mv(v):
            V = v.reshape(shape)
            out = np.einsum("lap,asbt,rbq,ptq->lsr", HL, Ws_j[0], HR, V, optimize="greedy")
            return out.reshape(-1)
        n = shape[0] * shape[1] * shape[2]
        return LinearOperator((n, n), matvec=mv)
    shape = (HL.shape[0], 2, 2, HR.shape[0])

    def mv(v):
        V = v.reshape(shape)
        out = np.einsum("lap,asbm,bucn,rcq,pmnq->lsur", HL, Ws_j[0], Ws_j[1], HR, V,
                        optimize="greedy")
        return out.reshape(-1)
    n = shape[0] * shape[1] * shape[2] * shape[3]
    return LinearOperator((n, n), matvec=mv)


def theta_expect(HL: np.ndarray, Ws_j: list[np.ndarray], HR: np.ndarray,
                 theta: np.ndarray, *, two_site: bool) -> float:
    """⟨θ|H_eff|θ⟩（两边均不归一化——校检 C6 的无条件下恒等式）。"""
    H = heff_dense(HL, Ws_j, HR, two_site=two_site)
    v = theta.reshape(-1)
    return float(np.real(v.conj() @ H @ v))


# ---------------------------------------------------------------- 整体量
def mps_to_vec(T: list[np.ndarray]) -> np.ndarray:
    """收缩为 2^N 维矢量（K2 位序：site 0 = 最低位）。"""
    N = len(T)
    psi = T[0].reshape(T[0].shape[1], T[0].shape[2])     # (d, χ1)
    for j in range(1, N):
        psi = np.tensordot(psi, T[j], axes=([-1], [0]))
    psi = psi.reshape([2] * N)                            # 轴序 (site0, site1, ..., siteN-1) 慢到快
    perm = _bit_reverse_perm(N)
    v = np.zeros(2**N, dtype=psi.dtype)
    v[perm] = psi.reshape(-1)
    return v


def energy(T: list[np.ndarray], Ws: list[np.ndarray]) -> float:
    """E = ⟨ψ|H|ψ⟩/⟨ψ|ψ⟩（全收缩，规范无关；用于收敛判据与校检 C3/C6）。"""
    D = Ws[0].shape[0]
    env = _vacuum_left(D)
    for j in range(len(T)):
        env = grow_HL(env, T[j], Ws[j])
    num = float(np.real(env[0, D - 1, 0]))
    # 范数：单位 MPO（D=1）
    I1 = np.eye(2).reshape(1, 2, 1, 2)
    env2 = _vacuum_left(1)
    for j in range(len(T)):
        env2 = grow_HL(env2, T[j], I1)
    den = float(np.real(env2[0, 0, 0]))
    return num / den


def expect_mpo(T: list[np.ndarray], Ws_obs: list[np.ndarray]) -> float:
    """⟨ψ|O|ψ⟩/⟨ψ|ψ⟩。X 用 D=1 的 Πσ^x；ΣZZZ 用 build_mpo(N, g=1, delta=0)。"""
    D = Ws_obs[0].shape[0]
    env = _vacuum_left(D)
    for j in range(len(T)):
        env = grow_HL(env, T[j], Ws_obs[j])
    num = float(np.real(env[0, D - 1, 0]))
    I1 = np.eye(2).reshape(1, 2, 1, 2)
    env2 = _vacuum_left(1)
    for j in range(len(T)):
        env2 = grow_HL(env2, T[j], I1)
    return num / float(np.real(env2[0, 0, 0]))


def schmidt_mps(T: list[np.ndarray], cut: int) -> tuple[np.ndarray, float]:
    """切口 cut（左侧 = 格点 0..cut-1）的 Schmidt 谱与纠缠熵（自然对数）。

    与 ed.schmidt_spectrum(vec, N, cut) 同一约定：cut ∈ 1..N-1，
    切口在格点 cut-1 与 cut 之间。实现：正则化到中心 cut-1，再 SVD 该张量
    (χ_{cut-2}·d, χ_{cut-1})。
    """
    N = len(T)
    if not 1 <= cut <= N - 1:
        raise ValueError(f"cut 须在 1..{N-1}，收到 {cut}")
    T2 = [t.copy() for t in T]
    canonicalize(T2, cut - 1)
    t = T2[cut - 1]
    Dl, d, Dr = t.shape
    s = sla.svdvals(t.reshape(Dl * d, Dr))
    p = s**2 / (s**2).sum()
    pc = p[p > 1e-14]
    return s, float(-(pc * np.log(pc)).sum())


# ---------------------------------------------------------------- 扫描
def _optimize_local(HL, Ws_j, HR, theta_shape):
    H = heff_dense(HL, Ws_j, HR, two_site=(len(Ws_j) == 2))
    w, V = sla.eigh(H)
    return float(w[0]), V[:, 0].reshape(theta_shape)


def sweep_1site(Ws: list[np.ndarray], T: list[np.ndarray], *, nsweep: int,
                tol: float = 1e-10, mutant: str | None = None,
                E_hist: list | None = None) -> dict:
    """1-site 来回扫描。返回 {'T','E','E_hist','bond_dims','iters'}。

    判据用相对式 |E−E_prev| < tol·max(1,|E|)（标准构造 的教训，B7）。
    mutant='nocanon'：跳过 QR/LQ（校检 C5/C7 的破坏实验）。
    """
    if mutant is not None and mutant not in ("nocanon",):
        raise ValueError(f"未知 mutant={mutant!r}")
    N = len(T)
    T = [t.copy() for t in T]
    canonicalize(T, 0, mutant=mutant)          # 确保右正则、中心在 0
    HL, HR = init_environments(Ws, T)
    E_prev = energy(T, Ws)
    if E_hist is not None:
        E_hist.append(E_prev)
    it = 0
    for it in range(1, nsweep + 1):
        # 左 -> 右（0..N-2）
        for i in range(N - 1):
            _, T[i] = _optimize_local(HL[i], [Ws[i]], HR[i], T[i].shape)
            if mutant != "nocanon":
                _qr_push_right(T, i)
                HL[i + 1] = grow_HL(HL[i], T[i], Ws[i])
        # 右 -> 左（N-1..1）
        for i in range(N - 1, 0, -1):
            _, T[i] = _optimize_local(HL[i], [Ws[i]], HR[i], T[i].shape)
            if mutant != "nocanon":
                _lq_push_left(T, i)
                HR[i - 1] = grow_HR(HR[i], T[i], Ws[i])
        E = energy(T, Ws)
        if E_hist is not None:
            E_hist.append(E)
        if abs(E - E_prev) < tol * max(1.0, abs(E)):
            E_prev = E
            break
        E_prev = E
    # 收尾：把中心放回 0（当前 R->L 结束后中心在 0？末步 LQ 于 i=1 -> 中心在 0）✓
    return {"T": T, "E": E_prev, "E_hist": E_hist or [], "bond_dims": bond_dims(T), "iters": it}


def _svd_split(Theta: np.ndarray, chimax: int | None, *, direction: str,
               mutant: str | None = None):
    """2-site SVD 拆分。direction='right'（中心右移：T[j]=U, T[j+1]=S·Vh）
    或 'left'（中心左移：T[j]=U·S, T[j+1]=Vh）。返回 (Tj, Tj1, eps, svals)。"""
    Dl, d1, d2, Dr = Theta.shape
    M = Theta.reshape(Dl * d1, d2 * Dr)
    U, S, Vh = np.linalg.svd(M, full_matrices=False)
    if mutant == "notrunc":
        chimax = len(S)
    r = min(chimax, len(S)) if chimax is not None else len(S)
    eps = float(np.sum(S[r:] ** 2) / np.sum(S ** 2))
    S = S[:r].copy()
    S /= np.linalg.norm(S)                       # 重归一化（标准构造）
    U, Vh = U[:, :r], Vh[:r]
    if direction == "right":
        Tj = U.reshape(Dl, d1, r)
        Tj1 = (S[:, None] * Vh).reshape(r, d2, Dr)
    else:
        Tj = (U * S[None, :]).reshape(Dl, d1, r)
        Tj1 = Vh.reshape(r, d2, Dr)
    return Tj, Tj1, eps, S


def sweep_2site(Ws: list[np.ndarray], T: list[np.ndarray], *, chimax: int,
                nsweep: int, tol: float = 1e-10, mutant: str | None = None,
                E_hist: list | None = None, eps_hist: list | None = None) -> dict:
    """2-site 来回扫描（能增大 χ）。返回 {'T','E','E_hist','bond_dims','eps','iters'}。

    mutant='notrunc'：不做截断（测试用）；未知取值 raise。
    """
    if mutant is not None and mutant not in ("notrunc",):
        raise ValueError(f"未知 mutant={mutant!r}")
    N = len(T)
    T = [t.copy() for t in T]
    # 初态需为右正则（中心在 0）——若不是则正则化
    canonicalize(T, 0)
    HL, HR = init_environments(Ws, T)
    E_prev = energy(T, Ws)
    if E_hist is not None:
        E_hist.append(E_prev)
    max_eps = 0.0
    eps_last: list[float] = []
    it = 0
    for it in range(1, nsweep + 1):
        max_eps = 0.0
        eps_this: list[float] = []
        # 左 -> 右：块 (j, j+1)，j = 0..N-2
        for j in range(N - 1):
            Theta = np.tensordot(T[j], T[j + 1], axes=([2], [0]))
            _, Theta = _optimize_local(HL[j], [Ws[j], Ws[j + 1]], HR[j + 1], Theta.shape)
            Tj, Tj1, eps, _ = _svd_split(Theta, chimax, direction="right", mutant=mutant)
            max_eps = max(max_eps, eps)
            eps_this.append(eps)
            T[j], T[j + 1] = Tj, Tj1
            HL[j + 1] = grow_HL(HL[j], T[j], Ws[j])
        # 右 -> 左：块 (j, j+1)，j = N-2..0
        for j in range(N - 2, -1, -1):
            Theta = np.tensordot(T[j], T[j + 1], axes=([2], [0]))
            _, Theta = _optimize_local(HL[j], [Ws[j], Ws[j + 1]], HR[j + 1], Theta.shape)
            Tj, Tj1, eps, _ = _svd_split(Theta, chimax, direction="left", mutant=mutant)
            max_eps = max(max_eps, eps)
            eps_this.append(eps)
            T[j], T[j + 1] = Tj, Tj1
            HR[j] = grow_HR(HR[j + 1], T[j + 1], Ws[j + 1])
        eps_last = eps_this
        E = energy(T, Ws)
        if E_hist is not None:
            E_hist.append(E)
        if eps_hist is not None:
            eps_hist.append(max_eps)
        if abs(E - E_prev) < tol * max(1.0, abs(E)):
            E_prev = E
            break
        E_prev = E
    return {"T": T, "E": E_prev, "E_hist": E_hist or [], "bond_dims": bond_dims(T),
            "eps": max_eps, "eps_last_sweep": eps_last,
            "eps_sum_last_sweep": float(np.sum(eps_last)), "iters": it}
