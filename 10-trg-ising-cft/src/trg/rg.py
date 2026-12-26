# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""TRG 本体：SVD 变形+截断（简并簇整取 + Z2 宇称纯化）、2x2 粗粒化、重整化（约定 P6-P9, N2-N3）。

算法要点（与 refs/conventions.md 对应）：
- SVD #1: M1[(u,l),(d,r)] -> S1=(U√s), S3=(√s V†)；SVD #2: M2[(l,d),(r,u)] -> S2, S4。
- 粗粒化（Levin-Nave 棋盘分工，偶格点拆 SVD#1/S1,S3、奇格点拆 SVD#2/S2,S4，
  每格点只拆一次 => 2N 个 S 张量 => N/2 个新张量，新格为 45° 旋转格）：
  围绕"偶格点 NW 角"顶点收缩四块 S（推导见 conventions §3）
      T'[u',l',d',r'] = Σ S2^{(上)}[l,d,u']·S3^{(左上)}[l',d,r]·S4^{(左)}[d',r,u]·S1^{(本)}[u,l,r']
- 简并处理：截断点落在简并簇（|s_i - s_{i+1}| <= deg_eps*s_max 链）中间时整簇保留；
  并在簇内做 Z2 宇称纯化（把 numpy SVD 的任意混合基转到 Z2 本征基），
  由此每个新腿指标携带确定的宇称 grade ∈ {+1,-1}，粗粒化张量满足 Gauss 型选择定则
      T' = 0 除非 g(u')g(l')g(d')g(r') = +1，
  转移矩阵 M 因此严格按宇称分块（核心步骤 的奇偶分块）。
- 重整化（第 3 步）：每轮 M' = build_M_uniform(T')，除数 = (tr M')^{1/4}，
  因子记入 ln Z（Z 守恒记账：ln Z_TN/N = Σ_k 2^{-k} ln g_k；
  式(3) 的 (1/8)Σ2^{-k}lnλ_k 给出 ln Z_Ising/N，差 = ln c(β)）。
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np

_VALID_MODES = ("degenerate", "naive")


def _clusters(s: np.ndarray, deg_eps: float) -> list[list[int]]:
    """按 |s_i - s_{i+1}| <= deg_eps * s_max 把（降序）奇异值聚成链式簇。"""
    n = len(s)
    clusters: list[list[int]] = [[0]]
    for i in range(1, n):
        if abs(s[i - 1] - s[i]) <= deg_eps * max(abs(s[0]), 1e-300):
            clusters[-1].append(i)
        else:
            clusters.append([i])
    return clusters


def svd_split(mat: np.ndarray, Dcut: int, *, mode: str = "degenerate",
              deg_eps: float = 1e-8, Z_row: np.ndarray | None = None,
              Z_col: np.ndarray | None = None):
    """SVD + 截断 + （degenerate 模式下）簇内 Z2 宇称纯化。

    返回 (S_left, S_right, s_kept, grade_left, grade_right)：
      S_left[i, a]  含 √s（行 = 原腿组合指标）,  S_right[a, j] 含 √s
      grade_*[a] ∈ {+1,-1} 为新指标 a 的 Z2 宇称（naive 模式下不纯化，返回占位 ±1）
    Z_row / Z_col: 行/列空间的 Z2 对称算符（对角 diag 或翻转置换），用于宇称纯化。
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"unknown mode={mode!r}; valid: {_VALID_MODES}")
    U, s, Vt = np.linalg.svd(mat, full_matrices=False)
    # 先剔除数值零：低于 sv_floor*s_max 的奇异值是数学秩之外的机器噪声，
    # 不能参与"简并簇整取"（否则噪声平台会被串成一簇，keep 失控爆维）。
    sv_floor = 1e-12
    n = int((s > sv_floor * max(s[0], 1e-300)).sum())
    keep = min(Dcut, n)
    if mode == "degenerate" and keep < n:
        # 截断点落在簇中间 -> 整簇保留，但限制最大超额（cap_extra）：
        # 低温下"其余=1"平台近似简并，无上限扩展会让维数失控（实测 OOM/极慢）
        cap_extra = 8
        for cl in _clusters(s[:n], deg_eps):
            if keep - 1 in cl:                 # 第 keep 个（0 基 keep-1）在簇内
                keep = min(cl[-1] + 1, Dcut + cap_extra)
    Uk, sk, Vtk = U[:, :keep], s[:keep], Vt[:keep, :]
    grade_l = np.ones(keep)
    grade_r = np.ones(keep)
    if mode == "degenerate" and Z_row is not None:
        # K = Uk^T Z Uk 在簇内块对角化 -> 旋转 U 与 V 用同一旋转（保持 SVD 结构）
        K = Uk.T @ (Z_row @ Uk)
        K = 0.5 * (K + K.T)
        for cl in _clusters(sk, deg_eps):
            if len(cl) < 2:
                g = K[cl[0], cl[0]]
                grade_l[cl[0]] = math.copysign(1.0, g) if abs(g) > 1e-8 else 1.0
                continue
            sub = K[np.ix_(cl, cl)]
            w, Q = np.linalg.eigh(sub)          # w ≈ ±1
            idx_in = np.array(cl)
            Uk[:, idx_in] = Uk[:, idx_in] @ Q
            Vtk[idx_in, :] = Q.T @ Vtk[idx_in, :]
            grade_l[idx_in] = np.sign(np.where(np.abs(w) < 1e-8, 1.0, w))
    grade_r = grade_l.copy()                    # 同一旋转作用两侧，宇称一致（见模块 docstring）
    sq = np.sqrt(sk)
    return Uk * sq[None, :], sq[:, None] * Vtk, sk, grade_l, grade_r


def _z2_diag(signs: np.ndarray) -> np.ndarray:
    return np.diag(signs.astype(np.float64))


def _z2_flip(dim_leg: int) -> np.ndarray:
    """指标翻转置换（第 0 轮，腿未分级时用）。仅对 dim_leg=2 有意义。"""
    P = np.zeros((dim_leg, dim_leg))
    P[np.arange(dim_leg), dim_leg - 1 - np.arange(dim_leg)] = 1.0
    return P


def _leg_z2(grades: np.ndarray | None, dim: int) -> np.ndarray:
    """单腿 Z2 算符：已分级 -> diag(grade)；未分级 -> 翻转置换。"""
    if grades is None:
        return _z2_flip(dim)
    return _z2_diag(grades)


def trg_step(T: np.ndarray, grades: np.ndarray | None, Dcut: int, *,
             mode: str = "degenerate", deg_eps: float = 1e-8):
    """一步 TRG（三步：deform+truncate / coarse grain / ——重整化在 trg_iterate 里做）。

    T 腿序 (u,l,d,r)；返回 (T', grades')。
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"unknown mode={mode!r}; valid: {_VALID_MODES}")
    du, dl, dd, dr = T.shape
    if grades is None:
        zu, zl, zd, zr = (_leg_z2(None, d) for d in (du, dl, dd, dr))
    else:
        zu, zl, zd, zr = (_z2_diag(np.asarray(g)) for g in grades)
    # SVD #1: rows (u,l), cols (d,r)
    M1 = T.transpose(0, 1, 2, 3).reshape(du * dl, dd * dr)
    Zrow1 = np.kron(zu, zl)
    Zcol1 = np.kron(zd, zr)
    S1m, S3m, s1, g1l, g1r = svd_split(M1, Dcut, mode=mode, deg_eps=deg_eps,
                                       Z_row=Zrow1, Z_col=Zcol1)
    # SVD #2: rows (l,d), cols (r,u)
    M2 = T.transpose(1, 2, 3, 0).reshape(dl * dd, dr * du)
    Zrow2 = np.kron(zl, zd)
    Zcol2 = np.kron(zr, zu)
    S2m, S4m, s2, g2l, g2r = svd_split(M2, Dcut, mode=mode, deg_eps=deg_eps,
                                       Z_row=Zrow2, Z_col=Zcol2)
    # 整形：S1[u,l,a] = S1m[(u,l),a];  S3[a,d,r];  S2[l,d,b];  S4[b,r,u]
    S1 = S1m.reshape(du, dl, -1)
    S3 = S3m.reshape(-1, dd, dr)
    S2 = S2m.reshape(dl, dd, -1)
    S4 = S4m.reshape(-1, dr, du)
    # 粗粒化（Levin-Nave 棋盘分工：偶格点拆成 S1/S3，奇格点拆成 S2/S4，
    # 每个旧格点只拆一次 => 共 2N 个 S 张量 => N/2 个新张量，新格为 45° 旋转格）：
    # 围绕"偶格点 NW 角"顶点的四块
    #   T'[u'',l'',d'',r''] = Σ S2^{上}[l,d,u'']·S3^{左上}[l'',d,r]·S4^{左}[d'',r,u]·S1^{本}[u,l,r'']
    # 内部哑指标：l(水平左键),d(竖直下键... 见 conventions 推导)，einsum 输出 (NE,NW,SW,SE)=(u'',l'',d'',r'')
    Tp = np.einsum("abI,bcJ,Kcd,Lda->ILKJ", S2, S1, S4, S3, optimize=True)
    # 输出腿序 (u', l', d', r')；各新腿的 Z2 宇称来自对应 SVD 侧：
    # u' = SVD#2 的 U 侧(S2)，l' = SVD#1 的 V 侧(S3)，d' = SVD#2 的 V 侧(S4)，r' = SVD#1 的 U 侧(S1)
    return Tp, (g2l, g1r, g2r, g1l)


def build_M_uniform(T: np.ndarray) -> np.ndarray:
    """L=2 单胞转移矩阵（核心步骤，约定 P8）：M = Ã·B̃ = ÃÃᵀ，(D^2, D^2)，PSD。

    Ã[(uB,dB),(uA,dA)] = Σ_{x,y} T[uB,x,dB,y]·T[uA,y,dA,x]（水平两键全部内缩，L=2 环）。
    实现为两个 D²×D² 矩阵相乘（内存 ~D⁴）。
    """
    du, dl, dd, dr = T.shape
    B1 = T.transpose(0, 2, 1, 3).reshape(du * dd, dl * dr)   # 行 (uB,dB), 列 (x,y)
    B2 = T.transpose(3, 1, 0, 2).reshape(dr * dl, du * dd)   # 行 (x,y), 列 (uA,dA)
    A = B1 @ B2                                               # Ã（方阵 du*dd × du*dd）
    return A @ A.T


@dataclass
class TRGResult:
    beta: float
    Dcut: int
    n_steps: int
    mode: str
    tensors: list = field(default_factory=list)       # 每轮（重整化后）张量
    grades: list = field(default_factory=list)        # 每轮四腿宇称 (gu,gl,gd,gr)
    ln_divisor: list = field(default_factory=list)    # ln g_k
    ln_trM: list = field(default_factory=list)        # 同轮除法前 ln tr M（= 基准实验的 ln λ_k 候选）
    max_abs: list = field(default_factory=list)       # 除法前 max|T'|（防发散监控）

    @property
    def free_energy(self) -> float:
        """Z 守恒记账：lnZ/N = Σ_k 2^{-k} ln g_k（N→N/2 每步；K 足够大时尾部可忽略）。"""
        return sum(lg / 2.0 ** k for k, lg in enumerate(self.ln_divisor, start=1))

    @property
    def free_energy_hw(self) -> float:
        """式(3)：lnZ/N = (1/8) Σ_k 2^{-k} ln λ_k，λ_k = 同轮除法前 tr M。

        经验证（M1 闸门）：本式给出 ln Z_Ising/N（与 Onsager 直接吻合）；
        而 free_energy 给出 ln Z_TN/N = ln Z_Ising/N + ln c(β)，
        两者之差 = 每格点常数的对数，与校检1 的 (Z_TN/Z_Ising)^{1/N} 一致。
        """
        return sum(l / 2.0 ** k for k, l in enumerate(self.ln_trM, start=1)) / 8.0


def trg_iterate(beta: float, Dcut: int, n_steps: int, *, mode: str = "degenerate",
                renorm: bool = True, deg_eps: float = 1e-8,
                keep_tensors: tuple = (), T0: np.ndarray | None = None,
                max_abs_guard: float = 1e300) -> TRGResult:
    """TRG 迭代。renorm=False 是测试用 mutant（校检 3：第 ~7 轮溢出）。"""
    from .model import initial_tensor
    if mode not in _VALID_MODES:
        raise ValueError(f"unknown mode={mode!r}; valid: {_VALID_MODES}")
    T = initial_tensor(beta) if T0 is None else T0.copy()
    grades = None
    res = TRGResult(beta=beta, Dcut=Dcut, n_steps=n_steps, mode=mode)
    for k in range(1, n_steps + 1):
        Tp, grades = trg_step(T, grades, Dcut, mode=mode, deg_eps=deg_eps)
        res.max_abs.append(float(np.abs(Tp).max()))
        M = build_M_uniform(Tp)
        trM = float(np.trace(M))
        res.ln_trM.append(math.log(trM))
        g = trM ** 0.25
        if renorm:
            Tp = Tp / g
            res.ln_divisor.append(math.log(g))
        else:
            res.ln_divisor.append(0.0)
        if k in keep_tensors or k == n_steps:
            res.tensors.append((k, Tp, grades))
        T = Tp
        if not np.isfinite(np.abs(T).max()) or np.abs(T).max() > max_abs_guard:
            res.tensors.append((k, T, grades))
            break
    return res
