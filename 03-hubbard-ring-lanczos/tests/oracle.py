# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""oracle.py — 独立参考实现（与 src/ 完全解耦的校验路径）。

设计原则：
- 行列式用「有序站点元组」(tuple_up, tuple_down) 表示，不用比特 mask、不用 popcount 表；
- 费米子符号用「有序列表中位于目标站点之前的电子个数」直接数出来（数学定义：
  c†_j |n1,n2,...> = (-1)^{#{q<j: n_q=1}} |..., n_j+1, ...>，每个自旋种类独立）；
- 稠密哈密顿量用显式二次量子化逐项构造（hopping 逐键、逐方向、逐自旋；U 项数双占格点）；
- U=0 能级、化学势、解析谱全部用解析公式独立推导。

此模块构成对 src/ 实现的真正交叉验证：两套代码只有「物理」是共同的。
"""

from __future__ import annotations

from itertools import combinations
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# 行列式基（独立路线：有序元组）
# ---------------------------------------------------------------------------

class OracleBasis:
    """固定 (n_up, n_down) 的行列式列表基。dets[i] = (up_tuple, down_tuple)。"""

    def __init__(self, num_sites: int, n_up: int, n_down: int):
        self.N = num_sites
        self.n_up = n_up
        self.n_down = n_down
        self.dets = [
            (u, d)
            for u in combinations(range(num_sites), n_up)
            for d in combinations(range(num_sites), n_down)
        ]
        self.index = {det: i for i, det in enumerate(self.dets)}
        self.dim = len(self.dets)

    def to_masks(self, det) -> tuple[int, int]:
        """行列式 -> (up_mask, down_mask)，仅用于与 src 的基做映射（约定：bit j = 格点 j）。"""
        up, dn = det
        return sum(1 << s for s in up), sum(1 << s for s in dn)


def occ_create(occ: tuple, site: int) -> Optional[tuple[tuple, int]]:
    """c†_site 作用在有序占据元组上。返回 (新元组, 符号)；已占据返回 None。

    符号 = (-1)^{元组中严格小于 site 的元素个数}（该自旋种类内部 Jordan-Wigner 计数）。
    """
    if site in occ:
        return None
    parity = sum(1 for s in occ if s < site)
    lst = list(occ)
    lst.append(site)
    lst.sort()
    return tuple(lst), (-1) ** parity


def occ_annihilate(occ: tuple, site: int) -> Optional[tuple[tuple, int]]:
    """c_site 作用在有序占据元组上。返回 (新元组, 符号)；未占据返回 None。"""
    if site not in occ:
        return None
    pos = occ.index(site)
    parity = pos  # 位于 site 之前的电子个数
    lst = list(occ)
    lst.remove(site)
    return tuple(lst), (-1) ** parity


def det_apply_hop(det, site_from: int, site_to: int, spin: int):
    """c†_{to} c_{from} 作用在行列式上（右边先作用）。返回 None 或 (新行列式, 总符号)。"""
    up, dn = det
    occ = up if spin == 0 else dn
    r1 = occ_annihilate(occ, site_from)
    if r1 is None:
        return None
    occ1, s1 = r1
    r2 = occ_create(occ1, site_to)
    if r2 is None:
        return None
    occ2, s2 = r2
    new_det = (occ2, dn) if spin == 0 else (up, occ2)
    return new_det, s1 * s2


def det_doublons(det) -> int:
    up, dn = det
    return len(set(up) & set(dn))


# ---------------------------------------------------------------------------
# 独立稠密哈密顿量
# ---------------------------------------------------------------------------

def dense_hamiltonian(N: int, t: float, U: float, n_up: int, n_down: int,
                      which: str = "full") -> np.ndarray:
    """显式二次量子化构造 (n_up,n_down) 块的稠密 H（列约定：H[new, old] += coef * sign）。

    which:
      "full"    — 完整 H（hopping + U）
      "noU"     — 去掉 U 项（对抗测试 3 的参考）
      "flip"    — 把键 (0,1) 的 +c†_0 c_1 方向 hopping 符号翻转（含 h.c. 也翻转，
                  保持厄米；对抗测试 1 参考之一）
      "nohc"    — 每条键只保留 c†_{j+1} c_j 一个方向（丢 h.c.；对抗测试 2 参考）
    """
    ob = OracleBasis(N, n_up, n_down)
    D = ob.dim
    H = np.zeros((D, D))
    for i, det in enumerate(ob.dets):
        if which == "full" or which == "nohc" or which == "flip":
            pass
        if which != "noU":
            H[i, i] += U * det_doublons(det)
        for spin in (0, 1):
            for j in range(N):
                jp = (j + 1) % N
                # 键 (j, j+1) 的两个方向：c†_{j+1} c_j 与 c†_j c_{j+1}
                directions = [(j, jp), (jp, j)]
                if which == "nohc":
                    directions = [(j, jp)]  # 只留一个方向 -> 非厄米
                for (a, b) in directions:
                    res = det_apply_hop(det, site_from=a, site_to=b, spin=spin)
                    if res is None:
                        continue
                    new_det, sign = res
                    coef = -t
                    if which == "flip" and spin == 0 and (a, b) == (0, 1):
                        coef = +t  # 单条跳跃项符号翻转（含 h.c. 同步翻转保厄米）
                    H[ob.index[new_det], i] += coef * sign
    return H


# ---------------------------------------------------------------------------
# 独立稀疏哈密顿量（N=8 主块用，避免 4900^2 稠密内存）
# ---------------------------------------------------------------------------

def sparse_hamiltonian_oracle(N: int, t: float, U: float, n_up: int, n_down: int):
    """与 dense_hamiltonian 同物理，但以 COO 三元组产出（返回 (rows, cols, vals, dim)）。"""
    import scipy.sparse as sp

    ob = OracleBasis(N, n_up, n_down)
    rows, cols, vals = [], [], []
    def add(r, c, v):
        rows.append(r)
        cols.append(c)
        vals.append(v)
    for i, det in enumerate(ob.dets):
        if U != 0.0:
            add(i, i, U * det_doublons(det))
        for spin in (0, 1):
            for j in range(N):
                jp = (j + 1) % N
                for (a, b) in [(j, jp), (jp, j)]:
                    res = det_apply_hop(det, site_from=a, site_to=b, spin=spin)
                    if res is None:
                        continue
                    new_det, sign = res
                    add(ob.index[new_det], i, -t * sign)
    H = sp.coo_matrix((vals, (rows, cols)), shape=(ob.dim, ob.dim)).tocsr()
    H.sum_duplicates()
    return H


# ---------------------------------------------------------------------------
# U=0 解析基准
# ---------------------------------------------------------------------------

def free_levels(N: int, t: float = 1.0) -> np.ndarray:
    """单粒子能级 eps_k = -2 t cos(2 pi k / N)。"""
    k = np.arange(N)
    return -2.0 * t * np.cos(2.0 * np.pi * k / N)


def free_fermion_ground_energy(N: int, n_elec: int, t: float = 1.0) -> float:
    """U=0 时 n_elec 个电子（自旋简并 2）的基态能量 = n_elec 个最低 mode 能量之和。"""
    modes = np.sort(np.concatenate([free_levels(N, t), free_levels(N, t)]))
    return float(np.sum(modes[:n_elec]))


def block_spectrum_free(N: int, t: float, n_spin: int) -> np.ndarray:
    """单自旋种类占据 n_spin 个 mode 的所有能量取值（含简并的多重数排列）。"""
    eps = free_levels(N, t)
    return np.array([sum(c) for c in combinations(eps, n_spin)]) if n_spin > 0 else np.zeros(1)


def block_eigs_free(N: int, t: float, n_up: int, n_down: int) -> np.ndarray:
    """U=0 时 (n_up,n_down) 块的解析能谱（up/down 卷积）。"""
    eu = block_spectrum_free(N, t, n_up)
    ed = block_spectrum_free(N, t, n_down)
    return np.sort((eu[:, None] + ed[None, :]).ravel())


def analytic_dos(omega_grid: np.ndarray, N: int, t: float, eta: float) -> np.ndarray:
    """U=0 解析总态密度 rho(w) = 2 sum_k (1/pi) eta / ((w - eps_k)^2 + eta^2)。"""
    eps = free_levels(N, t)
    w = np.asarray(omega_grid, dtype=float)
    return 2.0 * np.sum(
        (1.0 / np.pi) * eta / ((w[:, None] - eps[None, :]) ** 2 + eta ** 2), axis=1
    )


def analytic_mu_free(N: int, t: float = 1.0) -> float:
    """U=0 的 mu = [E0(N+1) - E0(N-1)] /2（N 个格点，此处 N=格点数，半满 N 电子）。"""
    return 0.5 * (free_fermion_ground_energy(N, N + 1, t)
                  - free_fermion_ground_energy(N, N - 1, t))


# ---------------------------------------------------------------------------
# 独立实现的连分数（与 src 对照用；本身用「b_M=0 约定」的反向递归）
# ---------------------------------------------------------------------------

def my_continued_fraction_g00(z: complex, alphas, betas) -> complex:
    """反向递归 [(z-H)^{-1}]_{00}：g = 0; for m in M..0: g = 1/(z - a_m - b_m^2 g)（b_M=0）。"""
    a = np.asarray(alphas, dtype=complex)
    b = np.asarray(betas, dtype=complex)
    M = len(a) - 1
    g = 0.0 + 0.0j
    for m in range(M, -1, -1):
        bm = b[m] if m < len(b) else 0.0
        g = 1.0 / (z - a[m] - bm * bm * g)
    return g


# ---------------------------------------------------------------------------
# 解析与高精度参考数值（用于独立交叉校验）
# ---------------------------------------------------------------------------

REF = {
    "E0_N8_U4": -4.60352629998919,
    "mu_U4": 2.0,
    "w_half_filling": 8.0,
    "residual_typ": 5.44e-15,
    "U0_benchmark_typ": 4.37e-14,
    "ratio_U0": 0.992,
    "ratio_U2": 0.0930,
    "ratio_U4": 0.0275,
    "ratio_U6": 0.0130,
    "ratio_U8": 0.00713,
    "transl_U4": 1.0,
    "transl_U0_N8": 0.877545257844,
    "off_by_one_dev": 3.5e-1,
    "forward_drift": 0.567,
}
