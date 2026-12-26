# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""基准与对称性工具：U=0 解析态密度（最强校检）与平移对称性判据。

U=0 时模型退化为自由费米子，总态密度必须严格等于
    rho(omega) = 2 * sum_k (1/pi) * eta / [ (omega - eps_k)^2 + eta^2 ],
    eps_k = -2 t cos(2 pi k / N)。
这条逐点基准同时锁定：跳跃幅度 t（峰位）、周期边界（k 简并 -> 峰高比 2:1）、
eta（峰宽/峰高）、权重归一化（总面积）——任何一处错都会使逐点比较失败。

平移算符 T（单粒子 c†_j -> c†_{j+1}）在基矢上的作用是带符号的循环移位：
电子绕过 N-1 -> 0 边界时要与路径上的电子反对易一次，因此
    T|m_up, m_down> = s(m_up) s(m_down) |rot(m_up), rot(m_down)>,
    s(m) = -1  当且仅当 bit N-1 置位且该种类粒子数为偶数。
（单元性自动成立；与 H 对易由数值校检验证。）
"""

import numpy as np
import scipy.sparse as sp

try:  # 兼容包导入与直接导入
    from .basis import FermionBasis, popcount_table
except ImportError:  # pragma: no cover
    from basis import FermionBasis, popcount_table


def analytic_free_fermion_dos(omega_grid: np.ndarray, num_sites: int,
                              hopping_t: float, eta: float) -> np.ndarray:
    """U=0 解析总态密度。omega_grid 为绝对频率轴（U=0 时 mu=0）。"""
    omega = np.asarray(omega_grid, dtype=np.float64)
    k_indices = np.arange(num_sites)
    eps_k = -2.0 * hopping_t * np.cos(2.0 * np.pi * k_indices / num_sites)
    rho = np.zeros_like(omega)
    for eps in eps_k:
        rho += (1.0 / np.pi) * eta / ((omega - eps) ** 2 + eta ** 2)
    return 2.0 * rho  # 自旋简并因子 2


def _rotate_mask(mask: int, num_sites: int) -> int:
    """mask 循环左移一位：bit j -> bit j+1，bit N-1 -> bit 0。"""
    return ((mask << 1) & ((1 << num_sites) - 1)) | (mask >> (num_sites - 1))


def translation_action(basis: FermionBasis):
    """平移算符在块基矢上的作用 (dst_index, sign) 数组。"""
    n = basis.num_sites
    pc = popcount_table(n)
    dim = basis.dim
    dst = np.empty(dim, dtype=np.int64)
    signs = np.empty(dim, dtype=np.float64)
    for idx in range(dim):
        mu, md = basis.masks(idx)
        ru = _rotate_mask(mu, n)
        rd = _rotate_mask(md, n)
        j = basis.index(ru, rd)
        if j < 0:
            raise RuntimeError("平移后的态不在同一块内（实现错误）")
        # 绕边界的电子需与 (n_species - 1) 个电子反对易：奇偶由 (n-1)*bit_{N-1} 决定
        su = -1.0 if ((mu >> (n - 1)) & 1) and (basis.n_up % 2 == 0) else 1.0
        sd = -1.0 if ((md >> (n - 1)) & 1) and (basis.n_down % 2 == 0) else 1.0
        dst[idx] = j
        signs[idx] = su * sd
    return dst, signs


def build_translation_sparse(basis: FermionBasis) -> sp.csr_matrix:
    """平移算符的稀疏矩阵表示（用于单元性/对易性校检）。"""
    dst, signs = translation_action(basis)
    rows = dst
    cols = np.arange(basis.dim)
    return sp.csr_matrix((signs, (rows, cols)), shape=(basis.dim, basis.dim))


def translation_overlap(state: np.ndarray, basis: FermionBasis) -> float:
    """|<Phi| T |Phi>|：接近 1 => 平移本征态（"一格点 x N" 捷径安全）；
    明显小于 1 => 简并基态的混合（单格点捷径不安全）。"""
    dst, signs = translation_action(basis)
    t_state = np.zeros(basis.dim)
    t_state[dst] = signs * np.asarray(state, dtype=np.float64)
    return abs(float(np.asarray(state) @ t_state))
