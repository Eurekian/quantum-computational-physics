# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""分块哈密顿量构造模块。

H = −t Σ_{⟨ij⟩,σ} (c†_{iσ}c_{jσ} + h.c.)    跃迁项（7 键 × 2 自旋 × 2 方向）
  + U Σ_i n_{i↑} n_{i↓}                        格点 Hubbard 排斥
  + V Σ_{⟨ij⟩} n_i n_j                          最近邻密度排斥（n_i = n_{i↑}+n_{i↓}）
  − μ Σ_{iσ} n_{iσ}                             化学势（扇区内为常数 −μ(N↑+N↓)）

为什么能分块：[H, N↑] = [H, N↓] = 0——跃迁项每次移动一个电子且不翻转自旋，
对每个自旋的粒子数净改变为 0；U/V/μ 三项是占据数的函数。因此希尔伯特空间
按 (N↑,N↓) 直和分解为 49 个块，最大 (3,3) 块 400 维，利用
U(1)×U(1) 对称性避免直接对角化 4096×4096 稠密矩阵。

为什么厄米是**结构性**成立的：对每条键、每个自旋同时枚举 (i→j) 与 (j→i)
两个方向。正向矩阵元 H[s', s] = −t·sign(s)，反向 H[s, s'] = −t·sign(s')；
s 与 s' 只在 source/target 两个模式位上不同，而 between 开区间内的占据在
两态中相同 ⇒ sign' = sign，故两元素相等，矩阵实对称。构造完成后仍**逐块
断言** max|H−Hᵀ| < 1e-12（校检 C4；它是必要条件，抓单方向跃迁缺失）。

效率：外层遍历 28 个跃迁项、内层扫扇区基矢，每态至多一次字典查找——
O(dim × 28)，绝不出现 O(dim²) 的逐矩阵元双循环；全部 49 块合计约
4096×28 ≈ 1.1×10⁵ 次初等操作，纯 Python 秒级以内。
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from basis import (ALL_SECTORS, DOWN_OFFSET, UP_OCCUPANCY_MASK, SectorBasis,
                   down_mode, hop, popcount, up_mode)
from lattice import BONDS


@dataclass(frozen=True)
class ModelParameters:
    """模型参数容器：t、U、V、μ（所有参数均经由此对象传入）。

    Attributes:
        hopping: 跃迁振幅 t（默认 1.0）。
        onsite_U: 格点 Hubbard 排斥 U（默认 4.0）。
        nearest_V: 最近邻密度排斥 V（默认 1.0）。
        chemical_potential: 化学势 μ（默认 4.0；H 中以 −μΣ_{iσ}n_{iσ} 出现）。

    Notes:
        另提供同义只读属性 hopping_amplitude / onsite_interaction /
        nearest_neighbor_interaction，兼容描述性命名调用方。
    """

    hopping: float = 1.0
    onsite_U: float = 4.0
    nearest_V: float = 1.0
    chemical_potential: float = 4.0

    @property
    def hopping_amplitude(self) -> float:
        """t 的描述性别名。"""
        return self.hopping

    @property
    def onsite_interaction(self) -> float:
        """U 的描述性别名。"""
        return self.onsite_U

    @property
    def nearest_neighbor_interaction(self) -> float:
        """V 的描述性别名。"""
        return self.nearest_V


def diagonal_energy(state: int, params: ModelParameters,
                    bonds: Sequence[tuple[int, int]] = BONDS) -> float:
    """基矢 state 的对角能量 E_diag（U + V − μ 三项，占据数的直接函数）。

    E_diag(s) = U·Σ_i n_{i↑}n_{i↓}
              + V·Σ_{⟨ij⟩∈bonds} n_i·n_j     （n_i = n_{i↑}+n_{i↓}，无序键只数一次）
              − μ·(N↑ + N↓)
    """
    s_up = state >> DOWN_OFFSET
    s_down = state & UP_OCCUPANCY_MASK
    # 格点 i 双占据 ⇔ up、down 两半区在位 i 同时为 1 → popcount(up & down)。
    double_occupancy_total = popcount(s_up & s_down)
    v_energy = 0.0
    for i, j in bonds:
        n_i = ((s_up >> i) & 1) + ((s_down >> i) & 1)
        n_j = ((s_up >> j) & 1) + ((s_down >> j) & 1)
        v_energy += n_i * n_j
    particle_number = popcount(s_up) + popcount(s_down)
    return (params.onsite_U * double_occupancy_total
            + params.nearest_V * v_energy
            - params.chemical_potential * particle_number)


def build_hamiltonian_block(basis: "SectorBasis | tuple[int, int]",
                            params: ModelParameters,
                            bonds: Sequence[tuple[int, int]] = BONDS) -> np.ndarray:
    """构造一个 (N↑,N↓) 块的哈密顿量稠密矩阵（实对称 float64）。

    Args:
        basis: SectorBasis 对象；也接受 (n_up, n_down) 元组（内部自动建基）。
        params: t/U/V/μ 参数对象。
        bonds: 无序键表（默认 BONDS；可替换用于自由极限/变异校检）。

    Returns:
        (basis.dim, basis.dim) 的厄米稠密矩阵，行=新态、列=旧态。

    Notes:
        矩阵元约定 H[s', s] = ⟨s'|H|s⟩。跃迁项对每条键每自旋的两个方向
        (i→j)、(j→i) 成对枚举（见模块 docstring 的厄米性论证）；U/V/μ 的
        对角项由占据位直接读出。
    """
    if isinstance(basis, tuple):
        basis = SectorBasis(basis[0], basis[1])
    matrix = np.zeros((basis.dim, basis.dim), dtype=np.float64)
    state_at = basis.state_at
    index_of = basis.index_of

    # 对角项：占据数的直接函数，每基矢一次扫描。
    for column, state in enumerate(state_at):
        matrix[column, column] = diagonal_energy(state, params, bonds)

    # 跃迁项：−t·(c†_target c_source + h.c.)。外层 7键 × 2自旋 × 2方向 = 28 项，
    # 内层扫扇区基矢；hop 内部先做占据判定，非法跃迁直接跳过。
    for i, j in bonds:
        for mode_of in (up_mode, down_mode):
            mode_i, mode_j = mode_of(i), mode_of(j)
            for source_mode, target_mode in ((mode_i, mode_j), (mode_j, mode_i)):
                for column, state in enumerate(state_at):
                    result = hop(state, target_mode, source_mode)
                    if result is not None:
                        new_state, sign = result
                        matrix[index_of[new_state], column] += -params.hopping * sign
    return matrix


def build_all_blocks(params: ModelParameters,
                     bonds: Sequence[tuple[int, int]] = BONDS
                     ) -> dict[tuple[int, int], np.ndarray]:
    """构造全部 49 个 (N↑,N↓) 块。

    Returns: {(N↑,N↓): H_block}，键取遍 lattice.NSITES+1 的平方（49 个）。
    """
    return {sector: build_hamiltonian_block(SectorBasis(*sector), params, bonds)
            for sector in ALL_SECTORS}


def hermiticity_defect(matrix: np.ndarray) -> float:
    """厄米性缺陷 max|H − Hᵀ|（实对称矩阵应为 0；断言阈值 1e-12）。

    Notes: 这是**必要条件**校检——只能抓单方向跃迁缺失、(p,q)/(q,p) 符号
    不一致；对成对对称的错误（t 整体变号、两方向同时漏键）不敏感，故不能
    替代谱级校检（C1/C2）。
    """
    return float(np.max(np.abs(matrix - matrix.T)))
