# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""2×3 开边界梯子几何模块。

格点编号与坐标（r_i = (i mod 3, i // 3)）：

    0 --- 1 --- 2   ← 上腿（y = 0）
    |     |     |
    3 --- 4 --- 5   ← 下腿（y = 1）

键表分两类：腿键 LEG_BONDS（沿 x 方向 4 条）与横档键 RUNG_BONDS（沿 y 方向
3 条），共 7 条无序键。BONDS 是全系统键表的**唯一数据来源**——哈密顿量跃迁项、
V 项、对称性校检全部引用它，避免键表在多处抄写造成漏键/多键（风险 R5）。

本模块还给出两个精确的空间对称置换（t/U/V/μ 各项在其作用下均不变），供
对称性校检 U_P H U_P^T = H 使用：
  * 腿交换 P_leg（上下腿互换）：site i ↔ i+3；
  * x 镜像 P_mirror（左右反转）：0↔2、3↔5、1 与 4 不动。
"""

from typing import Final

import numpy as np

NSITES: Final[int] = 6
"""格点总数（上腿 3 + 下腿 3）。"""

LEG_BONDS: Final[tuple[tuple[int, int], ...]] = ((0, 1), (1, 2), (3, 4), (4, 5))
"""腿键（沿 x 方向），4 条。"""

RUNG_BONDS: Final[tuple[tuple[int, int], ...]] = ((0, 3), (1, 4), (2, 5))
"""横档键（沿 y 方向），3 条。"""

BONDS: Final[tuple[tuple[int, int], ...]] = LEG_BONDS + RUNG_BONDS
"""全部 7 条无序键（腿在前、横档在后）。"""


def site_position(site: int) -> tuple[int, int]:
    """格点 site 的二维坐标 r = (x, y) = (site mod 3, site // 3)。

    Example: site_position(4) = (1, 1)（下腿中间格点）。
    """
    return (site % 3, site // 3)


def leg_exchange_permutation() -> list[int]:
    """腿交换置换（上腿 ↔ 下腿）。

    Returns:
        perm，perm[i] = 格点 i 经腿交换后到达的格点，即 [3, 4, 5, 0, 1, 2]
        （site i ↔ i+3，横档键两端互换、腿键换腿）。
    """
    return [3, 4, 5, 0, 1, 2]


def mirror_x_permutation() -> list[int]:
    """x 镜像置换（左右反转，x → 2 − x）。

    Returns:
        perm，perm[i] = 格点 i 经镜像后到达的格点，即 [2, 1, 0, 5, 4, 3]
        （0↔2、3↔5，中间列 1 与 4 不动）。
    """
    return [2, 1, 0, 5, 4, 3]


def adjacency_matrix() -> np.ndarray:
    """6×6 对称邻接矩阵（键为 1，其余为 0）。

    Notes:
        无相互作用单粒子跃迁哈密顿量 = −t × 本矩阵。P3×P2 网格的邻接矩阵
        本征值有解析形式 2cos(mπ/4) + 2cos(nπ/3)（m=1..3 沿 x，n=1..2 沿 y），
        故单粒子能量 ε_mn = −t·[2cos(mπ/4) + 2cos(nπ/3)]，是自由费米子
        极限校检（C2）的解析基准。
    """
    adjacency = np.zeros((NSITES, NSITES), dtype=np.float64)
    for i, j in BONDS:
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0
    return adjacency
