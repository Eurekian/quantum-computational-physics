# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""谱工具模块：分块对角化、简并簇聚类、全局谱合成与最低 k 态。

设计要点：
  * 只对 ≤400 维的块做 np.linalg.eigh；全系统谱 = 49 块谱的**归并**
    （不同 (N↑,N↓) 子空间相互正交，重数直接相加），绝不拼装/对角化
    4096×4096 稠密矩阵。
  * 简并聚类用相对容差：相邻值 a ≤ b 之差 ≤ max(abs_floor,
    rel_tol·max(1,|b|)) 归为一簇。为什么不用绝对容差：eigh 的数值误差随
    谱宽（本模型 |E| 可达 ~30）放大，绝对容差会在此尺度下误并/漏并；
    1e-8 相对容差比 eigh 的 ~1e-13 实际误差大 5 个量级、又比物理近简并
    间隙小许多量级，两侧都安全。
"""

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

ABS_FLOOR: float = 1e-10
"""绝对容差下限：|E| ≲ 1 时相对容差退化，用此下限兜底。"""


def diagonalize_block(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """厄米（实对称）块的本征分解。

    Args:
        matrix: 实对称稠密矩阵（≤400 维，来自 build_hamiltonian_block）。

    Returns:
        (升序本征值数组, 列本征矢数组)，evecs[:, k] 对应 evals[k]。
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    order = np.argsort(eigenvalues)  # eigh 已升序，再排一次是防御性冗余
    return eigenvalues[order], eigenvectors[:, order]


def _merge_threshold(value: float, rel_tol: float, abs_floor: float) -> float:
    """聚类判据的阈值 max(abs_floor, rel_tol·max(1, |value|))。"""
    return max(abs_floor, rel_tol * max(1.0, abs(value)))


def cluster_eigenvalues(values: Sequence[float], rel_tol: float = 1e-8,
                        abs_floor: float = ABS_FLOOR) -> list[tuple[float, int]]:
    """把本征值按容差聚成简并簇。

    判据：排序后**相邻两值**之差 ≤ max(abs_floor, rel_tol·max(1,|值|)) 则归入
    同一簇（链式归并：簇通过相邻对相连）。代表值取簇内平均——对真简并
    （eigh 误差 ~1e-13）平均与任一成员之差远小于容差，不影响判定。

    Args:
        values: 任意次序的本征值（内部会排序）。
        rel_tol: 相对容差（默认 1e-8）。
        abs_floor: 绝对容差下限。

    Returns:
        [(簇代表值(平均), 重数)]，按代表值升序；Σ重数 = len(values)。
    """
    clusters: list[list[float]] = []
    previous: float | None = None
    for value in sorted(values):
        if previous is not None and (
                value - previous) <= _merge_threshold(value, rel_tol, abs_floor):
            clusters[-1].append(value)
        else:
            clusters.append([value])
        previous = value
    return [(sum(members) / len(members), len(members)) for members in clusters]


def merge_block_spectra(spectra: Mapping[tuple[int, int], Sequence[float]],
                        rel_tol: float = 1e-8) -> list[tuple[float, int]]:
    """合并 49 块谱为全系统谱（升序、含重数）。

    为什么直接拼接即可：不同 (N↑,N↓) 块的希尔伯特子空间相互正交，
    全系统简并度 = 各块重数之和；无需（也禁止）拼装 4096 维矩阵。

    Returns:
        [(簇代表值, 总重数)]，Σ总重数 = Σ各块维数（本模型 4096）。
    """
    all_values: list[float] = []
    for block_values in spectra.values():
        all_values.extend(block_values)
    return cluster_eigenvalues(all_values, rel_tol=rel_tol)


@dataclass
class LowestK:
    """lowest_k 的结果：按重数截取的最低 k 个态所在的简并簇。"""

    entries: list[tuple[float, int]]
    """已并入的簇 [(代表值, 重数)]，升序。"""
    boundary_note: str
    """截断边界的说明（整簇并入 / 恰好边界 / 谱不足）。"""
    total_states: int
    """已并入的总态数（Σ重数，≥ k 或 = 谱总数）。"""


def lowest_k(merged: list[tuple[float, int]], k: int = 20) -> LowestK:
    """从合并谱中取最低 k 个**态**（按重数计，简并簇不切开）。

    为什么整簇处理：简并簇是一个物理多重态（SU(2) 或空间对称的直积），
    切开一半无物理意义；若第 k 个态落在簇内，则整簇并入并在 boundary_note
    注明「E ≤ E_k 的态共 N ≥ k 个」。
    """
    entries: list[tuple[float, int]] = []
    total = 0
    for value, multiplicity in merged:
        if total >= k:
            break
        entries.append((value, multiplicity))
        total += multiplicity
    if total > k:
        boundary_note = (f"第 {k} 个态位于简并簇内部：为保证简并簇完整，整簇并入，"
                         f"E ≤ E_{k} 的态共 {total} 个（≥ {k}）。")
    elif total == k:
        boundary_note = f"截断点恰好落在簇边界：E ≤ E_{k} 的态共 {total} 个。"
    else:
        boundary_note = f"谱中态总数 {total} < {k}，全部列出。"
    return LowestK(entries=entries, boundary_note=boundary_note, total_states=total)


def lowest_cluster_multiplicities(clusters: Sequence[tuple[float, int]],
                                  count: int) -> list[int]:
    """升序谱中前 count 个本征值各自所属简并簇的重数。

    为什么需要它：结果表要为「最低 8 个（+参考第 9 个）本征值」逐行标注块内
    簇重数；直接对整谱聚类后按簇展开即可，run_q1.py 与 run_physics.py 共用
    本函数，避免两处维护同一段展开逻辑。

    Args:
        clusters: cluster_eigenvalues 的输出（升序 [(代表值, 重数)]）。
        count: 需要标注的前多少个本征值。

    Returns:
        长度为 count 的列表，第 k 项 = 升序第 k 个本征值所在簇的重数
        （Σ_k 输出 ≤ 所用簇的重数之和）。
    """
    multiplicities: list[int] = []
    cumulative = 0
    for _, cluster_multiplicity in clusters:
        cumulative += cluster_multiplicity
        if len(multiplicities) < count:
            multiplicities.extend([cluster_multiplicity]
                                  * min(cluster_multiplicity, count - len(multiplicities)))
        if cumulative >= count:
            break
    return multiplicities


def ground_state_cluster(eigenvalues: np.ndarray, eigenvectors: np.ndarray,
                         rel_tol: float = 1e-8) -> tuple[int, np.ndarray]:
    """基态简并簇：从最低本征值起向后链式归并（判据与 cluster_eigenvalues 一致）。

    Args:
        eigenvalues: 升序本征值（diagonalize_block 的返回）。
        eigenvectors: 对应列本征矢。
        rel_tol: 相对容差。

    Returns:
        (简并度 g, 基矢 evecs[:, :g])。g 个基矢张成谱投影子 P 的像空间，
        后续观测量取投影平均 (1/g)Σ⟨ψ_k|O|ψ_k⟩（基无关，见规划 §1.6）。
    """
    degeneracy = 1
    n_levels = len(eigenvalues)
    while degeneracy < n_levels and (
            eigenvalues[degeneracy] - eigenvalues[degeneracy - 1]
            <= _merge_threshold(eigenvalues[degeneracy], rel_tol, ABS_FLOOR)):
        degeneracy += 1
    return degeneracy, eigenvectors[:, :degeneracy]
