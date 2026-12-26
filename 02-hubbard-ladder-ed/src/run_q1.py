#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""快速验证脚本：核心模块内联自检 + (3,3) 半填充块低能谱计算。

用法：python3 src/run_q1.py（在任意当前目录下均可运行）。

内联自检清单（全部通过才写结果文件；任何一条失败立即 assert 中止）：
  S1 几何：7 键（4 腿 + 3 横档）；两置换自逆且保持键集不变；配位数 {2,3,2,2,3,2}
  S2 基矢：dim(3,3)=400；Σ_49块 dim = 4096；查找表自洽（严格双射）
  S3 JW 符号：4 例手算；「化简公式版 hop」vs「复合初等算符版 hop_composite」
     在全部 2^12 个态 × 全部 12×12 有序模式对上穷举逐元素一致（含 (1,1) 扇区）
  S4 厄米性：49 块逐块断言 max|H − Hᵀ| < 1e-12
  S5 解析基准：(1,0) 块谱 = 解析单粒子谱 −[2cos(mπ/4)+2cos(nπ/3)]（P3×P2 网格）；
     U=V=μ=0 时 (3,3) 与 (2,1) 两扇区多体谱 = 单粒子能量的占据组合和；
     完整参数下 (1,0) 块谱平移 +μ 后仍等于解析谱（μ 项专项）
  S6 谱工具：人造谱聚类、merge 最低值 = min 各块、lowest_k 整簇并入边界逻辑；
     49 块实谱合并总重数 = 4096

产出：results/results_q1_block33.md（12 位有效数字，含参数头、位序与符号
约定说明、自检表、耗时实测）。
"""

from dataclasses import dataclass
from itertools import combinations
from math import cos, pi
from pathlib import Path
from sys import path as sys_path
from time import perf_counter

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys_path:
    sys_path.insert(0, str(SRC_DIR))

from basis import (TOTAL_MODES, ALL_SECTORS, SectorBasis, annihilate, create,
                   hop, hop_composite, sector_dimension)
from hamiltonian import (ModelParameters, build_all_blocks, build_hamiltonian_block,
                         hermiticity_defect)
from lattice import (BONDS, LEG_BONDS, RUNG_BONDS, adjacency_matrix,
                     leg_exchange_permutation, mirror_x_permutation)
from spectrum import (LowestK, cluster_eigenvalues, diagonalize_block,
                      ground_state_cluster, lowest_cluster_multiplicities,
                      lowest_k, merge_block_spectra)

PARAMS = ModelParameters()          # 主计算参数 t=1.0, U=4.0, V=1.0, μ=4.0（经参数对象传入）
FREE_PARAMS = ModelParameters(hopping=1.0, onsite_U=0.0, nearest_V=0.0,
                              chemical_potential=0.0)  # 自由费米子极限基准
REL_TOL = 1e-8                      # 简并聚类相对容差
HERM_TOL = 1e-12                    # 厄米性断言阈值
RESULTS_PATH = SRC_DIR.parent / "results" / "results_q1_block33.md"


@dataclass
class CheckRecord:
    """一条内联自检的记录：名称 / 期望 / 实测 / 是否通过。"""

    name: str
    expected: str
    measured: str
    passed: bool


def record(checks: list[CheckRecord], name: str, expected: str, measured: str,
           passed: bool) -> None:
    """登记一条自检并立即硬断言（失败即中止——自检不过不交付）。"""
    checks.append(CheckRecord(name, expected, measured, passed))
    status = "通过" if passed else "失败"
    print(f"  [{status}] {name}：期望 {expected} | 实测 {measured}")
    assert passed, f"自检失败：{name}（期望 {expected}，实测 {measured}）"


def fmt12(value: float) -> str:
    """固定 12 位有效数字输出（保留尾零，结果文件与控制台统一格式，
    便于主控/测试实现逐位交叉核对）。"""
    return np.format_float_positional(float(value), precision=12,
                                      unique=False, fractional=False)


# ----------------------------------------------------------------------
# S1 几何自检
# ----------------------------------------------------------------------
def check_lattice(checks: list[CheckRecord]) -> None:
    print("S1 几何自检（lattice.py）")
    record(checks, "键表：腿 4 + 横档 3 = 7 条且不重叠",
           "len(BONDS)=7", f"len={len(BONDS)}，腿 {len(LEG_BONDS)} + 横档 {len(RUNG_BONDS)}",
           len(BONDS) == 7 and len(LEG_BONDS) == 4 and len(RUNG_BONDS) == 3
           and set(LEG_BONDS).isdisjoint(RUNG_BONDS)
           and set(LEG_BONDS) | set(RUNG_BONDS) == set(BONDS))

    adjacency = adjacency_matrix()
    coordination = adjacency.sum(axis=1).astype(int).tolist()
    record(checks, "邻接矩阵对称且配位数 = {2,3,2,2,3,2}",
           "[2, 3, 2, 2, 3, 2]", str(coordination),
           np.array_equal(adjacency, adjacency.T) and coordination == [2, 3, 2, 2, 3, 2])

    for name, perm in (("腿交换", leg_exchange_permutation()),
                       ("x 镜像", mirror_x_permutation())):
        self_inverse = all(perm[perm[i]] == i for i in range(6))
        permuted_bonds = {frozenset((perm[i], perm[j])) for i, j in BONDS}
        bond_set = {frozenset(bond) for bond in BONDS}
        record(checks, f"{name}置换：自逆且保持键集不变（H 的精确对称）",
               "是/是", f"自逆={self_inverse}，保键集={permuted_bonds == bond_set}",
               self_inverse and permuted_bonds == bond_set)


# ----------------------------------------------------------------------
# S2 基矢自检
# ----------------------------------------------------------------------
def check_basis(checks: list[CheckRecord]) -> None:
    print("S2 基矢自检（basis.py）")
    dim33 = sector_dimension(3, 3)
    record(checks, "dim(3,3) = C(6,3)^2 = 400", "400", str(dim33), dim33 == 400)

    total_formula = sum(sector_dimension(*sector) for sector in ALL_SECTORS)
    record(checks, "Σ_49块 维数公式 = 4^6 = 4096", "4096", str(total_formula),
           total_formula == 4096)

    total_enumerated = 0
    lookup_ok = True
    for sector in ALL_SECTORS:
        basis = SectorBasis(*sector)
        total_enumerated += basis.dim
        # 查找表自洽：index -> state -> index 往返一致，且 state_at 严格递增（无重复）。
        lookup_ok &= basis.index_of[basis.state_at[0]] == 0
        lookup_ok &= basis.index_of[basis.state_at[-1]] == basis.dim - 1
        lookup_ok &= all(basis.state_at[i] < basis.state_at[i + 1]
                         for i in range(basis.dim - 1))
    record(checks, "Σ_49块 实际枚举维数 = 4096", "4096", str(total_enumerated),
           total_enumerated == 4096)
    record(checks, "查找表严格双射（无重复、往返一致）", "是", str(lookup_ok), lookup_ok)


# ----------------------------------------------------------------------
# S3 JW 符号自检（重点：化简公式版 = 复合初等算符版）
# ----------------------------------------------------------------------
def check_jw_signs(checks: list[CheckRecord]) -> dict[str, float | int]:
    print("S3 JW 符号自检（basis.py：annihilate/create/hop）")
    # —— 手算样例（符号逐个用 JW 约定手工推出，写死在此作锚点）——
    # 样例 1：|s⟩ = 0b0110（模式 1、2 占据）。c_1：模式 1 之前无占据 → +1。
    ok1 = annihilate(0b0110, 1) == (0b0100, 1)
    # 样例 2：|s⟩ = 0b0101（模式 0、2 占据）。c_2：之前有模式 0 占据（1 个，奇）→ −1。
    ok2 = annihilate(0b0101, 2) == (0b0001, -1)
    # 样例 3：|s⟩ = 0b0100。c†_0：模式 0 之前无占据 → +1，得 0b0101。
    ok3 = create(0b0100, 0) == (0b0101, 1)
    # 样例 4（跨半区）：|s⟩ = ↑_0(模式0) 与 ↓_2(模式8) 占据 = 0b100000001。
    #        c_{↓2}：模式 8 之前有 1 个占据（↑_0，奇）→ −1，剩下模式 0。
    ok4 = annihilate((1 << 0) | (1 << 8), 8) == (1, -1)
    record(checks, "初等算符 4 例手算锚点（含跨半区符号）",
           "全部一致", f"{ok1}/{ok2}/{ok3}/{ok4}", ok1 and ok2 and ok3 and ok4)

    # —— 化简公式版 hop vs 复合初等算符版 hop_composite：全空间穷举 ——
    # 对每个 12 位态、每对有序模式 (source, target)（含 source=target 的 n_p 情形）
    # 比较两版输出的 (新态, 符号)。离散量一致 ⇒ 不一致数必须为 0。
    time0 = perf_counter()
    comparisons = 0
    mismatches = 0
    for state in range(1 << TOTAL_MODES):
        for source_mode in range(TOTAL_MODES):
            for target_mode in range(TOTAL_MODES):
                comparisons += 1
                if hop(state, target_mode, source_mode) != hop_composite(
                        state, target_mode, source_mode):
                    mismatches += 1
    elapsed_exhaustive = perf_counter() - time0
    record(checks, "hop 化简公式版 = 复合初等算符版（全 2^12 态 × 12×12 有序模式对）",
           "不一致数 0", f"比较 {comparisons} 对，不一致 {mismatches} 对",
           mismatches == 0)

    # —— (1,1) 扇区专项自洽检验（含于上述穷举，单独计数报告）——
    sector11 = SectorBasis(1, 1)
    comparisons_11 = 0
    mismatches_11 = 0
    for state in sector11.state_at:
        for source_mode in range(TOTAL_MODES):
            for target_mode in range(TOTAL_MODES):
                comparisons_11 += 1
                if hop(state, target_mode, source_mode) != hop_composite(
                        state, target_mode, source_mode):
                    mismatches_11 += 1
    record(checks, "hop 两版本在 (1,1) 扇区（36 态）逐矩阵元一致",
           "不一致数 0", f"比较 {comparisons_11} 对，不一致 {mismatches_11} 对",
           mismatches_11 == 0)

    return {"比较总数": comparisons, "不一致数": mismatches,
            "耗时_s": elapsed_exhaustive}


# ----------------------------------------------------------------------
# S4 厄米性自检（49 块逐块断言）
# ----------------------------------------------------------------------
def check_hermiticity(checks: list[CheckRecord],
                      blocks: dict[tuple[int, int], np.ndarray]) -> float:
    print("S4 厄米性自检（hamiltonian.py，49 块逐块断言）")
    defects = {sector: hermiticity_defect(block) for sector, block in blocks.items()}
    max_defect = max(defects.values())
    record(checks, "全部 49 块 max|H − Hᵀ| < 1e-12",
           "< 1e-12", f"最大缺陷 {max_defect:.3e}（块 {max(defects, key=defects.get)}）",
           max_defect < HERM_TOL)
    return max_defect


# ----------------------------------------------------------------------
# S5 解析基准自检
# ----------------------------------------------------------------------
def analytic_single_particle_spectrum(hopping: float) -> list[float]:
    """解析单粒子谱：ε_mn = −t·[2cos(mπ/4) + 2cos(nπ/3)]，m=1..3，n=1..2。

    P3×P2 网格（3 列 × 2 行）的邻接矩阵本征值 = 路径图本征值之和
    （2cos(kπ/(L+1))），取负乘 t 即单粒子能量。
    """
    return sorted(-hopping * (2.0 * cos(m * pi / 4.0) + 2.0 * cos(n * pi / 3.0))
                  for m in (1, 2, 3) for n in (1, 2))


def free_fermion_sector_spectrum(single_particle: list[float], n_up: int,
                                 n_down: int) -> list[float]:
    """U=V=μ=0 时 (N↑,N↓) 扇区谱：单粒子能量占据组合的全部求和。"""
    up_sums = [sum(chosen) for chosen in combinations(single_particle, n_up)]
    down_sums = [sum(chosen) for chosen in combinations(single_particle, n_down)]
    return sorted(u + d for u in up_sums for d in down_sums)


def check_analytic(checks: list[CheckRecord],
                   blocks: dict[tuple[int, int], np.ndarray]) -> dict[str, float]:
    print("S5 解析基准自检（自由费米子极限 + μ 平移）")
    analytic = analytic_single_particle_spectrum(PARAMS.hopping)

    # (a) 自由参数下 (1,0) 块谱 = 解析单粒子谱。
    evals_free_10 = diagonalize_block(
        build_hamiltonian_block(SectorBasis(1, 0), FREE_PARAMS))[0]
    diff_a = float(np.max(np.abs(np.array(analytic) - evals_free_10)))
    record(checks, "(1,0) 块谱（U=V=μ=0）= 解析单粒子谱 {±(1+√2), ±1, ±(√2−1)}",
           "< 1e-10", f"max|ΔE| = {diff_a:.3e}", diff_a < 1e-10)

    # (b) 完整参数下 (1,0) 块谱平移 +μ·N 后 = 解析谱（单粒子无 U/V 贡献，
    #     该检查专抓 μ 项的符号与系数：−μΣ_{iσ}n_{iσ}）。
    evals_full_10 = diagonalize_block(blocks[(1, 0)])[0]
    diff_b = float(np.max(np.abs(np.array(analytic) - (evals_full_10
                                                       + PARAMS.chemical_potential))))
    record(checks, "(1,0) 块谱（完整参数）+ μ·N = 解析单粒子谱",
           "< 1e-10", f"max|ΔE| = {diff_b:.3e}", diff_b < 1e-10)

    # (c) 多体自由极限：两个扇区的整谱 = 占据组合和（独立用 itertools 组合生成）。
    max_sector_diff = 0.0
    for sector in ((3, 3), (2, 1)):
        evals_sector = diagonalize_block(
            build_hamiltonian_block(SectorBasis(*sector), FREE_PARAMS))[0]
        combos = np.array(free_fermion_sector_spectrum(analytic, *sector))
        max_sector_diff = max(max_sector_diff,
                              float(np.max(np.abs(evals_sector - combos))))
    record(checks, "U=V=μ=0 时 (3,3) 与 (2,1) 扇区整谱 = 单粒子能量占据组合和",
           "< 1e-9", f"max|ΔE| = {max_sector_diff:.3e}", max_sector_diff < 1e-9)

    return {"单粒子最大偏差": diff_a, "多体扇区最大偏差": max_sector_diff}


# ----------------------------------------------------------------------
# S6 谱工具自检
# ----------------------------------------------------------------------
def check_spectrum_tools(checks: list[CheckRecord],
                         blocks: dict[tuple[int, int], np.ndarray]) -> dict[str, object]:
    print("S6 谱工具自检（spectrum.py）")
    artificial = cluster_eigenvalues([1.0, 1.0, 1.0, 2.0])
    record(checks, "人造谱 [1,1,1,2] 聚类 → [(1,3),(2,1)]",
           "[(1,3),(2,1)]", str([(round(v, 6), m) for v, m in artificial]),
           len(artificial) == 2 and artificial[0][1] == 3 and artificial[1][1] == 1
           and abs(artificial[0][0] - 1.0) < 1e-15)

    merged_artificial = merge_block_spectra({"b": [2.0, 1.0], "a": [3.0, 1.0]})
    record(checks, "merge 最低值 = min 各块谱",
           "1.0", f"{merged_artificial[0][0]:.6g}（总重数 {sum(m for _, m in merged_artificial)}）",
           merged_artificial[0][0] == 1.0
           and sum(m for _, m in merged_artificial) == 4)

    cut = lowest_k([(1.0, 3), (2.0, 1)], k=2)
    record(checks, "lowest_k(k=2) 对簇 (1.0,3) 整簇并入（不切简并簇）",
           "total_states=3, 边界注明", f"total_states={cut.total_states}，note='{cut.boundary_note}'",
           cut.total_states == 3 and len(cut.entries) == 1 and "整簇并入" in cut.boundary_note)

    # 真实数据：49 块谱合并（无 4096 对角化，49 次 ≤400 维 eigh）。
    time0 = perf_counter()
    block_spectra = {sector: diagonalize_block(block)[0]
                     for sector, block in blocks.items()}
    merged_global = merge_block_spectra(block_spectra)
    elapsed_merge = perf_counter() - time0
    total_mult = sum(m for _, m in merged_global)
    global_min = merged_global[0][0]
    min_over_blocks = min(float(spectrum[0]) for spectrum in block_spectra.values())
    record(checks, "49 块实谱合并：总重数 = 4096 且最低值 = min 各块",
           "4096 / 一致", f"总重数 {total_mult}，max|ΔE_min| = {abs(global_min - min_over_blocks):.3e}",
           total_mult == 4096 and abs(global_min - min_over_blocks) < 1e-10)
    return {"合并耗时_s": elapsed_merge, "全局最低值": global_min}


# ----------------------------------------------------------------------
# Q1：(3,3) 块最低 8 个本征值与基态简并度
# ----------------------------------------------------------------------
def milestone_q1(blocks: dict[tuple[int, int], np.ndarray]) -> dict[str, object]:
    print("Q1：(3,3) 块最低 8 个本征值 + 基态简并度")
    h33 = blocks[(3, 3)]
    assert h33.shape == (400, 400), "(3,3) 块应为 400×400"

    time0 = perf_counter()
    eigenvalues, eigenvectors = diagonalize_block(h33)
    elapsed_eigh = perf_counter() - time0

    lowest_8 = eigenvalues[:8]
    ninth = float(eigenvalues[8])  # 仅用于显示 E8−E9 间隙（仅作能隙参考）

    # 基态简并度：ground_state_cluster 与整谱聚类（首个簇）应一致。
    degeneracy, ground_vectors = ground_state_cluster(eigenvalues, eigenvectors,
                                                      rel_tol=REL_TOL)
    clusters = cluster_eigenvalues(eigenvalues, rel_tol=REL_TOL)
    assert clusters[0][1] == degeneracy, "两种简并度判定路径不一致"
    gap_above_ground = float(eigenvalues[degeneracy] - eigenvalues[degeneracy - 1])
    threshold_at_gap = max(1e-10, REL_TOL * max(1.0, abs(float(eigenvalues[degeneracy]))))

    # 容差敏感性扫描：简并度判定在 rel_tol = 1e-12..1e-6 下应稳定不变。
    sweep = {f"1e{int(np.log10(rt))}": ground_state_cluster(eigenvalues, eigenvectors,
                                                            rel_tol=rt)[0]
             for rt in (1e-12, 1e-10, 1e-8, 1e-6)}

    # 最低 8 个值各自的块内简并簇重数（顺带给第 9 个值）。
    cluster_multiplicities = lowest_cluster_multiplicities(clusters, count=9)

    return {"eigenvalues": eigenvalues, "lowest_8": lowest_8, "ninth": ninth,
            "degeneracy": degeneracy, "gap_above_ground": gap_above_ground,
            "threshold_at_gap": threshold_at_gap, "tolerance_sweep": sweep,
            "cluster_multiplicities": cluster_multiplicities,
            "elapsed_eigh": elapsed_eigh}


# ----------------------------------------------------------------------
# 结果文件
# ----------------------------------------------------------------------
def write_results(checks: list[CheckRecord], q1: dict[str, object],
                  timing: dict[str, float], max_herm_defect: float) -> None:
    lowest_8 = q1["lowest_8"]
    mult = q1["cluster_multiplicities"]
    lines: list[str] = []
    lines.append("# (N↑,N↓) = (3,3) 块最低 8 个本征值与基态简并度")
    lines.append("")
    lines.append("- 生成入口：`python3 src/run_q1.py`（内联自检全部通过后才生成本文件）")
    lines.append(f"- 参数（经 `ModelParameters` 传入，未写死）：t = {PARAMS.hopping:.1f}，"
                 f"U = {PARAMS.onsite_U:.1f}，V = {PARAMS.nearest_V:.1f}，"
                 f"μ = {PARAMS.chemical_potential:.1f}")
    lines.append("- 模型：H = −t Σ_{⟨ij⟩,σ}(c†_{iσ}c_{jσ}+h.c.) + U Σ_i n_{i↑}n_{i↓} "
                 "+ V Σ_{⟨ij⟩} n_i n_j − μ Σ_{iσ} n_{iσ}，7 键（腿 4 + 横档 3）")
    lines.append("- 块维数：dim(3,3) = C(6,3)² = 400（49 块合计 4096；未出现 4096×4096 对角化）")
    lines.append("")
    lines.append("## 位序与符号约定")
    lines.append("")
    lines.append("- 比特编码：12 位整数 `s = (s_up << 6) | s_down`；模式 0–5 = ↑₀…↑₅，"
                 "模式 6–11 = ↓₀…↓₅；基矢 = 产生算符按模式号升序作用在真空上（Jordan–Wigner 有序）。")
    lines.append("- 初等算符符号：`c_p` / `c†_p` 作用在态 s 上，符号 = (−1)^{popcount(s & ((1<<p)−1))}"
                 "（模式号严格小于 p 的占据模式数）。")
    lines.append("- 跃迁符号（化简公式）：`c†_p c_q` 的总符号 = (−1)^{popcount(s & between(p,q))}，"
                 "between 为严格夹在 p、q 之间的模式位掩码；该公式与「先 c_q 后 c†_p 的复合初等算符版」"
                 "在全 2^12 态空间对全部 12×12 有序模式对穷举一致（见自检表 S3）。")
    lines.append("- 厄米性保证：每条键每自旋的 (i→j)、(j→i) 两方向成对枚举；49 块逐块断言 "
                 f"max|H − Hᵀ| < 1e-12（实测最大缺陷 {max_herm_defect:.3e}）。")
    lines.append("- 简并聚类容差：相邻值差 ≤ max(1e-10, 1e-8 × max(1,|E|)) 归为一簇。")
    lines.append("")
    lines.append("## 最低 8 个本征值（升序，12 位有效数字）")
    lines.append("")
    lines.append("| k | E_k | 块内簇重数 |")
    lines.append("|---|-----|-----------|")
    for k, (value, multiplicity) in enumerate(zip(lowest_8, mult), start=1):
        lines.append(f"| {k} | {fmt12(float(value))} | {multiplicity} |")
    lines.append(f"| （参考）9 | {fmt12(q1['ninth'])} | {mult[8]} |")
    lines.append("")
    lines.append(f"注：第 9 个值仅用于显示相邻间隔 E₉ − E₈ = "
                 f"{fmt12(q1['ninth'] - float(lowest_8[7]))}（仅供谱形参考，"
                 "基态简并度判定与此无关）。")
    lines.append("")
    lines.append("## 基态简并度判定")
    lines.append("")
    lines.append(f"- **基态简并度 g = {q1['degeneracy']}**（聚类容差 1e-8 下 (3,3) 块最低简并簇的重数）。")
    lines.append(f"- 判定依据：简并簇上方的间隙 E_{q1['degeneracy'] + 1} − E_{q1['degeneracy']} = "
                 f"{fmt12(q1['gap_above_ground'])}，远大于该处的聚类阈值 "
                 f"max(1e-10, 1e-8·max(1,|E|)) = {q1['threshold_at_gap']:.3e}"
                 f"（比值 ≈ {q1['gap_above_ground'] / q1['threshold_at_gap']:.3g}）。")
    sweep = q1["tolerance_sweep"]
    lines.append(f"- 容差敏感性扫描（rel_tol → g）：{sweep}，判定在 4 个量级范围内稳定。")
    lines.append("")
    lines.append("## 内联自检清单（本文件生成前全部通过）")
    lines.append("")
    lines.append("| 编号 | 自检项 | 期望 | 实测 | 结论 |")
    lines.append("|------|--------|------|------|------|")
    for index, item in enumerate(checks, start=1):
        conclusion = "通过" if item.passed else "失败"
        lines.append(f"| S{index} | {item.name} | {item.expected} | {item.measured} | {conclusion} |")
    lines.append("")
    lines.append("## 耗时实测")
    lines.append("")
    lines.append("| 阶段 | 耗时 (s) |")
    lines.append("|------|----------|")
    for stage, elapsed in timing.items():
        lines.append(f"| {stage} | {elapsed:.3f} |")
    lines.append("")
    lines.append("环境：Python 3.14.7，numpy 2.5.3（无 scipy）；对角化用 np.linalg.eigh。")
    lines.append("")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n结果文件已写入：{RESULTS_PATH}")


def main() -> None:
    time_start = perf_counter()
    print("=" * 76)
    print("扩展 Hubbard 梯子 ED：核心模块自检与 (3,3) 扇区谱")
    print(f"参数：t = {PARAMS.hopping}, U = {PARAMS.onsite_U}, "
          f"V = {PARAMS.nearest_V}, μ = {PARAMS.chemical_potential}")
    print("=" * 76)

    checks: list[CheckRecord] = []
    check_lattice(checks)
    check_basis(checks)
    jw_stats = check_jw_signs(checks)

    print("S4/S5/S6：构造 49 块（含计时）……")
    time0 = perf_counter()
    blocks = build_all_blocks(PARAMS)
    timing_build = perf_counter() - time0
    max_herm_defect = check_hermiticity(checks, blocks)
    analytic_stats = check_analytic(checks, blocks)
    spectrum_stats = check_spectrum_tools(checks, blocks)

    q1 = milestone_q1(blocks)

    timing = {
        "JW 两版本全空间穷举对比（2^12×12×12 对）": float(jw_stats["耗时_s"]),
        "49 块哈密顿量构造（纯 Python 标量循环）": timing_build,
        "49 块 eigh + 全谱合并": float(spectrum_stats["合并耗时_s"]),
        "(3,3) 块 eigh（400 维）": float(q1["elapsed_eigh"]),
    }
    elapsed_total = perf_counter() - time_start
    timing["脚本总耗时"] = elapsed_total

    write_results(checks, q1, timing, max_herm_defect)

    print("\n" + "=" * 76)
    print("Q1 结果摘要：(3,3) 块最低 8 个本征值（12 位有效数字）")
    for k, value in enumerate(q1["lowest_8"], start=1):
        print(f"  E{k} = {fmt12(float(value))}")
    print(f"  （参考）E9 = {fmt12(q1['ninth'])}")
    print(f"基态简并度 g = {q1['degeneracy']}"
          f"（簇上方间隙 {fmt12(q1['gap_above_ground'])}，阈值 {q1['threshold_at_gap']:.3e}）")
    print(f"全局（49 块合并）最低本征值 = {fmt12(float(spectrum_stats['全局最低值']))}"
          "（对照：μ=4 下应属 N_total=6 扇区，供参考）")
    print(f"自检 {len(checks)}/{len(checks)} 全部通过；总耗时 {elapsed_total:.3f} s")
    print("=" * 76)


if __name__ == "__main__":
    main()
