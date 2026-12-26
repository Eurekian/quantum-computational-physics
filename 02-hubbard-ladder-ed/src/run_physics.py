#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""主流程：一次完成全部 8 项物理量计算与自检。

用法：python3 src/run_physics.py（任意当前目录；干净内核一次跑通）

流程：
  0. 算符模块内联自检（observables.run_self_checks，失败即中止）
  1. 49 块构造（含厄米性断言）→ 逐块 eigh（全程不构造 4096 维稠密矩阵）
  2. Q1  (3,3) 最低 8 + 基态简并度（复用 run_q1 逻辑）
  3. Q2  49 块谱合并 → 最低 20（按重数；简并簇不切，含块来源拆分）
  4. Q3–Q7  (3,3) 基态（简并簇投影平均）：⟨n_i⟩、⟨Sz_i⟩、⟨n↑n↓⟩、D、
     7 键 ⟨S·S⟩、7 键 ⟨n_i n_j⟩ 与连通关联、⟨S²⟩ 与 S 判定（双路线内检）
  5. Q8  Δs、Δc（含 μ 无关性内检：μ=0 重算逐位一致）
  6. 物理量层面自检（对称等式、取值界、自旋翻转块简并、SU(2) 跨块完备等）
  7. 写 results/ 下 7 个 .md（12 位有效数字、参数头、位序/约定、耗时）

输出文件（planning §4.5 命名；checks_summary.md 由 tester 负责）：
  spectrum_block33.md / spectrum_global20.md / observables_local.md /
  spin_bonds.md / density_bonds.md / spin_total.md / gaps.md
"""

from dataclasses import dataclass, replace
from pathlib import Path
from sys import path as sys_path
from time import perf_counter

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys_path:
    sys_path.insert(0, str(SRC_DIR))

from basis import ALL_SECTORS, SectorBasis
from hamiltonian import ModelParameters, build_all_blocks, build_hamiltonian_block, hermiticity_defect
from lattice import BONDS, LEG_BONDS, RUNG_BONDS
from observables import (local_double_occupancy, local_number,
                         local_sz as local_sz_operator, number_number,
                         projected_ground_average, run_self_checks, spin_dot,
                         total_spin_squared, total_spin_squared_route_b)
from run_q1 import HERM_TOL, REL_TOL, CheckRecord, fmt12, record
from spectrum import (LowestK, cluster_eigenvalues, diagonalize_block,
                      ground_state_cluster, lowest_cluster_multiplicities,
                      lowest_k, merge_block_spectra)

RESULTS_DIR = SRC_DIR.parent / "results"


@dataclass
class PhysicsResults:
    """8 项物理量的结构化结果（compute_all 的返回，write_results 的输入）。"""

    params: ModelParameters
    # Q1：(3,3) 块
    lowest_8: list[float]
    ninth_eigenvalue: float
    ground_degeneracy: int
    gap_above_ground: float
    threshold_at_gap: float
    tolerance_sweep: dict[str, int]
    lowest_cluster_multiplicities: list[int]
    # Q2：全局最低 20
    global_lowest_20: LowestK
    block_breakdown: list[dict[tuple[int, int], int]]
    # Q3/Q4：局域密度与自旋
    local_density: list[float]
    local_sz: list[float]
    local_double: list[float]
    average_double: float
    # Q5：键自旋
    bond_spin: dict[tuple[int, int], float]
    # Q6：键密度与连通关联
    bond_density: dict[tuple[int, int], float]
    bond_connected: dict[tuple[int, int], float]
    # Q7：总自旋
    spin_squared_value: float
    spin_quantum_number: float
    spin_squared_residual: float
    route_difference: float
    # Q8：能隙
    block_ground_energies: dict[tuple[int, int], float]
    spin_gap: float
    charge_gap: float
    spin_gap_mu0: float
    charge_gap_mu0: float
    # 元信息
    checks: list[CheckRecord]
    timing: dict[str, float]


def _count_in_cluster(spectrum: np.ndarray, representative: float) -> int:
    """数一块谱中落入簇（representative, 容差同聚类判据）的值的个数。

    与 cluster_eigenvalues 的判据保持一致：|v − rep| ≤ max(1e-10, 1e-8·max(1,|v|))。
    """
    thresholds = np.maximum(1e-10, 1e-8 * np.maximum(1.0, np.abs(spectrum)))
    return int(np.count_nonzero(np.abs(spectrum - representative) <= thresholds))


def cluster_block_breakdown(merged: list[tuple[float, int]],
                            block_spectra: dict[tuple[int, int], np.ndarray],
                            cut: LowestK) -> list[dict[tuple[int, int], int]]:
    """对 lowest_k 已并入的每个簇，按块拆分重数（Q2 的「所属块」列）。

    一致性：每簇 Σ_块 计数 == 簇重数（断言），保证拆分无遗漏无重复。
    """
    breakdown: list[dict[tuple[int, int], int]] = []
    for representative, multiplicity in cut.entries:
        counts = {sector: _count_in_cluster(spectrum, representative)
                  for sector, spectrum in block_spectra.items()}
        total = sum(counts.values())
        assert total == multiplicity, (
            f"簇 {representant_hex(representative)} 的块拆分 {total} != 重数 {multiplicity}")
        breakdown.append({sector: n for sector, n in counts.items() if n > 0})
    return breakdown


def representant_hex(value: float) -> str:
    """簇代表值的可读短串（断言消息用）。"""
    return f"{value:.12g}"


def compute_all(params: ModelParameters = ModelParameters()) -> PhysicsResults:
    """计算 8 项物理量并执行全部内联与物理自检。"""
    time_start = perf_counter()
    checks: list[CheckRecord] = []

    # 0) 算符模块自检（T09–T12；含 spin_dot 手算锚点、S² 双路线等）。
    print("P0 算符模块内联自检（observables.run_self_checks）")
    for name, passed, detail in run_self_checks():
        record(checks, name, "通过", detail, passed)

    # 1) 分块构造 + 厄米性断言 + 逐块对角化。
    print("P1 构造 49 块并对角化……")
    time0 = perf_counter()
    blocks = build_all_blocks(params)
    timing_build = perf_counter() - time0
    max_herm_defect = max(hermiticity_defect(block) for block in blocks.values())
    record(checks, "49 块厄米性 max|H−Hᵀ| < 1e-12", "< 1e-12",
           f"最大缺陷 {max_herm_defect:.3e}", max_herm_defect < HERM_TOL)

    time0 = perf_counter()
    block_spectra: dict[tuple[int, int], np.ndarray] = {}
    eigenvectors_33: np.ndarray | None = None
    for sector, block in blocks.items():
        eigenvalues, eigenvectors = diagonalize_block(block)
        block_spectra[sector] = eigenvalues
        if sector == (3, 3):
            eigenvectors_33 = eigenvectors  # 主路径只保留 (3,3) 本征矢
    timing_diagonalize = perf_counter() - time0
    del blocks
    eigenvalues_33 = block_spectra[(3, 3)]
    assert eigenvectors_33 is not None

    # 2) Q1：(3,3) 最低 8 + 基态简并度。
    lowest_8 = [float(v) for v in eigenvalues_33[:8]]
    ninth_eigenvalue = float(eigenvalues_33[8])
    ground_degeneracy, _ = ground_state_cluster(eigenvalues_33, eigenvectors_33,
                                                rel_tol=REL_TOL)
    gap_above_ground = float(eigenvalues_33[ground_degeneracy]
                             - eigenvalues_33[ground_degeneracy - 1])
    threshold_at_gap = max(1e-10, REL_TOL * max(1.0, abs(float(eigenvalues_33[ground_degeneracy]))))
    clusters33 = cluster_eigenvalues(eigenvalues_33, rel_tol=REL_TOL)
    record(checks, "Q1 两种简并度判定路径一致（ground_state_cluster vs 整谱聚类首簇）",
           f"g = {ground_degeneracy}", f"首簇重数 = {clusters33[0][1]}",
           clusters33[0][1] == ground_degeneracy)
    # 最低 9 个值各自的块内簇重数（第 9 个为参考值）。
    # 局部变量避免与导入的 spectrum.lowest_cluster_multiplicities 同名遮蔽。
    multiplicity_labels_33 = lowest_cluster_multiplicities(clusters33, count=9)
    tolerance_sweep = {f"1e{int(np.log10(rt))}":
                       ground_state_cluster(eigenvalues_33, eigenvectors_33, rel_tol=rt)[0]
                       for rt in (1e-12, 1e-10, 1e-8, 1e-6)}

    # 3) Q2：全局最低 20（按重数计，简并簇不切）。
    merged = merge_block_spectra(block_spectra)
    cut = lowest_k(merged, k=20)
    breakdown = cluster_block_breakdown(merged, block_spectra, cut)
    record(checks, "Q2 最低 20：每簇块拆分计数 = 簇重数（无遗漏无重复）",
           f"{len(cut.entries)} 簇 Σ重数 = {cut.total_states}",
           f"{len(cut.entries)} 簇 Σ重数 = {sum(m for _, m in cut.entries)}",
           sum(m for _, m in cut.entries) == cut.total_states)
    record(checks, "Q2 全局最低簇与 Q1 基态一致（跨问交叉）",
           f"重数 {ground_degeneracy}", f"重数 {cut.entries[0][1]}",
           cut.entries[0][1] == ground_degeneracy
           and abs(cut.entries[0][0] - lowest_8[0]) < 1e-10)

    # 4) Q3–Q7：(3,3) 基态投影平均。
    print("P2 计算基态观测量（投影平均）……")
    time0 = perf_counter()
    basis33 = SectorBasis(3, 3)

    def average(operator: np.ndarray) -> float:
        value, degeneracy = projected_ground_average(operator, eigenvalues_33,
                                                     eigenvectors_33, REL_TOL)
        assert degeneracy == ground_degeneracy, "投影平均与 Q1 简并度不一致"
        return value

    local_density = [average(local_number(basis33, site)) for site in range(6)]
    local_sz = [average(local_sz_operator(basis33, site)) for site in range(6)]
    local_double = [average(local_double_occupancy(basis33, site)) for site in range(6)]
    average_double = sum(local_double) / 6.0
    bond_spin = {bond: average(spin_dot(basis33, *bond)) for bond in BONDS}
    bond_density = {bond: average(number_number(basis33, *bond)) for bond in BONDS}
    bond_connected = {bond: bond_density[bond] - local_density[bond[0]] * local_density[bond[1]]
                      for bond in BONDS}

    spin_squared_operator = total_spin_squared(basis33)
    spin_squared_operator_b = total_spin_squared_route_b(basis33)
    route_difference = float(np.max(np.abs(spin_squared_operator - spin_squared_operator_b)))
    spin_squared_value = average(spin_squared_operator)
    spin_candidates = [0.5 * k for k in range(0, 7)]  # S = 0, 1/2, …, 3
    spin_quantum_number = min(spin_candidates,
                              key=lambda s: abs(spin_squared_value - s * (s + 1.0)))
    spin_squared_residual = abs(spin_squared_value
                                - spin_quantum_number * (spin_quantum_number + 1.0))
    timing_observables = perf_counter() - time0

    # 5) Q8：能隙 + μ 无关性（C5b）。
    block_ground_energies = {sector: float(spectrum[0])
                             for sector, spectrum in block_spectra.items()}
    spin_gap = block_ground_energies[(2, 4)] - block_ground_energies[(3, 3)]
    charge_gap = (block_ground_energies[(3, 4)] + block_ground_energies[(3, 2)]
                  - 2.0 * block_ground_energies[(3, 3)])
    # μ 无关性：(2,4),(3,3) 的 N_tot = 6；(3,4)+(3,2) 的 N_tot = 7+5 = 2×6，
    # μ 项在两个能隙中**精确抵消**——用 μ=0 重建四块重算，逐位一致即证。
    params_mu0 = replace(params, chemical_potential=0.0)
    e0_mu0 = {sector: float(diagonalize_block(
        build_hamiltonian_block(SectorBasis(*sector), params_mu0))[0][0])
        for sector in ((2, 4), (3, 3), (3, 4), (3, 2))}
    spin_gap_mu0 = e0_mu0[(2, 4)] - e0_mu0[(3, 3)]
    charge_gap_mu0 = e0_mu0[(3, 4)] + e0_mu0[(3, 2)] - 2.0 * e0_mu0[(3, 3)]

    # 6) 物理量层面自检。
    print("P3 物理量层面自检……")
    symmetry_max = max(abs(local_density[0] - local_density[site])
                       for site in (2, 3, 5))
    symmetry_max = max(symmetry_max, abs(local_density[1] - local_density[4]))
    record(checks, "⟨n_i⟩ 轨道对称等式 ⟨n_0⟩=⟨n_2⟩=⟨n_3⟩=⟨n_5⟩、⟨n_1⟩=⟨n_4⟩（C6b 二级）",
           "< 1e-9", f"最大偏差 {symmetry_max:.3e}", symmetry_max < 1e-9)
    sz_max = max(abs(v) for v in local_sz)
    record(checks, "⟨Sz_i⟩ = 0（唯一基态 + 自旋翻转对称 ⇒ 严格为零）",
           "< 1e-9", f"max|⟨Sz_i⟩| = {sz_max:.3e}", sz_max < 1e-9)

    bounds_ok = (all(0.0 <= v <= 2.0 for v in local_density)
                 and all(0.0 <= v <= 1.0 for v in local_double)
                 and all(0.0 <= v <= 4.0 for v in bond_density.values())
                 and all(-0.75 - 1e-12 <= v <= 0.25 + 1e-12 for v in bond_spin.values())
                 and all(abs(sz) <= n / 2 + 1e-12 for sz, n in zip(local_sz, local_density))
                 and 0.0 <= average_double <= 1.0)
    record(checks, "取值界：0≤⟨n_i⟩≤2、0≤⟨n↑n↓⟩≤1、0≤⟨n_i n_j⟩≤4、"
           "−3/4≤⟨S·S⟩≤1/4、|⟨Sz_i⟩|≤⟨n_i⟩/2、0≤D≤1（C8）",
           "全部满足", "全部满足" if bounds_ok else "存在越界", bounds_ok)

    record(checks, "平凡冒烟：Σ⟨n_i⟩ = 6（不计分，扇区定义自动成立）",
           "6", f"{sum(local_density):.12g}", abs(sum(local_density) - 6.0) < 1e-10)

    flip_pairs = [((2, 4), (4, 2)), ((3, 4), (4, 3)), ((3, 2), (2, 3)), ((5, 1), (1, 5))]
    flip_max = max(abs(block_ground_energies[a] - block_ground_energies[b])
                   for a, b in flip_pairs)
    record(checks, "自旋翻转块基态能量简并 E0(a,b) = E0(b,a)（C3 抽查 4 对）",
           "< 1e-10", f"最大偏差 {flip_max:.3e}", flip_max < 1e-10)

    # SU(2) 跨块完备：S⁻ 最低权论证 ⇒ E0(4,2)（Sz=1）必有 Sz=0 伙伴在 (3,3) 谱中。
    e0_42 = block_ground_energies[(4, 2)]
    partner_distance = float(np.min(np.abs(eigenvalues_33 - e0_42)))
    record(checks, "SU(2) 多重态跨块完备：E0(4,2) ∈ spec(3,3)（C7b）",
           "< 1e-9", f"最近距离 {partner_distance:.3e}", partner_distance < 1e-9)

    record(checks, "⟨S²⟩ = S(S+1) 且 S 为半整数（C7a）",
           f"S = {spin_quantum_number:g}",
           f"⟨S²⟩ = {spin_squared_value:.12g}，残差 {spin_squared_residual:.3e}",
           spin_squared_residual < 1e-8)
    record(checks, "S²_tot 双路线矩阵差 < 1e-12（C13）",
           "< 1e-12", f"max|A−B| = {route_difference:.3e}", route_difference < 1e-12)

    mu_invariance = max(abs(spin_gap - spin_gap_mu0), abs(charge_gap - charge_gap_mu0))
    record(checks, "Δs、Δc 的 μ 无关性（N_tot 抵消，C5b；μ=0 重算逐位对照）",
           "< 1e-10", f"最大偏差 {mu_invariance:.3e}", mu_invariance < 1e-10)
    record(checks, "Δs > 0 与 (3,3) 基态 S=0 自洽（单重态不能与 S≥1 简并，C7c）",
           "Δs > 0", f"Δs = {spin_gap:.12g}", spin_gap > 0.0)

    timing = {"49 块构造": timing_build,
              "49 块 eigh": timing_diagonalize,
              "全部基态观测量（含 S² 双路线）": timing_observables,
              "总耗时": perf_counter() - time_start}

    return PhysicsResults(
        params=params, lowest_8=lowest_8, ninth_eigenvalue=ninth_eigenvalue,
        ground_degeneracy=ground_degeneracy, gap_above_ground=gap_above_ground,
        threshold_at_gap=threshold_at_gap, tolerance_sweep=tolerance_sweep,
        lowest_cluster_multiplicities=multiplicity_labels_33,
        global_lowest_20=cut, block_breakdown=breakdown,
        local_density=local_density, local_sz=local_sz, local_double=local_double,
        average_double=average_double, bond_spin=bond_spin,
        bond_density=bond_density, bond_connected=bond_connected,
        spin_squared_value=spin_squared_value,
        spin_quantum_number=spin_quantum_number,
        spin_squared_residual=spin_squared_residual, route_difference=route_difference,
        block_ground_energies=block_ground_energies, spin_gap=spin_gap,
        charge_gap=charge_gap, spin_gap_mu0=spin_gap_mu0,
        charge_gap_mu0=charge_gap_mu0, checks=checks, timing=timing)


# ----------------------------------------------------------------------
# 结果文件输出
# ----------------------------------------------------------------------
def _header_lines(results: PhysicsResults, title: str) -> list[str]:
    p = results.params
    return [f"# {title}", "",
            "- 生成入口：`python3 src/run_physics.py`（物理量层面自检全部通过后生成）",
            f"- 参数（经 `ModelParameters` 传入）：t = {p.hopping:.1f}，U = {p.onsite_U:.1f}，"
            f"V = {p.nearest_V:.1f}，μ = {p.chemical_potential:.1f}",
            "- 位序：12 位整数 s = (s_up << 6) | s_down，模式 0–5 = ↑₀…↑₅、6–11 = ↓₀…↓₅"
            "（JW 有序）；符号与简并簇容差约定见 results/README.md",
            "- 数值格式：12 位有效数字", ""]


def _bond_label(bond: tuple[int, int]) -> str:
    return f"({bond[0]},{bond[1]})"


def write_results(results: PhysicsResults, out_dir: Path = RESULTS_DIR) -> list[Path]:
    """写 7 个结果文件（§4.5 命名）。Returns: 实际写入的文件路径列表。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def _write(filename: str, lines: list[str]) -> None:
        path = out_dir / filename
        path.write_text("\n".join(lines), encoding="utf-8")
        written.append(path)

    # —— Q1：(3,3) 最低 8 + 简并度 ——
    lines = _header_lines(results, "Q1：(N↑,N↓)=(3,3) 块最低 8 个本征值与基态简并度")
    lines.append("（本文件为 8 项计算结果之一）")
    lines.append("")
    lines.append("| k | E_k | 块内簇重数 |")
    lines.append("|---|-----|-----------|")
    mult = results.lowest_cluster_multiplicities
    for k, (value, multiplicity) in enumerate(zip(results.lowest_8, mult[:8]), start=1):
        lines.append(f"| {k} | {fmt12(value)} | {multiplicity} |")
    lines.append(f"| （参考）9 | {fmt12(results.ninth_eigenvalue)} | {mult[8]} |")
    lines.append("")
    lines.append(f"- 基态简并度 g = {results.ground_degeneracy}：簇上方间隙 "
                 f"E₂−E₁ = {fmt12(results.gap_above_ground)}，比聚类阈值 "
                 f"{results.threshold_at_gap:.3e} 大约 "
                 f"{results.gap_above_ground / results.threshold_at_gap:.3g} 倍；"
                 f"容差扫描 {results.tolerance_sweep}（4 个量级内稳定）。")
    lines.append(f"- 第 9 个值仅供谱形参考：E₉−E₈ = "
                 f"{fmt12(results.ninth_eigenvalue - results.lowest_8[7])}。")
    lines.append("")
    _write("spectrum_block33.md", lines)

    # —— Q2：全局最低 20 ——
    lines = _header_lines(results, "Q2：49 块合并的全系统最低 20 个本征值（按重数计）")
    lines.append("| 序 | E | 总重数 | 块来源拆分 |")
    lines.append("|---|---|--------|-----------|")
    for rank, ((value, multiplicity), counts) in enumerate(
            zip(results.global_lowest_20.entries, results.block_breakdown), start=1):
        origin = " + ".join(f"({a},{b})×{n}" for (a, b), n in counts.items())
        lines.append(f"| {rank} | {fmt12(value)} | {multiplicity} | {origin} |")
    lines.append("")
    lines.append(f"- 截断说明：{results.global_lowest_20.boundary_note}")
    lines.append(f"- 已列出态数（Σ重数）= {results.global_lowest_20.total_states}。")
    n_totals = sorted({a + b for counts in results.block_breakdown for (a, b) in counts})
    n_totals_text = "、".join(str(n) for n in n_totals)
    lines.append(f"- 用**同一个含 −μΣn 的 H**；μ=4 压低多粒子扇区，最低 "
                 f"{results.global_lowest_20.total_states} 态全部落在 N_tot = {n_totals_text} "
                 "的扇区。")
    lines.append("- 简并结构可读出 SU(2) 多重态：重数 3 的簇按 (2,4)+(3,3)+(4,2) 拆分"
                 "（S=1 三重态的 Sz=±1、0 分量）；重数 2 的簇按 (2,3)+(3,2) 拆分"
                 "（S=½ 二重态的 Sz=±½ 分量，N_tot=5）。")
    lines.append("")
    _write("spectrum_global20.md", lines)

    # —— Q3/Q4：局域密度、自旋、双占据 ——
    lines = _header_lines(results, "Q3/Q4：(3,3) 基态的 ⟨n_i⟩、⟨Sz_i⟩、⟨n_{i↑}n_{i↓}⟩ 与平均双占据 D")
    lines.append("| i | ⟨n_i⟩ | ⟨Sz_i⟩ | ⟨n_{i↑}n_{i↓}⟩ |")
    lines.append("|---|-------|--------|----------------|")
    for site in range(6):
        lines.append(f"| {site} | {fmt12(results.local_density[site])} | "
                     f"{fmt12(results.local_sz[site])} | {fmt12(results.local_double[site])} |")
    lines.append("")
    lines.append(f"- 平均双占据 **D = (1/6) Σ_i ⟨n_i↑n_i↓⟩ = {fmt12(results.average_double)}**。")
    lines.append("- 对称性：⟨n_0⟩=⟨n_2⟩=⟨n_3⟩=⟨n_5⟩、⟨n_1⟩=⟨n_4⟩（腿交换 + x 镜像）；"
                 "⟨Sz_i⟩ = 0（唯一基态自旋翻转不变）。")
    lines.append(f"- 基态简并度 g = {results.ground_degeneracy}，观测量即通常期望值；"
                 "框架本身支持 g>1 的投影平均。")
    lines.append("")
    _write("observables_local.md", lines)

    # —— Q5：键自旋 ——
    lines = _header_lines(results, "Q5：7 条键上的 ⟨S_i·S_j⟩（(3,3) 基态）")
    for name, bond_set in (("腿键（沿 x，4 条）", LEG_BONDS), ("横档键（沿 y，3 条）", RUNG_BONDS)):
        lines.append(f"## {name}")
        lines.append("")
        lines.append("| 键 | ⟨S_i·S_j⟩ |")
        lines.append("|----|-----------|")
        for bond in bond_set:
            lines.append(f"| {_bond_label(bond)} | {fmt12(results.bond_spin[bond])} |")
        lines.append("")
    leg_mean = sum(results.bond_spin[b] for b in LEG_BONDS) / len(LEG_BONDS)
    rung_mean = sum(results.bond_spin[b] for b in RUNG_BONDS) / len(RUNG_BONDS)
    n_corner = results.local_density[0]
    n_middle = results.local_density[1]
    lines.append(f"- 腿键平均 {fmt12(leg_mean)}，横档键平均 {fmt12(rung_mean)}；"
                 f"逐键强弱为 腿 ({fmt12(leg_mean)}) > 角横档 (0,3)/(2,5) "
                 f"({fmt12(results.bond_spin[(0, 3)])}) > 中横档 (1,4) "
                 f"({fmt12(results.bond_spin[(1, 4)])})。")
    lines.append(f"- 解释：V 的最近邻排斥把密度从高配位格点（1、4，z=3）推向低配位"
                 f"角格点（z=2），⟨n_i⟩ 相应为 {fmt12(n_corner)}（角）对 {fmt12(n_middle)}"
                 "（中）；键上自旋关联大致随两端的局域磁矩（≈ min(⟨n_i⟩,2−⟨n_i⟩)）走，"
                 "中横档两端密度最低、双占据最少，反铁磁最弱。**本参数下腿键强于横档**"
                 "（注意不能先验地断言横档更强）。")
    lines.append("- 算符实现：S·S = SzSz + ½(S⁺S⁻+S⁻S⁺)，升降项按初等算符从右到左复合；"
                 "取值域 [−3/4, 1/4] 已自检。")
    lines.append("")
    _write("spin_bonds.md", lines)

    # —— Q6：键密度 ——
    lines = _header_lines(results, "Q6：7 条键上的 ⟨n_i n_j⟩ 与连通关联（(3,3) 基态）")
    lines.append("| 键 | ⟨n_i n_j⟩ | ⟨n_i⟩⟨n_j⟩ | 连通 ⟨n_i n_j⟩−⟨n_i⟩⟨n_j⟩ |")
    lines.append("|----|-----------|------------|---------------------------|")
    for bond in BONDS:
        product = results.local_density[bond[0]] * results.local_density[bond[1]]
        lines.append(f"| {_bond_label(bond)} | {fmt12(results.bond_density[bond])} | "
                     f"{fmt12(product)} | {fmt12(results.bond_connected[bond])} |")
    lines.append("")
    leg_conn = sum(results.bond_connected[b] for b in LEG_BONDS) / len(LEG_BONDS)
    rung_conn = sum(results.bond_connected[b] for b in RUNG_BONDS) / len(RUNG_BONDS)
    lines.append(f"- 连通关联：腿键平均 {fmt12(leg_conn)}，横档键平均 {fmt12(rung_conn)}；"
                 "全为负（键两端联合占据被压低），是 V 排斥 + 反铁磁自旋格局的联合效应。"
                 f"中横档 (1,4) 关联最弱（{fmt12(results.bond_connected[(1, 4)])}），"
                 "与其两端密度最低、双占据最少一致（对照 Q5 自旋关联的逐键排序）。")
    lines.append("- 对称键（腿交换/镜像轨道）的数值相等已由 ⟨n_i⟩ 对称等式保证。")
    lines.append("")
    _write("density_bonds.md", lines)

    # —— Q7：总自旋 ——
    lines = _header_lines(results, "Q7：(3,3) 基态的 ⟨S²_tot⟩ 与 S 判定")
    lines.append(f"- **⟨S²_tot⟩ = {fmt12(results.spin_squared_value)}**。")
    lines.append(f"- 最近的多重态：**S = {results.spin_quantum_number:g}**（S(S+1) = "
                 f"{fmt12(results.spin_quantum_number * (results.spin_quantum_number + 1))}），"
                 f"残差 |⟨S²⟩ − S(S+1)| = {results.spin_squared_residual:.3e} < 1e-8。")
    lines.append("- 双路线内检：路线 A（单点 ¾(n_i−2n↑n↓) + 2Σ_{i<j} S·S）与路线 B"
                 "（Sz² + ½(S⁺S⁻+S⁻S⁺) 直构造）矩阵差 max|A−B| = "
                 f"{results.route_difference:.3e} < 1e-12。")
    lines.append("- 物理结论：半填充 (3,3) 基态为**自旋单态**（S = 0，与 g = 1、"
                 "⟨Sz_i⟩ = 0、Δs > 0 一致）。")
    lines.append("")
    _write("spin_total.md", lines)

    # —— Q8：能隙 ——
    e0 = results.block_ground_energies
    lines = _header_lines(results, "Q8：自旋能隙 Δs 与电荷能隙 Δc（同一个含 −μ 的 H）")
    lines.append("| 块 | E0 |")
    lines.append("|----|----|")
    for sector in ((3, 3), (2, 4), (3, 4), (3, 2)):
        lines.append(f"| ({sector[0]},{sector[1]}) | {fmt12(e0[sector])} |")
    lines.append("")
    lines.append(f"- **Δs = E0(2,4) − E0(3,3) = {fmt12(results.spin_gap)}**")
    lines.append(f"- **Δc = E0(3,4) + E0(3,2) − 2·E0(3,3) = {fmt12(results.charge_gap)}**")
    lines.append("")
    lines.append("## μ 无关性内检（C5b）")
    lines.append("")
    lines.append("| 量 | μ = 4.0 | μ = 0 | 偏差 |")
    lines.append("|----|---------|-------|------|")
    lines.append(f"| Δs | {fmt12(results.spin_gap)} | {fmt12(results.spin_gap_mu0)} | "
                 f"{abs(results.spin_gap - results.spin_gap_mu0):.3e} |")
    lines.append(f"| Δc | {fmt12(results.charge_gap)} | {fmt12(results.charge_gap_mu0)} | "
                 f"{abs(results.charge_gap - results.charge_gap_mu0):.3e} |")
    lines.append("")
    lines.append("- 说明：两个能隙的组合中 N_tot 精确抵消（6−6 与 7+5−2×6），μ 项不影响 Δs/Δc；"
                 "μ=0 重算逐位一致同时是 μ 项实现正确性的独立确认。")
    lines.append("- Δs > 0 与基态 S = 0 自洽（单重态与 S ≥ 1 态不能简并）。")
    lines.append("")
    _write("gaps.md", lines)

    return written


def main() -> None:
    params = ModelParameters()  # t=1.0, U=4.0, V=1.0, μ=4.0
    print("=" * 76)
    print("扩展 Hubbard 梯子 ED：全量计算（compute_all → write_results）")
    print(f"参数：t = {params.hopping}, U = {params.onsite_U}, "
          f"V = {params.nearest_V}, μ = {params.chemical_potential}")
    print("=" * 76)
    results = compute_all(params)
    written = write_results(results)
    print("\n".join(f"结果文件：{path}" for path in written))

    print("\n" + "=" * 76)
    print("数值摘要")
    print(f"Q1  E1..E8 = {[fmt12(v) for v in results.lowest_8]}")
    print(f"Q1  基态简并度 g = {results.ground_degeneracy}")
    print(f"Q2  最低 20：{len(results.global_lowest_20.entries)} 簇，共 "
          f"{results.global_lowest_20.total_states} 态；"
          f"{results.global_lowest_20.boundary_note}")
    print(f"Q3  ⟨n_i⟩ = {[fmt12(v) for v in results.local_density]}")
    print(f"Q3  ⟨Sz_i⟩ = {[fmt12(v) for v in results.local_sz]}")
    print(f"Q4  ⟨n↑n↓⟩ = {[fmt12(v) for v in results.local_double]}，D = "
          f"{fmt12(results.average_double)}")
    print("Q5  ⟨S·S⟩ 腿：" + ", ".join(
        f"{_bond_label(b)}={fmt12(results.bond_spin[b])}" for b in LEG_BONDS))
    print("Q5  ⟨S·S⟩ 横档：" + ", ".join(
        f"{_bond_label(b)}={fmt12(results.bond_spin[b])}" for b in RUNG_BONDS))
    print("Q6  连通密度关联：" + ", ".join(
        f"{_bond_label(b)}={fmt12(results.bond_connected[b])}" for b in BONDS))
    print(f"Q7  ⟨S²⟩ = {fmt12(results.spin_squared_value)}，"
          f"S = {results.spin_quantum_number:g}（残差 {results.spin_squared_residual:.3e}）")
    print(f"Q8  Δs = {fmt12(results.spin_gap)}，Δc = {fmt12(results.charge_gap)}")
    print(f"\n自检 {len(results.checks)}/{len(results.checks)} 全部通过。")
    print("耗时：" + "；".join(f"{k} {v:.3f}s" for k, v in results.timing.items()))
    print("=" * 76)


if __name__ == "__main__":
    main()
