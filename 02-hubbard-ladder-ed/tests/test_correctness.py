# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""tests/test_correctness.py — 计分校检套件（T08：规划 §3 C1–C13 落地）。

独立性约定：
- 期望值一律来自【本 tester 的独立蛮力参照】（brute_reference.py，交错位序
  + 复合初等算符）或【解析式】；严禁从 src/ 或 results/ 抄数当期望。
- src/ 只在比对阶段被 import（构造块、算符、compute_all），绝不被修改。
- 每条校检记录五列：校检名/期望/实测/结论/针对错误类别（含失败方式）。

变异协议共用接口：block_spectra()/observable 路径全部经由 src 模块级函数
调用，test_mutation.py 通过 monkey-patch 这些名字注入破坏后重跑同一批
校检函数（内存 patch、不触磁盘）。
"""

from __future__ import annotations

import sys
import time
from itertools import combinations
from math import sqrt
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import harness  # noqa: E402
from harness import CheckResult, assert_allclose, assert_close, guard  # noqa: E402

import brute_reference as br  # noqa: E402  # 我的独立参照（零依赖 src）

# ---- src（仅比对阶段）----
import basis  # noqa: E402
import hamiltonian  # noqa: E402
import lattice  # noqa: E402
import observables  # noqa: E402
import run_physics  # noqa: E402
import spectrum  # noqa: E402

DEFAULT_PARAMS = hamiltonian.ModelParameters(1.0, 4.0, 1.0, 4.0)
FREE_PARAMS = hamiltonian.ModelParameters(1.0, 0.0, 0.0, 0.0)
MU0_PARAMS = hamiltonian.ModelParameters(1.0, 4.0, 1.0, 0.0)

# 我的独立键表与置换（不抄 src/lattice，二者一致性放平凡组对拍）
MY_BONDS = ((0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5))
PERM_LEG = (3, 4, 5, 0, 1, 2)      # 腿交换：site i → i+3 (mod 6)
PERM_MIRROR = (2, 1, 0, 5, 4, 3)   # x 镜像：0↔2、3↔5、1、4 不动


# ---------------------------------------------------------------------------
# 可注入的构造入口（变异协议经 monkey-patch 生效于同一入口）
# ---------------------------------------------------------------------------

def block_spectra(params, bonds=None) -> dict[tuple[int, int], np.ndarray]:
    """src 路径：49 块构造 + 逐块 eigh（变异 patch 于此生效）。"""
    blocks = (hamiltonian.build_all_blocks(params, bonds) if bonds is not None
              else hamiltonian.build_all_blocks(params))
    return {sec: spectrum.diagonalize_block(mat)[0] for sec, mat in blocks.items()}


# ---------------------------------------------------------------------------
# 计分校检 C1–C13 + 参照值比对 REF
# ---------------------------------------------------------------------------

def c1_brute_spectrum(spectra: dict, brute_evals: np.ndarray) -> CheckResult:
    """C1：src 49 块谱并集 vs 蛮力 4096 全谱逐值（最强校检）。"""
    def _run() -> str:
        merged = np.sort(np.concatenate(list(spectra.values())))
        assert merged.shape == (4096,), f"并集长度 {merged.shape} ≠ 4096"
        dev = assert_allclose(merged, np.sort(brute_evals), 1e-9, "C1 全谱并集")
        return f"4096 值逐值比对 max|Δ| = {dev:.2e}"
    return guard("C1 蛮力全谱参照（4096 值逐值）", "max|ΔE| < 1e-9", _run,
                 "位序/JW/漏键/参数/对角项/扇区/方向配对等一切 H 构造错；"
                 "错法：谱在 O(t) 量级上偏离参照")


def c2_free_fermion() -> list[CheckResult]:
    """C2：自由极限 U=V=μ=0 对解析单粒子谱与多体组合和。"""
    out = []

    def _single() -> str:
        lam_x = [2.0 * np.cos(k * np.pi / 4.0) for k in (1, 2, 3)]
        lam_y = [2.0 * np.cos(k * np.pi / 3.0) for k in (1, 2)]
        eps = sorted(-(lx + ly) for lx in lam_x for ly in lam_y)
        specs = block_spectra(FREE_PARAMS)
        worst = 0.0
        for sec in ((1, 0), (0, 1)):
            worst = max(worst, assert_allclose(specs[sec], eps, 1e-10,
                                               f"C2a 扇区{sec}"))
        return f"单粒子谱 2 扇区 vs 解析 6 值，max|Δ| = {worst:.2e}"
    out.append(guard("C2a 自由极限单粒子谱 = −t·邻接谱", "6 解析值逐位 < 1e-10", _single,
                     "键漏/键方向错/h.c. 缺方向/t 参数错；错法：单粒子谱偏离解析值"))

    def _many_body() -> str:
        lam_x = [2.0 * np.cos(k * np.pi / 4.0) for k in (1, 2, 3)]
        lam_y = [2.0 * np.cos(k * np.pi / 3.0) for k in (1, 2)]
        eps = sorted(-(lx + ly) for lx in lam_x for ly in lam_y)
        specs = block_spectra(FREE_PARAMS)
        worst = 0.0
        for (nu, nd) in ((3, 3), (2, 2), (4, 1)):
            su = sorted(sum(c) for c in combinations(eps, nu))
            sd = sorted(sum(c) for c in combinations(eps, nd))
            combo = sorted(a + b for a in su for b in sd)
            worst = max(worst, assert_allclose(specs[(nu, nd)], combo, 1e-9,
                                               f"C2b 块({nu},{nd})"))
        return f"3 个多体块谱 vs 占据组合和，max|Δ| = {worst:.2e}"
    out.append(guard("C2b 自由极限多体谱 = 占据组合和", "逐值 < 1e-9", _many_body,
                     "JW 符号整体错（多体态相位）/扇区混入错 N 态；错法：组合和逐值不符"))

    def _anchor() -> str:
        e0 = float(block_spectra(FREE_PARAMS)[(3, 3)][0])
        dev = assert_close(e0, -(2.0 + 4.0 * sqrt(2.0)), 1e-10, "C2c 锚点")
        return f"E0_free(3,3) = {e0:.12g}，偏差 {dev:.2e}"
    out.append(guard("C2c 自由极限锚点 E0(3,3) = −(2+4√2)", "< 1e-10", _anchor,
                     "t/U/V/μ 任何漏项残留在自由极限的偏差；错法：锚点漂移"))
    return out


def c3_spin_flip(spectra: dict) -> CheckResult:
    """C3：自旋翻转——全部 49 块整谱 (a,b) 与 (b,a) 逐值一致。"""
    def _run() -> str:
        worst = 0.0
        for a in range(7):
            for b in range(a + 1, 7):
                worst = max(worst, assert_allclose(
                    spectra[(a, b)], spectra[(b, a)], 1e-10, f"C3 ({a},{b})"))
        return f"49 块中 21 对镜像整谱逐值，max|Δ| = {worst:.2e}"
    return guard("C3 自旋翻转对称 spec(a,b)=spec(b,a)", "49 块整谱 < 1e-10", _run,
                 "↑/↓ 模式编码不对称、升降项单方向；错法：镜像块谱不一致"
                 "（局限：两扇区同错时对称仍成立，须与 C1/C2 联用）")


def c4_hermiticity() -> CheckResult:
    """C4：49 块厄米性（必要条件，盲区明示）。"""
    def _run() -> str:
        blocks = hamiltonian.build_all_blocks(DEFAULT_PARAMS)
        worst = max(hamiltonian.hermiticity_defect(m) for m in blocks.values())
        assert worst < 1e-12, f"厄米缺陷 {worst:.2e}"
        return f"49 块 max|H−Hᵀ| = {worst:.2e}"
    return guard("C4 49 块厄米性", "max|H−Hᵀ| < 1e-12", _run,
                 "单向跃迁漏配、(p,q)/(q,p) 符号不一致；错法：H−Hᵀ≠0。"
                 "盲区：对成对对称错误（t 整体翻号、双方向同漏键、U/V/μ 数值错）"
                 "不敏感——主校检地位归 C1/C2/C6")


def c5_mu_shift() -> list[CheckResult]:
    """C5：μ 线性移动定理（src 内部一致性 + 蛮力 E0 表锚定）。"""
    out = []

    def _internal() -> str:
        s4 = block_spectra(DEFAULT_PARAMS)
        s0 = block_spectra(MU0_PARAMS)
        worst = 0.0
        for sec in ((3, 3), (4, 2), (3, 2)):
            worst = max(worst, assert_allclose(
                s0[sec], s4[sec] + 4.0 * (sec[0] + sec[1]), 1e-9, f"C5 {sec}"))
        return f"3 块整谱平移 E(μ=0)=E(μ=4)+4N，max|Δ| = {worst:.2e}"
    out.append(guard("C5 μ 定理（src 内部 μ=0 vs μ=4 整谱平移）", "逐值 < 1e-9", _internal,
                     "μ 符号/系数错（单自旋 vs 双自旋计数）；错法：平移量偏离 4·N。"
                     "注：μ 若被对称地翻号，src 内部互比仍成立，由 C1 全谱锚定专杀"))
    return out


def c6_symmetry_matrix() -> CheckResult:
    """C6：空间对称矩阵恒等式 U_P H U_Pᵀ = H（腿交换 + x 镜像，49 块）。

    关键实现细节（费米子符号陷阱）：空间置换算符在 JW 正则基下【不是】
    纯 0/1 置换矩阵——把占据串重排回模式号升序需要若干次相邻反对易交换，
    U_P[P(s), s] = (−1)^{inv(P·occ_up) + inv(P·occ_dn)}（两半区逆序数之和）。
    若忽略此相位，会误报对称破缺 2·|t|（本 tester 调试中实际踩到）。
    """

    def _permuted(s: int, perm) -> tuple[int, int]:
        """返回 (置换后基矢, JW 相位)。逆序数 = 重排升序所需相邻交换数。"""
        s_up, s_dn = s >> 6, s & 63
        phase = 0
        new_up = new_dn = 0
        for half, target in ((s_up, "up"), (s_dn, "dn")):
            occ = [i for i in range(6) if (half >> i) & 1]
            mapped = [perm[i] for i in occ]
            inversions = sum(1 for a in range(len(mapped))
                             for b in range(a + 1, len(mapped))
                             if mapped[a] > mapped[b])
            phase += inversions
            for j in mapped:
                if target == "up":
                    new_up |= 1 << j
                else:
                    new_dn |= 1 << j
        return (new_up << 6) | new_dn, (-1) ** phase

    def _run() -> str:
        blocks = hamiltonian.build_all_blocks(DEFAULT_PARAMS)
        worst = 0.0
        for sec, mat in blocks.items():
            bas = basis.SectorBasis(*sec)
            for perm in (PERM_LEG, PERM_MIRROR):
                u = np.zeros((bas.dim, bas.dim))
                for col, s in enumerate(bas.state_at):
                    ps, ph = _permuted(s, perm)
                    u[bas.index_of[ps], col] = float(ph)
                defect = float(np.max(np.abs(u @ mat @ u.T - mat)))
                worst = max(worst, defect)
        assert worst < 1e-12, f"对称恒等式破缺 {worst:.2e}"
        return f"49 块 × 2 置换（含 JW 相位）max|U H Uᵀ−H| = {worst:.2e}"
    return guard("C6 空间对称矩阵恒等式（腿交换+镜像，含 JW 置换相位）",
                 "max|U_P H U_Pᵀ−H| < 1e-12", _run,
                 "漏键/多键/键重复计数/跃迁幅不均；错法：恒等式矩阵差非零。"
                 "局限：纯系数倍错（如 V 全局×2）不破坏对称，由 C1/C9 补位。"
                 "实现注：置换算符须带 (−1)^{逆序数} 相位，纯 0/1 矩阵会误报")


def c7_su2(spectra: dict) -> list[CheckResult]:
    """C7：SU(2) 多重态——⟨S²⟩=S(S+1)、E0(4,2)∈spec(3,3)、Δs>0。"""
    out = []

    def _s2() -> str:
        bas = basis.SectorBasis(3, 3)
        mat = hamiltonian.build_hamiltonian_block(bas, DEFAULT_PARAMS)
        evals, evecs = spectrum.diagonalize_block(mat)
        op = observables.total_spin_squared(bas)
        value, g = observables.projected_ground_average(op, evals, evecs)
        allowed = [s * (s + 1.0) for s in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)]
        dist = min(abs(value - c) for c in allowed)
        assert dist < 1e-8, f"⟨S²⟩={value} 不落在 S(S+1) 格点上（偏差 {dist:.1e}）"
        return f"⟨S²⟩ = {value:.12g}（g={g}），最近 S(S+1) 偏差 {dist:.1e}"
    out.append(guard("C7a (3,3) 基态 ⟨S²⟩ = S(S+1)", "偏差 < 1e-8", _s2,
                     "升降算符实现错/½ 系数错/S² 单点项公式错（如 ¾n_i 双占格点多算）；"
                     "错法：值落在两个 S(S+1) 之间"))

    def _multiplet() -> str:
        e42 = float(spectra[(4, 2)][0])
        spec33 = spectra[(3, 3)]
        tol = max(1e-10, 1e-8 * max(1.0, abs(e42)))
        hits = int(np.count_nonzero(np.abs(spec33 - e42) <= tol))
        assert hits >= 1, f"E0(4,2)={e42:.12g} 未出现在 (3,3) 谱中"
        return f"E0(4,2) = {e42:.12g} 命中 (3,3) 谱 {hits} 个值"
    out.append(guard("C7b 跨块完备 E0(4,2) ∈ spec(3,3)", "命中 ≥1 个（<1e-8）", _multiplet,
                     "块间 (N↑,N↓) 标签错、升降/自旋算符净粒子数改变；"
                     "错法：在 (3,3) 谱中找不到匹配值"))

    def _gap() -> str:
        ds = float(spectra[(2, 4)][0]) - float(spectra[(3, 3)][0])
        assert ds > 1e-6, f"Δs = {ds} 应 > 0（基态单重态）"
        return f"Δs = {ds:.12g} > 0 ✓（与基态 S=0 一致）"
    out.append(guard("C7c 基态 S=0 ⇒ Δs > 0", "Δs > 0", _gap,
                     "能隙公式/块标签错；错法：Δs ≤ 0 与单重态基态矛盾"))
    return out


def c8_bounds(res_compute) -> CheckResult:
    """C8：算符取值界（用 src compute_all 的观测量值）。"""
    def _run() -> str:
        for b, v in res_compute.bond_spin.items():
            assert -0.75 - 1e-9 <= v <= 0.25 + 1e-9, f"⟨S·S⟩[{b}]={v} 越界"
        for i, v in enumerate(res_compute.local_double):
            assert -1e-9 <= v <= 1 + 1e-9, f"⟨n↑n↓⟩[{i}]={v} 越界"
        for b, v in res_compute.bond_density.items():
            assert -1e-9 <= v <= 4 + 1e-9, f"⟨n_i n_j⟩[{b}]={v} 越界"
        for i, (n, sz) in enumerate(zip(res_compute.local_density, res_compute.local_sz)):
            assert abs(sz) <= n / 2 + 1e-9, f"|Sz_{i}| > n_{i}/2"
            assert -1e-9 <= n <= 2 + 1e-9
        assert -1e-9 <= res_compute.average_double <= 1 + 1e-9
        return ("7 键 S·S∈[−¾,¼]、n↑n↓∈[0,1]、n_in_j∈[0,4]、"
                "|Sz_i|≤n_i/2、D∈[0,1] 全部满足")
    return guard("C8 算符取值界（观测量物理约束）", "全部在界内", _run,
                 "½(S⁺S⁻+S⁻S⁺) 系数丢 ½（⟨S·S⟩ 会到 +1/2 越界）、归一化/投影平均错；"
                 "错法：越界即失败。局限：整体零点漂移类错误不敏感")


def c9_block_trace() -> CheckResult:
    """C9：块迹独立核算（我的独立对角统计，coder 位序下的另一条代码路径）。"""
    def _diag_energy_independent(state: int) -> float:
        """我独立重写的对角能（不用 src 的 diagonal_energy）。"""
        s_up, s_dn = state >> 6, state & 63
        e = 4.0 * (s_up & s_dn).bit_count()          # U（参数固定值独立写死）
        for (i, j) in MY_BONDS:
            n_i = ((s_up >> i) & 1) + ((s_dn >> i) & 1)
            n_j = ((s_up >> j) & 1) + ((s_dn >> j) & 1)
            e += 1.0 * n_i * n_j                     # V
        e -= 4.0 * (s_up.bit_count() + s_dn.bit_count())  # μ
        return e

    def _run() -> str:
        worst = 0.0
        for sec in ((3, 3), (2, 2), (4, 1)):
            bas = basis.SectorBasis(*sec)
            mat = hamiltonian.build_hamiltonian_block(bas, DEFAULT_PARAMS)
            tr_mat = float(np.trace(mat))
            tr_ind = sum(_diag_energy_independent(s) for s in bas.state_at)
            dev = assert_close(tr_mat, tr_ind, max(1e-9, 1e-9 * abs(tr_ind)),
                               f"C9 迹 {sec}")
            worst = max(worst, dev)
        return f"3 块迹 vs 独立对角统计，max|Δ| = {worst:.2e}"
    return guard("C9 块迹独立核算 Tr(H)=ΣE_diag", "相对 < 1e-9", _run,
                 "对角项（U/V/μ）公式错、基枚举重复/遗漏；错法：迹不匹配。"
                 "局限：跃迁项迹恒 0，抓不到任何跃迁错误——与 C1/C2 互补")


def c10_two_body_anchor() -> CheckResult:
    """C10：两体矩阵元手算对照（键 (0,3)、(1,1) 扇区，位序不变量）。"""
    def _run() -> str:
        bas = basis.SectorBasis(1, 1)
        op = observables.spin_dot(bas, 0, 3)
        evals = np.linalg.eigvalsh(op)
        has_triplet = bool(np.max(np.abs(evals - 0.25)) < 1e-10 or
                           np.min(np.abs(evals - 0.25)) < 1e-10)
        # 谱值集合检查：−3/4 与 +1/4 必须都出现（4 维子空间里）
        d_singlet = float(np.min(np.abs(evals + 0.75)))
        d_triplet = float(np.min(np.abs(evals - 0.25)))
        assert d_singlet < 1e-10, f"单重态值 −3/4 缺失（最近 {d_singlet:.1e}）"
        assert d_triplet < 1e-10, f"三重态值 +1/4 缺失（最近 {d_triplet:.1e}）"
        # 非对角元幅度（位序不变量：|⟨↑_0↓_3|S·S|↓_0↑_3⟩| = ½，对角 = −¼）
        sa = (1 << basis.up_mode(0)) | (1 << basis.down_mode(3))
        sb = (1 << basis.up_mode(3)) | (1 << basis.down_mode(0))
        ia, ib = bas.index_of[sa], bas.index_of[sb]
        assert abs(abs(op[ia, ib]) - 0.5) < 1e-12, f"|offdiag| = {abs(op[ia,ib])}"
        assert abs(op[ia, ia] + 0.25) < 1e-12, f"对角元 = {op[ia,ia]}"
        _ = has_triplet
        return ("单重 −3/4 / 三重 +1/4 均在谱中；|offdiag|=½、对角=−¼ ✓"
                "（幅度与谱值为位序不变量）")
    return guard("C10 两体矩阵元手算对照（键(0,3), (1,1) 子空间）",
                 "谱 {−¾,+¼}；|offdiag|=½；diag=−¼", _run,
                 "S⁺S⁻ 复合次序错/½ 系数错/JW 跨区符号错；"
                 "错法：矩阵元幅度或本征值偏离解析锚点")


def c13_s2_routes() -> CheckResult:
    """C13：S² 双路线矩阵一致（src 路线 A vs B，(3,3) 块）。"""
    def _run() -> str:
        bas = basis.SectorBasis(3, 3)
        a = observables.total_spin_squared(bas)
        b = observables.total_spin_squared_route_b(bas)
        dev = float(np.max(np.abs(a - b)))
        assert dev < 1e-12, f"双路线矩阵差 {dev:.2e}"
        return f"(3,3) 400×400 矩阵逐元素 max|A−B| = {dev:.2e}"
    return guard("C13 S²_tot 双路线矩阵一致", "max|A−B| < 1e-12", _run,
                 "spin_dot 与总升降实现的整体错误（含 ½ 系数、单点项公式）；"
                 "错法：两矩阵不符（注：规划 §2.7 的 ¾n_i 单点式在双占格点"
                 "高估 3/2，本条会以 A−B=¾·(#双占态加权) 的方式暴露）")


# ---------------------------------------------------------------------------
# 参照值逐项比对 REF（期望 = tests/reference_values.md 同源的 brute dict）
# ---------------------------------------------------------------------------

def ref_compare(res_compute, ref: dict) -> list[CheckResult]:
    """Q1–Q8 全量：src compute_all 数值 vs 我的蛮力参照值（逐项 1e-9）。"""
    out: list[CheckResult] = []
    TOL = 1e-9

    def _q1() -> str:
        dev = assert_allclose(res_compute.lowest_8, ref["lowest8_33"], TOL, "REF Q1")
        assert res_compute.ground_degeneracy == ref["ground_deg_33"], (
            f"基态简并度 src={res_compute.ground_degeneracy} "
            f"vs 参照={ref['ground_deg_33']}")
        return f"8 值 max|Δ|={dev:.1e}；g={res_compute.ground_degeneracy} 一致"
    out.append(guard("REF-Q1 (3,3) 最低 8 值 + 简并度 vs 蛮力参照",
                     "逐值 < 1e-9 且 g 相等", _q1,
                     "(3,3) 谱数值错误；错法：逐值偏差或简并度不符"))

    def _q2() -> str:
        src_entries = [(v, m) for v, m in res_compute.global_lowest_20.entries]
        ref_entries = [(v, m) for (v, m, _s) in ref["Q2"]["entries"]]
        assert len(src_entries) == len(ref_entries), (
            f"簇数 {len(src_entries)} vs 参照 {len(ref_entries)}")
        worst = 0.0
        for (vs, ms), (vr, mr) in zip(src_entries, ref_entries):
            worst = max(worst, assert_close(vs, vr, TOL, "REF Q2 值"))
            assert ms == mr, f"簇重数 {ms} vs 参照 {mr}（E={vs:.12g}）"
        # 块拆分对拍
        for src_bd, (vr, mr, ref_bd) in zip(res_compute.block_breakdown,
                                            ref["Q2"]["entries"]):
            src_norm = {k: v for k, v in src_bd.items() if v > 0}
            assert src_norm == ref_bd, (
                f"簇 E={vr:.12g} 块拆分 {src_norm} vs 参照 {ref_bd}")
        n_src = sum(m for _, m in src_entries)
        assert n_src == ref["Q2"]["n_states"], f"累计态数 {n_src} vs 参照"
        return (f"{len(src_entries)} 簇值/重数/块拆分全部一致，"
                f"累计 {n_src} 态；max|ΔE|={worst:.1e}")
    out.append(guard("REF-Q2 全局最低 20（值/重数/块拆分） vs 蛮力参照",
                     "逐簇一致（含边界簇整簇处理）", _q2,
                     "全局谱合成/重数/块归属错误；错法：簇值或重数或拆分不符"))

    def _q3() -> str:
        dn_ = assert_allclose(res_compute.local_density, ref["Q3"]["n"], TOL, "REF n")
        ds_ = assert_allclose(res_compute.local_sz, ref["Q3"]["sz"], 1e-10, "REF Sz")
        return f"⟨n_i⟩ max|Δ|={dn_:.1e}；⟨Sz_i⟩ max|Δ|={ds_:.1e}"
    out.append(guard("REF-Q3 ⟨n_i⟩、⟨S^z_i⟩ vs 蛮力参照", "逐格点 < 1e-9", _q3,
                     "对角算符/投影平均实现错；错法：格点值偏差"))

    def _q4() -> str:
        dd = assert_allclose(res_compute.local_double, ref["Q4"]["docc"], TOL, "REF docc")
        dv = assert_close(res_compute.average_double, ref["Q4"]["D"], TOL, "REF D")
        return f"⟨n↑n↓⟩ max|Δ|={dd:.1e}；D 偏差={dv:.1e}"
    out.append(guard("REF-Q4 ⟨n_{i↑}n_{i↓}⟩ 与 D vs 蛮力参照", "< 1e-9", _q4,
                     "双占据算符/D 归一化错；错法：格点值或 D 偏差"))

    def _q5() -> str:
        ref_all = {**ref["Q5"]["legs"], **ref["Q5"]["rungs"]}
        worst = 0.0
        for b in MY_BONDS:
            worst = max(worst, assert_close(res_compute.bond_spin[b], ref_all[b],
                                            TOL, f"REF S·S {b}"))
        return f"7 键 ⟨S·S⟩ max|Δ| = {worst:.1e}"
    out.append(guard("REF-Q5 7 键 ⟨S_i·S_j⟩ vs 蛮力参照（复合算符独立实现）",
                     "< 1e-9", _q5,
                     "spin_dot 矩阵元/JW 符号/½ 系数错；错法：键值偏差"))

    def _q6() -> str:
        worst = 0.0
        for b in MY_BONDS:
            worst = max(worst, assert_close(res_compute.bond_density[b],
                                            ref["Q6"]["nn"][b], TOL, f"REF nn {b}"))
            worst = max(worst, assert_close(res_compute.bond_connected[b],
                                            ref["Q6"]["connected"][b], TOL,
                                            f"REF conn {b}"))
        return f"7 键 ⟨n_i n_j⟩ 与连通关联 max|Δ| = {worst:.1e}"
    out.append(guard("REF-Q6 7 键 ⟨n_i n_j⟩ 与连通关联 vs 蛮力参照", "< 1e-9", _q6,
                     "密度关联算符/连通关联公式错；错法：键值偏差"))

    def _q7() -> str:
        dev = assert_close(res_compute.spin_squared_value, ref["Q7"]["S2"], 1e-8,
                           "REF S²")
        return (f"⟨S²⟩ src={res_compute.spin_squared_value:.12g} vs "
                f"参照={ref['Q7']['S2']:.12g}（|Δ|={dev:.1e}；"
                f"参照双路线 A/B 互检 {ref['Q7']['S2']:.2e}/"
                f"{ref['Q7']['S2_route_B']:.2e}）")
    out.append(guard("REF-Q7 ⟨S²_tot⟩ vs 蛮力参照（Σ_ij 路线 + B 路线互检）",
                     "|Δ| < 1e-8（若 src 用 ¾n_i 单点式将偏高 9D≈1.18）", _q7,
                     "S² 单点项公式错（双占格点 ¾n_i 高估）/升降项错；"
                     "错法：偏差 O(1)（如 +9D）或落在 S(S+1) 格点之间"))

    def _q8() -> str:
        worst = 0.0
        for sec, v in ref["Q8"]["e0_table"].items():
            worst = max(worst, assert_close(res_compute.block_ground_energies[sec],
                                            v, TOL, f"REF E0 {sec}"))
        ds = assert_close(res_compute.spin_gap, ref["Q8"]["delta_s"], TOL, "REF Δs")
        dc = assert_close(res_compute.charge_gap, ref["Q8"]["delta_c"], TOL, "REF Δc")
        return (f"49 扇区 E0 max|Δ|={worst:.1e}；Δs 偏差={ds:.1e}；"
                f"Δc 偏差={dc:.1e}")
    out.append(guard("REF-Q8 49 扇区 E0 全表 + Δs/Δc vs 蛮力参照", "< 1e-9", _q8,
                     "能隙公式/扇区基态提取错；错法：E0 表或能隙偏差"))

    def _mu0() -> str:
        ds = assert_close(res_compute.spin_gap_mu0, ref["Q8"]["delta_s"], 1e-10,
                          "REF Δs(μ=0)")
        dc = assert_close(res_compute.charge_gap_mu0, ref["Q8"]["delta_c"], 1e-10,
                          "REF Δc(μ=0)")
        return (f"μ=0 下 Δs/Δc 与 μ=4 完全一致（|Δ|≤{max(ds,dc):.1e}），"
                "μ 项在能隙中精确抵消 ✓")
    out.append(guard("REF-C5b Δs/Δc 的 μ 无关性", "μ=0 与 μ=4 逐位一致 < 1e-10", _mu0,
                     "μ 计入方式错；错法：能隙随 μ 漂移"))
    return out


# ---------------------------------------------------------------------------
# 平凡检查（仅作结构 sanity check，不能替代非平凡谱校验）
# ---------------------------------------------------------------------------

def trivial_checks(res_compute, spectra) -> list[CheckResult]:
    out = []

    def _dims() -> str:
        assert sum(basis.sector_dimension(a, b) for a in range(7) for b in range(7)) == 4096
        assert basis.sector_dimension(3, 3) == 400
        assert len(lattice.BONDS) == 7
        assert sorted(lattice.BONDS) == sorted(MY_BONDS)
        return "Σdim=4096、dim(3,3)=400、键表与我的独立键表一致（7 键）"
    out.append(guard("T-a 维数/键表冒烟（平凡，不计分）", "4096/400/7 键", _dims,
                     "仅防低级崩溃；H 错也照样过——不计入校检清单"))

    def _conservation() -> str:
        assert abs(sum(res_compute.local_density) - 6.0) < 1e-10
        assert abs(sum(res_compute.local_sz)) < 1e-10
        return "Σ⟨n_i⟩=6、Σ⟨Sz_i⟩=0（扇区定义自动成立——平凡，不计分）"
    out.append(guard("T-b 守恒量（平凡，不计分）", "Σn=6、ΣSz=0", _conservation,
                     "由 (3,3) 扇区定义自动成立，H 错也不变——不计分"))
    return out


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def run_correctness(ref: dict | None = None, brute_spectra: dict | None = None,
                    brute_evals=None) -> tuple[list[CheckResult], list[CheckResult], dict]:
    """执行全部计分校检。

    Args:
        ref: compute_reference_values() 的参照 dict（None 则现算，~6 s）。
        brute_spectra: 蛮力扇区谱（None 则现算，~5 s）。
        brute_evals: 蛮力 4096 全谱。

    Returns:
        (计分结果列表, 平凡结果列表, 共享数据 dict)。
    """
    t0 = time.perf_counter()
    if ref is None:
        ref = br.compute_reference_values()
    if brute_spectra is None or brute_evals is None:
        res_b = br.run_reference()
        brute_spectra, brute_evals = res_b.sector_spectra, res_b.evals

    scoring: list[CheckResult] = []
    spectra = block_spectra(DEFAULT_PARAMS)          # src 主参数 49 块谱
    scoring.append(c1_brute_spectrum(spectra, brute_evals))
    scoring += c2_free_fermion()
    scoring.append(c3_spin_flip(spectra))
    scoring.append(c4_hermiticity())
    scoring += c5_mu_shift()
    scoring.append(c6_symmetry_matrix())

    def _c6b() -> str:
        n = res_compute.local_density
        worst = max(max(abs(n[0] - n[i]) for i in (0, 2, 3, 5)), abs(n[1] - n[4]))
        assert worst < 1e-9, f"轨道对称破缺 {worst:.2e}"
        return f"⟨n_0⟩=⟨n_2⟩=⟨n_3⟩=⟨n_5⟩、⟨n_1⟩=⟨n_4⟩（max|Δ|={worst:.1e}）"
    scoring += c7_su2(spectra)

    print("P-REF 调用 src compute_all……")
    t1 = time.perf_counter()
    res_compute = run_physics.compute_all(DEFAULT_PARAMS)
    t_compute = time.perf_counter() - t1
    scoring.append(guard("C6b 观测值轨道对称（二级）", "max|Δ| < 1e-9", _c6b,
                         "基矢选取/投影平均错（若 C6 过而本条败）；错法：轨道等式破缺"))
    scoring.append(c8_bounds(res_compute))
    scoring.append(c9_block_trace())
    scoring.append(c10_two_body_anchor())
    scoring.append(c13_s2_routes())
    scoring += ref_compare(res_compute, ref)
    trivial = trivial_checks(res_compute, spectra)

    shared = {"res_compute": res_compute, "spectra": spectra, "ref": ref,
              "seconds": time.perf_counter() - t0,
              "compute_all_seconds": t_compute}
    return scoring, trivial, shared
