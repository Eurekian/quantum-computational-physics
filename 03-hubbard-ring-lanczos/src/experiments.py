# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""8 项数值实验驱动器：每项返回结构化结果字典并落盘。

约定：所有校检都登记进 CheckRegistry；稠密对角化只出现在校检/对比路径
（简并度计数、连分数直接求解对比），谱函数数据一律来自 Lanczos + 连分数。
"""

import json
import os
import time

import numpy as np

try:  # 兼容包导入与直接导入
    from .config import HubbardParameters, RESULTS_DIR, FIGURES_DIR, SEED
    from .basis import FermionBasis, popcount_table
    from .operators import apply_creation, apply_annihilation
    from .hamiltonian import HubbardModel
    from .lanczos import (LanczosEngine, residual_check, orthogonality_defect,
                          find_ground_state)
    from .green_function import (continued_fraction_g00, direct_resolvent_g00,
                                 forward_recursion_WRONG, off_by_one_WRONG,
                                 continued_fraction_convergence)
    from .spectra import (SpectralFunctionCalculator, chemical_potential,
                          sum_rule_weights, get_ground_state, build_target_state)
    from .benchmarks import (analytic_free_fermion_dos, translation_overlap,
                             build_translation_sparse)
    from .checks import CheckRegistry
except ImportError:  # pragma: no cover
    from config import HubbardParameters, RESULTS_DIR, FIGURES_DIR, SEED
    from basis import FermionBasis, popcount_table
    from operators import apply_creation, apply_annihilation
    from hamiltonian import HubbardModel
    from lanczos import (LanczosEngine, residual_check, orthogonality_defect,
                         find_ground_state)
    from green_function import (continued_fraction_g00, direct_resolvent_g00,
                                forward_recursion_WRONG, off_by_one_WRONG,
                                continued_fraction_convergence)
    from spectra import (SpectralFunctionCalculator, chemical_potential,
                         sum_rule_weights, get_ground_state, build_target_state)
    from benchmarks import (analytic_free_fermion_dos, translation_overlap,
                            build_translation_sparse)
    from checks import CheckRegistry

# 高精度参考值（用于交叉校验）
LECTURE_E0_U4 = -4.60352629998919
LECTURE_RESIDUAL_60 = 5.44e-15

# 稠密谱缓存（仅校检路径使用：简并度计数 / 能级密度统计）
_DENSE_EIGVALS: dict = {}


# --------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------- #
def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, complex):
        return {"re": obj.real, "im": obj.imag}
    return obj


def save_json(name: str, payload: dict) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(payload), fh, ensure_ascii=False, indent=1)
    return path


def _dense_spectrum(params: HubbardParameters) -> np.ndarray:
    """稠密对角化（仅校检路径：简并度、能级密度统计）。"""
    key = (params.N, params.t, params.U, params.n_up, params.n_down)
    if key not in _DENSE_EIGVALS:
        basis = FermionBasis(params.N, params.n_up, params.n_down)
        model = HubbardModel(basis, params.t, params.U)
        _DENSE_EIGVALS[key] = np.linalg.eigvalsh(model.build_sparse().toarray())
    return _DENSE_EIGVALS[key]


# ===================================================================== #
# 条目 1：分块与基态
# ===================================================================== #
def run_item1(params: HubbardParameters, registry: CheckRegistry) -> dict:
    from math import comb

    basis = FermionBasis(params.N, params.n_up, params.n_down)
    model = HubbardModel(basis, params.t, params.U)
    rng = np.random.default_rng(SEED)

    out = {"N": params.N, "t": params.t, "U": params.U,
           "n_up": params.n_up, "n_down": params.n_down, "dim": basis.dim}

    # A1：维度 + 查找表往返
    registry.check("A1 (4,4) 块维度 = C(8,4)^2 = 4900",
                   "分块/组合数/查找表错位", comb(8, 4) ** 2, basis.dim, tol=0)
    roundtrip_ok = all(
        basis.index(*basis.masks(i)) == i for i in range(0, basis.dim, 7)
    ) and basis.index(0, 0) == -1
    registry.register_manual(
        "A1 mask<->index 全块往返一致（抽样）+ 非法 mask 返回 -1",
        "查找表错位、排序不唯一", "全部一致", "全部一致", roundtrip_ok)
    pc = popcount_table(params.N)
    registry.check("A1 popcount 表抽查 pc[255]=8", "popcount 表错", 8, int(pc[255]), tol=0)

    # A2：费米子符号（小系统全空间反对易关系对拍）
    anticom_dev = _anticommutator_check(params.N)
    registry.check("A2 全空间 {c_i,s, c†_j,s} = delta_ij（65536 维稀疏对拍）",
                   "费米子符号错（B6）", 0.0, anticom_dev, tol=1e-12)
    n_j_ok = True
    for _ in range(50):
        m = int(rng.integers(0, 1 << params.N))
        j = int(rng.integers(0, params.N))
        if m >> j & 1:
            nm, s1 = apply_annihilation(m, j)
            nm2, s2 = apply_creation(nm, j)
            n_j_ok &= (nm2 == m and s1 * s2 == 1)
        else:
            nm, s1 = apply_creation(m, j)
            nm2, s2 = apply_annihilation(nm, j)
            n_j_ok &= (nm2 == m and s1 * s2 == 1)
    registry.register_manual("A2 c†_j c_j |m> = n_j|m>（随机 50 例）",
                             "产生/湮灭符号或序错", "恒等式成立", "全部成立", bool(n_j_ok))

    # A3：matrix-free vs 稀疏 + 厄米性
    h_sparse = model.build_sparse()
    devs = []
    for _ in range(5):
        v = rng.standard_normal(basis.dim)
        devs.append(float(np.abs(model.apply(v) - h_sparse @ v).max()))
    apply_dev = max(devs)
    registry.check("A3 matrix-free apply(H) 与显式稀疏矩阵一致（5 个随机向量）",
                   "跳跃/对角项拼装错", 0.0, apply_dev, tol=1e-12)
    herm = model.hermiticity_defect()
    registry.check("A3 ||H - H^T||_inf = 0（厄米）", "费米子符号错/丢 h.c.（B6）",
                   0.0, herm, tol=1e-12)
    out["apply_vs_sparse_dev"] = apply_dev
    out["hermiticity_defect"] = herm

    # A3 对抗自检：故意改错 H，对应校检必须失败
    bad_hc = HubbardModel(basis, params.t, params.U, defect="drop_hc")
    herm_bad_hc = bad_hc.hermiticity_defect()
    registry.expect_failure(
        "A3-对抗 丢 h.c. 后厄米性校检必须失败",
        "检验厄米性校检的非平凡性", f"herm > 1e-6", f"herm = {herm_bad_hc:.3f}",
        failed_as_expected=herm_bad_hc > 1e-6)

    # A4：基态（Lanczos vs eigsh vs 基准值 vs 简并度）
    e0, gs_vec, _ = get_ground_state(params)
    from scipy.sparse.linalg import eigsh
    e0_eigsh = float(eigsh(h_sparse, k=1, which="SA", return_eigenvectors=False)[0])
    registry.check("A4 Lanczos E0 vs scipy eigsh('SA')", "Lanczos 起始/收敛错",
                   e0_eigsh, e0, tol=1e-10)
    registry.check("A4 E0 vs 基准值 -4.60352629998919",
                   "边界键符号/漏项/参数写死（任何 H 实现错误）",
                   LECTURE_E0_U4, e0, tol=1e-9)
    dense = _dense_spectrum(params)
    degeneracy = int(np.sum(np.abs(dense - e0) < 1e-8))
    registry.check("A4 基态简并度（稠密 eigvalsh 计数，仅校检路径）= 1",
                   "鬼本征值/重正交化失效（B11）", 1, degeneracy, tol=0)
    out.update({"E0": e0, "E0_eigsh": e0_eigsh, "degeneracy": degeneracy,
                "spectrum_min": float(dense.min()), "spectrum_max": float(dense.max())})

    # 对抗：flip_boundary_sign 仍厄米但 E0 偏离参考值 -> E0 参考校检必须抓住
    bad_flip = HubbardModel(basis, params.t, params.U, defect="flip_boundary_sign")
    _, e0_flip, _ = find_ground_state(bad_flip, max_steps=100, seed=SEED)
    registry.expect_failure(
        "A4-对抗 翻转边界键符号后 E0-参考值校检必须失败",
        "检验 E0 参考校检能抓边界符号错（厄米性抓不到）",
        "|E0_defect - E0_ref| > 1e-3", f"偏差 = {abs(e0_flip - LECTURE_E0_U4):.6f}",
        failed_as_expected=abs(e0_flip - LECTURE_E0_U4) > 1e-3)
    bad_u = HubbardModel(basis, params.t, params.U, defect="drop_u")
    _, e0_nou, _ = find_ground_state(bad_u, max_steps=100, seed=SEED)
    registry.expect_failure(
        "A4-对抗 去掉 U 项后 E0-参考值校检必须失败",
        "检验 E0 参考校检能抓 U 项丢失", "|E0_defect - E0_ref| > 0.1",
        f"E0(drop_u) = {e0_nou:.6f}（即自由费米子值）",
        failed_as_expected=abs(e0_nou - LECTURE_E0_U4) > 0.1)

    save_json("item1_block_ground_state.json", out)
    return out


def _anticommutator_check(num_sites: int) -> float:
    """在 4^N 维全空间稀疏表示下验证 {c_i,s, c†_j,s} = delta_ij。"""
    import scipy.sparse as sp

    size = 1 << (2 * num_sites)
    ident = sp.identity(size, format="csr")

    def build_c(site, spin):
        rows, cols, vals = [], [], []
        shift = spin * num_sites
        spec = ((1 << num_sites) - 1) << shift
        for s in range(size):
            m = (s >> shift) & ((1 << num_sites) - 1)
            r = apply_annihilation(m, site)
            if r is not None:
                nm, sg = r
                ns = (s & ~spec) | (nm << shift)
                rows.append(ns)
                cols.append(s)
                vals.append(sg)
        return sp.csr_matrix((vals, (rows, cols)), shape=(size, size))

    max_dev = 0.0
    for spin in (0, 1):
        cs = [build_c(i, spin) for i in range(num_sites)]
        cds = [c.T.tocsr() for c in cs]
        for i in range(num_sites):
            for j in range(num_sites):
                anti = cs[i] @ cds[j] + cds[j] @ cs[i]
                if i == j:
                    anti = anti - ident
                if anti.nnz:
                    max_dev = max(max_dev, float(abs(anti).max()))
    return max_dev


# ===================================================================== #
# 条目 2：Lanczos 三对角化
# ===================================================================== #
def run_item2(params: HubbardParameters, registry: CheckRegistry) -> dict:
    basis = FermionBasis(params.N, params.n_up, params.n_down)
    model = HubbardModel(basis, params.t, params.U)

    rng = np.random.default_rng(SEED)
    start = rng.standard_normal(basis.dim)
    start /= np.linalg.norm(start)
    engine = LanczosEngine(model.apply, basis.dim, max_steps=60)
    result = engine.run(start)

    resid = residual_check(model.apply, result.basis_vectors, result.alphas, result.betas)
    ortho = orthogonality_defect(result.basis_vectors)
    registry.check("B1 ||H V^T - V^T T||_inf（前 59 列）~ 1e-14（预期 ~1e-15）",
                   "三项递推漏 b_{m-1} 项（B1）/ 正交性丢失", 0.0, resid, tol=1e-12)
    registry.check("B1 ||V V^T - I||_inf ~ 1e-15", "正交性丢失（B11）", 0.0, ortho, tol=1e-12)

    # B2：严格基态作起点 -> 第 1 步即停（b_0 < tol，即残差范数为零）
    e0, gs_vec, _ = get_ground_state(params)
    res_gs = LanczosEngine(model.apply, basis.dim, max_steps=60).run(gs_vec)
    b0 = (res_gs.breakdown_residual if res_gs.breakdown_residual is not None
           else (float(res_gs.betas[0]) if len(res_gs.betas) else float("nan")))
    registry.register_manual(
        "B2 严格基态起点：b_0 = 0，递推第 1 步终止（alphas 数 = 1）",
        "概念验证（B10）：本征态起点张成一维不变子空间",
        f"alphas=1, breakdown=True, b_0<1e-12",
        f"alphas={len(res_gs.alphas)}, breakdown={res_gs.converged_by_breakdown}, b_0={b0:.2e}",
        bool(len(res_gs.alphas) == 1 and res_gs.converged_by_breakdown and b0 < 1e-12))

    # 保存系数与 T
    t_mat = result.tridiagonal_matrix()
    np.save(os.path.join(RESULTS_DIR, "lanczos_T60.npy"), t_mat)
    with open(os.path.join(RESULTS_DIR, "lanczos_coefficients.dat"), "w") as fh:
        fh.write("# 60-step Lanczos from seeded random start, block (4,4), N=8 U=4 t=1\n")
        fh.write("# m       a_m                 b_m\n")
        for m in range(len(result.alphas)):
            b_str = f"{result.betas[m]:.14f}" if m < len(result.betas) else "—"
            fh.write(f"{m:3d}  {result.alphas[m]:.14f}  {b_str}\n")

    out = {"first_6_alphas": result.alphas[:6].tolist(),
           "first_6_betas": result.betas[:6].tolist(),
           "n_alphas": len(result.alphas), "n_betas": len(result.betas),
           "residual_inf": resid, "orthogonality_defect": ortho,
           "ground_state_start": {"n_alphas": len(res_gs.alphas),
                                  "breakdown": bool(res_gs.converged_by_breakdown),
                                  "b0": b0,
                                  "a0_minus_E0": float(res_gs.alphas[0] - e0)}}
    save_json("item2_lanczos.json", out)
    return out


# ===================================================================== #
# 条目 3：连分数
# ===================================================================== #
def run_item3(params: HubbardParameters, registry: CheckRegistry) -> dict:
    basis = FermionBasis(params.N, params.n_up, params.n_down)
    model = HubbardModel(basis, params.t, params.U)
    h_sparse = model.build_sparse()

    # 起点与直接求解一致：e0 = 块内第一基矢
    e0_vec = np.zeros(basis.dim)
    e0_vec[0] = 1.0
    result = LanczosEngine(model.apply, basis.dim, max_steps=400).run(e0_vec)
    alphas, betas = result.alphas, result.betas

    z_list = [0.7 + 0.11j, -1.3 + 0.11j, 5.0 + 0.11j]
    steps_list = [10, 50, 100, 200, 400]
    dense = _dense_spectrum(params)  # 仅用于统计 z 邻域能级密度（校检路径）

    table = []
    for z in z_list:
        g_direct = direct_resolvent_g00(h_sparse, z)
        devs = continued_fraction_convergence(z, alphas, betas, steps_list,
                                              direct_value=g_direct)
        n_levels = int(np.sum(np.abs(dense - z.real) < 0.5))
        table.append({"z": {"re": z.real, "im": z.imag}, "g_direct": g_direct,
                      "levels_within_0.5": n_levels,
                      "steps": steps_list, "deviations": devs})
        final_dev = devs[-1]
        registry.check(f"C1 z={z} 连分数(400步) vs 直接求解", "连分数层数/方向错（B2）",
                       0.0, final_dev, tol=1e-6)

    registry.check("C1 z=0.7+0.11i 200 步偏差 <= 1e-13（预期 ~1e-15）",
                   "连分数收敛不足", 0.0, table[0]["deviations"][3], tol=1e-13)
    registry.check("C1 z=-1.3+0.11i 50 步偏差 <= 1e-8（谱底稀疏处收敛快）",
                   "连分数收敛不足", 0.0, table[1]["deviations"][1], tol=1e-8)
    registry.check("C1 z=5+0.11i 400 步偏差 <= 1e-6（谱最密处收敛最慢）",
                   "连分数收敛不足", 0.0, table[2]["deviations"][4], tol=1e-6)

    # C2：错误连分数对照（8 层截断，对比 8x8 三对角精确逆）
    z_demo = 5.0 + 0.11j
    n_layers = 8
    t_small = (np.diag(alphas[:n_layers]) + np.diag(betas[:n_layers - 1], 1)
               + np.diag(betas[:n_layers - 1], -1))
    ref_small = complex(np.linalg.inv(z_demo * np.eye(n_layers) - t_small)[0, 0])
    ok_dev = abs(complex(continued_fraction_g00(z_demo, alphas[:n_layers],
                                                betas[:n_layers - 1])) - ref_small)
    fw_dev = abs(complex(forward_recursion_WRONG(z_demo, alphas[:n_layers],
                                                 betas[:n_layers - 1])) - ref_small)
    ob_dev = abs(complex(off_by_one_WRONG(z_demo, alphas[:n_layers],
                                          betas[:n_layers - 1])) - ref_small)
    registry.check("C2 正确反向递归 == 同深度 8x8 精确逆（机器精度）",
                   "连分数实现正确性", 0.0, ok_dev, tol=1e-14)
    registry.expect_failure("C2-对抗 正向递归必须显著偏离", "检验对比实验能抓递归方向错（B2）",
                            "偏差 > 1e-2", f"偏差 = {fw_dev:.3e}",
                            failed_as_expected=fw_dev > 1e-2)
    registry.expect_failure("C2-对抗 丢 a_M 层必须显著偏离", "检验对比实验能抓 off-by-one（B2）",
                            "偏差 > 1e-2", f"偏差 = {ob_dev:.3e}",
                            failed_as_expected=ob_dev > 1e-2)

    out = {"z_table": table,
           "wrong_versions_8layer": {"z": "5+0.11i", "correct_dev": ok_dev,
                                     "forward_wrong_dev": fw_dev,
                                     "off_by_one_dev": ob_dev},
           "explanation": (
               "偏差大小由 z 邻域的能级密度决定：z=5+0.11i 附近 0.5 内有 ~325 个能级"
               "（谱最密处），resolvent 变化剧烈，需要 ~400 步才到 1e-8；"
               "z=-1.3 在谱底稀疏处，50 步即到 1e-9；z 在谱外则几步即到机器精度。"
               "eta=0.11 把 z 推离实轴，是有限步数可行的原因。")}
    save_json("item3_continued_fraction.json", out)
    return out


# ===================================================================== #
# 条目 4：总态密度（U=4）
# ===================================================================== #
def run_item4(params: HubbardParameters, registry: CheckRegistry,
              make_figure: bool = True) -> dict:
    e0, gs_vec, basis = get_ground_state(params)

    mu = chemical_potential(params)
    registry.check("D1 mu = [E0(N+1)-E0(N-1)]/2 = 2.0 = U/2（粒子-空穴对称）",
                   "z 平移/化学势符号错", 2.0, mu, tol=1e-10)

    w_add_analytic, w_rem_analytic = sum_rule_weights(gs_vec, basis)
    registry.check("D2 w_add(解析) = N = 8", "求和规则/目标块错（B4/B7）",
                   float(params.N), w_add_analytic, tol=1e-10)
    registry.check("D2 w_rem(解析) = N = 8", "求和规则/目标块错（B4/B7）",
                   float(params.N), w_rem_analytic, tol=1e-10)

    calc = SpectralFunctionCalculator(params, gs_vec, e0, n_lanczos_steps=300)
    calc.moment_checks(registry)  # 64 条逐支矩校检（0th=alpha^2, 1st=<Psi|H|Psi>）

    omega_grid = np.linspace(-8.0, 8.0, 2001)
    dos = calc.total_dos(omega_grid)
    registry.check("D3 w_add(数值 sum alpha^2) = 8（加法支单独检查）",
                   "漏乘 alpha^2（B3）/ 目标块错（B4）", 8.0, dos["w_add"], tol=1e-10)
    registry.check("D4 w_rem(数值 sum alpha^2) = 8（减法支单独检查）",
                   "漏乘 alpha^2（B3）/ z 符号（B5）", 8.0, dos["w_rem"], tol=1e-10)

    d_omega = omega_grid[1] - omega_grid[0]
    int_add = float(np.trapezoid(dos["rho_add"], omega_grid))
    int_rem = float(np.trapezoid(dos["rho_rem"], omega_grid))
    registry.check("D3 网格积分 int rho_add d(omega-mu) ~ 8（[-8,8] 洛伦兹尾，容差 0.15）",
                   "权重归一化", 8.0, int_add, tol=0.15)
    registry.check("D4 网格积分 int rho_rem d(omega-mu) ~ 8（[-8,8] 洛伦兹尾，容差 0.15）",
                   "权重归一化", 8.0, int_rem, tol=0.15)
    registry.register_manual("D5 rho(omega) >= 0（谱函数非负）", "谱函数符号/共轭错",
                             "min >= -1e-12", f"min = {dos['rho'].min():.3e}",
                             bool(dos["rho"].min() > -1e-12))

    # 宽窗口自证：[-8,8] 的缺额纯属洛伦兹尾窗口截断——把窗口放到 [-160,160]
    # （覆盖全部主带与谱端点 ±21，尾 ~ eta/(pi*d) 按 1/d 衰减到 <1e-2），
    # 积分应回到 16 附近。步长 0.02：梯形公式对解析洛伦兹尾为谱精度
    # （误差 ~ exp(-2*pi*eta/h)），峰区采样误差可忽略。
    wide_grid = np.linspace(-160.0, 160.0, 16001)
    dos_wide = calc.total_dos(wide_grid, mu=mu)   # Lanczos 已缓存，只有连分数求值
    int_wide_add = float(np.trapezoid(dos_wide["rho_add"], wide_grid))
    int_wide_rem = float(np.trapezoid(dos_wide["rho_rem"], wide_grid))
    int_wide_total = int_wide_add + int_wide_rem
    registry.check("D3/4 宽窗口 [-160,160] 积分 int rho_total ~ 16（缺额 < 1e-2，"
                   "自证 7.918 的缺口纯属窗口截断而非权重丢失）",
                   "权重归一化（宽窗口自证）", 16.0, int_wide_total, tol=0.01)

    np.save(os.path.join(RESULTS_DIR, "dos_U4.npy"),
            np.column_stack([omega_grid, dos["rho"], dos["rho_add"], dos["rho_rem"]]))

    if make_figure:
        _figure_dos_u4(omega_grid, dos, params, mu)

    rho_at_0 = float(np.interp(0.0, omega_grid, dos["rho"]))
    out = {"mu": mu, "w_add": dos["w_add"], "w_rem": dos["w_rem"],
           "w_add_analytic": w_add_analytic, "w_rem_analytic": w_rem_analytic,
           "integral_add": int_add, "integral_rem": int_rem,
           "integral_wide_window": {
               "window": "[-160,160], 16001 pts (d_omega=0.02)",
               "integral_add": int_wide_add, "integral_rem": int_wide_rem,
               "integral_total": int_wide_total,
               "deficit_from_16": 16.0 - int_wide_total,
               "note": "[-8,8] 窗口的 7.918 缺口 ~0.08/支为洛伦兹尾截断所致（尾 ~eta/(pi*d) "
                       "按 1/d 缓慢衰减，谱端点达 omega-mu≈±21）；加宽窗口后缺额 <1e-2，"
                       "佐证权重归一化本身无损"},
           "rho_max": float(dos["rho"].max()), "rho_at_zero": rho_at_0,
           "ratio_rho0_over_rhomax": rho_at_0 / float(dos["rho"].max()),
           "d_omega": d_omega}
    save_json("item4_total_dos.json", out)
    return out


def _figure_dos_u4(omega_grid, dos, params, mu):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(omega_grid, dos["rho"], color="k", lw=1.6, label=r"total $\rho(\omega-\mu)$")
    ax.fill_between(omega_grid, dos["rho_add"], color="tab:red", alpha=0.35,
                    label=r"addition $\rho^{\rm add}$ (IPES)")
    ax.fill_between(omega_grid, dos["rho_rem"], color="tab:blue", alpha=0.35,
                    label=r"removal $\rho^{\rm rem}$ (ARPES)")
    ax.axvline(0.0, color="gray", ls="--", lw=1.0)
    ax.annotate(r"$\omega=\mu$ ($\mu$=U/2=2.0)", xy=(0, dos["rho"].max() * 0.55),
                xytext=(0.4, dos["rho"].max() * 0.72), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="gray"))
    ax.annotate("Mott gap", xy=(0, 0.05), xytext=(-2.6, 1.6), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="tab:green"))
    ax.set_xlabel(r"$\omega-\mu$")
    ax.set_ylabel(r"$\rho(\omega-\mu)$")
    ax.set_title(f"Hubbard ring N={params.N}, U={params.U}, half filling: "
                 f"total DOS (Lanczos + continued fraction, $\\eta$={params.eta})")
    ax.legend(loc="upper left")
    ax.set_xlim(-8, 8)
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, "fig_dos_U4.png"), dpi=300)
    plt.close(fig)


# ===================================================================== #
# 条目 5：U=0 解析基准（最强校检）
# ===================================================================== #
def run_item5(params: HubbardParameters, registry: CheckRegistry,
              make_figure: bool = True) -> dict:
    p0 = HubbardParameters(N=params.N, t=params.t, U=0.0, eta=params.eta)
    e0, gs_vec, _ = get_ground_state(p0)
    exact_e0 = 2.0 * (-2.0 - 2.0 * np.sqrt(2.0))  # N=8 半满自由费米子解析值
    if params.N == 8:
        registry.check("E0(U=0) E0 = -4-4*sqrt(2)（自由费米子解析）",
                       "H 实现错（跳跃/边界/U 残留）", exact_e0, e0, tol=1e-10)

    mu0 = chemical_potential(p0)
    registry.check("E1(U=0) mu = 0", "化学势计算错", 0.0, mu0, tol=1e-10)

    calc = SpectralFunctionCalculator(p0, gs_vec, e0, n_lanczos_steps=300)
    omega_grid = np.linspace(-6.0, 6.0, 2001)
    dos = calc.total_dos(omega_grid, mu=mu0)
    rho_exact = analytic_free_fermion_dos(omega_grid, params.N, params.t, params.eta)
    max_dev = float(np.abs(dos["rho"] - rho_exact).max())
    peak = float(rho_exact.max())
    registry.check("E1 U=0 数值 rho vs 解析 2*sum_k Lorentzian：max|dev| <= 1e-10 "
                   "（机器精度量级）",
                   "同时锁定 t/周期边界/eta/权重归一化（B5 镜像、B3 漏乘 alpha^2 等）",
                   0.0, max_dev, tol=1e-10)
    registry.check("E1(U=0) w_add = 8", "求和规则", 8.0, dos["w_add"], tol=1e-10)
    registry.check("E1(U=0) w_rem = 8", "求和规则", 8.0, dos["w_rem"], tol=1e-10)

    # N=6 对照
    p6 = HubbardParameters(N=6, t=params.t, U=0.0, eta=params.eta)
    e06, gs6, _ = get_ground_state(p6)
    calc6 = SpectralFunctionCalculator(p6, gs6, e06, n_lanczos_steps=300)
    dos6 = calc6.total_dos(omega_grid, mu=chemical_potential(p6))
    rho6 = analytic_free_fermion_dos(omega_grid, 6, params.t, params.eta)
    max_dev6 = float(np.abs(dos6["rho"] - rho6).max())
    registry.check("E1(U=0, N=6) 数值 vs 解析：max|dev| <= 1e-10", "同上（不同 N）",
                   0.0, max_dev6, tol=1e-10)

    if make_figure:
        _figure_benchmark(omega_grid, dos["rho"], rho_exact, max_dev, dos6["rho"], rho6)

    out = {"N8_max_dev": max_dev, "N8_max_dev_over_peak": max_dev / peak,
           "N8_peak": peak, "N6_max_dev": max_dev6,
           "w_add": dos["w_add"], "w_rem": dos["w_rem"],
           "why_strongest": (
               "U=0 时谱有解析式且逐点比较：峰位锁定 t、峰高比 2:1 锁定周期边界的 k 简并、"
               "峰宽/峰高锁定 eta、总面积锁定权重归一化（含 alpha^2）。减法谱 z 符号错"
               "（镜像反转）与漏乘 alpha^2 都只在此处暴露——求和规则对它们无感。")}
    save_json("item5_benchmark_U0.json", out)
    return out


def _figure_benchmark(omega_grid, rho_num, rho_exact, max_dev, rho6_num, rho6_exact):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(8, 8.4), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1.4]})
    ax = axes[0]
    ax.plot(omega_grid, rho_num, "o", ms=2.2, color="tab:red", label="numerical (Lanczos+CF)")
    ax.plot(omega_grid, rho_exact, "-", lw=1.2, color="k", label=r"analytic $2\sum_k \frac{1}{\pi}\frac{\eta}{(\omega-\epsilon_k)^2+\eta^2}$")
    ax.set_ylabel(r"$\rho(\omega-\mu)$")
    ax.set_title(f"U=0 benchmark, N=8: max deviation = {max_dev:.2e} (grid [-6,6], 2001 pts)")
    ax.legend(loc="upper right", fontsize=9)
    ax = axes[1]
    ax.plot(omega_grid, rho6_num, "o", ms=2.2, color="tab:blue", label="numerical N=6")
    ax.plot(omega_grid, rho6_exact, "-", lw=1.2, color="k", label="analytic N=6")
    ax.set_ylabel(r"$\rho(\omega-\mu)$")
    ax.legend(loc="upper right", fontsize=9)
    ax = axes[2]
    ax.semilogy(omega_grid, np.abs(rho_num - rho_exact) + 1e-20, color="tab:red", lw=0.9)
    ax.semilogy(omega_grid, np.abs(rho6_num - rho6_exact) + 1e-20, color="tab:blue", lw=0.9)
    ax.axhline(1e-10, color="gray", ls="--", lw=1.0, label="tolerance 1e-10")
    ax.set_ylabel(r"$|\Delta\rho|$")
    ax.set_xlabel(r"$\omega-\mu$")
    ax.set_ylim(1e-20, 1e-8)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, "fig_benchmark_U0.png"), dpi=300)
    plt.close(fig)


# ===================================================================== #
# 实验 6：基态简并陷阱
# ===================================================================== #
def run_item6(params: HubbardParameters, registry: CheckRegistry) -> dict:
    cases = [HubbardParameters(N=6, t=params.t, U=0.0, eta=params.eta),
             HubbardParameters(N=8, t=params.t, U=0.0, eta=params.eta),
             HubbardParameters(N=8, t=params.t, U=4.0, eta=params.eta)]
    out = {"cases": []}
    import scipy.sparse as sp
    for p in cases:
        e0, gs_vec, basis = get_ground_state(p)
        # 平移算符合法性：单元 + 与 H 对易
        t_op = build_translation_sparse(basis)
        h_op = HubbardModel(basis, p.t, p.U).build_sparse()
        comm = t_op @ h_op - h_op @ t_op
        comm_dev = float(abs(comm).max()) if comm.nnz else 0.0
        unit_dev = float(abs(t_op @ t_op.T - sp.identity(basis.dim, format="csr")).max())
        registry.check(f"6(N={p.N},U={p.U}) [T,H]=0 且 T 单位（平移算符实现正确）",
                       "平移算符符号错", 0.0, max(comm_dev, unit_dev), tol=1e-12)

        overlap = translation_overlap(gs_vec, basis)

        # 全求和 w 与"一格点(两自旋) x N"捷径 w
        w_full_add = w_full_rem = 0.0
        w_one_site_add = w_one_site_rem = 0.0  # 格点 0 上两个自旋之和
        for spin in ("up", "down"):
            for site in range(p.N):
                for branch in ("add", "rem"):
                    _, _, alpha2 = build_target_state(basis, gs_vec, site, spin, branch)
                    if branch == "add":
                        w_full_add += alpha2
                    else:
                        w_full_rem += alpha2
                    if site == 0:
                        if branch == "add":
                            w_one_site_add += alpha2
                        else:
                            w_one_site_rem += alpha2
        w_short_add = p.N * w_one_site_add
        w_short_rem = p.N * w_one_site_rem

        if p.U == 4.0:
            registry.check("6 U=4 N=8: |<Phi|T|Phi>| = 1（非简并，平移本征态）",
                           "简并陷阱判据", 1.0, overlap, tol=1e-8)
            registry.check("6 U=4 N=8: 一格点xN 捷径 w_add = 8（安全）", "B7 捷径误用",
                           8.0, w_short_add, tol=1e-8)
            registry.check("6 U=4 N=8: 一格点xN 捷径 w_rem = 8（安全）", "B7 捷径误用",
                           8.0, w_short_rem, tol=1e-8)
        else:
            registry.check(f"6 U=0 N={p.N}: 全求和 w_add = N（任何基态都成立）",
                           "实现错（全求和是安全的）", float(p.N), w_full_add, tol=1e-10)
            registry.check(f"6 U=0 N={p.N}: 全求和 w_rem = N", "实现错",
                           float(p.N), w_full_rem, tol=1e-10)
            if p.N == 6:
                registry.check("6 U=0 N=6: |<Phi|T|Phi>| ~ 1（闭壳层非简并，捷径安全）",
                               "简并陷阱判据", 1.0, overlap, tol=1e-8)
                registry.check("6 U=0 N=6: 捷径 w_add = 6", "B7", 6.0, w_short_add, tol=1e-8)
            else:
                registry.register_manual(
                    "6 U=0 N=8: |<Phi|T|Phi>| < 0.99（简并基态，捷径不安全）",
                    "简并陷阱（B7）", "overlap < 0.99", f"overlap = {overlap:.12f}",
                    bool(overlap < 0.99))
                registry.register_manual(
                    "6 U=0 N=8: 捷径 w 偏离 8 超过 1e-2（错误但总和守恒）",
                    "简并陷阱（B7）", "|w_short - 8| > 1e-2",
                    f"w_short_add = {w_short_add:.6f}, w_short_rem = {w_short_rem:.6f}",
                    bool(abs(w_short_add - 8.0) > 1e-2 or abs(w_short_rem - 8.0) > 1e-2))

        out["cases"].append({"N": p.N, "U": p.U, "dim": basis.dim,
                             "translation_overlap": overlap,
                             "w_full_add": w_full_add, "w_full_rem": w_full_rem,
                             "w_shortcut_add": w_short_add, "w_shortcut_rem": w_short_rem,
                             "shortcut_safe": bool(abs(overlap - 1.0) < 1e-8)})

    out["criterion"] = ("判据：|<Phi|T|Phi>| = 1（基态是平移本征态，非简并闭壳层）"
                        "则所有格点等价，一格点xN 安全；|<Phi|T|Phi>| < 1 说明简并基态"
                        "是不同动量态的混合，<n_j> 不均匀，捷径给出 w != N。"
                        "事先看费米面附近 eps_k 是否简并即可预判（U=0 N=8 的 eps=0 能级"
                        "二重简并 -> 陷阱；N=6 闭壳 -> 安全；U=4 基态非简并 -> 安全）。")
    save_json("item6_degeneracy_trap.json", out)
    return out


# ===================================================================== #
# 实验 7：Mott 转变
# ===================================================================== #
def run_item7(params: HubbardParameters, registry: CheckRegistry,
              make_figure: bool = True) -> dict:
    u_list = [0.0, 2.0, 4.0, 6.0, 8.0]
    omega_grid = np.linspace(-8.0, 8.0, 2001)
    lecture_ref = {0.0: 0.992, 2.0: 0.0930, 4.0: 0.0275, 6.0: 0.0130, 8.0: 0.00713}
    curves, table = [], []
    for u_val in u_list:
        p = HubbardParameters(N=params.N, t=params.t, U=u_val, eta=params.eta)
        e0, gs_vec, _ = get_ground_state(p)
        calc = SpectralFunctionCalculator(p, gs_vec, e0, n_lanczos_steps=300)
        dos = calc.total_dos(omega_grid)
        rho0 = float(np.interp(0.0, omega_grid, dos["rho"]))
        rho_max = float(dos["rho"].max())
        ratio = rho0 / rho_max
        table.append({"U": u_val, "rho_at_0": rho0, "rho_max": rho_max,
                      "ratio": ratio, "lecture_ref": lecture_ref[u_val],
                      "rel_dev_from_ref": abs(ratio - lecture_ref[u_val]) / lecture_ref[u_val]})
        curves.append((u_val, dos["rho"]))
        np.save(os.path.join(RESULTS_DIR, f"dos_U{u_val:g}.npy"),
                np.column_stack([omega_grid, dos["rho"]]))

    by_u = {row["U"]: row for row in table}
    registry.check("7 U=0: rho(0)/rho_max ~ 1（金属）", "Mott 物理错", 1.0,
                   by_u[0.0]["ratio"], tol=0.02)
    registry.check("7 U=4: rho(0)/rho_max ~ 0.0275（预期趋势，容差 20%）",
                   "Mott 物理错", 0.0275, by_u[4.0]["ratio"], tol=0.0055)
    registry.register_manual(
        "7 rho(0)/rho_max 随 U 单调下降（0->8）", "Mott 物理错",
        "ratio(0) > ratio(2) > ratio(4) > ratio(6) > ratio(8)",
        " -> ".join(f"{by_u[u]['ratio']:.4f}" for u in u_list),
        all(by_u[u_list[i]]["ratio"] > by_u[u_list[i + 1]]["ratio"] for i in range(4)))

    if make_figure:
        _figure_mott(omega_grid, curves, table)
    out = {"table": table}
    save_json("item7_mott.json", out)
    return out


def _figure_mott(omega_grid, curves, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(curves)))
    offsets = np.arange(len(curves))[::-1] * 2.6
    for (u_val, rho), color, off in zip(curves, colors, offsets):
        ratio = [r["ratio"] for r in table if r["U"] == u_val][0]
        ax1.plot(omega_grid, rho + off, color=color, lw=1.3,
                 label=f"U={u_val:g}  ($\\rho(0)/\\rho_{{\\max}}$={ratio:.4f})")
    ax1.set_xlabel(r"$\omega-\mu$")
    ax1.set_ylabel(r"$\rho(\omega-\mu)$ (stacked, offset for clarity)")
    ax1.set_title(f"Mott transition, N=8 half filling, $\\eta$=0.11 "
                  "(curves offset vertically)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.set_xlim(-8, 8)
    us = [r["U"] for r in table]
    ratios = [r["ratio"] for r in table]
    refs = [r["lecture_ref"] for r in table]
    ax2.semilogy(us, ratios, "o-", color="tab:red", label="this work")
    ax2.semilogy(us, refs, "s--", color="gray", ms=5, label="lecture reference")
    ax2.set_xlabel("U")
    ax2.set_ylabel(r"$\rho(0)/\rho_{\max}$")
    ax2.set_title("DOS suppression at the Fermi level")
    ax2.legend()
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, "fig_mott.png"), dpi=300)
    plt.close(fig)


# ===================================================================== #
# 实验 8：Krylov 维度收敛性
# ===================================================================== #
def run_item8(params: HubbardParameters, registry: CheckRegistry,
              make_figure: bool = True) -> dict:
    basis = FermionBasis(params.N, params.n_up, params.n_down)
    model = HubbardModel(basis, params.t, params.U)
    e0, gs_vec, _ = get_ground_state(params)

    # (a) 最低 Ritz 值随 L（与条目 2 相同的种子化随机起点）
    rng = np.random.default_rng(SEED)
    start = rng.standard_normal(basis.dim)
    start /= np.linalg.norm(start)
    res60 = LanczosEngine(model.apply, basis.dim, max_steps=60).run(start)
    ritz_table = []
    for n_l in range(1, 61):
        theta = float(np.linalg.eigvalsh(res60.tridiagonal_matrix()[:n_l, :n_l])[0])
        ritz_table.append({"L": n_l, "theta": theta, "error": theta - e0})
    err60 = ritz_table[-1]["error"]
    registry.check("8 最低 Ritz 值 L=60 时 |theta - E0| <= 1e-12（能量收敛极快）",
                   "收敛判据错", 0.0, abs(err60), tol=1e-12)

    # (b) 谱形收敛：复用条目 4 的 300 步缓存，把连分数截断到 L 层
    calc = SpectralFunctionCalculator(params, gs_vec, e0, n_lanczos_steps=300)
    omega_grid = np.linspace(-8.0, 8.0, 401)
    ref = calc.total_dos(omega_grid)["rho"]  # L=300 参考曲线
    spec_devs = []
    for n_l in (5, 10, 15, 20, 25, 30, 40, 50, 60, 100, 200):
        rho_l = calc.total_dos(omega_grid, n_steps=n_l)["rho"]
        spec_devs.append({"L": n_l, "max_abs_dev": float(np.abs(rho_l - ref).max())})
    registry.register_manual(
        "8 谱形收敛远慢于能量（B8）",
        "用能量收敛判断谱收敛",
        f"能量 L=60 误差 {abs(err60):.1e}；谱形 L=60 偏差 {spec_devs[-4]['max_abs_dev']:.1e}",
        f"谱形偏差序列 L=5..200: " + ", ".join(f"{d['L']}:{d['max_abs_dev']:.1e}" for d in spec_devs),
        bool(spec_devs[-4]["max_abs_dev"] > 1e-3))  # L=60 的谱形仍差 >1e-3

    if make_figure:
        _figure_convergence(omega_grid, calc, ritz_table, spec_devs, e0)
    out = {"ritz_table": ritz_table, "spectral_deviation": spec_devs,
           "conclusion": (
               "能量是变分量：40 步到 1e-7、60 步到机器精度；谱形需要所有极点（含权重"
               "很小的）都正确，L=60 时总谱偏差仍 ~1e-3，L~200 才与 L=300 一致到 ~1e-4。"
               "收敛判据必须针对真正要算的量（B8）。")}
    save_json("item8_convergence.json", out)
    return out


def _figure_convergence(omega_grid, calc, ritz_table, spec_devs, e0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 4.6))
    gs_grid = fig.add_gridspec(1, 3, width_ratios=[1, 1.2, 1])
    ax1 = fig.add_subplot(gs_grid[0, 0])
    ell = [r["L"] for r in ritz_table]
    ax1.semilogy(ell, np.abs([r["error"] for r in ritz_table]) + 1e-18, lw=1.4)
    ax1.axhline(1e-14, color="gray", ls="--", lw=1)
    ax1.set_xlabel("Lanczos steps L")
    ax1.set_ylabel(r"$|\theta_{\min}(L)-E_0|$")
    ax1.set_title("ground-state energy converges fast")
    ax2 = fig.add_subplot(gs_grid[0, 1])
    for i, n_l in enumerate((5, 10, 20, 40, 60)):
        rho_l = calc.total_dos(omega_grid, n_steps=n_l)["rho"]
        ax2.plot(omega_grid, rho_l + (4 - i) * 2.6, lw=1.2, label=f"L={n_l}")
    ax2.set_xlabel(r"$\omega-\mu$")
    ax2.set_ylabel(r"$\rho(\omega-\mu)$ (stacked)")
    ax2.set_title("spectral shape converges slowly (U=4)")
    ax2.set_ylim(-1.0, 16.5)
    ax2.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.01, 0.99))
    ax3 = fig.add_subplot(gs_grid[0, 2])
    ax3.semilogy([d["L"] for d in spec_devs], [max(d["max_abs_dev"], 1e-18) for d in spec_devs],
                 "o-", ms=4, lw=1.2)
    ax3.set_xlabel("Lanczos steps L")
    ax3.set_ylabel(r"$\max_\omega|\rho_L-\rho_{300}|$")
    ax3.set_title("spectral deviation vs L (ref L=300)")
    fig.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, "fig_convergence.png"), dpi=300)
    plt.close(fig)
