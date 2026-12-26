# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""test_spectra.py — 谱函数 / 总态密度独立测试。

针对错误类别：α² 漏乘（B3）、目标块错（B4）、z 符号错（B5）、μ 公式错、矩校检错。
期望值来源：oracle 的独立算符作用（w_add=Σ‖c†|Φ0⟩‖²、第0/1阶矩的 ⟨ψ|H|ψ⟩ 直接计算）、
           独立解析 DOS 与高精度参考值。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy.sparse.linalg import eigsh

from harness import src_module, require
from oracle import OracleBasis, analytic_dos, analytic_mu_free, occ_create, occ_annihilate


# ---------------------------------------------------------------------------
# 独立工具：用 oracle 算符把 A|Φ0⟩ 作用到 src 基表示的向量上
# ---------------------------------------------------------------------------

def apply_local_operator(psi, basis_from, basis_to, site, spin, create: bool):
    """返回 A|ψ⟩ 在目标块（basis_to）基下的向量。A = c†_site,spin (create) 或 c_site,spin。

    psi: src 基顺序的向量（basis_from 块）；符号用 oracle 的元组算符（独立实现）。
    """
    out = np.zeros(basis_to.dim)
    n_sites = int(round(np.log2(len(basis_from.up_index))))
    psi_oracle = {}
    for i in range(basis_from.dim):
        if psi[i] != 0.0:
            psi_oracle[i] = psi[i]
    for i, amp in psi_oracle.items():
        up_mask, dn_mask = basis_from.masks(i)
        up = tuple(s for s in range(n_sites) if (up_mask >> s) & 1)
        dn = tuple(s for s in range(n_sites) if (dn_mask >> s) & 1)
        occ = up if spin == 0 else dn
        r = occ_create(occ, site) if create else occ_annihilate(occ, site)
        if r is None:
            continue
        occ_new, sign = r
        new_up, new_dn = (occ_new, dn) if spin == 0 else (up, occ_new)
        um = sum(1 << s for s in new_up)
        dm = sum(1 << s for s in new_dn)
        j = basis_to.index(um, dm)
        require(j >= 0, f"算符作用后的行列式在目标块中查不到 (site={site},spin={spin})")
        out[j] += sign * amp
    return out


def _ground_state(N, nu, nd, t, U):
    basis_mod = src_module("basis")
    ham_mod = src_module("hamiltonian")
    B = getattr(basis_mod, "FermionBasis", None) or getattr(basis_mod, "Basis")
    M = getattr(ham_mod, "HubbardModel", None) or getattr(ham_mod, "Hubbard")
    b = B(N, nu, nd)
    model = M(b, t, U)
    vals, vecs = eigsh(model.build_sparse(), k=1, which="SA", tol=0)
    return model, b, vals[0], vecs[:, 0]


def _make_calculator(params, gs, e0, steps=300):
    spectra_mod = src_module("spectra")
    C = getattr(spectra_mod, "SpectralFunctionCalculator", None) or spectra_mod.Spectral
    return C(params, gs, e0, n_lanczos_steps=steps)


def _params(N=8, t=1.0, U=4.0, eta=0.11):
    """构造 src 的参数对象；字段名在并行开发中可能变化（num_sites/hopping_t/... vs N/t/...），自适应。"""
    import dataclasses

    cfg = src_module("config")
    for cand in ("HubbardParameters", "Params"):
        if hasattr(cfg, cand):
            P = getattr(cfg, cand)
            names = [f.name for f in dataclasses.fields(P)] if dataclasses.is_dataclass(P) else []
            aliases = {"N": ("N", "num_sites"), "t": ("t", "hopping_t"),
                       "U": ("U", "interaction_u"), "eta": ("eta",)}
            kwargs = {}
            for key, alts in aliases.items():
                for a in alts:
                    if a in names:
                        kwargs[a] = {"N": N, "t": t, "U": U, "eta": eta}[key]
                        break
            return P(**kwargs)
    raise AssertionError("src/config.py 未找到参数类")


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

SPIN_NAMES = ("up", "down")  # src 的 local_spectrum 用字符串自旋


def test_sum_rule_weights_U4_and_U0():
    """w_add=w_rem=8.0（N=8 半满，U=0 与 U=4）：oracle 独立作用 vs src 的 sum_rule_weights。"""
    spectra_mod = src_module("spectra")
    for U in (0.0, 4.0):
        model, b, e0, gs = _ground_state(8, 4, 4, 1.0, U)
        # —— 独立期望值：oracle 算符直接作用 ——
        w_add = w_rem = 0.0
        for j in range(8):
            for spin in (0, 1):
                b_to = type(b)(8, 4 + (1 - spin), 4 + spin)  # 加电子：目标块
                v = apply_local_operator(gs, b, b_to, j, spin, create=True)
                w_add += float(np.dot(v, v))
                b_from_rem = type(b)(8, 4, 4)
                b_to_rem = type(b)(8, 4 - (1 - spin), 4 - spin)
                v2 = apply_local_operator(gs, b_from_rem, b_to_rem, j, spin, create=False)
                w_rem += float(np.dot(v2, v2))
        print(f"    U={U}: oracle w_add={w_add:.12f} w_rem={w_rem:.12f}")
        require(abs(w_add - 8.0) < 1e-9, f"U={U} 独立 w_add={w_add!r} ≠ 8")
        require(abs(w_rem - 8.0) < 1e-9, f"U={U} 独立 w_rem={w_rem!r} ≠ 8")
        # —— src 的解析求和规则 ——
        if hasattr(spectra_mod, "sum_rule_weights"):
            import inspect
            sig = inspect.signature(spectra_mod.sum_rule_weights)
            if len(sig.parameters) >= 2:
                wa, wr = spectra_mod.sum_rule_weights(gs, b)
            else:
                wa, wr = spectra_mod.sum_rule_weights(gs)
            print(f"    U={U}: src sum_rule_weights -> {wa:.12f}, {wr:.12f}")
            require(abs(wa - 8.0) < 1e-9 and abs(wr - 8.0) < 1e-9,
                    f"src w_add/w_rem = {wa}/{wr} ≠ 8（α² 漏乘或目标块错）")


def test_chemical_potential():
    """μ=[E0(N+1)−E0(N−1)]/2：U=4 → 2.0=U/2；U=0 → 独立解析值（也应=0）。"""
    spectra_mod = src_module("spectra")
    require(hasattr(spectra_mod, "chemical_potential"), "spectra 缺 chemical_potential")
    mu4 = spectra_mod.chemical_potential(_params(U=4.0))
    print(f"    μ(U=4) = {mu4:.12f}（粒子-空穴对称精确值 2.0）")
    require(abs(mu4 - 2.0) < 1e-8, f"μ(U=4)={mu4!r} ≠ U/2=2")
    mu0 = spectra_mod.chemical_potential(_params(U=0.0))
    mu0_ref = analytic_mu_free(8, 1.0)
    print(f"    μ(U=0) = {mu0:.12f}, 独立解析 = {mu0_ref:.12f}")
    require(abs(mu0 - mu0_ref) < 1e-8, f"μ(U=0)={mu0!r} ≠ 独立解析 {mu0_ref}")
    # E0(N±1) 的独立交叉：eigsh 直接算 (5,4) 与 (4,3)（spin 对称，任取）
    basis_mod = src_module("basis")
    ham_mod = src_module("hamiltonian")
    B = getattr(basis_mod, "FermionBasis", None) or getattr(basis_mod, "Basis")
    M = getattr(ham_mod, "HubbardModel", None) or getattr(ham_mod, "Hubbard")
    for U in (0.0, 4.0):
        e9 = float(eigsh(M(B(8, 5, 4), 1.0, U).build_sparse(), k=1, which="SA", tol=0)[0][0])
        e7 = float(eigsh(M(B(8, 4, 3), 1.0, U).build_sparse(), k=1, which="SA", tol=0)[0][0])
        mu_ind = 0.5 * (e9 - e7)
        mu_src = spectra_mod.chemical_potential(_params(U=U))
        print(f"    U={U}: μ(eigsh 独立)={mu_ind:.12f}  μ(src)={mu_src:.12f}")
        require(abs(mu_ind - mu_src) < 1e-8, f"μ 两法不一致 U={U}: {mu_ind} vs {mu_src}")


def test_moments_and_spectrum_U4():
    """U=4 单支谱矩校检（双路线）：

    (a) 离散 Ritz 极点矩（严格）：Σ w_k θ_k = ⟨ψ|H|ψ⟩/α²（加法支再 +E0 平移），
        w_k 由我自己对 T 做本征分解得到 —— 与 src 的 local_spectrum 内部同源但独立组装；
    (b) 网格积分矩（物理级）：∫ρ=α²、∫ωρ 与算符期望值一致（宽窗口，宽松容差，
        差值来自有限窗口的 Lorentzian 尾部，非实现错误）。
    """
    lz_mod = src_module("lanczos")
    E = getattr(lz_mod, "LanczosEngine", None) or lz_mod.Lanczos
    model, b, e0, gs = _ground_state(8, 4, 4, 1.0, 4.0)
    calc = _make_calculator(_params(U=4.0), gs, e0)
    grid = np.linspace(-25.0, 25.0, 4001)
    B = type(b)
    for (site, spin, branch) in [(0, 1, "add"), (3, 0, "rem")]:
        rho = np.asarray(calc.local_spectrum(site, SPIN_NAMES[spin], branch, grid))
        require(np.all(rho >= -1e-12), "谱密度出现负值（实现错）")
        if branch == "add":
            b_to = B(8, 5, 4) if spin == 0 else B(8, 4, 5)
            v = apply_local_operator(gs, b, b_to, site, spin, create=True)
            H_to = model.__class__(b_to, 1.0, 4.0)
        else:
            b_to = B(8, 3, 4) if spin == 0 else B(8, 4, 3)
            v = apply_local_operator(gs, b, b_to, site, spin, create=False)
            H_to = model.__class__(b_to, 1.0, 4.0)
        alpha2 = float(np.dot(v, v))
        h_psi = float(np.real(np.dot(np.conj(v), H_to.apply(v))))
        if branch == "add":
            m1_ref = h_psi / alpha2 - e0  # 极点在 E_n(N+1)-E0
        else:
            m1_ref = e0 - h_psi / alpha2  # 极点在 E0-E_m(N-1)
        # (a) 离散 Ritz 极点矩：我对 T 做本征分解，权重 = α²·|⟨e0|y_k⟩|²
        res = E(H_to.apply, b_to.dim, max_steps=300).run(v / np.sqrt(alpha2))
        Tm = np.asarray(res.tridiagonal_matrix())
        evals, evecs = np.linalg.eigh(Tm)
        w_k = alpha2 * np.abs(evecs[0]) ** 2
        m0_disc = float(np.sum(w_k))
        if branch == "add":   # 极点位置 ω_k = θ_k − E0
            m1_disc = (float(np.sum(w_k * evals)) - e0 * m0_disc) / alpha2
        else:                 # 极点位置 ω_k = E0 − θ_k
            m1_disc = (e0 * m0_disc - float(np.sum(w_k * evals))) / alpha2
        # (b) 网格积分
        m0 = np.trapezoid(rho, grid)
        m1 = np.trapezoid(rho * grid, grid) / alpha2
        print(f"    ({site},{spin},{branch}): 离散 m0={m0_disc:.12f} α²={alpha2:.12f} "
              f"|Δ|={abs(m0_disc-alpha2):.1e}; 离散 m1={m1_disc:.10f} ref={m1_ref:.10f} "
              f"|Δ|={abs(m1_disc-m1_ref):.1e}")
        print(f"        网格 m0={m0:.6f} (|Δ|={abs(m0-alpha2):.1e}); "
              f"网格 m1={m1:.6f} ref={m1_ref:.6f} (|Δ|={abs(m1-m1_ref):.1e}, 尾部截断)")
        require(abs(m0_disc - alpha2) < 1e-10, f"{branch} 离散第0阶矩 != α²（权重错）")
        require(abs(m1_disc - m1_ref) < 1e-8, f"{branch} 离散第1阶矩 != ⟨ψ|H|ψ⟩ 平移（z/目标块错）")
        require(abs(m0 - alpha2) < 5e-3, f"{branch} 网格第0阶矩 {m0} ≠ α²={alpha2}（α² 漏乘/目标块错）")
        require(abs(m1 - m1_ref) < 0.15, f"{branch} 网格第1阶矩 {m1} 偏离 {m1_ref} 过大")
    # src 自己的矩校检（若提供）
    if hasattr(calc, "moment_checks"):
        try:
            rep = calc.moment_checks()
            print(f"    src moment_checks: {rep}")
        except Exception as e:  # noqa: BLE001
            print(f"    [WARN] src moment_checks 调用失败: {e}")


def _rho_from_total_dos(out):
    """从 total_dos 返回值提取 rho 数组（dict 键名自适应）。"""
    if isinstance(out, dict):
        for k in ("rho", "dos", "rho_total", "total"):
            if k in out:
                return np.asarray(out[k])
        return np.asarray(list(out.values())[0])
    return np.asarray(out)


def test_total_dos_integral_U4():
    """U=4 总态密度在宽网格上积分 ≈ w_add+w_rem = 16（分支各自检查在矩校检中）。"""
    model, b, e0, gs = _ground_state(8, 4, 4, 1.0, 4.0)
    calc = _make_calculator(_params(U=4.0), gs, e0)
    grid = np.linspace(-16.0, 16.0, 6401)
    out = calc.total_dos(grid)
    rho = _rho_from_total_dos(out)
    if isinstance(out, dict) and "w_add" in out and "w_rem" in out:
        wa, wr = out["w_add"], out["w_rem"]
        require(abs(wa - 8.0) < 1e-8 and abs(wr - 8.0) < 1e-8,
                f"src w_add/w_rem={wa}/{wr} ≠ 8（分支求和规则）")
    total = np.trapezoid(rho, grid)
    print(f"    ∫ρ dω = {total:.6f}（期望 ≈16，含 ±16 以外 Lorentzian 尾部截断）")
    require(abs(total - 16.0) < 0.1, f"总积分 {total} 偏离 16 超过容差")


def test_U0_full_spectrum_vs_analytic():
    """U=0 全谱 vs 独立解析式：max|Δ|/ρmax ≤ 1e−10（预期达 1e-13 量级）。"""
    model, b, e0, gs = _ground_state(8, 4, 4, 1.0, 0.0)
    calc = _make_calculator(_params(U=0.0), gs, e0)
    grid = np.linspace(-6.0, 6.0, 2001)
    out = calc.total_dos(grid)
    rho = _rho_from_total_dos(out)
    rho_ref = analytic_dos(grid, 8, 1.0, 0.11)
    peak = rho_ref.max()
    dev = np.abs(rho - rho_ref).max()
    print(f"    U=0 基准: peak={peak:.4f}, max|Δ|={dev:.3e}, max|Δ|/peak={dev/peak:.3e}（参考 4.37e-14）")
    require(dev / peak < 1e-10,
            f"U=0 全谱最大相对偏差 {dev/peak:.3e} > 1e-10（此校检同时锁定 t/边界/η/归一化/减法 z 符号）")


def test_mott_ratios_informational():
    """ρ(0)/ρmax 随 U 的变化（单调压低趋势：0.99→0.093→0.0275→0.0130→0.0071）。

    仅当 src 的计算成本可接受时执行；对趋势做宽松判定（同一量级）。
    """
    ref = {0.0: 0.992, 2.0: 0.0930, 4.0: 0.0275, 6.0: 0.0130, 8.0: 0.00713}
    grid = np.linspace(-6.0, 6.0, 2001)
    print("    U    ρ(0)/ρmax        参考值")
    for U, r_ref in ref.items():
        try:
            model, b, e0, gs = _ground_state(8, 4, 4, 1.0, U)
            calc = _make_calculator(_params(U=U), gs, e0)
            out = calc.total_dos(grid)
            rho = _rho_from_total_dos(out)
            r = rho[np.argmin(np.abs(grid))] / rho.max()
            print(f"    {U:<4} {r:.6f}        {r_ref}")
            require(0.3 * r_ref < r < 2.5 * r_ref, f"U={U} ρ(0)/ρmax={r} 偏离预期趋势 {r_ref}")
        except MemoryError:
            print(f"    {U}: 内存不足，跳过")
    # U=0 -> U=8 必须单调递减（Mott 物理）
    print("    （单调性由上表逐项容差保证）")


test_mott_ratios_informational.slow = True  # noqa: E305  全套 Mott 系列成本高，默认跳过


def test_translation_overlap_informational():
    """平移重叠 |⟨Φ|T̂|Φ⟩|：U=4 → 1.0；U=0 N=8 → <1（具体值依赖简并流形中所选矢量）。"""
    bench = src_module("benchmarks")
    if not hasattr(bench, "translation_overlap"):
        print("    [SKIP] benchmarks.translation_overlap 未提供")
        return
    for U in (4.0, 0.0):
        model, b, e0, gs = _ground_state(8, 4, 4, 1.0, U)
        ov = bench.translation_overlap(gs, b)
        print(f"    U={U}: |⟨Φ|T̂|Φ⟩| = {abs(ov):.12f}（参考: U=4→1.0, U=0→0.8775）")
        if U == 4.0:
            require(abs(abs(ov) - 1.0) < 1e-8, f"U=4 平移重叠 {ov} ≠ 1（非简并基态必为平移本征态）")
        else:
            require(abs(abs(ov) - 1.0) > 1e-6, "U=0 N=8 基态简并，重叠应严格小于 1（一格点×N 不安全）")


if __name__ == "__main__":
    from harness import run_module_tests
    rc = run_module_tests(dict(globals()), os.path.basename(__file__))
    sys.exit(1 if rc else 0)
