# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""test_adversarial.py — 对抗测试（故意注入缺陷以验证校验有效性）。

对 8 类故意破坏，验证「对应校检必须失败（记录失败值）、改回后必须恢复」：
  1) 翻转某条跳跃项符号      -> 厄米性校检（单方向翻转）/ 独立对拍 + E0 校检（含 h.c. 翻转）
  2) 漏掉 h.c.               -> 厄米性校检 + 独立对拍 + E0
  3) 去掉 U 项               -> 独立对拍 + E0（注意 U=0 基准抓不到它——文档化）
  4) 加↓电子目标块错写成 (N↑+1,N↓) -> 结构性 mask 校检 + 0/1 阶矩校检
  5) 连分数正向递归           -> 直接求解对比（偏差 O(0.1-1)）
  6) 连分数丢最深层 a_M       -> 8×8 T 求逆对比（预期偏差 ~3.5e-1）
  7) 漏乘 α²                 -> 第 0 阶矩求和规则（∫ρ = α²）
  8) 减法谱 z 符号错 (+ω)     -> U=0 全谱解析基准（求和规则抓不到——文档化）

破坏对象优先使用 src 的可注入接口（*_WRONG 教学函数等）；否则在测试内基于 src 的
真实组件（build_sparse / Lanczos / 连分数）构造受损对象——破坏的位置用 oracle 的物理
定义独立定位，不依赖 src 的内部实现。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, spsolve

from harness import src_module, require
from oracle import (OracleBasis, analytic_dos, det_apply_hop, det_doublons,
                    sparse_hamiltonian_oracle)

RESULTS = []  # (编号, 破坏描述, 失败校检, 失败值, 恢复后)


def _record(no, desc, check, fail_value, restored="PASS"):
    RESULTS.append((no, desc, check, fail_value, restored))
    print(f"    [{no}] {desc}\n        校检 [{check}] 失败值 = {fail_value}；恢复后 = {restored}")


def _src_classes():
    basis_mod = src_module("basis")
    ham_mod = src_module("hamiltonian")
    B = getattr(basis_mod, "FermionBasis", None) or getattr(basis_mod, "Basis")
    M = getattr(ham_mod, "HubbardModel", None) or getattr(ham_mod, "Hubbard")
    return B, M


def _n8_model(U=4.0, defect=None):
    B, M = _src_classes()
    b = B(8, 4, 4)
    try:
        return M(b, 1.0, U, defect=defect), b
    except TypeError:  # 无 defect 注入接口时走默认
        return M(b, 1.0, U), b


def _has_defect_injection():
    B, M = _src_classes()
    return "defect" in M.__init__.__code__.co_varnames


# --------- 通用校检（与 test_hamiltonian/test_spectra 同口径）---------

def chk_herm(H):
    return abs(H - H.getH()).max()


def chk_match(H, H_ref):
    return abs(H - H_ref).max() if H.shape == H_ref.shape else np.inf


def chk_e0(H, ref=-4.60352629998919, tol=1e-8):
    e0 = float(eigsh(H, k=1, which="SA", tol=0)[0][0])
    return abs(e0 - ref), e0


# ---------------------------------------------------------------------------
# 破坏 1：翻转一条跳跃项符号
# ---------------------------------------------------------------------------

def test_adv1_flip_hopping_sign():
    model, b = _n8_model()
    H_ref = sparse_hamiltonian_oracle(8, 1.0, 4.0, 4, 4)
    # --- 变体 A：只翻转一条矩阵元（单向）-> 厄米性必须失败（外科式破坏 src 的 H） ---
    H = sp.lil_matrix(model.build_sparse())
    ob = OracleBasis(8, 4, 4)
    found = None
    for det in ob.dets:
        res = det_apply_hop(det, site_from=0, site_to=1, spin=0)
        if res is not None:
            new_det, sign = res
            um, dm = ob.to_masks(det)
            um2, dm2 = ob.to_masks(new_det)
            i, j = b.index(um, dm), b.index(um2, dm2)
            require(abs(H[j, i] - (-sign)) < 1e-12, "定位失败：src 的该矩阵元 != -t*sign")
            found = (i, j)
            break
    require(found is not None, "oracle 未找到可用跳跃矩阵元")
    i, j = found
    H[j, i] = -H[j, i]
    v = chk_herm(H.tocsr())
    require(v > 1e-6, f"破坏1A 后厄米校检未失败（‖H-H†‖={v}）——校检无判别力！")
    _record("1A", f"翻转单条跳跃元 H[{j},{i}] 符号（键 0→1, ↑）",
            "厄米性 ‖H−H†‖∞", f"{v:.3f} (阈值1e-13)")
    H[j, i] = -H[j, i]  # 恢复
    v = chk_herm(H.tocsr())
    require(v < 1e-13, "恢复后厄米校检仍失败")
    # --- 变体 B：整条跳跃项（含 h.c.）符号翻转，保持厄米 -> 必须被对拍 + E0 抓住 ---
    if _has_defect_injection():
        model_bad, _ = _n8_model(defect="flip_boundary_sign")
        desc = "src defect='flip_boundary_sign'（边界键两方向符号翻转，仍厄米）"
    else:  # 后备：外科式翻转一个键的两方向
        H2 = sp.lil_matrix(model.build_sparse())
        pairs = []
        for det in ob.dets:
            res = det_apply_hop(det, site_from=0, site_to=1, spin=0)
            if res is not None:
                new_det, _ = res
                um, dm = ob.to_masks(det)
                um2, dm2 = ob.to_masks(new_det)
                pairs.append((b.index(um2, dm2), b.index(um, dm)))
        for (jj, ii) in pairs:
            H2[jj, ii] = -H2[jj, ii]
            H2[ii, jj] = -H2[ii, jj]
        model_bad = None
        Hd = H2.tocsr()
        desc = f"外科式翻转键 0→1 ↑ 跳跃项 {len(pairs)} 对矩阵元（含 h.c.，保厄米）"
    if model_bad is not None:
        Hd = model_bad.build_sparse()
    vm = chk_match(Hd, H_ref)
    vh = chk_herm(Hd)
    ve0, e0 = chk_e0(Hd)
    require(vm > 1e-6 and ve0 > 1e-6,
            f"破坏1B 后对拍/E0 校检未失败（match={vm}, ΔE0={ve0}）——校检无判别力！")
    _record("1B", desc, "独立对拍 / E0 参考值",
            f"max|ΔH|={vm:.2f}, ‖H−H†‖={vh:.1e}(仍厄米), E0={e0:.10f} (Δ={ve0:.1e})")
    vm = chk_match(model.build_sparse(), H_ref)
    ve0, _ = chk_e0(model.build_sparse())
    require(vm < 1e-12 and ve0 < 1e-10, "恢复后对拍/E0 校检仍失败")


# ---------------------------------------------------------------------------
# 破坏 2：漏掉 h.c.（键 0-1 ↑ 只留一个方向）
# ---------------------------------------------------------------------------

def test_adv2_drop_hc():
    model, b = _n8_model()
    H_ref = sparse_hamiltonian_oracle(8, 1.0, 4.0, 4, 4)
    if _has_defect_injection():
        model_bad, _ = _n8_model(defect="drop_hc")
        Hd = model_bad.build_sparse()
        desc = "src defect='drop_hc'（每个键只留一个方向）"
    else:
        H = sp.lil_matrix(model.build_sparse())
        ob = OracleBasis(8, 4, 4)
        pairs = []
        for det in ob.dets:
            res = det_apply_hop(det, site_from=0, site_to=1, spin=0)
            if res is not None:
                new_det, _ = res
                um, dm = ob.to_masks(det)
                um2, dm2 = ob.to_masks(new_det)
                pairs.append((b.index(um2, dm2), b.index(um, dm)))
        require(len(pairs) > 100, "定位到的方向矩阵元过少")
        for (jj, ii) in pairs:
            H[jj, ii] = 0.0
        Hd = H.tocsr()
        desc = f"外科式清零键 0→1 ↑ 方向全部 {len(pairs)} 个矩阵元（漏 h.c.）"
    v = chk_herm(Hd)
    vm = chk_match(Hd, H_ref)
    ve0, e0 = chk_e0(Hd)
    require(v > 1e-6 and vm > 1e-6 and ve0 > 1e-6, "破坏 2 后三条校检均未失败——无判别力！")
    _record("2", desc, "厄米性 / 独立对拍 / E0",
            f"‖H−H†‖={v:.2f}, max|ΔH|={vm:.2f}, E0={e0:.8f}")
    # 恢复：干净模型
    v = chk_herm(model.build_sparse())
    vm = chk_match(model.build_sparse(), H_ref)
    require(v < 1e-13 and vm < 1e-12, "恢复后厄米/对拍校检仍失败")


# ---------------------------------------------------------------------------
# 破坏 3：去掉 U 项
# ---------------------------------------------------------------------------

def test_adv3_remove_U():
    model, b = _n8_model()
    H_ref = sparse_hamiltonian_oracle(8, 1.0, 4.0, 4, 4)
    if _has_defect_injection():
        model_bad, _ = _n8_model(defect="drop_u")
        Hd = model_bad.build_sparse()
        desc = "src defect='drop_u'（去掉 U 项）"
    else:
        H = model.build_sparse().tolil()
        for i in range(b.dim):
            um, dm = b.masks(i)
            d = bin(um & dm).count("1")
            if d:
                H[i, i] = H[i, i] - 4.0 * d
        Hd = H.tocsr()
        desc = "外科式对角减 U·双占数"
    vm = chk_match(Hd, H_ref)
    ve0, e0 = chk_e0(Hd)
    require(vm > 1.0 and ve0 > 1e-3, "破坏 3 后对拍/E0 未失败——无判别力！")
    _record("3", desc, "独立对拍 / E0 参考值",
            f"max|ΔH|={vm:.2f}, E0={e0:.10f} (参考 -4.6035263000)")
    # 说明：U=0 解析基准抓不到这一条（U=0 时该错误不改变 H）——由对拍/E0 抓
    vm = chk_match(model.build_sparse(), H_ref)
    require(vm < 1e-12, "恢复后对拍仍失败")


# ---------------------------------------------------------------------------
# 破坏 4：加↓电子目标块错写成 (N↑+1, N↓)
# ---------------------------------------------------------------------------

def test_adv4_wrong_target_block():
    B, M = _src_classes()
    b44 = B(8, 4, 4)
    model, b = _n8_model()
    _, vecs = eigsh(model.build_sparse(), k=1, which="SA", tol=0)
    gs = vecs[:, 0]
    b_to_ok = B(8, 4, 5)     # 正确：加 ↓ -> (4,5)
    b_to_bad = B(8, 5, 4)    # 错误：加 ↑ 块

    from oracle import occ_create

    def build_start(basis_to, wrong_spin_semantics=False):
        """c†_{0↓}|Φ0>（wrong_spin_semantics=True 时错实现为加 ↑）。"""
        out = np.zeros(basis_to.dim)
        for i in np.nonzero(gs)[0]:
            um, dm = b44.masks(i)
            up = tuple(s for s in range(8) if (um >> s) & 1)
            dn = tuple(s for s in range(8) if (dm >> s) & 1)
            if wrong_spin_semantics:
                if 0 in up:
                    continue
                occ_new, sgn = occ_create(up, 0)
                new_up, new_dn = occ_new, dn
            else:
                if 0 in dn:
                    continue
                occ_new, sgn = occ_create(dn, 0)
                new_up, new_dn = up, occ_new
            out[basis_to.index(sum(1 << s for s in new_up),
                                sum(1 << s for s in new_dn))] += sgn * gs[i]
        return out

    # 正确构造：c†_{0↓}|Φ0> 在 (4,5) 块 -> 结构校检通过
    v_ok = build_start(b_to_ok, False)
    ok_all = all(bin(b_to_ok.masks(i)[1]).count("1") == 5
                 and bin(b_to_ok.masks(i)[0]).count("1") == 4
                 for i in np.nonzero(v_ok)[0])
    require(ok_all, "正确构造的起点向量未通过结构性校检（测试自身有误）")
    alpha2_ok = float(np.dot(v_ok, v_ok))
    # α² 独立参考 = 1 - <n_{0,down}>
    n_occ = sum(abs(gs[i]) ** 2 for i in range(b44.dim) if (b44.masks(i)[1] >> 0) & 1)
    require(abs(alpha2_ok - (1.0 - n_occ)) < 1e-9, "α² 与独立参考 1-<n> 不一致（测试自身有误）")

    # 受损 A（语义互换：加↓实现成加↑，放入 (5,4)）——对单重态基态，α²/矩等数值校检
    # 恰好测不出差别（这正是 B4 陷阱的要点）；结构性 mask 校检必须失败。
    v_bad_sem = build_start(b_to_bad, True)
    bad_all = all(bin(b_to_bad.masks(i)[1]).count("1") == 5
                  for i in np.nonzero(v_bad_sem)[0])
    require(not bad_all, "结构性校检未抓住语义互换（校检无判别力）")
    n_fail = sum(1 for i in np.nonzero(v_bad_sem)[0]
                 if bin(b_to_bad.masks(i)[1]).count("1") != 5)
    _record("4A", "加↓电子错实现为加↑（目标块 (N↑+1,N↓)=(5,4)）",
            "结构性 mask 校检（目标块 down 占据数应=5）",
            f"{n_fail}/{len(np.nonzero(v_bad_sem)[0])} 个非零分量的 ↓ 占据数=4（应=5）")

    # 受损 B（正确算出 (4,5) 块的振幅，但索引到 (5,4) 块：负索引回绕污染）——数值校检必须失败
    v_bad_idx = np.zeros(b_to_bad.dim)
    for i in np.nonzero(gs)[0]:
        um, dm = b44.masks(i)
        if (dm >> 0) & 1:
            continue
        up = tuple(s for s in range(8) if (um >> s) & 1)
        dn = tuple(s for s in range(8) if (dm >> s) & 1)
        occ_new, sgn = occ_create(dn, 0)
        new_up, new_dn = up, occ_new
        j = b_to_bad.index(sum(1 << s for s in new_up), sum(1 << s for s in new_dn))
        v_bad_idx[j] += sgn * gs[i]   # up 为 4 位 -> up_index=-1 -> 负索引静默回绕
    alpha2_bad = float(np.dot(v_bad_idx, v_bad_idx))
    dev = abs(alpha2_bad - alpha2_ok)
    require(dev > 1e-9, f"0 阶矩校检未抓住错块索引（|Δα²|={dev}）——无判别力")
    _record("4B", "(4,5) 块振幅误索引到 (5,4) 块（负索引回绕）",
            "第0阶矩/求和规则（α²=‖c†|Φ0⟩‖²）",
            f"α²_bad={alpha2_bad:.6f} vs α²_ok={alpha2_ok:.6f} (|Δ|={dev:.1e})")
    # 恢复：正确块 + 正确索引 -> 结构校检与 α² 求和规则均通过
    _record("4R", "恢复（正确目标块 (4,5)、正确索引）", "结构校检 + α² 求和规则",
            f"α²={alpha2_ok:.6f} = 1-⟨n₀↓⟩ 通过", restored="PASS")


# ---------------------------------------------------------------------------
# 破坏 5 / 6：连分数正向递归 / 丢最深层 a_M
# ---------------------------------------------------------------------------

def _cf_setup(n_steps=60):
    """N=8 (4,4) U=4 块，从 e0 出发做 n_steps 步 Lanczos，返回 (gf_mod, model, b, a, beta)。"""
    gf_mod = src_module("green_function")
    lz_mod = src_module("lanczos")
    E = getattr(lz_mod, "LanczosEngine", None) or lz_mod.Lanczos
    model, b = _n8_model()
    e0 = np.zeros(b.dim)
    e0[0] = 1.0
    res = E(model.apply, b.dim, max_steps=n_steps).run(e0)
    return gf_mod, model, b, np.asarray(res.alphas), np.asarray(res.betas)


def _cf_forward_wrong(z, a, beta):
    g = 0.0 + 0.0j
    bb = np.append(beta, 0.0)
    for m in range(len(a)):
        g = 1.0 / (z - a[m] - bb[m] ** 2 * g)
    return g


def _cf_off_by_one_wrong(z, a, beta):
    M = len(a) - 1
    g = 0.0 + 0.0j
    for m in range(M - 1, -1, -1):
        g = 1.0 / (z - a[m] - beta[m] ** 2 * g)
    return g


def test_adv5_forward_recursion():
    gf_mod, model, b, a, beta = _cf_setup(n_steps=400)
    z = 5.0 + 0.11j
    A = sp.identity(b.dim, dtype=complex, format="csc") * z - model.build_sparse().astype(complex)
    x = spsolve(A, np.eye(b.dim, dtype=complex)[:, 0])
    g_dir = x[0]
    # 优先用 src 提供的错误示范函数
    if hasattr(gf_mod, "forward_recursion_WRONG"):
        g_bad = gf_mod.forward_recursion_WRONG(z, a, beta)
    else:
        g_bad = _cf_forward_wrong(z, a, beta)
    dev = abs(g_bad - g_dir)
    g_ok = gf_mod.continued_fraction_g00(z, a, beta)
    dev_ok = abs(g_ok - g_dir)
    require(dev > 1e-3, f"破坏 5 未被直接求解对比抓住（|Δ|={dev}）——无判别力")
    _record("5", "连分数正向递归（浅层->深层）", "与 spsolve 直接解 (z-H)x=e0 对比",
            f"|g_wrong-g_direct|={dev:.4f}（预期漂移 ~0.567）；正确反向递归(400步) |Δ|={dev_ok:.1e}")
    require(dev_ok < 1e-7, f"恢复（反向递归）后仍未通过直接求解对比（|Δ|={dev_ok:.1e}）")


def test_adv6_off_by_one():
    gf_mod, model, b, a, beta = _cf_setup()
    z = 5.0 + 0.11j
    # 8×8 截断：与 numpy 直接求逆的 [0,0] 元对比
    a8, b8 = a[:8], beta[:7]
    T8 = np.diag(a8) + np.diag(b8, 1) + np.diag(b8, -1)
    g_inv = np.linalg.inv(z * np.eye(8, dtype=complex) - T8)[0, 0]
    g_ok8 = gf_mod.continued_fraction_g00(z, a8, b8)
    if hasattr(gf_mod, "off_by_one_WRONG"):
        g_bad = gf_mod.off_by_one_WRONG(z, a8, b8)
    else:
        g_bad = _cf_off_by_one_wrong(z, a8, b8)
    dev = abs(g_bad - g_inv)
    dev_ok = abs(g_ok8 - g_inv)
    require(dev > 1e-2, f"破坏 6 未被抓到（|Δ|={dev}）——无判别力")
    _record("6", "反向递归丢最深层 a_M（g=0 且 range(M-1,-1,-1)）",
            "8×8 T 直接求逆 [0,0] 元对比",
            f"|g_wrong-T^-1_00|={dev:.3f}（预期偏差 ~3.5e-1）；正确实现 |Δ|={dev_ok:.1e}")
    require(dev_ok < 1e-12, "恢复后仍未通过 8×8 求逆对比")


# ---------------------------------------------------------------------------
# 破坏 7：漏乘 α²
# ---------------------------------------------------------------------------

def test_adv7_missing_alpha2():
    lz_mod = src_module("lanczos")
    gf_mod = src_module("green_function")
    B, M = _src_classes()
    E = getattr(lz_mod, "LanczosEngine", None) or lz_mod.Lanczos
    model, b = _n8_model()
    e0v, vecs = eigsh(model.build_sparse(), k=1, which="SA", tol=0)
    gs, e0 = vecs[:, 0], float(e0v[0])
    # 构造 c†_{0↓}|Φ0> 在 (4,5) 块
    b_to = B(8, 4, 5)
    psi = np.zeros(b_to.dim)
    from oracle import occ_create
    for i in np.nonzero(gs)[0]:
        um, dm = b.masks(i)
        if (dm >> 0) & 1:
            continue
        up = tuple(s for s in range(8) if (um >> s) & 1)
        dn = tuple(s for s in range(8) if (dm >> s) & 1)
        occ_new, sgn = occ_create(dn, 0)
        psi[b_to.index(sum(1 << s for s in up), sum(1 << s for s in occ_new))] += sgn * gs[i]
    alpha2 = float(np.dot(psi, psi))
    res = E(model.__class__(b_to, 1.0, 4.0).apply, b_to.dim, max_steps=200).run(psi / np.sqrt(alpha2))
    grid = np.linspace(-15.0, 25.0, 4001)
    rho_ok = np.zeros_like(grid)
    rho_bad = np.zeros_like(grid)
    for k, w in enumerate(grid):
        z = w + 0.11j + e0
        g = gf_mod.continued_fraction_g00(z, res.alphas, res.betas)
        rho_ok[k] = -(1.0 / np.pi) * np.imag(alpha2 * g)
        rho_bad[k] = -(1.0 / np.pi) * np.imag(g)  # 漏乘 α²
    m0_ok = np.trapezoid(rho_ok, grid)
    m0_bad = np.trapezoid(rho_bad, grid)
    print(f"    α²={alpha2:.6f}  ∫ρ_ok={m0_ok:.6f}  ∫ρ_bad={m0_bad:.6f}")
    require(abs(m0_ok - alpha2) < 5e-3, "正确实现未通过第 0 阶矩校检（测试自身问题）")
    require(abs(m0_bad - alpha2) > 1e-3, f"漏乘 α² 未被求和规则抓住（|Δ|={abs(m0_bad-alpha2)}）")
    _record("7", "谱函数漏乘 α²（只用归一化起点算 g00）",
            "第 0 阶矩求和规则 ∫ρ_jσ dω = α²",
            f"∫ρ_bad={m0_bad:.4f} vs α²={alpha2:.4f}（整条曲线差常数因子，谱形不变）")


# ---------------------------------------------------------------------------
# 破坏 8：减法谱 z 符号错（+ω 代替 −ω）
# ---------------------------------------------------------------------------

def _u0_branch_spectra(steps=300, grid=None):
    """U=0：对全部 16 支 (j,σ) 分别构造加/减法谱（用 src 的 Lanczos+连分数组件）。

    返回 (rho_add_sum, rho_rem_ok_sum, rho_rem_bad_sum)。对任意简并基态流形向量，
    Σ_{j,σ} 的总谱严格等于解析式（对 j 求和消去简并态依赖）。
    """
    lz_mod = src_module("lanczos")
    gf_mod = src_module("green_function")
    B, M = _src_classes()
    E = getattr(lz_mod, "LanczosEngine", None) or lz_mod.Lanczos
    b = B(8, 4, 4)
    model = M(b, 1.0, 0.0)
    e0v, vecs = eigsh(model.build_sparse(), k=1, which="SA", tol=0)
    gs, e0 = vecs[:, 0], float(e0v[0])
    if grid is None:
        grid = np.linspace(-6.0, 6.0, 1201)
    rho_add = np.zeros_like(grid)
    rho_rem_ok = np.zeros_like(grid)
    rho_rem_bad = np.zeros_like(grid)
    occ = []
    for i in range(b.dim):
        um, dm = b.masks(i)
        occ.append((tuple(s for s in range(8) if (um >> s) & 1),
                    tuple(s for s in range(8) if (dm >> s) & 1)))

    def branch_vector(site, spin, create):
        if create:
            bt = B(8, 4 + (1 - spin), 4 + spin)
        else:
            bt = B(8, 4 - (1 - spin), 4 - spin)
        out = np.zeros(bt.dim)
        for i in np.nonzero(gs)[0]:
            up, dn = occ[i]
            o = up if spin == 0 else dn
            from oracle import occ_create, occ_annihilate
            r = occ_create(o, site) if create else occ_annihilate(o, site)
            if r is None:
                continue
            o_new, sgn = r
            nu = o_new if spin == 0 else up
            nd = o_new if spin == 1 else dn
            out[bt.index(sum(1 << s for s in nu), sum(1 << s for s in nd))] += sgn * gs[i]
        return out, bt

    for site in range(8):
        for spin in (0, 1):
            for create in (True, False):
                psi, bt = branch_vector(site, spin, create)
                alpha2 = float(np.dot(psi, psi))
                res = E(M(bt, 1.0, 0.0).apply, bt.dim, max_steps=steps).run(psi / np.sqrt(alpha2))
                for k, w in enumerate(grid):
                    z = (w if create else -w) + 0.11j + e0
                    g = gf_mod.continued_fraction_g00(z, res.alphas, res.betas)
                    val = -(1.0 / np.pi) * np.imag(alpha2 * g)
                    if create:
                        rho_add[k] += val
                    else:
                        rho_rem_ok[k] += val
                        z_bad = w + 0.11j + e0  # 破坏：+ω 代替 -ω
                        g_bad = gf_mod.continued_fraction_g00(z_bad, res.alphas, res.betas)
                        rho_rem_bad[k] += -(1.0 / np.pi) * np.imag(alpha2 * g_bad)
    return rho_add, rho_rem_ok, rho_rem_bad, grid


def test_adv8_removal_z_sign():
    rho_add, rho_rem_ok, rho_rem_bad, grid = _u0_branch_spectra()
    ref = analytic_dos(grid, 8, 1.0, 0.11)
    peak = ref.max()
    total_ok = rho_add + rho_rem_ok
    total_bad = rho_add + rho_rem_bad
    dev_ok = np.abs(total_ok - ref).max() / peak
    dev_bad = np.abs(total_bad - ref).max() / peak
    print(f"    U=0 基准: 正确 |Δ|/peak={dev_ok:.2e}  受损 |Δ|/peak={dev_bad:.2e}")
    require(dev_ok < 1e-6, f"正确减法谱未通过 U=0 基准（{dev_ok:.1e}）——支路构造有误")
    require(dev_bad > 1e-2, f"z 符号错未被 U=0 基准抓住（{dev_bad:.1e}）——无判别力")
    # 求和规则确实抓不到它（文档化 B5）
    integ_bad = np.trapezoid(total_bad, grid)
    _record("8", "减法谱 z=−ω+iη+E0 错写成 z=+ω+iη+E0（谱左右镜像）",
            "U=0 全谱解析基准（max|Δ|/peak）",
            f"受损 {dev_bad:.2e} vs 正确 {dev_ok:.2e}；∫ρ_受损={integ_bad:.3f}（求和规则仍≈16，抓不到）")


def test_adversarial_summary():
    require(len(RESULTS) >= 8, f"对抗测试记录不足 8 条（当前 {len(RESULTS)}）")
    print("  ==== 对抗测试汇总 ====")
    for r in RESULTS:
        print("   ", r)


if __name__ == "__main__":
    from harness import run_module_tests
    rc = run_module_tests(dict(globals()), os.path.basename(__file__))
    sys.exit(1 if rc else 0)
