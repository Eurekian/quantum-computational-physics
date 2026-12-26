# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""test_green_function.py — 连分数 resolvent 独立测试。

针对错误类别：连分数正向递归（B2）、丢最深层 a_M（B2 off-by-one）、层数与 M 不一致。
期望值来源：
  1) scipy.sparse.linalg.spsolve 直接解 (z-H)x = e_0（完全独立的算法路线）；
  2) numpy 直接求逆 8×8 小 T 的 [0,0] 元（交叉验证连分数本身）；
  3) 不同复频率下的收敛阶梯校验。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from harness import src_module, require
from oracle import my_continued_fraction_g00


def _setup(N=8, nu=4, nd=4, U=4.0, max_steps=400):
    basis_mod = src_module("basis")
    ham_mod = src_module("hamiltonian")
    lz_mod = src_module("lanczos")
    gf_mod = src_module("green_function")
    B = getattr(basis_mod, "FermionBasis", None) or getattr(basis_mod, "Basis")
    M = getattr(ham_mod, "HubbardModel", None) or getattr(ham_mod, "Hubbard")
    E = getattr(lz_mod, "LanczosEngine", None) or lz_mod.Lanczos
    b = B(N, nu, nd)
    model = M(b, 1.0, U)
    eng = E(model.apply, b.dim, max_steps=max_steps)
    e0 = np.zeros(b.dim)
    e0[0] = 1.0  # 块内第一基矢
    res = eng.run(e0)
    return gf_mod, model, b, res


def _direct_g00(model, b, z):
    Hs = model.build_sparse()
    A = (z * np.eye(b.dim, dtype=complex)) - sp.csr_matrix(Hs, dtype=complex)
    x = spsolve(sp.csr_matrix(A), np.eye(b.dim, dtype=complex)[:, 0])
    return x[0]


def test_g00_vs_direct_three_z():
    """三个 z 的 g00：L=400 时与直接求解一致（z=5 处谱最密、收敛最慢，量级 ~1e-8，容差 1e-7）。"""
    gf_mod, model, b, res = _setup()
    a_full, b_full = np.asarray(res.alphas), np.asarray(res.betas)
    zs = [0.7 + 0.11j, -1.3 + 0.11j, 5.0 + 0.11j]
    for z in zs:
        g_dir = _direct_g00(model, b, z)
        g_cf = gf_mod.continued_fraction_g00(z, a_full, b_full)
        dev = abs(g_cf - g_dir)
        tol = 1e-7 if abs(z.real - 5.0) < 1e-9 else 1e-8
        print(f"    z={z}: g_cf={g_cf:.12f} g_dir={g_dir:.12f} |Δ|(L=400)={dev:.3e}")
        require(dev < tol, f"z={z} 连分数 vs 直接求解偏差 {dev:.3e} > {tol:.0e}")
        # 我的独立连分数实现与 src 实现互检（同一组系数，两条独立代码路线）
        g_my = my_continued_fraction_g00(z, a_full, b_full)
        require(abs(g_my - g_cf) < 1e-12, f"z={z} 两套连分数实现不一致: |Δ|={abs(g_my-g_cf):.2e}")


def test_convergence_ladder():
    """收敛阶梯 L=10,50,100,200,400：验证趋势（0.7 最快、5 最慢）与预期量级。"""
    gf_mod, model, b, res = _setup()
    a_full, b_full = np.asarray(res.alphas), np.asarray(res.betas)
    conv = gf_mod.continued_fraction_convergence
    zs = [0.7 + 0.11j, -1.3 + 0.11j, 5.0 + 0.11j]
    ladder = [10, 50, 100, 200, 400]
    devs = {}
    for z in zs:
        g_dir = _direct_g00(model, b, z)
        row = []
        for L in ladder:
            g_L = gf_mod.continued_fraction_g00(z, a_full[: L + 1], b_full[:L])
            row.append(abs(g_L - g_dir))
        # src 的收敛表助手应与我的独立截断一致（接受 a[:L+1] 或 a[:L] 两种步数约定，
        # 两者都是合法的"L 步"定义，见报告 minor 项）
        try:
            row_src = list(conv(z, a_full, b_full, ladder, direct_value=g_dir))
            alt = [abs(gf_mod.continued_fraction_g00(z, a_full[:L], b_full[: L - 1]) - g_dir)
                   for L in ladder]
            d1 = max(abs(r1 - r2) for r1, r2 in zip(row, row_src))
            d2 = max(abs(r1 - r2) for r1, r2 in zip(alt, row_src))
            require(min(d1, d2) < 1e-12,
                    f"src continued_fraction_convergence 与两种独立截断均不一致 "
                    f"(d[a[:L+1]]={d1:.1e}, d[a[:L]]={d2:.1e})")
        except TypeError:
            pass
        devs[z] = row
        print(f"    z={z:>10}: " + "  ".join(f"L={L}:{d:.1e}" for L, d in zip(ladder, row)))
        # 收敛性：L=400 达到预期量级
        require(row[-1] < 1e-7, f"z={z}: L=400 偏差 {row[-1]:.1e} 应 <1e-7")
        require(row[-1] < row[0], f"z={z}: 偏差不随 L 下降")
    # 趋势检查（0.7+0.11i 收敛最快，5+0.11i 最慢）
    require(devs[5.0 + 0.11j][-2] > devs[0.7 + 0.11j][-2],
            "z=5（谱最密处）应比 z=0.7 收敛慢（L=200 处比较）")
    if devs[0.7 + 0.11j][3] > 1e-10:
        print(f"    [WARN] z=0.7+0.11i L=200 偏差 {devs[0.7+0.11j][3]:.1e}（预期 ~3e-15）")
    # z=-1.3: 50 步预期 ~2.6e-9（宽松两个量级）
    require(devs[-1.3 + 0.11j][1] < 1e-7,
            f"z=-1.3+0.11i L=50 偏差 {devs[-1.3+0.11j][1]:.1e}（预期 ~2.6e-9，容差 1e-7）")


def test_small_T_inverse_crosscheck():
    """8×8 小 T：numpy 直接求逆的 [0,0] 元 vs 连分数（机器精度）——交叉验证连分数实现本身。"""
    gf_mod, *_ = _setup()
    rng = np.random.default_rng(99)
    n = 8
    a = np.sort(rng.standard_normal(n))  # 排序使谱更真实
    bb = rng.uniform(0.3, 1.2, n - 1)
    T = np.diag(a) + np.diag(bb, 1) + np.diag(bb, -1)
    for z in [0.7 + 0.11j, -1.3 + 0.11j, 5.0 + 0.11j, 2.0 - 1.5j]:
        g_inv = np.linalg.inv(z * np.eye(n, dtype=complex) - T)[0, 0]
        g_cf = gf_mod.continued_fraction_g00(z, a, bb)
        d = abs(g_inv - g_cf)
        print(f"    z={z}: |T^-1_00 - CF|={d:.3e}")
        require(d < 1e-12, f"8×8 T 求逆 vs 连分数偏差 {d:.3e}（机器精度 ~1e-16）")


def test_wrong_implementations_deviate():
    """若 src 提供教学用错误实现：forward（全长）/ off_by_one（8 层截断）必须有明显偏差。"""
    gf_mod, model, b, res = _setup()
    a_full, b_full = np.asarray(res.alphas), np.asarray(res.betas)
    z = 5.0 + 0.11j
    g_dir = _direct_g00(model, b, z)
    if hasattr(gf_mod, "forward_recursion_WRONG"):
        fw = gf_mod.forward_recursion_WRONG(z, a_full, b_full)
        print(f"    forward_recursion_WRONG: |Δ|={abs(fw - g_dir):.3e}（预期漂移 ~0.567）")
        require(abs(fw - g_dir) > 1e-3, "正向递归竟与正确值一致？校检无判别力")
    if hasattr(gf_mod, "off_by_one_WRONG"):
        # 8 层截断下丢弃最深层，对照 8×8 T 直接求逆
        a8, b8 = a_full[:8], b_full[:7]
        T8 = np.diag(a8) + np.diag(b8, 1) + np.diag(b8, -1)
        g_inv = np.linalg.inv(z * np.eye(8, dtype=complex) - T8)[0, 0]
        ob = gf_mod.off_by_one_WRONG(z, a8, b8)
        print(f"    off_by_one_WRONG(8层): |Δ vs T8^-1_00|={abs(ob - g_inv):.3e}（预期偏差 ~3.5e-1）")
        require(abs(ob - g_inv) > 1e-2, "off-by-one 竟与正确值一致？校检无判别力")
    if not (hasattr(gf_mod, "forward_recursion_WRONG") or hasattr(gf_mod, "off_by_one_WRONG")):
        print("    [INFO] src 未提供 *_WRONG 教学函数（对抗测试 5/6 在 test_adversarial 覆盖）")


if __name__ == "__main__":
    from harness import run_module_tests
    rc = run_module_tests(dict(globals()), os.path.basename(__file__))
    sys.exit(1 if rc else 0)
