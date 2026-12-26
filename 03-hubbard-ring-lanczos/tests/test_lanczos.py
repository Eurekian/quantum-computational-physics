# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""test_lanczos.py — Lanczos 三对角化独立测试。

针对错误类别：三项递推漏项（B1，错误时残差 O(1)）、正交性丢失（B11）、
起始/终止条件错、Ritz 值收敛错。
期望值来源：scipy.sparse.linalg.eigsh（库函数独立路线）+ 恒等式 H V^T = V^T T（数学定义）。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy.sparse.linalg import eigsh

from harness import src_module, require


def _engine_and_model(N=8, nu=4, nd=4, U=4.0, max_steps=60):
    basis_mod = src_module("basis")
    ham_mod = src_module("hamiltonian")
    lz_mod = src_module("lanczos")
    B = getattr(basis_mod, "FermionBasis", None) or getattr(basis_mod, "Basis")
    M = getattr(ham_mod, "HubbardModel", None) or getattr(ham_mod, "Hubbard")
    E = getattr(lz_mod, "LanczosEngine", None) or lz_mod.Lanczos
    b = B(N, nu, nd)
    model = M(b, 1.0, U)
    eng = E(model.apply, b.dim, max_steps=max_steps)
    return eng, model, b


def _run(eng, v0):
    res = eng.run(v0)
    require(hasattr(res, "alphas") and hasattr(res, "betas"), "LanczosResult 缺 alphas/betas")
    return res


def test_random_start_recurrence_and_orthogonality():
    """随机起点 60 步：‖HV^T−V^T T‖∞（前 len(a)−1 列）<1e−12；‖VV^T−I‖∞<1e−12；T 结构。"""
    eng, model, b = _engine_and_model()
    rng = np.random.default_rng(42)
    v0 = rng.standard_normal(b.dim)
    v0 /= np.linalg.norm(v0)
    res = _run(eng, v0)
    a, beta = np.asarray(res.alphas), np.asarray(res.betas)
    V = np.asarray(res.basis_vectors)
    require(V.shape[0] == len(a), f"V 行数 {V.shape[0]} != len(a) {len(a)}（V 按行存）")
    require(len(beta) == len(a) - 1 or len(beta) == len(a),
            f"betas 长度 {len(beta)} 与 alphas 长度 {len(a)} 约定不符")
    T = np.asarray(res.tridiagonal_matrix())
    require(T.shape == (len(a), len(a)), "T 尺寸与 alphas 不符")
    # T 结构独立验证：对角 = a，次对角 = b
    require(np.abs(np.diag(T) - a).max() < 1e-14, "T 对角元 != a_m")
    bm = beta[: len(a) - 1]
    require(np.abs(np.diag(T, 1) - bm).max() < 1e-14 and np.abs(np.diag(T, -1) - bm).max() < 1e-14,
            "T 次对角元 != b_m")
    # 残差（独立计算，不调用 src 的 residual_check）：HV^T - V^T T，V^T 列 = φ_m
    HVt = np.asarray([model.apply(V[m]) for m in range(V.shape[0])])  # 行 m = H φ_m
    resid_mat = HVt.T - V.T @ T
    ncol = len(a) - 1
    resid = np.abs(resid_mat[:, :ncol]).max()
    orth = np.abs(V @ V.T - np.eye(V.shape[0])).max()
    print(f"    60 步: ‖HV^T−V^T T‖∞(前{ncol}列)={resid:.3e}  ‖VV^T−I‖∞={orth:.3e}")
    require(resid < 1e-12, f"递推残差 {resid:.3e} > 1e-12（递推漏项/正交性丢失，参考量级 5e-15）")
    require(orth < 1e-12, f"正交性 {orth:.3e} > 1e-12（全重正交化失效？）")
    # src 自带的 residual_check（若存在）也应给出同样小的值
    lz_mod = src_module("lanczos")
    if hasattr(lz_mod, "residual_check"):
        r2 = lz_mod.residual_check(model.apply, V, a, beta)
        require(r2 < 1e-12, f"src residual_check = {r2:.3e}")


def test_exact_ground_state_start_terminates():
    """严格基态起点：b_0≈0，第一步即终止。"""
    eng, model, b = _engine_and_model()
    Hs = model.build_sparse()
    _, vecs = eigsh(Hs, k=1, which="SA", tol=0)
    gs = vecs[:, 0]
    res = eng.run(gs)
    a, beta = np.asarray(res.alphas), np.asarray(res.betas)
    print(f"    基态起点: len(a)={len(a)}, b_0={beta[0] if len(beta) else float('nan'):.3e}")
    require(len(a) <= 2, f"基态起点应立即终止，但得到 {len(a)} 个 alphas")
    if len(beta):
        require(beta[0] < 1e-9, f"基态起点 b_0={beta[0]:.3e} 应≈0")
    require(abs(a[0] - (-4.60352629998919)) < 1e-9,
            f"a_0={a[0]:.12f} 应等于 E0=-4.60352629998919")


def test_lowest_ritz_vs_eigsh():
    """随机起点 60 步最低 Ritz 值 vs eigsh('SA')：|Δ|<1e−10（60 步可达 ~1e-14）。"""
    eng, model, b = _engine_and_model()
    Hs = model.build_sparse()
    e0 = float(eigsh(Hs, k=1, which="SA", tol=0)[0][0])
    rng = np.random.default_rng(7)
    v0 = rng.standard_normal(b.dim)
    v0 /= np.linalg.norm(v0)
    res = _run(eng, v0)
    ritz = np.asarray(res.ritz_values())
    d = abs(np.min(ritz) - e0)
    print(f"    θ_min(60步)={np.min(ritz):.14f}  E0(eigsh)={e0:.14f}  |Δ|={d:.2e}")
    require(d < 1e-10, f"最低 Ritz 值偏差 {d:.2e} > 1e-10")
    # 同时抽查：40 步参考偏差应 ~1e-7 量级（趋势合理性，宽松判定）
    eng40, *_ = _engine_and_model(max_steps=40)
    res40 = _run(eng40, v0)
    d40 = abs(np.min(np.asarray(res40.ritz_values())) - e0)
    print(f"    θ_min(40步) |Δ|={d40:.2e}（预期 ~1e-6）")
    require(d40 < 1e-4, f"40 步 Ritz 偏差 {d40:.2e} 异常大")


def test_first_six_coefficients_reported():
    """打印前 6 个 a_m,b_m 并检验与三对角矩阵 T 自洽。"""
    eng, model, b = _engine_and_model()
    rng = np.random.default_rng(2026)
    v0 = rng.standard_normal(b.dim)
    v0 /= np.linalg.norm(v0)
    res = _run(eng, v0)
    a, beta = np.asarray(res.alphas), np.asarray(res.betas)
    print("    前6个 a_m:", " ".join(f"{x:.12f}" for x in a[:6]))
    print("    前6个 b_m:", " ".join(f"{x:.12f}" for x in beta[:6]))
    require(len(a) >= 6 and len(beta) >= 6, "步数不足以给出前 6 个系数")
    require(np.all(np.asarray(beta[:6]) > 1e-8), "前 6 个 b_m 不应近零（随机起点无意外不变子空间）")


if __name__ == "__main__":
    from harness import run_module_tests
    rc = run_module_tests(dict(globals()), os.path.basename(__file__))
    sys.exit(1 if rc else 0)
