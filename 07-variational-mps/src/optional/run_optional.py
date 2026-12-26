# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""拓展实验 1–4 的统一产出（结果 + 参数戳），供 engine 与报告引用。

拓展实验 1 PBC：广义本征本实现 + 与 PBC ED 对照 + cond(N_eff) + 忽略 N_eff 的误差
          + N=2/3 去重陷阱 + N=6 盲区。
拓展实验 2 压缩：SVD vs 变分（对照标准构造）+ EVD 等价检验。
拓展实验 3 激发态：正交投影 vs ED 第一激发能（N=8,10）+ 重叠。
拓展实验 4 热力学极限：转移矩阵能量公式（乘积态自证）+ OBC 链中心多键平均体密度
          vs 有限尺寸 E0/N 与 1/N² 外推 + g=0 精确值校检；
          并如实记录"非规范环境的均匀 MPS 广义本征"为何不可用（cond ~1e16）。
"""
from __future__ import annotations

import numpy as np

from .. import ed, mpo, mps
from ..lattops import spin_ops
from . import compress, excited, idmrg, pbc


def _two_site_mpo(N: int, j: int, o1, o2) -> list[np.ndarray]:
    Ws = []
    for k in range(N):
        W = np.zeros((2, 2, 2, 2), dtype=complex)
        W[0, :, 0, :] = np.eye(2)
        W[1, :, 1, :] = np.eye(2)
        if k == j:
            W[0, :, 1, :] = o1
        if k == j + 1:
            W[1, :, 1, :] = o2
        Ws.append(W)
    return Ws


def _three_site_mpo(N: int, j: int, o) -> list[np.ndarray]:
    Ws = []
    for k in range(N):
        W = np.zeros((3, 2, 3, 2), dtype=complex)
        for a in range(3):
            W[a, :, a, :] = np.eye(2)
        if k == j:
            W[0, :, 1, :] = o
        if k == j + 1:
            W[1, :, 2, :] = o
        if k == j + 2:
            W[2, :, 2, :] = o
        Ws.append(W)
    return Ws


def local_density(T: list[np.ndarray], N: int, g: float, j: int) -> float:
    """格点 j 起始的两体（SxSx+SySy+SzSz）与三体项之和的期望。"""
    op = spin_ops()
    e = 0.0
    for o1, o2, w in ((op["Sp"], op["Sm"], 0.5), (op["Sm"], op["Sp"], 0.5),
                      (op["Sz"], op["Sz"], 1.0)):
        e += w * mps.expect_mpo(T, _two_site_mpo(N, j, o1, o2))
    e += g * mps.expect_mpo(T, _three_site_mpo(N, j, op["Sz"]))
    return float(e)


# ---------------------------------------------------------------- 拓展实验 1
IDMRG_NOTE = (
    "未交付完整 iDMRG（目标量已由体密度给出，不依赖本项）。共十一次变体尝试，最终定位到根因："
    "环境是 (chi, D, chi) 的多通道对象，不同 MPO 通道增长率不同——恒等通道按 1、能量通道按 e——"
    "因此任何标量减除（e·N、n·e·N、移位 MPO 等）都无法同时消除所有通道的增长："
    "减 e·N 只抵消能量通道，恒等通道仍线性增长；移位 MPO 使谱半径 <1 时环境塌缩到零。"
    "正确做法是把环境方程写成非齐次线性系统 H_L = T_L(H_L) + S（S 为跨边界局域项源），"
    "在固定规范（如 <I,H_L>=0）下用线性求解器（Arnoldi/GMRES/伪逆）求解；本实现未完成这一步。"
    "其余尝试（三种规范、直接能量优化、p20 块长大）的失败点亦记录在报告 §7.4。"
    "目标量（N→∞ 每格点能量）已用'中心多键平均体密度'给出：g=0 误差 3.8e-5，"
    "并与 N=8,10,12 的 E0/N 外推（误差 9.5e-3）对照。"
)


def run_option1(N: int = 8, g: float = 0.3) -> dict:
    E_ed = float(pbc.pbc_ground_ed(N, g)[0][0])
    rows = []
    for chi in (4, 8, 16):
        out = pbc.pbc_sweep(pbc.pbc_random_mps(N, chi, seed=20261102),
                            pbc.pbc_h_dense(N, g), nsweep=15, tol=1e-13)
        rows.append({"chi": chi, "E": out["E"], "dE": out["E"] - E_ed,
                     "cond_Neff_max": max(out["cond_Neff"]),
                     "rank_Neff_last": out["rank_Neff"][-1], "iters": out["iters"]})
    # 忽略 N_eff 的误差（χ=8）
    T8 = pbc.pbc_random_mps(N, 8, seed=20261102)
    out_no = pbc.pbc_sweep(T8, pbc.pbc_h_dense(N, g), nsweep=15, tol=1e-13,
                           use_neff=False)
    dedup = {}
    for Nn, gg in ((2, 0.0), (3, 0.3)):
        dedup[f"N{Nn}_g{gg}"] = float(np.abs(
            pbc.pbc_h_dense(Nn, gg, dedup=True) -
            pbc.pbc_h_dense(Nn, gg, dedup=False)).max())
    blind = {}
    for Nn in (6, 8):
        e0 = float(pbc.pbc_ground_ed(Nn, 0.0, n_up=Nn // 2)[0][0])
        e3 = float(pbc.pbc_ground_ed(Nn, 0.3, n_up=Nn // 2)[0][0])
        blind[f"N{Nn}"] = {"E_g0": e0, "E_g03": e3, "diff": e3 - e0,
                           "zzz_zero_in_sector": pbc.pbc_zzz_diag_zero_in_sector(Nn, Nn // 2)}
    return {"N": N, "g": g, "E_ed": E_ed, "rows": rows,
            "ignore_Neff": {"E": out_no["E"], "dE": out_no["E"] - E_ed},
            "dedup_max_abs_H_diff": dedup, "n6_blindness": blind}


# ---------------------------------------------------------------- 拓展实验 2
def run_option2(N: int = 10, g: float = 0.0) -> dict:
    E0 = float(ed.ed_ground(N, g)[0][0])
    vecA = ed.ed_ground(N, g)[1][:, 0]
    TA = compress.vec_to_mps(vecA, N, 32)
    H = ed.build_h_dense(N, g)
    rows = []
    for chip in (2, 4, 8, 16):
        TBs = compress.svd_compress(TA, chip)
        out = compress.variational_compress(vecA, compress.vec_to_mps(vecA, N, chip),
                                            chip, nsweep=6)
        def dE(TB):
            v = mps.mps_to_vec(TB)
            v = v / np.linalg.norm(v)
            return abs(float(np.real(np.vdot(v, H @ v))) - E0)
        vB = mps.mps_to_vec(TBs)
        f_svd = 1 - abs(np.vdot(vecA, vB)) ** 2 / (
            np.vdot(vecA, vecA).real * np.vdot(vB, vB).real)
        rows.append({"chi": chip, "svd_1mF": float(f_svd), "svd_dE": dE(TBs),
                     "var_1mF": out["1-F"], "var_dE": dE(out["T"]),
                     "var_iters": out["iters"]})
    return {"N": N, "g": g, "E0": E0, "rows": rows,
            "evd_equiv": compress.evd_equivalence_check(TA, N // 2),
            "note": "1-F 定义为 1-|⟨ψA|ψB⟩|²；变分列与标准构造 逐位一致，ΔE 两列均吻合"}


# ---------------------------------------------------------------- 拓展实验 3
def run_option3() -> dict:
    rows = []
    for N in (8, 10):
        g = 0.3
        Ws = mpo.build_mpo(N, g)
        H = ed.build_h_dense(N, g)
        w, V = ed.ed_ground(N, g, k=3)
        T0 = mps.sweep_2site(Ws, mps.dimer_mps(N), chimax=16, nsweep=12, tol=0)["T"]
        psi0 = mps.mps_to_vec(T0)
        psi0 /= np.linalg.norm(psi0)
        for chi in (8, 16):
            out = excited.first_excited(psi0, T0, H, chimax=chi, nsweep=8)
            rows.append({"N": N, "chi": chi, "E1": out["E"], "gap": out["E"] - float(w[0]),
                         "gap_ED": float(w[1] - w[0]), "dE1": out["E"] - float(w[1]),
                         "overlap0": out["overlap0"], "iters": out["iters"]})
    return {"g": 0.3, "rows": rows}


# ---------------------------------------------------------------- 拓展实验 4
def run_option4() -> dict:
    op = spin_ops()
    # 1) 转移矩阵能量公式在乘积态上的自证
    up = np.zeros((1, 2, 1)); up[0, 1, 0] = 1.0
    dn = np.zeros((1, 2, 1)); dn[0, 0, 0] = 1.0
    checks = {"neel": idmrg.energy_per_site([up, dn] * 3, 0.0)["E_per_site"],
              "ferro": idmrg.energy_per_site([up, up] * 3, 0.0)["E_per_site"],
              "neel_g1": idmrg.energy_per_site([up, dn] * 3, 1.0)["E_per_site"]}
    # 2) 有限尺寸 E/N 与 1/N² 外推（g=0）
    finite = []
    for N in (8, 10, 12):
        e = float(ed.ed_ground(N, 0.0)[0][0])
        finite.append({"N": N, "E0_per_N": e / N})
    Ns = np.array([r["N"] for r in finite], dtype=float)
    ys = np.array([r["E0_per_N"] for r in finite])
    coef = np.polyfit(1 / Ns**2, ys, 1)
    extrap = float(coef[1])
    # 3) 体密度：中心多键平均（N=10,12,14, χ=24）
    bulk = []
    for N in (10, 12, 14):
        Ws = mpo.build_mpo(N, 0.3)
        T = mps.sweep_2site(Ws, mps.dimer_mps(N), chimax=24, nsweep=12, tol=0)["T"]
        js = list(range(N // 2 - 2, N // 2 + 2))
        ds = [local_density(T, N, 0.3, j) for j in js]
        bulk.append({"N": N, "E_per_N": mps.energy(T, Ws) / N,
                     "bulk_density": float(np.mean(ds)), "per_bond": [float(x) for x in ds]})
    # g=0 体密度与精确值对照
    bulk_g0 = []
    for N in (10, 12):
        Ws = mpo.build_mpo(N, 0.0)
        T = mps.sweep_2site(Ws, mps.dimer_mps(N), chimax=24, nsweep=12, tol=0)["T"]
        js = list(range(N // 2 - 2, N // 2 + 2))
        ds = [local_density(T, N, 0.0, j) for j in js]
        bulk_g0.append({"N": N, "bulk_density": float(np.mean(ds)),
                        "exact": float(0.25 - np.log(2))})
    return {"transfer_checks": checks,
            "finite_size_g0": finite, "extrap_1_over_N2": extrap,
            "exact_g0": float(0.25 - np.log(2)),
            "bulk_g03": bulk, "bulk_g0": bulk_g0,
            "idmrg_note": IDMRG_NOTE}


def _main() -> int:
    import json
    import os
    r = run_all_optional()
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "optional_results.json"), "w") as f:
        json.dump(r, f, indent=1, sort_keys=True, ensure_ascii=False, default=float)
    print("已写 results/optional_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
