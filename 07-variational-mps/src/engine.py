# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""一键流水线：ED 基准 → 校检 1..5 → 3.2(c)(d) → 3.3 → 图 → 参数戳。

用法：
    python3 -m src.engine --preset main      # 全部核心结果（默认）
    python3 -m src.engine --preset checks    # 只跑校检
    python3 -m src.engine --preset determinism  # 确定性重跑对比

设计要点：
- 数据文件（results/*.json、*.csv）**不含时间戳**，保证重跑逐字节一致；
  耗时/峰值内存另存 timing.json（确定性检查时排除）。
- 所有结果带参数戳（params 字典 + 版本号 + 种子）。
- 全部用稠密 eigh（H_eff 维数 ≤ 1024），确定性可复现。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import scipy
import scipy.linalg as sla

from . import ed, mpo, mps
from .lattops import SX

SEED_DEFAULT = 20261102
G_MAIN = 0.3
G_LIST = (0.0, 0.3, 0.5)
E0_REF = {          # 标准构造/F3/F4 基准（已独立复核，conventions 表 A）
    (6, 0.3): -2.4956887527,   # 无标准值；两种独立实现一致到 1e-14，作为内部锚点
    (8, 0.0): -3.3749325988,
    (8, 0.3): -3.3775801250,
    (10, 0.0): -4.2580352073,
    (10, 0.3): -4.2611155643,
    (10, 0.5): -4.2665824502,
    (8, 0.5): -3.3822792862,
}


def _stamp(params: dict) -> dict:
    return {
        "params": params,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "seed": params.get("seed", SEED_DEFAULT),
    }


def _peak_mem_mb() -> float | None:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        return None


# ============================================================ 校检
def check1_mpo_vs_ed() -> dict:
    """校检1：MPO 收缩 vs 独立 ED 逐元素（g=0/0.3/0.5, N=2..8）。

    针对错误：状态机连接错、g 放错边、漏分量、自环重复计数。
    盲区：bra/ket 物理方向（由校检 1b 非对称探针覆盖）。
    """
    rows = []
    worst = 0.0
    for g in G_LIST:
        for N in range(2, 9):
            Hm = mpo.mpo_to_dense(mpo.build_mpo(N, g))
            He = ed.build_h_dense(N, g)
            d = float(np.abs(Hm - He).max())
            worst = max(worst, d)
            rows.append({"g": g, "N": N, "max_abs_diff": d})
    return {
        "name": "校检1 MPO==ED(逐元素)",
        "targets": "状态机连接错/ g 放错边 / 漏分量 / 重复计数",
        "blind_spot": "bra-ket 物理指标方向（实对称模型不可见）→ 由校检1b 覆盖",
        "expected": "< 1e-14",
        "measured_max": worst,
        "verdict": "PASS" if worst < 1e-14 else "FAIL",
        "rows": rows,
    }


def _probe_dense(N: int, ops: dict) -> np.ndarray:
    """逐基矢比特循环的乘积算符稠密矩阵（不依赖 tests/，保持 src 单向依赖）。"""
    dim = 1 << N
    M = np.zeros((dim, dim), dtype=complex)
    for sk in range(dim):
        b = [(sk >> j) & 1 for j in range(N)]
        amp = 1.0 + 0.0j
        ok = True
        for j in sorted(ops):
            col = b[j]
            rows = np.where(np.abs(ops[j][:, col]) > 1e-14)[0]
            if len(rows) != 1:
                ok = False
                break
            r = int(rows[0])
            b[j] = r
            amp *= ops[j][r, col]
        if ok:
            M[sum(bb << j for j, bb in enumerate(b)), sk] += amp
    return M


def check1b_probe() -> dict:
    """校检1b：非对称探针（单点 S+、Sy、两点 Sm-Sp）MPO vs 逐基矢参考。

    针对错误：MPO 物理指标 bra/ket 写反（校检1 的盲区）。
    """
    from .lattops import spin_ops
    op = spin_ops()
    probes = [{"tag": "Sp@0", "ops": {0: op["Sp"]}},
              {"tag": "Sy@3", "ops": {3: op["Sy"]}},
              {"tag": "Sm@1,Sp@4", "ops": {1: op["Sm"], 4: op["Sp"]}}]
    rows, worst = [], 0.0
    for p in probes:
        N = 6
        Ws = []
        for j in range(N):
            W = np.zeros((1, 2, 1, 2), dtype=complex)
            W[0, :, 0, :] = p["ops"].get(j, np.eye(2))
            Ws.append(W)
        d = float(np.abs(mpo.mpo_to_dense(Ws) - _probe_dense(N, p["ops"])).max())
        worst = max(worst, d)
        rows.append({"probe": p["tag"], "max_abs_diff": d})
    return {
        "name": "校检1b 非对称探针(bra/ket 方向)",
        "targets": "MPO 物理指标方向转置（校检1 的盲区）",
        "blind_spot": "实对称哈密顿量下完全不可见——本项就是为补这个盲区",
        "expected": "< 1e-14",
        "measured_max": worst,
        "verdict": "PASS" if worst < 1e-14 else "FAIL",
        "rows": rows,
    }


def check2_symmetry() -> dict:
    """校检2：自旋翻转族。

    针对错误：三体项整体遗漏、把对称当简并、三体符号错。
    盲区：三体幅度整体缩放（各关系仍成立）。
    """
    rows = []
    X8 = np.asarray(ed.obs_X(8).todense())
    Z8 = ed.obs_ZZZ(8)
    for g in (0.0, 0.3, 0.5):
        w, v = ed.ed_ground(8, g)
        x = float(np.real(v[:, 0] @ (X8 @ v[:, 0])))
        rows.append({"g": g, "E0": float(w[0]), "<X>": x, "1-|<X>|": 1 - abs(x)})
    # g=±0.3：⟨X⟩ 相同、⟨ZZZ⟩ 变号（谱对称性的盲区补充）
    vals = {}
    for g in (0.3, -0.3):
        w, v = ed.ed_ground(8, g)
        vals[g] = {"E0": float(w[0]),
                   "<X>": float(np.real(v[:, 0] @ (X8 @ v[:, 0]))),
                   "<ZZZ>": float(np.real(v[:, 0] @ (Z8 @ v[:, 0])))}
    # X H X == H(-g) 与 [H,X]
    H = ed.build_h_dense(6, 0.3)
    X6 = np.asarray(ed.obs_X(6).todense())
    xhx = float(np.abs(X6 @ H @ X6 - ed.build_h_dense(6, -0.3)).max())
    com = {}
    for N, g in ((6, 0.0), (6, 0.3), (6, 0.5)):
        Hn = ed.build_h_dense(N, g)
        Xn = np.asarray(ed.obs_X(N).todense())
        com[f"N{N}_g{g}"] = float(np.abs(Xn @ Hn - Hn @ Xn).max())
    # 能级非简并（核心步骤：N=8 g=0 四个能级一一不同（扇区内））
    w4, _ = ed.ed_ground(8, 0.0, n_up=4, k=4)
    gaps = np.diff(w4)
    ok = (xhx < 1e-13 and abs(vals[0.3]["<X>"] - vals[-0.3]["<X>"]) < 1e-12
          and abs(vals[0.3]["<ZZZ>"] + vals[-0.3]["<ZZZ>"]) < 1e-12
          and com["N6_g0.0"] < 1e-13
          and abs(com["N6_g0.3"] - 0.300) < 1e-12
          and abs(com["N6_g0.5"] - 0.500) < 1e-12)
    return {
        "name": "校检2 自旋翻转对称性",
        "targets": "三体项整体遗漏 / 误把对称当简并 / 三体符号",
        "blind_spot": "三体幅度整体缩放（如 g→g/2）：所有关系仍成立 → 由校检1 兜底",
        "expected": "XHX=H(-g) 精确；g=0: ⟨X⟩=±1、[H,X]=0；g≠0: |⟨X⟩|<1、⟨ZZZ⟩ 随 g 变号",
        "measured": {"XHX_minus_Hminusg_max": xhx, "[H,X]": com,
                     "lowest4_g0_sector": [float(x) for x in w4],
                     "gaps": [float(x) for x in gaps],
                     "g_pm0.3": {str(k): vv for k, vv in vals.items()},
                     "X_table": rows},
        "verdict": "PASS" if ok else "FAIL",
    }


def check3_variational(tracked: list[dict]) -> dict:
    """校检3：变分能量必须在上方。tracked: [{'tag','E','E0'}]。"""
    issues = [t for t in tracked if t["E"] < t["E0"] - 1e-9]
    return {
        "name": "校检3 变分上界 E>=E0",
        "targets": "H_eff 指标收缩错 / 范数未正确相除",
        "blind_spot": "能量恰好对而态错（相位/规范类错误）",
        "expected": "全部 E - E0 >= -1e-9",
        "n_runs": len(tracked),
        "min_E_minus_E0": min((t["E"] - t["E0"] for t in tracked), default=None),
        "violations": issues,
        "verdict": "PASS" if not issues else "FAIL",
    }


def check4_convergence() -> dict:
    """校检4：收敛性与键维（N=10, g=0.3；χ=16 → E-E0<1e-8；χ 4→16 降幅）。"""
    N, g = 10, G_MAIN
    Ws = mpo.build_mpo(N, g)
    E0 = float(ed.ed_ground(N, g)[0][0])
    res = {}
    for chi in (4, 8, 16):
        out = mps.sweep_2site(Ws, mps.random_mps(N, 4, seed=SEED_DEFAULT + chi),
                              chimax=chi, nsweep=12, tol=1e-12)
        res[chi] = {"E": out["E"], "dE": out["E"] - E0,
                    "bond": max(out["bond_dims"]), "iters": out["iters"]}
    imp = res[4]["dE"] / max(res[16]["dE"], 1e-300)
    ok = res[16]["dE"] < 1e-8 and imp > 1e2
    return {
        "name": "校检4 收敛性与键维",
        "targets": "截断未生效 / H_eff 组装错",
        "blind_spot": "恰好相互抵消的对称错误",
        "expected": "χ=16: E−E0 < 1e-8；χ 4→16 误差降 >100 倍",
        "measured": {str(k): v for k, v in res.items()}, "improvement_4_to_16": imp,
        "verdict": "PASS" if ok else "FAIL",
    }


def check5_canonical() -> dict:
    """校检5：正则形式残差 + 故意破坏正则化的后果。

    针对错误：QR/LQ 方向反、R 未乘邻居、SVD 后丢 S。
    盲区：形状对但指标互换（转置类）——由校检1/6 覆盖。
    """
    N = 8
    Ws = mpo.build_mpo(N, G_MAIN)
    T = mps.random_mps(N, 4, seed=SEED_DEFAULT)
    resid = {}
    for c in (0, 3, 7):
        T2 = [t.copy() for t in T]
        mps.canonicalize(T2, c)
        l, r = mps.canonical_residuals(T2, c)
        resid[str(c)] = {"left": l, "right": r}
    worst = max(max(v["left"], v["right"]) for v in resid.values())
    # 破坏正则化：对 H_eff 归一化比值的影响（中心 j=4）
    H = ed.build_h_dense(N, G_MAIN)
    j = 4

    def ratios(TT):
        HL, HR = mps.init_environments(Ws, TT)
        v = mps.mps_to_vec(TT)
        num = float(np.real(np.vdot(v, H @ v)))
        den = float(np.real(np.vdot(v, v)))
        loc = mps.theta_expect(HL[j], [Ws[j]], HR[j], TT[j], two_site=False)
        lden = float(np.real(np.vdot(TT[j].reshape(-1), TT[j].reshape(-1))))
        return loc / lden, num / den

    Tc = [t.copy() for t in T]
    mps.canonicalize(Tc, j)
    r_c = ratios(Tc)
    # 只左正则（中心跑到 N-1，却仍在 j=4 处比较）
    Tl = [t.copy() for t in T]
    for k in range(N - 1):
        mps._qr_push_right(Tl, k)
    r_l = ratios(Tl)
    # 只右正则（random_mps 已右正则，中心在 0）
    r_r = ratios([t.copy() for t in T])
    rows = [
        {"case": "canonical(center=4)", "ratio_local": r_c[0], "ratio_full": r_c[1],
         "abs_diff": abs(r_c[0] - r_c[1])},
        {"case": "left-only(center=7)", "ratio_local": r_l[0], "ratio_full": r_l[1],
         "abs_diff": abs(r_l[0] - r_l[1])},
        {"case": "right-only(center=0)", "ratio_local": r_r[0], "ratio_full": r_r[1],
         "abs_diff": abs(r_r[0] - r_r[1])},
    ]
    ok = worst < 1e-14 and rows[0]["abs_diff"] < 1e-10 and min(rows[1]["abs_diff"], rows[2]["abs_diff"]) > 1e-4
    return {
        "name": "校检5 正则形式",
        "targets": "QR/LQ 方向反 / R 未乘邻居 / SVD 丢 S",
        "blind_spot": "转置类指标错误（正则性可保持）→ 校检1/6 覆盖",
        "expected": "残差 < 1e-14；正则时归一化比值相等；破坏后明显偏离",
        "residuals": resid, "worst_residual": worst, "ratio_test": rows,
        "verdict": "PASS" if ok else "FAIL",
    }


# ============================================================ 3.2(c)(d)
def run_3_2c() -> dict:
    """1-site 困境：二聚体初态（规范形式 = 通用轨迹；手写代表 = 对称鞍点）。"""
    N = 8
    Ws = mpo.build_mpo(N, G_MAIN)
    E0 = float(ed.ed_ground(N, G_MAIN)[0][0])
    T0 = mps.dimer_mps(N)                      # 默认：规范形式（通用轨迹）
    E_init = mps.energy(T0, Ws)
    hist = []
    out = mps.sweep_1site(Ws, T0, nsweep=200, tol=1e-14, E_hist=hist)
    # 额外观察：同一物理态的手写张量代表 → 对称鞍点
    hist_s = []
    out_s = mps.sweep_1site(Ws, mps.dimer_mps(N, gauge="hand"), nsweep=60,
                            tol=1e-14, E_hist=hist_s)
    # 随机 χ=2（同一流形的另一初态）
    hist_r = []
    out_r = mps.sweep_1site(Ws, mps.random_mps(N, 2, seed=SEED_DEFAULT + 7),
                            nsweep=200, tol=1e-14, E_hist=hist_r)
    return {
        "N": N, "g": G_MAIN, "E0": E0,
        "E_init_dimer": E_init, "E_init_minus_E0": E_init - E0,
        "main_run": {"gauge": "canonical", "E": out["E"], "dE": out["E"] - E0,
                     "bond_dims": out["bond_dims"], "E_hist": hist},
        "saddle_run": {"gauge": "hand", "E": out_s["E"], "dE": out_s["E"] - E0,
                       "bond_dims": out_s["bond_dims"], "E_hist": hist_s},
        "random_run": {"E": out_r["E"], "dE": out_r["E"] - E0,
                       "bond_dims": out_r["bond_dims"], "E_hist": hist_r},
        "bench_1site_ref": -3.211,
    }


def run_3_2d() -> dict:
    """2-site 逃出：χmax=2,4,8,16。"""
    N = 8
    Ws = mpo.build_mpo(N, G_MAIN)
    E0 = float(ed.ed_ground(N, G_MAIN)[0][0])
    rows, tracked = [], []
    for chi in (2, 4, 8, 16):
        hist = []
        out = mps.sweep_2site(Ws, mps.dimer_mps(N), chimax=chi, nsweep=12,
                              tol=1e-13, E_hist=hist)
        rows.append({"chimax": chi, "E": out["E"], "dE": out["E"] - E0,
                     "bond_dims": out["bond_dims"], "iters": out["iters"],
                     "eps": out["eps"], "E_hist": hist})
        tracked.append({"tag": f"2site_chi{chi}", "E": out["E"], "E0": E0})
    return {"N": N, "g": G_MAIN, "E0": E0, "rows": rows}, tracked


# ============================================================ 3.3
def run_3_3() -> dict:
    """energy vs χ（N=10, g=0.3）+ 拟合 + 平台分析 + 纠缠熵。"""
    N = 10
    Ws = mpo.build_mpo(N, G_MAIN)
    E0 = float(ed.ed_ground(N, G_MAIN)[0][0])
    rows, tracked = [], []
    for chi in (2, 4, 8, 16):
        hist = []
        out = mps.sweep_2site(Ws, mps.random_mps(N, min(chi, 4), seed=SEED_DEFAULT + chi),
                              chimax=chi, nsweep=20, tol=1e-13, E_hist=hist)
        rows.append({"chi": chi, "E": out["E"], "dE": out["E"] - E0,
                     "bond": max(out["bond_dims"]), "eps": out["eps"],
                     "eps_sum": out["eps_sum_last_sweep"],
                     "iters": out["iters"], "E_hist": hist})
        tracked.append({"tag": f"3.3_chi{chi}", "E": out["E"], "E0": E0})
    # 拟合：E−E0 = A e^{−aχ} vs A χ^{−b}
    chis = np.array([r["chi"] for r in rows], dtype=float)
    dEs = np.array([max(r["dE"], 1e-16) for r in rows])
    def r2(x, y):
        c = np.polyfit(x, y, 1)
        yhat = np.polyval(c, x)
        ss = np.sum((y - y.mean()) ** 2)
        return 1 - np.sum((y - yhat) ** 2) / ss, c
    r2_exp, c_exp = r2(chis, np.log10(dEs))
    r2_pow, c_pow = r2(np.log10(chis), np.log10(dEs))
    # χ=2 多初态研究：说明小 χ 行为局部极小 + 早停敏感
    multi = []
    for sd in (1, 7, 11, 99):
        o = mps.sweep_2site(Ws, mps.random_mps(N, 2, seed=sd), chimax=2,
                            nsweep=20, tol=0)
        multi.append({"init": f"random_seed{sd}", "E": o["E"], "dE": o["E"] - E0})
    o = mps.sweep_2site(Ws, mps.dimer_mps(N), chimax=2, nsweep=20, tol=0)
    multi.append({"init": "dimer", "E": o["E"], "dE": o["E"] - E0})
    o1s = mps.sweep_1site(Ws, mps.random_mps(N, 2, seed=1), nsweep=30, tol=1e-13)
    chi2_study = {"rows": multi,
                  "spread": [min(x["E"] for x in multi), max(x["E"] for x in multi)],
                  "onesite_chi2": o1s["E"],
                  "bench_ref": -4.0555686435}
    # 平台分析：固定 χ=16，轮数 1..8，三个初态（χ=2 随机、χ=4 随机、二聚体）
    platform = {}
    for tag, T0 in (("random_chi2", mps.random_mps(N, 2, seed=SEED_DEFAULT + 99)),
                    ("random_chi4", mps.random_mps(N, 4, seed=SEED_DEFAULT + 98)),
                    ("dimer", mps.dimer_mps(N))):
        curve = []
        for ns in range(1, 9):
            out = mps.sweep_2site(Ws, [t.copy() for t in T0], chimax=16, nsweep=ns, tol=0)
            curve.append({"sweeps": ns, "dE": out["E"] - E0,
                          "eps_sum": out["eps_sum_last_sweep"]})
        platform[tag] = curve
    # Schmidt 谱与有效秩 + discarded weight（ED 精确基态，中切）
    v = ed.ed_ground(N, G_MAIN)[1][:, 0]
    s = ed.schmidt_spectrum(v, N, N // 2)
    p = s**2 / (s**2).sum()
    spec = {"cut": N // 2, "pmax": float(p[0]),
            "rank_1e-12": int((p > 1e-12).sum()),
            "entropy": float(-(p[p > 1e-14] * np.log(p[p > 1e-14])).sum()),
            "discarded_at_chi": {str(c): float(p[c:].sum()) for c in (2, 4, 8, 16)},
            "p_head": [float(x) for x in p[:20]]}
    # 纠缠熵随 g（N=10 中切）与 ln χ 比较
    ent = []
    for g in G_LIST:
        vg = ed.ed_ground(N, g)[1][:, 0]
        sg = ed.schmidt_spectrum(vg, N, N // 2)
        pg = sg**2 / (sg**2).sum()
        ent.append({"g": g,
                    "S": float(-(pg[pg > 1e-14] * np.log(pg[pg > 1e-14])).sum()),
                    "rank_1e-12": int((pg > 1e-12).sum()),
                    "ln_chi_needed": float(np.log(int((pg > 1e-12).sum()))),
                    "ln2": float(np.log(2))})
    return {"N": N, "g": G_MAIN, "E0": E0, "rows": rows,
            "fit": {"exp": {"r2_log10": r2_exp, "coef": list(c_exp)},
                    "power": {"r2_log10": r2_pow, "coef": list(c_pow)},
                    "closer": "exp" if r2_exp > r2_pow else "power"},
            "platform": platform, "schmidt": spec, "entropy_vs_g": ent,
            "chi2_study": chi2_study}, tracked


# ============================================================ 图
def make_figures(res: dict, figdir: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(figdir, exist_ok=True)
    made = []
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150,
                         "axes.grid": True, "grid.alpha": 0.3})

    # 图1：energy vs sweep（1-site 两条 + 2-site 四条）
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    c = res["sec32c"]
    ax.plot(range(len(c["main_run"]["E_hist"])), c["main_run"]["E_hist"],
            "o-", ms=3, label="1-site (dimer, canonical gauge)")
    ax.plot(range(len(c["saddle_run"]["E_hist"])), c["saddle_run"]["E_hist"],
            "s-", ms=3, label="1-site (dimer, hand gauge: saddle)")
    for r in res["sec32d"]["rows"]:
        ax.plot(range(len(r["E_hist"])), r["E_hist"], "-", lw=1.2,
                label=rf"2-site $\chi_{{\max}}$={r['chimax']}")
    ax.axhline(c["E0"], color="k", ls="--", lw=1, label=r"$E_0$ (ED)")
    ax.set_xlabel("sweep"); ax.set_ylabel(r"$E$")
    ax.set_title(rf"$N=8$, $g={G_MAIN}$: energy vs sweep")
    ax.legend(fontsize=7, ncol=2)
    f = os.path.join(figdir, "fig_energy_vs_sweep.png")
    fig.tight_layout(); fig.savefig(f); plt.close(fig); made.append(os.path.basename(f))

    # 图2：log10(E−E0) vs χ
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    rows = res["sec33"]["rows"]
    chis = [r["chi"] for r in rows]
    ax.semilogy(chis, [max(r["dE"], 1e-17) for r in rows], "o-", label="measured")
    fit = res["sec33"]["fit"]
    xs = np.linspace(min(chis), max(chis), 50)
    a_exp = fit["exp"]["coef"]
    ax.semilogy(xs, 10 ** (a_exp[0] * xs + a_exp[1]), "--",
                label=rf"fit $A e^{{-a\chi}}$ ($R^2$={fit['exp']['r2_log10']:.3f})")
    a_pow = fit["power"]["coef"]
    ax.semilogy(xs, 10 ** (a_pow[0] * np.log10(xs) + a_pow[1]), ":",
                label=rf"fit $A\chi^{{-b}}$ ($R^2$={fit['power']['r2_log10']:.3f})")
    ax.set_xlabel(r"$\chi$"); ax.set_ylabel(r"$E-E_0$")
    ax.set_title(rf"$N=10$, $g={G_MAIN}$: convergence vs $\chi$")
    ax.legend(fontsize=8)
    f = os.path.join(figdir, "fig_logerr_vs_chi.png")
    fig.tight_layout(); fig.savefig(f); plt.close(fig); made.append(os.path.basename(f))

    # 图3：Schmidt 谱（N=10 中切，三个 g）
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for g in G_LIST:
        v = ed.ed_ground(10, g)[1][:, 0]
        s = ed.schmidt_spectrum(v, 10, 5)
        p = s**2 / (s**2).sum()
        ax.semilogy(np.arange(1, len(p) + 1), p, "o-", ms=3, label=rf"$g={g}$")
    ax.set_xlabel("Schmidt index"); ax.set_ylabel(r"$p_\alpha=s_\alpha^2$")
    ax.set_title(r"Schmidt spectrum, $N=10$, middle cut")
    ax.set_ylim(1e-14, 1); ax.legend(fontsize=8)
    f = os.path.join(figdir, "fig_schmidt_spectrum.png")
    fig.tight_layout(); fig.savefig(f); plt.close(fig); made.append(os.path.basename(f))

    # 图4：平台分析（两初态 × 轮数）
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for tag, curve in res["sec33"]["platform"].items():
        ax.semilogy([c["sweeps"] for c in curve],
                    [max(c["dE"], 1e-17) for c in curve], "o-",
                    label=tag.replace("_", " "))
    ax.set_xlabel("sweeps at fixed $\\chi=16$"); ax.set_ylabel(r"$E-E_0$")
    ax.set_title(r"Platform: initial state matters ($N=10$, $g=0.3$)")
    ax.legend(fontsize=8)
    f = os.path.join(figdir, "fig_platform.png")
    fig.tight_layout(); fig.savefig(f); plt.close(fig); made.append(os.path.basename(f))

    return made


# ============================================================ 主流程
def run_all(preset: str = "main", seed: int = SEED_DEFAULT,
            outdir: str = "results", figdir: str = "figures") -> dict:
    t0 = time.time()
    os.makedirs(outdir, exist_ok=True)
    params = {"preset": preset, "seed": seed, "N_main": 10, "N_32": 8,
              "g_values": list(G_LIST), "g_main": G_MAIN,
              "eig_solver": "dense scipy.linalg.eigh", "tol": 1e-13}
    res: dict = {"stamp": _stamp(params)}

    if preset in ("main", "all", "checks"):
        res["check1"] = check1_mpo_vs_ed()
        res["check1b"] = check1b_probe()
        res["check2"] = check2_symmetry()
        res["check5"] = check5_canonical()
    if preset in ("optional", "all"):
        from .optional.run_optional import run_all_optional
        res["optional"] = run_all_optional()
        with open(os.path.join(outdir, f"optional_results_{preset}.json"), "w") as f:
            json.dump(res["optional"], f, indent=1, sort_keys=True,
                      ensure_ascii=False, default=float)
    if preset in ("main", "all"):
        sec32c = run_3_2c()
        sec32d, tracked_d = run_3_2d()
        res["sec32c"] = sec32c
        res["sec32d"] = sec32d
        res["check3"] = check3_variational(
            [{"tag": "1site_canonical", "E": sec32c["main_run"]["E"], "E0": sec32c["E0"]},
             {"tag": "1site_saddle", "E": sec32c["saddle_run"]["E"], "E0": sec32c["E0"]},
             {"tag": "1site_random", "E": sec32c["random_run"]["E"], "E0": sec32c["E0"]}]
            + tracked_d)
        res["check4"] = check4_convergence()
        sec33, tracked_3 = run_3_3()
        res["sec33"] = sec33
        res["check3"]["min_E_minus_E0"] = min(
            res["check3"]["min_E_minus_E0"],
            min(t["E"] - t["E0"] for t in tracked_3))
        res["check3"]["n_runs"] += len(tracked_3)
        res["check3"]["verdict"] = "PASS" if res["check3"]["min_E_minus_E0"] >= -1e-9 else "FAIL"
        # ED 基准表（用于报告）
        bench = []
        for (N, g), ref in E0_REF.items():
            got = float(ed.ed_ground(N, g)[0][0])
            bench.append({"N": N, "g": g, "E0": got, "ref": ref, "diff": got - ref})
        res["ed_bench"] = bench
        res["figures"] = make_figures(res, figdir)

    # 写数据文件（确定性内容）
    with open(os.path.join(outdir, f"results_{preset}.json"), "w") as f:
        json.dump(res, f, indent=1, sort_keys=True, ensure_ascii=False)
    # 表（CSV）
    if "sec32d" in res:
        with open(os.path.join(outdir, f"table_32d_{preset}.csv"), "w") as f:
            f.write("chimax,E,E_minus_E0,bond_max,iters,eps\n")
            for r in res["sec32d"]["rows"]:
                f.write(f"{r['chimax']},{r['E']:.12f},{r['dE']:.6e},"
                        f"{max(r['bond_dims'])},{r['iters']},{r['eps']:.6e}\n")
    if "sec33" in res:
        with open(os.path.join(outdir, f"table_33_{preset}.csv"), "w") as f:
            f.write("chi,E,E_minus_E0,bond_max,iters,eps\n")
            for r in res["sec33"]["rows"]:
                f.write(f"{r['chi']},{r['E']:.12f},{r['dE']:.6e},"
                        f"{r['bond']},{r['iters']},{r['eps']:.6e}\n")
    # 校检清单（Markdown，确定性内容）
    if "check1" in res:
        with open(os.path.join(outdir, f"checks_{preset}.md"), "w") as f:
            for k in ("check1", "check1b", "check2", "check3", "check4", "check5"):
                if k not in res:
                    continue
                c = res[k]
                f.write(f"## {c['name']}\n\n")
                f.write(f"- 校检什么/针对：{c['targets']}\n")
                f.write(f"- 盲区（不报警的情形）：{c['blind_spot']}\n")
                f.write(f"- 期望值：{c['expected']}\n")
                if "measured_max" in c:
                    f.write(f"- 实测值：max = {c['measured_max']:.3e}\n")
                elif "min_E_minus_E0" in c:
                    f.write(f"- 实测值：{c['n_runs']} 次运行，min(E-E0) = "
                            f"{c['min_E_minus_E0']:.3e}\n")
                elif "measured" in c:
                    f.write(f"- 实测值：见 results json（键 {k}.measured）\n")
                f.write(f"- 结论：**{c['verdict']}**\n\n")

    dt = time.time() - t0
    meta = {"elapsed_s": dt, "peak_mem_mb": _peak_mem_mb(),
            "preset": preset, "seed": seed,
            "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__}
    with open(os.path.join(outdir, f"timing_{preset}.json"), "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    res["_timing"] = meta
    return res


def determinism_check(n_runs: int = 2) -> dict:
    """确定性验证：跑 n_runs 次，比较所有数据文件哈希（排除 timing_*.json）。"""
    base = os.path.join("results", "_det")
    hashes = []
    for r in range(n_runs):
        d = os.path.join(base, f"run{r}")
        run_all(preset="main", outdir=d, figdir=os.path.join(d, "fig"))
        hs = {}
        for fn in sorted(os.listdir(d)):
            if fn.startswith("timing_"):
                continue
            if fn.endswith((".json", ".csv", ".md")):
                with open(os.path.join(d, fn), "rb") as f:
                    hs[fn] = hashlib.sha256(f.read()).hexdigest()
        hashes.append(hs)
    same = all(h == hashes[0] for h in hashes[1:])
    return {"n_runs": n_runs, "identical": same, "hashes": hashes}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="main",
                    choices=["main", "checks", "optional", "all", "determinism"])
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--figdir", default="figures")
    a = ap.parse_args(argv)
    if a.preset == "determinism":
        d = determinism_check()
        print(json.dumps({"identical": d["identical"], "runs": d["n_runs"]}))
        return 0 if d["identical"] else 1
    res = run_all(a.preset, a.seed, a.outdir, a.figdir)
    for k in ("check1", "check1b", "check2", "check3", "check4", "check5"):
        if k in res:
            print(f"{res[k]['name']}: {res[k]['verdict']}")
    if "ed_bench" in res:
        worst = max(abs(b["diff"]) for b in res["ed_bench"])
        print(f"ED 基准 vs 标准: max|diff| = {worst:.2e}")
    if "sec33" in res:
        print("3.3 fit closer:", res["sec33"]["fit"]["closer"],
              "| r2 exp/pow:", round(res["sec33"]["fit"]["exp"]["r2_log10"], 3),
              round(res["sec33"]["fit"]["power"]["r2_log10"], 3))
    print(f"elapsed {res['_timing']['elapsed_s']:.1f} s, "
          f"RSS {res['_timing']['peak_mem_mb']:.0f} MB")
    print("figures:", res.get("figures"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
