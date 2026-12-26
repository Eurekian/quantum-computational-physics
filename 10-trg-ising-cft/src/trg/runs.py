# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""生产任务编排：3.1 / 3.2 / 校检1-5 / 拓展实验 1-2 的数据与图（全部带参数戳）。"""
from __future__ import annotations
import json
import math
import os
import time

import numpy as np

from .model import BETA_C, initial_tensor
from .exact import brute_force_partition, contract_torus_exact, onsager_free_energy
from . import rg as RG
from . import transfer as XF

STAMP_FIELDS = ("task", "beta", "Dcut", "n_steps", "mode", "deg_eps", "rounds")


def _stamp(task: str, **kw) -> str:
    parts = [f"# 10-trg-ising-cft v1.0 task={task}"]
    parts += [f"# {k}={v}" for k, v in kw.items()]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------- 3.1(a) 校检1
def run_small_lattice(outdir: str, Ls=(2, 3, 4), betas=(0.30, 0.44, 0.60)) -> dict:
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for L in Ls:
        N = L * L
        for b in betas:
            Zb = brute_force_partition(L, b)
            Zt = contract_torus_exact(L, b)
            r = Zt / Zb
            rows.append((L, N, b, Zt, Zb, r, r ** (1.0 / N),
                         (2 * math.cosh(b) ** 2) ** 0))  # 占位
    # 每格点常数的 L 依赖（收敛性）
    lines = [_stamp("check1_small_lattice", Ls=Ls, betas=betas,
                    note="ratio=Z_TN/Z_Ising brute(2N键); ratio^(1/N) 应随 L 收敛")]
    lines.append("L,N,beta,Z_TN,Z_Ising,ratio,ratio^(1/N)")
    for row in rows:
        lines.append(f"{row[0]},{row[1]},{row[2]:.4f},{row[3]:.8e},{row[4]:.8e},"
                     f"{row[5]:.8f},{row[6]:.8f}")
    with open(os.path.join(outdir, "check1_small_lattice.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    # 收敛判据：同 beta 下相邻 L 的 ratio^(1/N) 差
    conv = {}
    for b in betas:
        seq = [row[6] for row in rows if row[2] == b]
        conv[b] = max(abs(seq[i + 1] - seq[i]) for i in range(len(seq) - 1))
    summary = {"convergence_max_adjL_diff": conv,
               "L2_beta0.3_ratio": next(r[5] for r in rows if r[0] == 2 and abs(r[2] - 0.3) < 1e-9)}
    with open(os.path.join(outdir, "check1_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


# ---------------------------------------------------------------- 3.1(b,c) 校检2,3
def run_free_energy(outdir: str, betas=None, Dcuts=(8, 12, 16, 20),
                    n_steps: int = 25) -> dict:
    os.makedirs(outdir, exist_ok=True)
    if betas is None:
        betas = list(np.linspace(0.05, 0.85, 40)) + [0.9, 0.95, 1.0]
    # 校检2: 高温极限
    ht = []
    for b in (0.001, 0.01, 0.05):
        fe = onsager_free_energy(b)
        ht.append((b, fe, fe - math.log(2)))
    lines = [_stamp("check2_high_temp", expected="beta=0.01 -> 0.69325")]
    lines.append("beta,lnZ/N_exact")
    for b, fe, d in ht:
        lines.append(f"{b:.4f},{fe:.6f}")
    with open(os.path.join(outdir, "check2_high_temp.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 自由能扫描
    lines = [_stamp("free_energy", Dcuts=Dcuts, n_steps=n_steps,
                    note="fe_hw=式(3); fe_TN=Z守恒口径(=Onsager+ln c(beta))")]
    lines.append("beta,Dcut,fe_TRG,fe_Onsager,rel_err")
    maxerr = {d: 0.0 for d in Dcuts}
    for d in Dcuts:
        for b in betas:
            # 远离临界区(有能隙)收敛快, 减轮次省时; 临界窗口保持全精度
            nb = n_steps if abs(b - BETA_C) <= 0.15 else (10 if b > 0.85 else 12)
            res = RG.trg_iterate(float(b), d, nb)
            fe = res.free_energy_hw
            fon = onsager_free_energy(float(b))
            rel = abs(fe - fon) / max(abs(fon), 1e-12)
            maxerr[d] = max(maxerr[d], rel)
            lines.append(f"{b:.6f},{d},{fe:.10f},{fon:.10f},{rel:.3e}")
    with open(os.path.join(outdir, "free_energy_vs_beta.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 校检3: ln lambda_k 序列 + 无重整化 mutant
    res = RG.trg_iterate(BETA_C, 16, 12)
    lines = [_stamp("check3_lambda_seq", beta=BETA_C, Dcut=16, n_steps=12,
                    expected="首轮大, 后稳于-0.64附近")]
    lines.append("k,ln_lambda_k(=ln trM raw),ln_divisor,max_absT_before_div")
    for k, (ltr, ld, mx) in enumerate(zip(res.ln_trM, res.ln_divisor, res.max_abs), 1):
        lines.append(f"{k},{ltr:.6f},{ld:.6f},{mx:.6e}")
    with open(os.path.join(outdir, "check3_lambda_seq.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    res_bad = RG.trg_iterate(BETA_C, 16, 12, renorm=False)
    lines = [_stamp("check3_mutant_no_renorm", beta=BETA_C, Dcut=16,
                    expected="约第7轮 max|T| 溢出/巨大")]
    lines.append("k,ln_trM,max_absT")
    for k, (ltr, mx) in enumerate(zip(res_bad.ln_trM, res_bad.max_abs), 1):
        lines.append(f"{k},{ltr:.6f},{mx:.6e}")
    with open(os.path.join(outdir, "check3_mutant_no_renorm.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    overflow_round = next((k for k, mx in enumerate(res_bad.max_abs, 1)
                           if not np.isfinite(mx) or mx > 1e100), None)
    return {"max_rel_err_by_Dcut": maxerr,
            "check2_beta0.01": ht[1][1],
            "lambda_tail_mean": float(np.mean(res.ln_trM[2:])),
            "mutant_overflow_round": overflow_round,
            "mutant_max": float(np.max(res_bad.max_abs))}


# ---------------------------------------------------------------- 3.2 CFT
def run_cft(outdir: str, Dcuts=(8, 12, 16, 20, 24, 32), n_steps: int = 15,
            beta: float = BETA_C) -> dict:
    os.makedirs(outdir, exist_ok=True)
    lines = [_stamp("cft_scan", beta=beta, Dcuts=Dcuts, n_steps=n_steps,
                    mode="degenerate", n_eig_cap=30)]
    lines.append("Dcut,k,D,leakage,c,n_even,n_odd,"
                 "sig,eps,d2,d3,Delta_even_1..8,Delta_odd_1..6")
    best = {}
    for Dcut in Dcuts:
        T = initial_tensor(beta); grades = None
        for k in range(1, n_steps + 1):
            Tp, grades = RG.trg_step(T, grades, Dcut)
            ln_trM_raw = math.log(float(np.trace(RG.build_M_uniform(Tp))))
            T = Tp / math.exp(ln_trM_raw / 4)
            d = XF.cft_data(T, grades, n_eig=30, ln_trM_raw=ln_trM_raw)
            c = d["c_variants"]["cC_full"]
            sig = d["Delta_odd"][0] if d["n_odd"] else float("nan")
            eps = d["Delta_even"][1] if d["n_even"] > 1 else float("nan")
            d2 = d["Delta_even"][2] if d["n_even"] > 2 else float("nan")
            d3 = d["Delta_even"][3] if d["n_even"] > 3 else float("nan")
            lines.append(f"{Dcut},{k},{Tp.shape[0]},{d['leakage']:.2e},{c:.6f},"
                         f"{d['n_even']},{d['n_odd']},{sig:.6f},{eps:.6f},{d2:.6f},{d3:.6f},"
                         + ";".join(f"{x:.5f}" for x in d["Delta_even"][:8]) + ","
                         + ";".join(f"{x:.5f}" for x in d["Delta_odd"][:6]))
            best.setdefault(Dcut, []).append((k, c, sig, eps))
    with open(os.path.join(outdir, "cft_scan.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 校检5: 本征值个数明细
    lines = [_stamp("check5_spectrum_counts", beta=beta, n_eig_cap=30)]
    lines.append("Dcut,k,D,dim_even,n_even,dim_odd,n_odd,Delta_even_min")
    for Dcut in (8, 16, 32):
        T = initial_tensor(beta); grades = None
        for k in range(1, 11):
            Tp, grades = RG.trg_step(T, grades, Dcut)
            ln_trM_raw = math.log(float(np.trace(RG.build_M_uniform(Tp))))
            T = Tp / math.exp(ln_trM_raw / 4)
            d = XF.cft_data(T, grades, n_eig=30)
            lines.append(f"{Dcut},{k},{Tp.shape[0]},{d['dim_even']},{d['n_even']},"
                         f"{d['dim_odd']},{d['n_odd']},{d['Delta_even'][0] if d['n_even'] else float('nan'):.2e}")
    with open(os.path.join(outdir, "check5_spectrum_counts.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    ref = best.get(32, [])
    at7 = ref[6] if len(ref) >= 7 else (None,)
    return {"c_at_D32_k7": at7[1], "sig_at_D32_k7": at7[2], "eps_at_D32_k7": at7[3]}


def run_naive_vs_degenerate(outdir: str, Dcut: int = 32, n_steps: int = 9,
                            beta: float = BETA_C) -> dict:
    """3.2 核心问题：朴素 SVD vs 简并处理。两种读数口径：
    (a) 宇称分块谱（degenerate 下 σ=odd[0]；naive 下宇称被破坏，记录泄漏与错位）
    (b) 不分块全谱第二能级（两模式均可读，对照截断误差本身）"""
    os.makedirs(outdir, exist_ok=True)
    out = {}
    lines = [_stamp("naive_vs_degenerate", beta=beta, Dcut=Dcut, n_steps=n_steps)]
    lines.append("mode,k,D,leakage,par_sig,par_eps,full_sig")
    for mode in ("degenerate", "naive"):
        T = initial_tensor(beta); grades = None
        for k in range(1, n_steps + 1):
            Tp, grades = RG.trg_step(T, grades, Dcut, mode=mode)
            ln_trM_raw = math.log(float(np.trace(RG.build_M_uniform(Tp))))
            T = Tp / math.exp(ln_trM_raw / 4)
            d = XF.cft_data(T, grades, n_eig=30)
            sig = d["Delta_odd"][0] if d["n_odd"] else float("nan")
            eps = d["Delta_even"][1] if d["n_even"] > 1 else float("nan")
            R = XF.row_transfer(T)
            ev = np.linalg.eigvals(R)
            ev2 = ev[np.argsort(-np.abs(ev))] ** 2
            full_sig = -math.log(abs(ev2[1]) / abs(ev2[0])) / (2 * math.pi)
            lines.append(f"{mode},{k},{Tp.shape[0]},{d['leakage']:.2e},"
                         f"{sig:.6f},{eps:.6f},{full_sig:.6f}")
            out.setdefault(mode, []).append((k, sig, eps, d["leakage"], full_sig))
    with open(os.path.join(outdir, "naive_vs_degenerate.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return out


# ---------------------------------------------------------------- 拓展
def run_optional_offcritical(outdir: str, betas=(0.35, 0.55), Dcut: int = 16,
                             n_steps: int = 9) -> dict:
    os.makedirs(outdir, exist_ok=True)
    lines = [_stamp("optional1_offcritical", betas=betas, Dcut=Dcut, n_steps=n_steps)]
    lines.append("beta,k,sig,eps,gap=ln(lam0/lam1)_odd_sector")
    res = {}
    for b in betas:
        T = initial_tensor(b); grades = None
        res[b] = []
        for k in range(1, n_steps + 1):
            Tp, grades = RG.trg_step(T, grades, Dcut)
            ln_trM_raw = math.log(float(np.trace(RG.build_M_uniform(Tp))))
            T = Tp / math.exp(ln_trM_raw / 4)
            d = XF.cft_data(T, grades, n_eig=30)
            sig = d["Delta_odd"][0] if d["n_odd"] else float("nan")
            eps = d["Delta_even"][1] if d["n_even"] > 1 else float("nan")
            # 奇块内谱隙 -> 关联长度
            lam_ratio = math.exp(-2 * math.pi * d["Delta_odd"][1]) if d["n_odd"] > 1 else float("nan")
            xi = 1.0 / (-math.log(lam_ratio)) if lam_ratio and 0 < lam_ratio < 1 else float("inf")
            lines.append(f"{b},{k},{sig:.6f},{eps:.6f},{d['Delta_odd'][1] if d['n_odd']>1 else float('nan'):.6f},{xi:.4f}")
            res[b].append((k, sig, eps, xi))
    with open(os.path.join(outdir, "optional1_offcritical.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return res


def run_optional_scaling(outdir: str, Dcuts=(6, 8, 10, 12, 16, 20, 24, 32),
                         k_ref: int = 7, beta: float = BETA_C) -> dict:
    os.makedirs(outdir, exist_ok=True)
    lines = [_stamp("optional2_error_scaling", beta=beta, k_ref=k_ref)]
    lines.append("Dcut,D,k,sig,err=sig-0.125")
    rows = []
    for Dcut in Dcuts:
        T = initial_tensor(beta); grades = None
        sig = float("nan")
        for k in range(1, k_ref + 1):
            Tp, grades = RG.trg_step(T, grades, Dcut)
            ln_trM_raw = math.log(float(np.trace(RG.build_M_uniform(Tp))))
            T = Tp / math.exp(ln_trM_raw / 4)
            if k == k_ref:
                d = XF.cft_data(T, grades, n_eig=30)
                sig = d["Delta_odd"][0] if d["n_odd"] else float("nan")
        rows.append((Dcut, Tp.shape[0], k_ref, sig, sig - 0.125))
        lines.append(f"{Dcut},{Tp.shape[0]},{k_ref},{sig:.6f},{sig - 0.125:.6f}")
    with open(os.path.join(outdir, "optional2_error_scaling.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return {"rows": rows}
