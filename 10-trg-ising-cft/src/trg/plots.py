# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""图件生成（第5步图件关的前置；每张图的数据均来自 results/ 的 csv）"""
from __future__ import annotations
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .model import BETA_C
from .exact import onsager_free_energy

plt.rcParams.update({"font.size": 11, "figure.dpi": 150, "savefig.bbox": "tight",
                     "font.sans-serif": ["PingFang SC", "Hiragino Sans GB",
                                          "Arial Unicode MS", "DejaVu Sans"],
                     "axes.unicode_minus": False})


def _load_csv(path):
    rows, header = [], None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if header is None:
                header = parts
                continue
            rows.append([p for p in parts])
    return header, rows


def make_all_plots(outdir: str) -> dict:
    made = []

    # ---- 图1: 小格精确对照 ----
    p = os.path.join(outdir, "check1_small_lattice.csv")
    if os.path.exists(p):
        hdr, rows = _load_csv(p)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for b in (0.3, 0.44, 0.6):
            Ls = [int(r[0]) for r in rows if abs(float(r[2]) - b) < 1e-9]
            ys = [float(r[6]) for r in rows if abs(float(r[2]) - b) < 1e-9]
            ax.plot(Ls, ys, "o-", label=fr"$\beta={b}$")
        ax.set_xlabel("L"); ax.set_ylabel(r"$(Z_{TN}/Z_{Ising})^{1/N}$")
        ax.set_xticks(Ls)
        ax.set_title("校检1：每格点常数随 L 收敛（不指数增长）")
        ax.legend(); ax.grid(alpha=.3)
        fig.savefig(os.path.join(outdir, "fig1_small_lattice.png")); plt.close(fig)
        made.append("fig1")

    # ---- 图2: 自由能 ----
    p = os.path.join(outdir, "free_energy_vs_beta.csv")
    if os.path.exists(p):
        hdr, rows = _load_csv(p)
        data = {}
        for r in rows:
            d = int(r[1])
            data.setdefault(d, []).append((float(r[0]), float(r[2]), float(r[3])))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        betas = sorted({float(r[0]) for r in rows})
        a1.plot(betas, [onsager_free_energy(b) for b in betas], "k-", lw=2,
                label="Onsager 精确解")
        for d in sorted(data):
            pts = sorted(data[d])
            a1.plot([x[0] for x in pts], [x[1] for x in pts], "--", label=f"TRG $D_{{cut}}$={d}")
        a1.axvline(BETA_C, color="gray", ls=":", lw=1)
        a1.set_xlabel(r"$\beta$"); a1.set_ylabel(r"$\ln Z/N$")
        a1.set_title("自由能（式(3)与精确解"); a1.legend(fontsize=8); a1.grid(alpha=.3)
        for d in sorted(data):
            pts = sorted(data[d])
            a2.semilogy([x[0] for x in pts], [max(abs(x[1]-x[2])/max(abs(x[2]),1e-12), 1e-16)
                                              for x in pts], "o-", ms=3, label=f"$D_{{cut}}$={d}")
        a2.axvline(BETA_C, color="gray", ls=":", lw=1)
        a2.set_xlabel(r"$\beta$"); a2.set_ylabel("相对误差")
        a2.set_title("误差随 $D_{{cut}}$ 收敛"); a2.legend(fontsize=8); a2.grid(alpha=.3)
        fig.savefig(os.path.join(outdir, "fig2_free_energy.png")); plt.close(fig)
        made.append("fig2")

    # ---- 图3: ln lambda_k ----
    p = os.path.join(outdir, "check3_lambda_seq.csv")
    p2 = os.path.join(outdir, "check3_mutant_no_renorm.csv")
    if os.path.exists(p):
        hdr, rows = _load_csv(p)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        ks = [int(r[0]) for r in rows]
        a1.plot(ks, [float(r[1]) for r in rows], "o-", label=r"$\ln\lambda_k=\ln\,{\rm tr}\,M_k$")
        a1.axhline(-0.64, color="r", ls="--", label="期望 −0.64")
        a1.set_xlabel("迭代轮数 k"); a1.set_title(r"重整化因子序列（$\beta_c$, $D_{cut}$=16）")
        a1.legend(); a1.grid(alpha=.3)
        if os.path.exists(p2):
            hdr2, rows2 = _load_csv(p2)
            ks_all = [int(r[0]) for r in rows2]
            ks, vals, k_inf = [], [], None
            for r in rows2:
                v = float(r[2])
                if np.isfinite(v):
                    ks.append(int(r[0])); vals.append(v)
                else:
                    k_inf = int(r[0])
            a2.semilogy(ks, vals, "s-", color="tab:red", label=r"$\max|T'|$（有限轮）")
            if k_inf is not None:
                a2.scatter([k_inf], [vals[-1]], marker="x", s=80, color="k")
                a2.annotate(f"第{k_inf}轮 $\\to\\infty$（float64 溢出）",
                            xy=(k_inf, vals[-1]), xycoords="data",
                            xytext=(0.25, 0.78), textcoords="axes fraction",
                            ha="left", va="center",
                            arrowprops=dict(arrowstyle="->", lw=1), fontsize=10)
            a2.set_xlabel("迭代轮数 k"); a2.set_ylabel(r"$\max|T'|$")
            a2.set_ylim(1, 3e220)
            a2.set_title("不做第3步 → 溢出"); a2.legend(loc="lower right"); a2.grid(alpha=.3)
        fig.savefig(os.path.join(outdir, "fig3_lambda_seq.png")); plt.close(fig)
        made.append("fig3")

    # ---- 图4: 标度维数谱（偶/奇两列）+ c 收敛 ----
    p = os.path.join(outdir, "cft_scan.csv")
    if os.path.exists(p):
        hdr, rows = _load_csv(p)
        k_ref, d_ref = 7, 32
        row = next((r for r in rows if int(r[0]) == d_ref and int(r[1]) == k_ref), None)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.6),
                                     gridspec_kw={"width_ratios": [1, 1.4]})
        if row:
            De = [float(x) for x in row[11].split(";") if x]
            Do = [float(x) for x in row[12].split(";") if x]
            rng = np.random.default_rng(0)
            a1.scatter(np.zeros(len(De)), De, marker="o", color="tab:blue", label=r"$\Delta_{even}$")
            a1.scatter(np.ones(len(Do)), Do, marker="s", color="tab:orange", label=r"$\Delta_{odd}$")
            for lvl, ex in ((0, "0"), (1, "1"), (2, "2"), (3, "3")):
                a1.axhline(lvl, color="gray", lw=.5)
            for lvl, lab in ((1/8, "1/8"), (9/8, "1+1/8")):
                a1.axhline(lvl, color="gray", lw=.5, ls="--")
            a1.set_xlim(-.5, 2); a1.set_ylim(-0.09, 5)
            a1.set_xticks([0, 1]); a1.set_xticklabels(["even", "odd"])
            a1.set_ylabel(r"$\Delta$")
            a1.set_title(fr"标度维数谱 ($D_{{cut}}$=32, 第{k_ref}轮)")
            a1.legend(); a1.grid(alpha=.3, axis="y")
        data = {}
        for r in rows:
            d = int(r[0])
            data.setdefault(d, []).append((int(r[1]), float(r[4])))
        for d in sorted(data):
            pts = [p for p in data[d] if p[0]>=2]
            a2.plot([x[0] for x in pts], [x[1] for x in pts], "o-", ms=3, label=f"$D_{{cut}}$={d}")
        a2.axhline(0.5, color="k", ls="--", lw=1, label="精确 c=1/2")
        a2.axhspan(0.49, 0.51, color="gray", alpha=.15)
        a2.set_xlabel("迭代轮数 k"); a2.set_ylabel("c")
        a2.set_title(r"中心荷 $c=(6/\pi)(\ln\lambda_0-\ln\lambda_{norm})$ 随轮数漂移")
        a2.legend(fontsize=8); a2.grid(alpha=.3); a2.set_xlim(1.8, max(int(r[1]) for r in rows)+0.3); a2.set_ylim(min(0.15, min(float(r[4]) for r in rows if int(r[1])>=2)-0.03), max(0.78, max(float(r[4]) for r in rows if int(r[1])>=2)+0.03)); a2.set_title("中心荷随轮数漂移（第 2 轮起）")
        fig.savefig(os.path.join(outdir, "fig4_spectrum_c.png")); plt.close(fig)
        made.append("fig4")

    # ---- 图5: c & Delta_sigma 随 Dcut 收敛 + 拓展实验 2 标度 ----
    p = os.path.join(outdir, "cft_scan.csv")
    p2 = os.path.join(outdir, "optional2_error_scaling.csv")
    if os.path.exists(p):
        hdr, rows = _load_csv(p)
        by_D = {}
        for r in rows:
            d = int(r[0])
            by_D.setdefault(d, []).append((int(r[1]), float(r[4]), float(r[7])))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        Ds = sorted(by_D)
        a1.errorbar(Ds, [np.mean([x[1] for x in by_D[d] if 5 <= x[0] <= 10]) for d in Ds],
                    yerr=[np.std([x[1] for x in by_D[d] if 5 <= x[0] <= 10]) for d in Ds],
                    fmt="o-", capsize=3, label=r"$c$ (5–10轮均值±std)")
        a1.axhline(0.5, color="k", ls="--", label="c=1/2")
        a1.set_xlabel(r"$D_{cut}$"); a1.set_title("c 随 $D_{cut}$ 收敛")
        a1.legend(); a1.grid(alpha=.3)
        a1b = a1.twinx()
        a1b.plot(Ds, [np.mean([x[2] for x in by_D[d] if 5 <= x[0] <= 10]) for d in Ds],
                 "s--", color="tab:orange", label=r"$\Delta_\sigma$")
        a1b.axhline(0.125, color="tab:orange", ls=":", label=r"$1/8$（精确）")
        a1b.set_ylabel(r"$\Delta_\sigma$", color="tab:orange")
        a1b.tick_params(axis="y", colors="tab:orange")
        h1, l1 = a1.get_legend_handles_labels()
        h2, l2 = a1b.get_legend_handles_labels()
        a1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
        if os.path.exists(p2):
            hdr2, rows2 = _load_csv(p2)
            Dd = [int(r[0]) for r in rows2]
            err = [abs(float(r[4])) for r in rows2]
            a2.semilogy(Dd, err, "o-", label=r"$|\Delta_\sigma(D_{cut})-1/8|$")
            lnD = np.log(Dd)
            # 对照 e^{-c (ln D)^2}
            for cc in (0.15, 0.3, 0.6):
                a2.semilogy(Dd, err[-1] * np.exp(-cc * (lnD ** 2 - lnD[-1] ** 2)),
                            "--", lw=1, label=fr"$\propto e^{{-{cc}(\ln D)^2}}$")
            a2.set_xlabel(r"$D_{cut}$"); a2.set_title(r"拓展实验 2：误差随 $D_{cut}$ 的标度")
            a2.legend(fontsize=8); a2.grid(alpha=.3, which="both")
        fig.subplots_adjust(wspace=0.52)
        fig.savefig(os.path.join(outdir, "fig5_convergence.png")); plt.close(fig)
        made.append("fig5")

    # ---- 图6: 拓展实验 1 偏离临界点 ----
    p = os.path.join(outdir, "optional1_offcritical.csv")
    if os.path.exists(p):
        hdr, rows = _load_csv(p)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for b in {float(r[0]) for r in rows}:
            pts = [(int(r[1]), float(r[2]), float(r[3])) for r in rows if abs(float(r[0]) - b) < 1e-9]
            ax.plot([x[0] for x in pts], [x[1] for x in pts], "o-", label=fr"$\beta={b}$: $\Delta_1$")
            ax.plot([x[0] for x in pts], [x[2] for x in pts], "s--", label=fr"$\beta={b}$: $\Delta_2$")
        ax.axhline(0.125, color="gray", ls=":", lw=1)
        ax.annotate("β=0.55: Δ₁→0 = 低温相 Z₂破缺\n的（近）简并基态（物理信号）",
                    xy=(8.6, 0.06), xytext=(4.35, 0.38), fontsize=9, color="tab:green",
                    arrowprops=dict(arrowstyle="->", color="tab:green", lw=1))
        ax.set_xlabel("迭代轮数 k"); ax.set_ylabel(r"$\Delta$")
        ax.set_title("拓展实验 1：偏离临界点——谱随轮数漂移，无稳定标度维数")
        ax.legend(fontsize=8); ax.grid(alpha=.3)
        fig.savefig(os.path.join(outdir, "fig6_offcritical.png")); plt.close(fig)
        made.append("fig6")

    # ---- 图7: naive vs degenerate ----
    p = os.path.join(outdir, "naive_vs_degenerate.csv")
    if os.path.exists(p):
        hdr, rows = _load_csv(p)
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        # 列: mode(0),k(1),D(2),leakage(3),par_sig(4),par_eps(5),full_sig(6)
        for mode, color, mk in (("degenerate", "tab:blue", "o"), ("naive", "tab:red", None)):
            pts = [(int(r[1]), float(r[6])) for r in rows if r[0] == mode]
            if mk:
                ax.plot([x[0] for x in pts], [x[1] for x in pts], "-", color=color,
                        marker=mk, label=f"{mode}: 全谱第二能级 $\\Delta_1$")
            else:  # naive 与 degenerate 完全重合 -> 空心大 marker 叠画以可见
                ax.plot([x[0] for x in pts], [x[1] for x in pts], "o", mfc="none",
                        mec=color, mew=1.6, ms=9, label=f"{mode}: 全谱 $\\Delta_1$（重合）")
        pts_e = [(int(r[1]), float(r[4])) for r in rows
                 if r[0] == "degenerate" and np.isfinite(float(r[4]))]
        ax.plot([x[0] for x in pts_e], [x[1] for x in pts_e], "s--", color="tab:blue",
                alpha=.7, label="degenerate: 宇称奇块 $\\Delta_\\sigma$")
        ax.axhline(0.125, color="k", ls="--", lw=1, label="1/8")
        ax.text(0.02, 0.045,
                "naive: 奇块为空（$\\Delta_\\sigma$=NaN）—— 此模式未追踪宇称，\n"
                "全谱 $\\Delta_1$ 与 degenerate 逐轮重合（在表格输出精度内）",
                transform=ax.transAxes, fontsize=10, color="black", va="bottom")
        ax.set_xlabel("迭代轮数 k"); ax.set_ylabel(r"$\Delta$")
        ax.set_title(r"朴素 SVD vs 简并处理（$D_{cut}$=32）")
        ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(0.98, 0.82))
        ax.set_ylim(-0.008, 0.14); ax.grid(alpha=.3)
        fig.savefig(os.path.join(outdir, "fig7_naive_vs_degenerate.png")); plt.close(fig)
        made.append("fig7")

    return {"figures": made}
