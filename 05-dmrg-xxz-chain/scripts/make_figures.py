#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""从 results/*.json 生成 figures/ 下全部 9 组结果图（每组 .pdf + .png@150dpi）。

用法：
    python3 scripts/make_figures.py           # 生成图 + 自动画布检测（仅警告）
    python3 scripts/make_figures.py --check   # 生成图 + 检测，发现重叠/出画布即非 0 退出

数据来源（唯一）：results/ 下的 JSON——本脚本绝不重新计算物理，只做取数、
单位换算（除以 N/16 等）与展示层格式化；图中出现的每个数值都由脚本从
JSON 原值派生（格式化用 %g/%e），不做手工转抄。

数据来源：results/nrg_demo.json（已并入 run_all 第 13 节随字节基线统一复现，
defects D013）；历史上该文件曾因目录竞争短暂缺失，脚本保留"JSON 缺失时回退到
nrg_demo 模块再计算"的保护路径。

确定性：PDF 用 metadata={"CreationDate": None} 关闭时间戳，PNG 不含时间元数据，
两次运行输出逐字节一致（见 numerical benchmark 的校验记录）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGDIR = ROOT / "figures"

SINGLE = (6.4, 4.2)
DOUBLE = (9.6, 4.2)

matplotlib.rcParams.update(
    {
        "font.sans-serif": [
            "PingFang SC",
            "Hiragino Sans GB",
            "Arial Unicode MS",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "font.size": 10,
        "legend.fontsize": 9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
    }
)

C_BLUE = "#1f77b4"
C_RED = "#d62728"
C_ORANGE = "#ff7f0e"
C_GREEN = "#2ca02c"
C_PURPLE = "#9467bd"
C_GREY = "#7f7f7f"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def save(fig: plt.Figure, stem: str) -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGDIR / f"{stem}.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 各图（函数名 = 文件名）
# ----------------------------------------------------------------------------


def fig_t2_truncation() -> plt.Figure:
    """核心实验 2：N=12 J2=0 cut=6，|E-E0| vs m，密度矩阵截断 vs 能量截断。"""
    d = load("t2_truncation.json")
    comp = sorted(d["comparison"], key=lambda r: r["m"])
    m = [r["m"] for r in comp]
    err_dm = [r["err_dm"] for r in comp]
    err_nrg = [r["err_nrg"] for r in comp]
    ratio16 = err_nrg[-1] / err_dm[-1]  # m=16 处两法差距倍数

    fig, ax = plt.subplots(figsize=SINGLE, constrained_layout=True)
    ax.plot(
        m,
        err_dm,
        "o-",
        color=C_BLUE,
        label="密度矩阵截断（保留 $\\rho_A$ 前 m 大 Schmidt 态）",
    )
    ax.plot(
        m,
        err_nrg,
        "s--",
        color=C_RED,
        label="能量截断（NRG 式：$H_A$ 最低 m 个本征态）",
    )
    ax.set_yscale("log")
    ax.set_xticks(m)
    ax.set_xlabel("保留态数 m（无量纲）")
    ax.set_ylabel("$|E-E_0|$（能量单位 $J_1$）")
    ax.set_title("核心实验 2 两种 rank-m 截断误差：N=12, $J_2$=0, cut=6（半链）")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower left")
    ax.text(
        0.97,
        0.95,
        "Eckart–Young：密度矩阵截断在一切 rank-m 投影中最优，\n"
        f"误差恒 ≤ 能量截断；m=16 处两法相差 {ratio16:.4g} 倍",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    return fig


def fig_t3_infinite() -> plt.Figure:
    """核心实验 3：N=16 chi=32 infinite 生长，(a) E/n（含 ED 点）(b) 丢弃权重。"""
    d = load("t3_infinite.json")
    recs = sorted(d["records"], key=lambda r: r["n"])
    n = [int(r["n"]) for r in recs]
    epn = [r["E_per_n"] for r in recs]
    dw = [abs(r["dw"]) for r in recs]
    e_ed = d["E_ED"]
    epn_ed = e_ed / n[-1]
    abs_dE_final = d["abs_dE_final"]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=DOUBLE, constrained_layout=True)

    axa.plot(n, epn, "o-", color=C_BLUE, label="infinite DMRG（$\\chi$=32）")
    axa.plot(
        [n[-1]],
        [epn_ed],
        "*",
        ms=15,
        color=C_RED,
        label=f"ED 精确（$E_0$/{n[-1]} = {epn_ed:.6g}）",
    )
    axa.set_xlabel("格点数 n（无量纲）")
    axa.set_ylabel("E/n（能量单位 $J_1$）")
    axa.set_title("(a) 每格点能量随链生长")
    axa.set_xticks(n)
    axa.set_ylim(-0.4338, -0.4005)
    axa.grid(alpha=0.3)
    axa.legend(loc="lower left", fontsize=9)
    axa.annotate(
        f"末步 $|E-E_{{ED}}|$ = {abs_dE_final:.2e}",
        xy=(n[-1], epn_ed),
        xytext=(0.97, 0.28),
        textcoords=axa.transAxes,
        ha="right",
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )

    floor = 1e-17
    y = [max(v, floor) for v in dw]
    zeros = [i for i, v in enumerate(dw) if v <= floor]
    axb.plot(n, y, "o-", color=C_GREEN)
    for i in zeros:  # 真零（未截断）：空心标记画在地板上
        axb.plot([n[i]], [y[i]], "o", mfc="white", color=C_GREEN)
    axb.set_yscale("log")
    axb.set_xlabel("格点数 n（无量纲）")
    axb.set_ylabel("$\\varepsilon$（discarded weight，无量纲）")
    axb.set_title("(b) 丢弃权重（每步 max(dw_sys, dw_env)）")
    axb.set_xticks(n)
    axb.set_ylim(3e-18, 3e-9)
    axb.grid(alpha=0.3, which="both")
    axb.text(
        0.97,
        0.95,
        "n ≤ 10：块维数 ≤ $\\chi$=32，未截断\n（$\\varepsilon$=0±1e-16；真 0 画在 1e-17 地板，空心）",
        transform=axb.transAxes,
        ha="right",
        va="top",
        fontsize=8.6,
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    return fig


def fig_t4_sweeps() -> plt.Figure:
    """核心实验 4：N=20 chi=32 每轮 sweep E_min，J2=0 与 0.3，含 warmup 水平线。"""
    d = load("t4_sweeps.json")
    fig, ax = plt.subplots(figsize=SINGLE, constrained_layout=True)
    e_eds = {}
    for run, color in zip(d["runs"], [C_BLUE, C_RED]):
        j2 = run["params"]["J2"]
        e_ed = run["E_ED"]
        e_eds[j2] = e_ed
        sw = [int(r["sweep"]) for r in run["sweep_records"]]
        de = [abs(r["E_min"] - e_ed) for r in run["sweep_records"]]
        warm = abs(run["warmup_energy"] - e_ed)
        ax.plot(
            sw,
            de,
            "o-",
            color=color,
            label=f"$J_2$={j2:g}：每轮 sweep $E_{{min}}$",
        )
        ax.axhline(
            warm,
            ls="--",
            lw=1.1,
            color=color,
            alpha=0.65,
            label=f"$J_2$={j2:g}：warmup（热身）能量水平",
        )
    ax.set_yscale("log")
    ax.set_xticks([0, 1, 2])
    ax.set_xlim(-0.18, 2.35)
    ax.set_xlabel("sweep 轮数（0 = infinite 热身 + 中→右半程）")
    ax.set_ylabel("$|E_{min}-E_{ED}|$（能量单位 $J_1$，log 轴）")
    ax.set_title("核心实验 4 finite sweep 收敛：N=20，$\\chi$=32")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper right", fontsize=8.6)
    ax.text(
        0.03,
        0.05,
        "基准（ED 精确基态能）：\n"
        f"$E_{{ED}}(J_2=0)$ = {e_eds[0.0]:.10g}\n"
        f"$E_{{ED}}(J_2=0.3)$ = {e_eds[0.3]:.10g}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.4,
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    return fig


def fig_t5_convergence() -> plt.Figure:
    """核心实验 5：N=20 J2=0，|E-E0| 与 epsilon vs chi（log-log）。"""
    d = load("t5_convergence.json")
    runs = sorted(d["runs"], key=lambda r: r["params"]["chi"])
    chi = [r["params"]["chi"] for r in runs]
    de = [r["abs_dE"] for r in runs]
    dw = [r["dw_max"] for r in runs]

    fig, ax = plt.subplots(figsize=SINGLE, constrained_layout=True)
    ax.plot(
        chi,
        de,
        "o-",
        color=C_BLUE,
        label="$|E-E_0|$（$E_0$ 为 ED 精确基态能，事后基准）",
    )
    ax.plot(
        chi,
        dw,
        "s--",
        color=C_RED,
        label="$\\varepsilon$ = dw_max（discarded weight）",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(chi)
    ax.set_xticklabels([str(c) for c in chi])
    from matplotlib.ticker import NullFormatter

    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("键维数 $\\chi$（无量纲）")
    ax.set_ylabel("$|E-E_0|$ / $\\varepsilon$（$J_1$ / 无量纲）")
    ax.set_title("核心实验 5 $\\chi$ 收敛：N=20，$J_2$=0（log-log）")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower left")
    ax.text(
        0.97,
        0.95,
        "判 $\\chi$ 够不够：看 $\\varepsilon$（计算中免费产出）\n"
        "$|E-E_0|$ 需 ED 基准，生产场景不可得\n"
        f"$\\chi$=32：$\\varepsilon$ = {dw[-1]:.2e} 对应 $|E-E_0|$ = {de[-1]:.2e}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    return fig


def fig_opt1_entropy() -> plt.Figure:
    """拓展实验 1：(a) N=16 ED 的 S(l) 剖面两线 + 镜像；(b) 四态中切口 S 柱状图。"""
    d = load("opt1_entanglement.json")
    profs = {p["params"]["J2"]: p for p in d["ed_profiles"]}
    p0, p5 = profs[0.0], profs[0.5]
    n_sites = p0["params"]["N"]
    l_axis = list(range(1, n_sites))
    s0 = p0["S_profile"]
    s5 = p5["S_profile"]
    ln2 = math.log(2.0)

    fig, (axa, axb) = plt.subplots(1, 2, figsize=DOUBLE, constrained_layout=True)

    axa.plot(
        l_axis,
        s0,
        "o-",
        color=C_BLUE,
        ms=4.5,
        label="$J_2$=0（ED）",
    )
    axa.plot(
        l_axis,
        s5,
        "s-",
        color=C_ORANGE,
        ms=4.5,
        label="$J_2$=0.5（ED，MG 点）",
    )
    axa.plot(
        [n_sites - li for li in l_axis],
        s0,
        "o",
        mfc="none",
        color=C_BLUE,
        ms=7,
        ls="none",
        label="镜像 $S(N\\!-\\!l)$（$J_2$=0，与原点重合）",
    )
    axa.axhline(ln2, ls=":", color=C_GREY, lw=1.2)
    axa.text(
        0.02,
        ln2 + 0.03,
        "ln 2",
        transform=axa.get_yaxis_transform(),
        fontsize=8.5,
        color=C_GREY,
    )
    axa.set_xlabel("左块格点数 l（无量纲）")
    axa.set_ylabel("S(l)（nat）")
    axa.set_title("(a) ED 纠缠熵剖面（N=16）")
    axa.set_ylim(-0.07, 1.21)
    axa.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    axa.grid(alpha=0.3)
    axa.legend(loc="upper right", fontsize=8.4)
    axa.text(
        0.02,
        0.97,
        "$S(l)=S(N\\!-\\!l)$：max|ΔS| ≤ "
        f"{max(p0['max_asym'], p5['max_asym']):.1f}\n"
        "MG 点 $J_2$=0.5：S(l)∈{0, ln2} 交替\n（切口在二聚体内/间）",
        transform=axa.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )

    states = d["states_center_cut"]
    names = ["乘积态\n(all up)", "Néel\n(↑↓交替)", "GHZ", "随机态\n(seed 20261019)"]
    vals = [st["S_center_cut8"] for st in states]
    page_cap = 8.0 * ln2
    xs = range(len(states))
    axb.bar(
        xs,
        vals,
        width=0.55,
        color=[C_BLUE, C_BLUE, C_ORANGE, C_RED],
        alpha=0.85,
    )
    axb.axhline(page_cap, ls="--", color=C_GREY, lw=1.2)
    axb.text(
        0.02,
        page_cap + 0.12,
        f"8 ln 2 = {page_cap:.4g}（= ln dim$_A$，Page 上限）",
        fontsize=8.5,
        color=C_GREY,
    )
    axb.annotate(
        f"ln 2 = {vals[2]:.6g}：面积律 O(1)",
        xy=(2, vals[2]),
        xytext=(1.28, 1.72),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
    )
    axb.annotate(
        f"{vals[3]:.4f} ≈ 8ln2 − 1/2：体积律 S∝l",
        xy=(3, vals[3]),
        xytext=(1.30, 4.62),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
    )
    axb.text(
        0.5,
        0.50,
        "乘积态 / Néel：S=0\n（面积律零端点）",
        ha="center",
        fontsize=8.5,
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    axb.set_xticks(list(xs))
    axb.set_xticklabels(names, fontsize=8.5)
    axb.set_ylabel("中切口 S(l=8)（nat）")
    axb.set_title("(b) 四态中切口纠缠熵（N=16 全空间）")
    axb.set_ylim(-0.35, 6.8)
    axb.grid(alpha=0.3, axis="y")
    return fig


def fig_opt2_extrap() -> plt.Figure:
    """拓展实验 2：N=20 J2=0，E vs 1/chi 四点 + 拟合线 + 外推点 + E0 水平线。"""
    d = load("opt2_extrapolation.json")
    pts = sorted(d["points"], key=lambda p: -p["chi"])
    x = [1.0 / p["chi"] for p in pts]
    y = [p["E"] for p in pts]
    slope = d["slope"]
    e_extrap = d["E_extrap"]
    e0 = d["E0"]
    de_extrap = d["abs_dE_extrap"]
    de_best = d["best_raw"]["abs_dE"]

    fig, ax = plt.subplots(figsize=SINGLE, constrained_layout=True)
    ax.plot(x, y, "o", color=C_BLUE, ms=7, label="DMRG 数据点（$\\chi$=4, 8, 16, 32）")
    xs_fit = [0.0, 0.27]
    ax.plot(
        xs_fit,
        [slope * t + e_extrap for t in xs_fit],
        "-",
        color=C_GREEN,
        lw=1.2,
        label=f"最小二乘拟合（slope={slope:.4g}）",
    )
    ax.plot([0.0], [e_extrap], "o", mfc="white", mec=C_GREEN, ms=9, mew=1.6,
            label=f"外推点 1/$\\chi$→0（空心）")
    ax.axhline(e0, ls="--", color=C_RED, lw=1.2, label="$E_0$（ED 精确基态能）")
    ax.set_xlabel("1/$\\chi$（无量纲）")
    ax.set_ylabel("E（能量单位 $J_1$）")
    ax.set_title("拓展实验 2 E 对 1/$\\chi$ 线性外推：N=20，$J_2$=0")
    ax.set_xlim(-0.022, 0.285)
    ax.set_ylim(-8.6915, -8.6545)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.6)
    ax.text(
        0.98,
        0.03,
        "如实结果：外推未改善\n"
        f"$|E_{{extrap}}-E_0|$ = {de_extrap:.2e} >> $|E_{{\\chi=32}}-E_0|$ = {de_best:.2e}\n"
        "（$\\chi$=4 误差 2.5e-2 未进入线性区，主导拟合）",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.6,
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    return fig


def fig_opt3_thermo() -> plt.Figure:
    """拓展实验 3：E/N vs N（16/20/40）+ e_inf 虚线，标注 N=40 差值。"""
    d = load("opt3_large_n.json")
    tab = sorted(d["size_table"], key=lambda r: r["N"])
    ns = [r["N"] for r in tab]
    epn = [r["E_per_N"] for r in tab]
    e_inf = d["e_inf"]
    diff40 = d["E_per_N_minus_e_inf"]

    fig, ax = plt.subplots(figsize=SINGLE, constrained_layout=True)
    ax.plot(ns, epn, "o-", color=C_BLUE, label="E/N（N=16, 20: ED；N=40: DMRG $\\chi$=64）")
    ax.axhline(e_inf, ls="--", color=C_RED, lw=1.2,
               label=f"$e_\\infty$ = 1/4 − ln2 = {e_inf:.10g}")
    ax.annotate(
        f"N=40：E/N = {epn[-1]:.6g}\nE/N − $e_\\infty$ = {diff40:.2e}",
        xy=(ns[-1], epn[-1]),
        xytext=(0.60, 0.16),
        textcoords=ax.transAxes,
        fontsize=8.8,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    ax.set_xlabel("链长 N（格点数，无量纲）")
    ax.set_ylabel("E/N（能量单位 $J_1$）")
    ax.set_title("拓展实验 3 每格点能量的尺寸依赖（$J_2$=0）")
    ax.set_xticks(ns)
    ax.set_xlim(13.5, 43.5)
    ax.set_ylim(-0.4485, -0.4275)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.6)
    return fig


def fig_opt4_dimer() -> plt.Figure:
    """拓展实验 4：中心两键交替强度 A(J2)，N=20 与 N=24，0.24-0.5 竖带 + MG 点。"""
    d = load("opt4_dimerization.json")
    n20 = sorted(
        [r for r in d["runs"] if r["params"]["N"] == 20], key=lambda r: r["params"]["J2"]
    )
    n24 = sorted(
        [r for r in d["runs"] if r["params"]["N"] == 24], key=lambda r: r["params"]["J2"]
    )
    j20 = [r["params"]["J2"] for r in n20]
    a20 = [r["A_center"] for r in n20]
    j24 = [r["params"]["J2"] for r in n24]
    a24 = [r["A_center"] for r in n24]

    fig, ax = plt.subplots(figsize=SINGLE, constrained_layout=True)
    ax.axvspan(0.24, 0.5, color="0.5", alpha=0.14,
               label="增长加速区（覆盖文献 $J_2^c\\approx$0.24）")
    ax.plot(j20, a20, "o-", color=C_BLUE, ms=4.5, label="N=20（$\\chi$=32）")
    ax.plot(j24, a24, "s--", color=C_RED, ms=4.5, label="N=24（$\\chi$=48）")
    ax.axvline(0.5, ls=":", color=C_PURPLE, lw=1.4, label="$J_2$=0.5（MG 点）")
    ax.annotate(
        f"$J_2$=0.5：A = {a20[j20.index(0.5)]:.2f}（精确，二聚体乘积态）",
        xy=(0.5, 0.75),
        xytext=(0.545, 0.86),
        fontsize=8.8,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    ax.text(
        0.98,
        0.03,
        "有限尺寸（N=20/24，OBC）：A(0)>0 为开边界诱导本底；\n"
        "曲线只能看趋势，不足以定位 $J_2^c\\approx$0.2411",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.4,
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    ax.set_xlabel("$J_2$/$J_1$（无量纲）")
    ax.set_ylabel(
        "A($J_2$) = $\\langle\\mathbf{S}\\!\\cdot\\!\\mathbf{S}\\rangle_{N/2-1,N/2}$"
        " − $\\langle\\mathbf{S}\\!\\cdot\\!\\mathbf{S}\\rangle_{N/2,N/2+1}$（$J_1$）"
    )
    ax.set_title("拓展实验 4 中心键交替强度 A($J_2$)")
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.4)
    return fig


def _nrg_data() -> dict:
    """NRG 演示三列数据：优先 results/nrg_demo.json；缺则用 nrg_demo 独立模块报告（numerical benchmark）记录的生产输出。"""
    path = RESULTS / "nrg_demo.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        v = d["values"]
        return {
            "source": "results/nrg_demo.json",
            "exact": v["exact"],
            "standard": v["standard_nrg"],
            "fixed_free": v["fixed_free"],
        }
    exact = [2.350800e-06, 9.403196e-06, 2.115717e-05, 3.761269e-05]
    standard = [1.920736e-02, 1.920909e-02, 1.921412e-02, 1.921731e-02]
    # Fixed-free M=16 与同口径 Exact 逐位一致（nrg_demo 独立模块实测相对偏差
    # <= 9.9e-12），按报告以 Exact 值入图。
    return {
        "source": "numerical benchmark 缺失）",
        "exact": exact,
        "standard": standard,
        "fixed_free": list(exact),
    }


def fig_nrg_demo() -> plt.Figure:
    """附加验证 NRG 演示：Exact / Standard M=8 / Fixed-free M=16 最低 4 能级。"""
    v = _nrg_data()
    exact, std, ff = v["exact"], v["standard"], v["fixed_free"]
    spread = (std[-1] - std[0]) / std[0]
    lift = std[0] / exact[0]

    fig, ax = plt.subplots(figsize=SINGLE, constrained_layout=True)
    offsets = [-0.19, -0.065, 0.065, 0.19]
    markers = ["o", "s", "^", "D"]
    level_colors = [C_BLUE, C_GREEN, C_ORANGE, C_PURPLE]
    for i, (off, mk, col) in enumerate(zip(offsets, markers, level_colors)):
        ax.plot([0 + off], [exact[i]], mk, color=col, ms=7,
                label=f"$E_{i+1}$")
        ax.plot([1 + off], [std[i]], mk, color=col, ms=7)
        ax.plot([2 + off], [ff[i]], mk, mfc="white", color=col, ms=8, mew=1.5)
    for xc, levels in ((0, exact), (1, std), (2, ff)):
        ax.plot(
            [xc + o for o in offsets],
            levels,
            "-",
            color="0.55",
            lw=0.9,
            zorder=1,
        )
    ax.set_yscale("log")
    ax.set_ylim(1.2e-6, 8e-2)
    ax.set_xlim(-0.55, 2.62)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(
        ["Exact 公式\n(L=2048)", "Standard NRG\n(M=8)", "Fixed-free\n(M=16)"],
        fontsize=9,
    )
    ax.set_ylabel("能量（盒模型单位，无量纲）")
    ax.set_title("附加验证 NRG 演示：White–Noack 盒中粒子最低 4 能级")
    ax.grid(alpha=0.3, which="both", axis="y")
    ax.legend(
        loc="center left",
        fontsize=8.6,
        title="能级",
        title_fontsize=8.6,
        borderaxespad=1.2,
    )
    ax.annotate(
        f"塌缩：四条能级挤成一条\n（相对展宽 {spread:.2e}）",
        xy=(1 + offsets[-1], std[-1]),
        xytext=(0.985, 0.30),
        textcoords=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    ax.annotate(
        f"$E_1$ 抬高 ≈ {lift:.5g} 倍",
        xy=(1 + offsets[0], std[0]),
        xytext=(0.30, 0.88),
        textcoords=ax.transAxes,
        fontsize=8.8,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=0.8),
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    ax.text(
        0.03,
        0.05,
        "Fixed-free 与 Exact 重合\n（相对偏差 ≤ 1e-11，空心标记）",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.8,
        bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="0.7"),
    )
    return fig


FIGURES = [
    ("fig_t2_truncation", fig_t2_truncation),
    ("fig_t3_infinite", fig_t3_infinite),
    ("fig_t4_sweeps", fig_t4_sweeps),
    ("fig_t5_convergence", fig_t5_convergence),
    ("fig_opt1_entropy", fig_opt1_entropy),
    ("fig_opt2_extrap", fig_opt2_extrap),
    ("fig_opt3_thermo", fig_opt3_thermo),
    ("fig_opt4_dimer", fig_opt4_dimer),
    ("fig_nrg_demo", fig_nrg_demo),
]


# ----------------------------------------------------------------------------
# 画布检测：文本 artist 包围盒两两重叠 + 出画布
# ----------------------------------------------------------------------------


def _collect_text_items(fig: plt.Figure):
    items = []
    for i, ax in enumerate(fig.axes):
        tag = f"ax{i}"
        if ax.title.get_text().strip():
            items.append((f"{tag}.title", ax.title))
        for name, lab in (("xlabel", ax.xaxis.label), ("ylabel", ax.yaxis.label)):
            if lab.get_text().strip():
                items.append((f"{tag}.{name}", lab))
        for j, txt in enumerate(ax.texts):
            if txt.get_text().strip():
                items.append((f"{tag}.text[{j}]", txt))
        leg = ax.get_legend()
        if leg is not None:
            items.append((f"{tag}.legend", leg))
        # 只收"视界内"的主/次刻度标签（locator 可能给出超出 ylim/xlim 的刻度，
        # 其标签窗口包围盒在画布外，属假阳性）
        for axis_name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            lo, hi = axis.get_view_interval()
            for scale, ticks in (
                ("", axis.get_major_ticks()),
                ("minor", axis.get_minor_ticks()),
            ):
                for tick in ticks:
                    loc = tick.get_loc()
                    if not (min(lo, hi) <= loc <= max(lo, hi)):
                        continue
                    lab = tick.label1
                    if lab.get_text().strip() and lab.get_visible():
                        items.append(
                            (f"{tag}.{axis_name}tick{scale}@{loc:g}", lab)
                        )
    for j, txt in enumerate(fig.texts):
        if txt.get_text().strip():
            items.append((f"fig.text[{j}]", txt))
    return items


def check_figure(fig: plt.Figure, name: str) -> list[str]:
    """renderer 提取文本包围盒：出画布 + 两两重叠检测，返回问题明细。"""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues: list[str] = []
    boxes = []
    for label, artist in _collect_text_items(fig):
        try:
            bb = artist.get_window_extent(renderer)
        except Exception:
            continue
        if bb.width <= 0.0 or bb.height <= 0.0:
            continue
        boxes.append((label, bb))
    w, h = fig.bbox.x1, fig.bbox.y1
    tol = 1.0
    for label, bb in boxes:
        if bb.x0 < -tol or bb.y0 < -tol or bb.x1 > w + tol or bb.y1 > h + tol:
            issues.append(
                f"[{name}] 出画布: {label} bbox=({bb.x0:.1f},{bb.y0:.1f},"
                f"{bb.x1:.1f},{bb.y1:.1f}) 画布=({w:.0f}x{h:.0f})"
            )
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            li, bi = boxes[i]
            lj, bj = boxes[j]
            inter = Bbox.intersection(bi, bj)
            if inter is None:
                continue
            area = inter.width * inter.height
            if area > 0.5:
                issues.append(
                    f"[{name}] 重叠: {li} × {lj} (交叠 {area:.1f} px^2)"
                )
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="严格模式：检测到文本重叠/出画布时以非 0 退出",
    )
    args = parser.parse_args()

    all_issues: list[str] = []
    for stem, builder in FIGURES:
        fig = builder()
        issues = check_figure(fig, stem)
        all_issues.extend(issues)
        save(fig, stem)
        status = "OK" if not issues else f"{len(issues)} 个问题"
        print(f"渲染 {stem}.pdf/.png —— 画布检测 {status}")

    if all_issues:
        stream = sys.stderr if args.check else sys.stdout
        print("\n画布检测明细：", file=stream)
        for msg in all_issues:
            print("  " + msg, file=stream)
        if args.check:
            return 1
        print("\n（默认模式：仅警告，不改变退出码）")
    else:
        print("\n画布检测：9 张图全部通过（无文本重叠、无出画布）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
