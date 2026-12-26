# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""生成全部图（F1-F5），只读 results/*.json（数据同源），并做文本包围盒重叠检测。

跑法：python3 scripts/make_figures.py [--check]
--check：重生成并逐字节比对（确定性）。
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "figures"
RES = ROOT / "results"

plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.dpi": 150,
                     "axes.grid": True, "grid.alpha": 0.3, "mathtext.fontset": "cm",
                     "font.family": "sans-serif",
                     "font.sans-serif": ["PingFang SC", "Hiragino Sans GB",
                                         "Arial Unicode MS", "DejaVu Sans"]})
_TXT_OVERLAPS = []


def _check_text_overlap(fig, name):
    """客观检测：收集可见文本 artist 的窗口包围盒，两两查重叠。

    注意 matplotlib 会为刻度标签生成隐藏副本（退化包围盒 ~0-1px），必须过滤，
    否则全是假阳性。
    """
    fig.canvas.draw()
    hidden_ticks = set()
    for ax_ in fig.axes:
        if not ax_.axison:
            hidden_ticks.update(ax_.get_xticklabels())
            hidden_ticks.update(ax_.get_yticklabels())
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_text().strip() or not t.get_visible() or t in hidden_ticks:
            continue
        b = t.get_window_extent()
        if b.width <= 1.5 or b.height <= 1.5:
            continue
        boxes.append((t, b))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                _TXT_OVERLAPS.append(f"{name}: '{boxes[i][0].get_text()}' × "
                                     f"'{boxes[j][0].get_text()}'")
    return len(boxes)


def save(fig, name):
    n = _check_text_overlap(fig, name)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print(f"  {name}: {n} 个文本标签，重叠检测通过")


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


# ---------------------------------------------------------------- F1 自动机
from matplotlib.path import Path as _MPath


def _bez(ax, p0, p1, peak, color, lw=1.7, mutation=12):
    """二次贝塞尔箭头：peak = 弧顶相对弦中点的抬升（带符号）。"""
    mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
    ctrl = (mx, my + 2.0 * peak)
    path = _MPath([p0, ctrl, p1], [_MPath.MOVETO, _MPath.CURVE3, _MPath.CURVE3])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=mutation,
                                 color=color, lw=lw, zorder=2,
                                 shrinkA=10, shrinkB=10))


def draw_automaton(ax, mpo, title, has_j2):
    """列式布局自动机（零交叉扇入拓扑）。

    start | wait1(x/y/z) | [wait2(x/y/z)] | end
    - 发射边（蓝）start->wait1；pass 边（灰，放 I）wait1->wait2；
    - J2 完成边（橙）wait2->end 直连；
    - J1 完成边（红）wait1->end 走上方（x,y 两行嵌套弧）与下方（z 行）的贝塞尔
      弧扇入 end——拓扑上不与任何行内横边相交，体现"两条完成出路"。
    """
    labels = mpo.state_labels
    D = mpo.D
    rows = {"x": 0.88, "y": 0.0, "z": -0.88}
    cols = [0.0, 2.3, 4.6, 6.9] if has_j2 else [0.0, 2.5, 5.0]
    R = 0.30

    def alpha_of(name):
        return name.strip().split("_S")[-1][-1]

    pos = {0: (cols[0], 0.0), D - 1: (cols[-1], 0.0)}
    tag = {0: ("start", None), D - 1: ("end", None)}
    if has_j2:
        for i, nm in enumerate(labels[1:D - 1]):
            k = 1 if "wait1" in nm else 2
            a = alpha_of(nm)
            pos[1 + i] = (cols[k], rows[a])
            tag[1 + i] = (f"wait{k}", a)
    else:
        for i, nm in enumerate(labels[1:D - 1]):
            a = alpha_of(nm)
            pos[1 + i] = (cols[1], rows[a])
            tag[1 + i] = ("wait", a)

    # ---- 节点：圈内只放编号（语义见图例行）----
    for st, (x, y) in pos.items():
        fc = "#dceaf7" if st == 0 else ("#f9e0dc" if st == D - 1 else "white")
        ax.add_patch(Circle((x, y), R, fc=fc, ec="k", lw=1.3, zorder=4))
        ax.text(x, y, str(st), ha="center", va="center", fontsize=12.5,
                zorder=5, fontweight="bold")
    legend = (r"$0$=start（自环 $I$），$1/2/3$=wait$_{x/y/z}$（已放 $\hat S^\alpha$ 待配对），"
              r"$4$=end（自环 $I$）") if not has_j2 else \
             (r"$0$=start；$1/3/5$=wait1$_\alpha$（已放 $\hat S^\alpha$）；"
              r"$2/4/6$=wait2$_\alpha$（隔一格中）；$7$=end；$\alpha=x,y,z$")
    ax.text(0.5, -0.03, legend, transform=ax.transAxes, ha="center",
            va="top", fontsize=10.5)

    # ---- 自环（放 I）----
    for st in (0, D - 1):
        x, y = pos[st]
        ax.add_patch(FancyArrowPatch((x - 0.16, y + 0.26), (x + 0.16, y + 0.26),
                                     connectionstyle="arc3,rad=2.6",
                                     arrowstyle="-|>", mutation_scale=10,
                                     color="k", lw=1.2, zorder=3))
        ax.text(x, y + 0.68, "I", ha="center", fontsize=10)

    # ---- 分类绘制边 ----
    emitted, passed, j2_edges, j1_edges = [], [], [], []
    for e in mpo.edges:
        if e.a_from == e.a_to:
            continue
        if e.a_from == 0:
            emitted.append(e)
        elif e.op == "I":
            passed.append(e)
        elif has_j2 and labels[e.a_from].startswith("wait2"):
            j2_edges.append(e)
        else:
            j1_edges.append(e)

    # 发射边（蓝）：标签放在边中点外侧
    for e in emitted:
        a = e.op[1]
        p0, p1 = pos[e.a_from], pos[e.a_to]
        _bez(ax, p0, p1, peak=0.0, color="steelblue")
        off = {"x": (0.06, 0.17), "y": (-0.02, 0.17), "z": (0.06, -0.22)}[a]
        ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1],
                rf"$\hat S^{{{a}}}$", fontsize=10.5, color="steelblue",
                ha="center", zorder=6)

    # pass 边（灰）：短横边，标签 I 置于上方
    for e in passed:
        p0, p1 = pos[e.a_from], pos[e.a_to]
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>",
                                     mutation_scale=12, color="gray",
                                     lw=1.5, zorder=2, shrinkA=10, shrinkB=10))
        ax.text((p0[0] + p1[0]) / 2, p0[1] + 0.13, "I", fontsize=10,
                color="dimgray", ha="center", zorder=6)

    # J2 完成边（橙）：wait2 -> end 直弧，标签置于边外侧
    for e in j2_edges:
        a = e.op[1]
        p0, p1 = pos[e.a_from], pos[e.a_to]
        _bez(ax, p0, p1, peak={"x": 0.16, "y": 0.0, "z": -0.16}[a],
             color="darkorange")
        lab = rf"$J_2{'\\Delta' if a == 'z' else ''}\hat S^{{{a}}}$"
        off = {"x": (-0.15, 0.16), "y": (0.25, 0.16), "z": (-0.15, -0.30)}[a]
        ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1],
                lab, fontsize=10.5, color="darkorange", ha="center", zorder=6)

    # J1 完成边（红）：wait1 -> end 扇入弧
    for e in j1_edges:
        a = e.op[1]
        p0, p1 = pos[e.a_from], pos[e.a_to]
        if has_j2:
            peak = {"x": 0.80, "y": 1.62, "z": -1.62}[a]
        else:
            peak = {"x": 0.46, "y": 0.0, "z": -0.46}[a]
        _bez(ax, p0, p1, peak=peak, color="firebrick", lw=1.8, mutation=13)
        lab = rf"$J_1{'\\Delta' if a == 'z' else ''}\hat S^{{{a}}}$"
        mid = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + peak)
        # 标签错位：x 弧顶上方 / y 弧内下方（与 x 弧拉开）/ z 弧下方（对称）
        if has_j2:
            xy = {"x": (mid[0] - 0.2, mid[1] + 0.17),
                  "y": (mid[0] + 0.5, mid[1] - 0.30),
                  "z": (mid[0] - 0.75, mid[1] - 0.34)}[a]
        else:
            xy = {"x": (mid[0] - 0.75, mid[1] + 0.18),
                  "y": (mid[0] - 0.35, mid[1] + 0.16),
                  "z": (mid[0] - 0.75, mid[1] - 0.34)}[a]
        ax.text(*xy, lab, fontsize=10.5, color="firebrick", ha="center",
                zorder=6)

    if has_j2:
        ax.set_xlim(-0.95, 7.85)
        ax.set_ylim(-2.55, 2.62)
    else:
        ax.set_xlim(-0.95, 6.15)
        ax.set_ylim(-1.72, 1.85)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, pad=8, fontsize=12.5)


def fig1():
    from src.mpo import xxz_mpo
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 9.2))
    draw_automaton(axes[0], xxz_mpo(6, kind="nn"),
                   r"(a) $J_2=0$：Heisenberg 自动机，$D_{\rm mpo}=5$", has_j2=False)
    draw_automaton(axes[1], xxz_mpo(6, J2=0.3, kind="minimal"),
                   r"(b) $J_1$-$J_2$：共用等待态，$D_{\rm mpo}=8$", has_j2=True)
    fig.tight_layout(h_pad=2.2)
    save(fig, "F1_automata")


# ---------------------------------------------------------------- F2 J2 扫描
def fig2():
    d = load("checks_1_2_3")["check1"]["j2_scan_N8"]
    x = [row[0] for row in d]
    y = [float(row[1]) for row in d]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.plot(x, y, "o-", color="C0", ms=5, label=r"$E_0(J_2)$（$N=8$，OBC）")
    ax.axvline(0.5, color="gray", ls="--", lw=1)
    ax.annotate("MG 点 $J_2=0.5$\n$E_0=-3=\\frac{3}{8}NJ_1$", (0.5, -3.0),
                xytext=(0.56, -3.22), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="gray"))
    ax.set_xlabel(r"$J_2$")
    ax.set_ylabel(r"$E_0$")
    ax.set_xlim(-0.06, 0.66)
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo - 0.05, yhi + 0.03)
    ax.legend(loc="lower left")
    save(fig, "F2_j2_scan")


# ---------------------------------------------------------------- F3 截断
def fig3():
    full = load("t4_mps")
    d = full["states"]
    chis, errs = [], []
    for k in ("trunc_chi2", "trunc_chi4", "trunc_chi8", "trunc_chi16",
              "trunc_chi32", "trunc_chi64"):
        chis.append(d[k]["chi"])
        errs.append(max(d[k]["one_minus_overlap"], 1e-17))
    L5 = full["L5_gapped_contrast"]
    l5m = [4, 8, 12, 16]
    l5e = [L5["m=4"], L5["m=8"], L5["m=12"], L5["m=16"]]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.loglog(chis, errs, "o-", color="C3",
              label=r"随机态（体积律）")
    ax.loglog(l5m, l5e, "s--", color="C0",
              label=r"有能隙基态（面积律，本模块）")
    ax.set_xlabel(r"$\chi$")
    ax.set_ylabel("误差")
    from matplotlib.ticker import NullFormatter, NullLocator
    # x 轴钉在数据的真实取值（等比 ×2 -> 对数轴上等间距），关闭十进位次刻度
    ax.set_xticks([2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["2", "4", "8", "16", "32", "64"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(1.7, 75)
    ax.set_ylim(1e-17, 2.0)
    ax.legend(fontsize=9.5, borderpad=0.7, labelspacing=0.7, handlelength=1.8)
    save(fig, "F3_truncation")


# ---------------------------------------------------------------- F4 拓展实验 2
def fig4():
    d = load("opt2_spectra")
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for key, c, mk in (("J2=0.0", "C0", "o"), ("J2=0.5", "C1", "s")):
        cur = d[key]["curve"]
        x = [c_["chi"] for c_ in cur]
        y1 = [max(c_["discarded_center"], 1e-17) for c_ in cur]
        y2 = [max(c_["absE_minus_E0"], 1e-17) for c_ in cur]
        ax.loglog(x, y1, mk + "-", color=c,
                  label=fr"$\varepsilon(\chi)$ {key}")
        ax.loglog(x, y2, mk + "--", color=c, mfc="none",
                  label=fr"$|E(\chi)-E_0|$ {key}")
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"统一截断 $\chi$")
    ax.set_ylabel(r"$\varepsilon(\chi)$ 或 $|E(\chi)-E_0|$")
    ax.legend(fontsize=8)
    ax.set_title(r"$N=12$ 精确基态：中心切口 $\varepsilon$ 与能量偏差")
    save(fig, "F4_opt2_spectra")


# ---------------------------------------------------------------- F5 AKLT
def fig5():
    d = load("opt3_aklt")
    Ns = [4, 6, 8]
    w0 = [d["main"][str(N)]["mid_bond_weights"]["0"] for N in Ns]
    w1 = [d["main"][str(N)]["mid_bond_weights"]["1"] for N in Ns]
    conv = d["convergence"]["S_dot_S"]
    Nc = [2, 4, 6, 8]
    ec = [conv[str(N)] for N in Nc]

    def fmt(x):
        return f"{x:.4f}".rstrip("0")

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    ax = axes[0]
    idx = np.arange(len(Ns))
    ax.bar(idx - 0.17, w0, 0.32, label=r"$w_0$（单态 $S_{ij}=0$）", color="#4477aa", zorder=2)
    ax.bar(idx + 0.17, w1, 0.32, label=r"$w_1$（三重态 $S_{ij}=1$）", color="#ee7733", zorder=2)
    for yv, c, lab in ((1 / 3, "#4477aa", r"$\lim w_0=1/3$"),
                       (2 / 3, "#ee7733", r"$\lim w_1=2/3$")):
        ax.axhline(yv, color=c, lw=1.5, ls=(0, (5, 3)), zorder=3)
        ax.text(2.42, yv + 0.012, lab, color=c, fontsize=9.5, ha="right", zorder=4)
    ax.set_xticks(idx, [str(N) for N in Ns])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 0.82)
    ax.set_xlabel("$N$")
    ax.set_ylabel("中间键权重")
    ax.set_title(r"(a) 键权重：$w_2\equiv0$（严格），$w_{0,1}$ 随 $N$ 收敛", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.9)

    ax = axes[1]
    ax.plot(Nc, ec, "o-", color="#228833", ms=5,
            label=r"$\langle\hat S_i\!\cdot\!\hat S_{i+1}\rangle$")
    ax.axhline(-4 / 3, color="gray", lw=1.5, ls=(0, (5, 3)))
    ax.text(2.05, -4 / 3 - 0.058, r"$-4/3$（$N\to\infty$）", color="gray",
            fontsize=9.5, ha="left")
    for N, e in zip(Nc, ec):
        ax.annotate(fmt(e), (N, e), xytext=(N + 0.14, e + 0.02),
                    fontsize=9, ha="left")
    ax.set_xticks([2, 4, 6, 8])
    ax.set_xlim(1.5, 8.3)
    ylo, yhi = min(ec), max(ec)
    ax.set_ylim(ylo - 0.09, yhi + 0.09)
    ax.set_xlabel("$N$")
    ax.set_ylabel(r"$\langle\hat S_i\cdot\hat S_{i+1}\rangle$（$J_1$ 单位）")
    ax.set_title("(b) 中间键键能收敛（边界约定 $(A\\varepsilon A\\cdots)_{00}$）",
                 fontsize=11)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    save(fig, "F5_aklt")


def main():
    FIG.mkdir(exist_ok=True)
    check = "--check" in sys.argv
    if check:
        before = {p.name: p.read_bytes() for p in sorted(FIG.glob("*"))}
    print("[figures] F1-F5 …")
    fig1(); fig2(); fig3(); fig4(); fig5()
    if _TXT_OVERLAPS:
        print("[FAIL] 文本包围盒重叠：")
        for x in _TXT_OVERLAPS:
            print("   ", x)
        return 1
    if check:
        after = {p.name: p.read_bytes() for p in sorted(FIG.glob("*"))}
        if set(before) != set(after) or any(before[k] != after[k] for k in after):
            print("[FAIL] 图重生成不一致")
            return 1
        print(f"[PASS] {len(after)} 个图文件重生成逐字节一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
