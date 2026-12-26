#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""M7 出图（v2，修复视觉复核发现的全部缺陷）。

修复清单：
 fig1  τ 标签被坐标轴裁切、早期 sweep（1–100）无刻度 → 白底居中标签 + 完整刻度
 fig2  Ds=12 三个吸引子点重合不可辨、两条参考线（差 2.1e-5）重合成一条
       → 改为 1×3：(a) 对称分支 (b) Ds=12 吸引子横向点图（可分辨） (c) ⟨σx⟩/S
 fig3  三键曲线完全重合、绿线盖住其余 → bond0 实线 + bond1/2 大号空心标记
 fig4  结论与数据矛盾 → 改画 E(τ) 与 |dev| 双对数 + 实测斜率（数据来自 summary_recheck）
 fig5  "g_c" 标签落在坐标轴外、g=0.5 产品态的 ξ 伪影 → axes 分数坐标 + 产品态单独标注
 fig6  x 轴 offset 记法误导、按种子着色不可辨 → 绝对刻度 + 按吸引子聚类标注
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
FIG = ROOT / "results" / "figs"
FIG.mkdir(parents=True, exist_ok=True)

S = json.loads((ROOT / "results" / "summary_m3m4.json").read_text())
S6 = json.loads((ROOT / "results" / "summary_m6.json").read_text())
SX = json.loads((ROOT / "results" / "summary_xi.json").read_text())
SR = json.loads((ROOT / "results" / "summary_recheck.json").read_text())
SA = json.loads((ROOT / "results" / "summary_final_audit.json").read_text())

PNG_META = {"Software": "itebd-hw08"}
plt.rcParams.update({
    "font.size": 11.5, "axes.grid": True, "grid.alpha": 0.28,
    "figure.dpi": 150, "savefig.dpi": 150,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": 0.10,
    "figure.constrained_layout.h_pad": 0.10,
    "axes.titlesize": 11.0, "legend.fontsize": 9.0,
})


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", metadata=PNG_META)
    plt.close(fig)
    print("saved", name)


def overlap_check(fig, name):
    """客观检测：可见文本包围盒两两相交（排除 twinx 重复标签与画布外刻度）。"""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    boxes = []
    for ax in fig.axes:
        arts = [ax.title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
        if ax.get_legend():
            arts += [ax.get_legend()]
        arts += ax.get_xticklabels() + ax.get_yticklabels()
        for a in arts:
            try:
                if a.get_text() and a.get_visible():
                    bb = a.get_window_extent(ren)
                    if bb.x1 < 0 or bb.y1 < 0 or bb.x0 > W or bb.y0 > H:
                        continue
                    boxes.append((a.get_text()[:16], bb))
            except Exception:
                pass
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            t1, b1 = boxes[i]
            t2, b2 = boxes[j]
            if t1 == t2 and abs(b1.x0 - b2.x0) < 1 and abs(b1.y0 - b2.y0) < 1:
                continue
            if b1.overlaps(b2):
                if min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > 2 and \
                   min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > 2:
                    bad.append((t1, t2))
    print(f"[overlap] {name}: {'OK' if not bad else bad}")
    return bad


# ===================== fig1 收敛曲线 =====================
d = np.load(ROOT / "results/data/main_g0.428_Ds6_seed0_maxit20000.npz")
sw, E, dG, tau = d["history_sweep"], d["history_energy"], d["history_dG0"], d["history_tau"]
REF0428 = -1.0117311468

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
axes[0].plot(sw, E, lw=0.9, color="tab:blue")
axes[0].axhline(REF0428, color="crimson", ls="--", lw=0.9)
tr = mtransforms.blended_transform_factory(axes[0].transData, axes[0].transAxes)
for tv, txt in ((0.1, r"$\tau$=0.1"), (0.01, r"$\tau$=0.01"), (0.001, r"$\tau$=0.001")):
    k = np.nonzero(np.isclose(tau, tv))[0]
    if k.size:
        axes[0].axvline(sw[k[0]], color="gray", ls=":", lw=0.8)
        axes[0].text(sw[k[0]], 0.62, txt, fontsize=8.6, rotation=90, va="center", ha="center",
                     color="dimgray", transform=tr,
                     bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
axes[0].set_xscale("log")
axes[0].set_xticks([1, 10, 100, 1000, 10000])
axes[0].set_xticklabels(["1", "10", "100", "10$^3$", "10$^4$"])
axes[0].set_xlim(0.9, sw[-1] * 1.15)
axes[0].margins(y=0.10)
axes[0].set_xlabel("sweep"); axes[0].set_ylabel("E per site")
axes[0].text(0.97, 0.90, "crimson dashed: reference $-1.0117311468$",
             transform=axes[0].transAxes, fontsize=8.4, color="crimson",
             ha="right", va="top",
             bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))

axes[1].loglog(sw, np.maximum(dG, 1e-300), lw=0.9, color="tab:blue")
axes[1].axhline(1e-10, color="crimson", ls="--", lw=0.9)
axes[1].set_xticks([1, 10, 100, 1000, 10000])
axes[1].set_xticklabels(["1", "10", "100", "10$^3$", "10$^4$"])
axes[1].set_yticks([1e0, 1e-2, 1e-4, 1e-6, 1e-8])
axes[1].set_xlim(0.9, sw[-1] * 1.15)
axes[1].set_ylim(float(np.min(dG)) * 0.45, 3.0)
axes[1].set_xlabel("sweep"); axes[1].set_ylabel(r"$\sum_r|\Delta G_r^{(0)}|$")
axes[1].text(0.03, 0.10, r"crimson dashed: $10^{-10}$ tolerance", transform=axes[1].transAxes,
             fontsize=7, color="crimson",
             bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
fig.suptitle("Convergence at g=0.428, Ds=6, seed=0 (tau annealed 0.1 → 0.01 → 0.001)",
             fontsize=9.5)
overlap_check(fig, "fig1")
save(fig, "fig1_convergence_g0.428_Ds6_seed0.png")

# ===================== fig2 Ds 收敛（1×3） =====================
scan = S["s34a"]
Ds_sym = [2, 4, 6, 8]
E_sym = [scan[str(k)]["E"] for k in Ds_sym]
sx_sym = [scan[str(k)]["sx"] for k in Ds_sym]
S_sym = [scan[str(k)]["S"] for k in Ds_sym]
w12 = scan["12_warmstart_from8"]
cat12 = scan["12_symmetric_seed0"]
bro12 = S["s34d"]["ref_anomaly"]

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5), width_ratios=[1.1, 1.05, 1.0])

# (a) 对称分支
ax = axes[0]
ax.plot(Ds_sym + [12], E_sym + [w12["E"]], "o-", color="tab:blue", ms=5,
        label="symmetric branch")
ax.axhline(-1.0117524, color="green", ls=":", lw=1.0, label=r"ED 3-pt extrap. $-1.0117524$")
ax.axhline(REF0428, color="crimson", ls="--", lw=1.0, label=r"reference $-1.0117311$")
ax.set_xlabel("$D_s$"); ax.set_ylabel("E per site")
ax.set_title("(a) symmetric branch", fontsize=9)
ax.set_xticks([2, 4, 6, 8, 12])
ax.legend(loc="upper right", framealpha=0.95)

# (b) Ds=12 吸引子（横向点图；x 轴用 E-E_ref 以 1e-5 为单位，避免 offset 记法）
ax = axes[1]
items = [
    ("warm start\n(from $D_s$=8)", w12["E"], "tab:blue", "o"),
    ("cold: cat state", cat12["E"], "tab:green", "s"),
    ("cold: generic\n(= unconstrained)", bro12["E"], "crimson", "*"),
]
for i, (lab, val, col, mk) in enumerate(items):
    xv = (val - REF0428) * 1e5
    ax.plot([xv], [i], mk, color=col, ms=13 if mk == "*" else 9, zorder=5)
    ax.annotate(f"{val:.9f}", xy=(xv, i), xytext=(13, 0), textcoords="offset points",
                va="center", fontsize=9.0, color=col)
ax.axvline(0, color="crimson", ls="--", lw=0.9)
ax.set_yticks(range(3))
ax.set_yticklabels([it[0] for it in items], fontsize=7.5)
ax.set_ylim(-0.6, 2.6)
ax.set_xlim(-13.4, -4.4)
ax.set_xticks([-12, -10, -8])
ax.set_xlabel(r"$E-E_{\rm ref}$  ($10^{-5}$)")
ax.set_title(r"(b) the three $D_s$=12 attractors", fontsize=9)
ax.grid(axis="y", alpha=0.15)

# (c) ⟨σx⟩ 与 S
ax = axes[2]
ax.plot(Ds_sym + [12], sx_sym + [w12["sx"]], "o-", color="tab:blue", ms=5,
        label=r"$\langle\sigma^x\rangle$")
ax.plot(Ds_sym + [12], S_sym + [w12["S"]], "s-", color="tab:orange", ms=5,
        label="S (mean over 3 bonds)")
ax.plot([12], [bro12["sx"]], "*", color="crimson", ms=10, label=r"broken: $\langle\sigma^x\rangle$")
ax.plot([12], [cat12["sx"]], "D", mfc="none", mec="tab:green", ms=7,
        label=r"cat: $\langle\sigma^x\rangle$")
ax.set_xlabel("$D_s$"); ax.set_ylim(0, 1.08); ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xticks([2, 4, 6, 8, 12])
ax.set_title(r"(c) $\langle\sigma^x\rangle$ and S", fontsize=9)
ax.legend(loc="center left", framealpha=0.95)
fig.suptitle(r"$D_s$ convergence at g=0.428: one physical branch, two spurious attractors",
             fontsize=9.5)
overlap_check(fig, "fig2")
save(fig, "fig2_EvsDs_g0.428.png")

# ===================== fig3 Schmidt 谱 =====================
G = S["main_g0428"]["schmidt"]
ES = S["main_g0428"]["entanglement_spectrum"]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
xs = np.arange(1, 7)
axes[0].semilogy(xs, G[0], "-", color="tab:blue", lw=1.4, zorder=2, label="bond 0 (line)")
axes[0].semilogy(xs, G[1], "o", mfc="none", mec="tab:orange", ms=9, mew=1.4, zorder=3,
                 label="bond 1 (open)")
axes[0].semilogy(xs, G[2], "s", mfc="none", mec="tab:green", ms=7, mew=1.4, zorder=4,
                 label="bond 2 (open)")
axes[0].set_xlabel(r"Schmidt index $\alpha$"); axes[0].set_ylabel(r"$\lambda_\alpha$")
axes[0].set_xticks(xs)
axes[0].legend(loc="upper right", framealpha=0.92)
axes[0].set_title("Schmidt spectra: the three bonds coincide", fontsize=9)
axes[0].text(0.04, 0.10, r"max$_\alpha|G_r-G_{r+1}|=2.1\times10^{-5}$",
             transform=axes[0].transAxes, fontsize=9.0, color="dimgray")

axes[1].plot(xs, ES[0], "-", color="tab:blue", lw=1.4, zorder=2, label="bond 0 (line)")
axes[1].plot(xs, ES[1], "o", mfc="none", mec="tab:orange", ms=9, mew=1.4, zorder=3,
             label="bond 1 (open)")
axes[1].plot(xs, ES[2], "s", mfc="none", mec="tab:green", ms=7, mew=1.4, zorder=4,
             label="bond 2 (open)")
axes[1].set_xlabel(r"$\alpha$"); axes[1].set_ylabel(r"$-\ln\lambda_\alpha$")
axes[1].set_xticks(xs)
axes[1].legend(loc="lower right", framealpha=0.92)
axes[1].set_title("Entanglement spectra", fontsize=9)
fig.suptitle(r"g=0.428, $D_s$=6: open markers (bonds 1,2) sit on the bond-0 line", fontsize=9.5)
overlap_check(fig, "fig3")
save(fig, "fig3_schmidt_g0.428_Ds6.png")

# ===================== fig4 3.1(d) τ 标度 =====================
scan4 = SR["tau_scan"]
REF1 = -1.2477387570  # g=1 参考值（本图全部能量为 g=1）

fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
style = {"divided": ("tab:orange", "o", r"$\hat h$ divided (main)"),
         "firstsite": ("tab:blue", "s", r"$\tilde h$ first-site")}

# (a) |E - E_ref| 双对数；实心 = E>E_ref（Trotter），空心 = E<E_ref（已到 χ=6 变分底之下）
ax = axes[0]
ax.axhspan(4e-5, 2.6e-4, color="0.88", zorder=0)
ax.text(6.2e-4, 7.0e-5, r"$\chi$=6 variational floor", fontsize=8.4, color="0.30", va="center")
for var, (col, mk, lab) in style.items():
    rows = scan4[var]
    for r in rows:
        if r["absdev"] <= 1e-9:
            continue
        filled = r["dev"] > 0
        ax.plot([r["tau"]], [r["absdev"]], mk, color=col, ms=6.5,
                mfc=col if filled else "white", mew=1.2, zorder=4)
    ax.plot([], [], mk + "-", color=col, ms=6.5, lw=1.0, label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1.3e-4, 3.2e-2); ax.set_ylim(2e-6, 1.4e-2)
ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2])
ax.set_xticks([1e-3, 1e-2])
ax.yaxis.set_minor_formatter(mticker.NullFormatter())
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
ax.set_xlabel(r"Trotter step $\tau$"); ax.set_ylabel(r"$|E(\tau)-E_{\rm ref}|$")
ax.set_title(r"(a) filled: $E>E_{\rm ref}$; open: $E<E_{\rm ref}$", fontsize=9)
ax.legend(loc="upper left", framealpha=0.95, fontsize=8.8)
_ratio = [r2["absdev"] / r1["absdev"]
          for r1, r2 in zip(scan4["divided"], scan4["firstsite"])
          if r1["dev"] > 0 and r2["dev"] > 0]
ax.text(0.97, 0.10, r"$\dfrac{|E-\bar E|_{\rm first}}{|E-\bar E|_{\rm div}}=$ "
        + ", ".join(f"{x:.1f}" for x in _ratio)
        + "\n" + r"($\tau$=0.02, 0.01, 0.005, 0.002)",
        transform=ax.transAxes, fontsize=8.4, color="0.20", ha="right", va="bottom",
        bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.6))

# (b) 绝对能量：两种写法收敛到同一 τ→0 极限（在 E_ref 之下）
ax = axes[1]
for var, (col, mk, lab) in style.items():
    rows = scan4[var]
    ax.semilogx([r["tau"] for r in rows], [r["E"] for r in rows], mk + "-", color=col,
                ms=5, lw=1.0, label=lab)
ax.axhline(REF1, color="crimson", ls="--", lw=1.0,
           label=r"$E_{\rm ref}$ ($\tau$=0.001 fixed point)")
ax.set_xlim(1.3e-4, 3.2e-2); ax.set_ylim(-1.2482, -1.2440)
ax.set_xticks([1e-3, 1e-2])
ax.set_yticks([-1.248, -1.247, -1.246, -1.245])
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
ax.set_xlabel(r"Trotter step $\tau$"); ax.set_ylabel("E per site")
ax.set_title(r"(b) one common $\tau\to0$ limit for both forms", fontsize=9)
ax.legend(loc="upper left", framealpha=0.95, fontsize=8.8)
ax.annotate(r"$\tau\to0$ limit $\approx-1.24786$" + "\n" + r"(both forms, below $E_{\rm ref}$)",
            xy=(2.05e-4, -1.24783), xytext=(2.6e-4, -1.2460), fontsize=8.4, color="0.25",
            va="top", ha="left",
            arrowprops=dict(arrowstyle="->", lw=0.7, color="0.35", shrinkB=2))
fig.suptitle(r"3.1(d): the two window forms differ in the $O(\tau)$ coefficient, "
             r"not in the $\tau\to0$ limit", fontsize=9.5)
overlap_check(fig, "fig4")
save(fig, "fig4_tau_scan_g1_Ds6.png")

# ===================== fig5 g 扫描 + ξ =====================
rows = SX["rows"]
gs = [r["g"] for r in rows]
xi = [r["xi_z"] for r in rows]
sx = [r["sx"] for r in rows]
eng = [r["E"] for r in rows]
brk = [r["sz_absmax_generic"] if "sz_absmax_generic" in r else None for r in rows]

fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))

ax = axes[0]
ax.plot(gs, eng, "o-", color="tab:blue", ms=5, label=r"$E$/site")
ax.set_xlabel("$g$"); ax.set_ylabel("E per site")
ax2 = ax.twinx()
ax2.plot(gs, sx, "s--", color="tab:orange", ms=4, label=r"$\langle\sigma^x\rangle$")
ax2.set_ylabel(r"$\langle\sigma^x\rangle$", color="tab:orange")
ax2.tick_params(axis="y", colors="tab:orange")
ax2.set_ylim(0.5, 1.08); ax2.set_yticks([0.6, 0.8, 1.0])
ax2.grid(False)
ax.axvline(0.428, color="crimson", ls="--", lw=0.9)
ax.set_xticks([0.30, 0.35, 0.40, 0.45, 0.50])
ax.set_title(r"Energy and $\langle\sigma^x\rangle$ (crimson: $g_c$=0.428)", fontsize=9)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="center right", framealpha=0.92)

ax = axes[1]
finite = [(g, x) for g, x in zip(gs, xi) if x is not None]
ax.semilogy([p[0] for p in finite], [p[1] for p in finite], "o-", color="tab:blue", ms=5,
            label=r"$\xi_z$ (sites), fit of $C_z(r)$")
ax.semilogy([0.5], [0.6], "x", color="tab:gray", ms=9, mew=1.6,
            label=r"$g$=0.5: product state ($C\equiv0$)")
bx = [r["g"] for r in S6["opt1"]]
by = [r["sz_absmax_generic"] for r in S6["opt1"]]
ax3 = ax.twinx()
ax3.plot(bx, by, "s--", color="crimson", ms=4, label=r"$|\langle\sigma^z\rangle|_{\max}$, generic init")
ax3.set_ylabel(r"$|\langle\sigma^z\rangle|_{\max}$", color="crimson")
ax3.tick_params(axis="y", colors="crimson")
ax3.set_ylim(0, 1.15); ax3.set_yticks([0, 0.5, 1.0])
ax3.grid(False)
ax.axvline(0.428, color="crimson", ls="--", lw=0.9)
ax.set_xlabel("$g$"); ax.set_xticks([0.30, 0.35, 0.40, 0.45, 0.50])
ax.set_ylim(0.4, 40)
ax.set_title(r"Correlation length and symmetry breaking", fontsize=9)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower left", framealpha=0.92)

fig.suptitle(r"Opt-1: g-scan at $D_s$=6 ($g_c$=0.428; $g$=0.5 frustration-free, $E$=-1 exact)",
             fontsize=9.5)
overlap_check(fig, "fig5")
save(fig, "fig5_gscan_Ds6.png")

# ===================== fig6 异常吸引子 =====================
an = S["s34d"]["runs"]
groups = {}
for a in an:
    groups.setdefault((round(a["E"], 9), round(a["sx"], 6)), []).append(a["seed"])

fig, ax = plt.subplots(figsize=(6.6, 4.4))
pts = [
    (S["main_g0428"]["E"], S["main_g0428"]["sx_mean"], "D", "tab:purple", 9,
     f"$D_s$=6 main: E={S['main_g0428']['E']:.6f}, " + r"$\langle\sigma^x\rangle$="
     f"{S['main_g0428']['sx_mean']:.3f}"),
    (w12["E"], w12["sx"], "P", "tab:cyan", 12,
     f"$D_s$=12 warm start: E={w12['E']:.6f}, " + r"$\langle\sigma^x\rangle$="
     f"{w12['sx']:.3f}"),
]
for key, seeds in sorted(groups.items()):
    sd = ",".join(str(s) for s in seeds)
    is_broken = abs(key[1] - 0.329) > 0.01
    if is_broken and key[0] < -1.0118476:      # seeds 0,2,5 = 规格异常
        pts.append((key[0], key[1], "*", "crimson", 18,
                    f"$D_s$=12 seeds {sd}: E={key[0]:.6f}, " + r"$\langle\sigma^x\rangle$="
                    f"{key[1]:.3f}  [unconstrained]"))
    elif is_broken:                            # seed 1
        pts.append((key[0], key[1], "o", "tab:blue", 8,
                    f"$D_s$=12 seed {sd}: E={key[0]:.6f}, " + r"$\langle\sigma^x\rangle$="
                    f"{key[1]:.3f}"))
    else:                                      # seeds 3,4,6,7 + cold symmetric cat
        pts.append((key[0], key[1], "s", "tab:green", 9,
                    f"$D_s$=12 seeds {sd} + cold symmetric: E={key[0]:.6f}, "
                    + r"$\langle\sigma^x\rangle$=" + f"{key[1]:.3f}"))
for x, y, mk, col, ms, lab in pts:
    ax.plot([x], [y], mk, color=col, ms=ms, zorder=5, label=lab)
ax.set_xlim(-1.01187, -1.01170)
ax.set_ylim(0.26, 0.95)
ax.ticklabel_format(axis="x", useOffset=False, style="plain")
ax.set_xticks([-1.01186, -1.01184, -1.01182, -1.01180, -1.01178, -1.01176, -1.01174])
ax.set_xticklabels([f"{v:.5f}" for v in [-1.01186, -1.01184, -1.01182, -1.01180,
                                         -1.01178, -1.01176, -1.01174]], fontsize=7.6)
ax.set_xlabel("E per site"); ax.set_ylabel(r"$\langle\sigma^x\rangle$")
ax.set_title("3.4(d): where $D_s$=12 runs land at g=0.428 (all values in the legend)",
             fontsize=9)
ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1,
          framealpha=0.95, handletextpad=0.6)
overlap_check(fig, "fig6")
save(fig, "fig6_anomaly_attractors_g0.428_Ds12.png")


# ===================== fig7 3.3(b)(c) 谱与演化（2x2 合并） =====================
ev = np.load(ROOT / "results/data/schmidt_evolution_g0.428_Ds6_seed0.npz")
sw_e = ev["sweep"]
G0e, G1e, G2e = ev["G0"], ev["G1"], ev["G2"]
bd = np.max(np.abs(np.stack([G0e - G1e, G1e - G2e, G2e - G0e])), axis=(0, 2))
Gs = S["main_g0428"]["schmidt"]
ES = S["main_g0428"]["entanglement_spectrum"]
xs = np.arange(1, 7)
stage_bounds = [SA["spectrum_evolution"]["stage_ends"][k]["sweep"] for k in ("0.1", "0.01")]

fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8))

# (a) 收敛态三键谱
ax = axes[0, 0]
ax.semilogy(xs, Gs[0], "-", color="tab:blue", lw=1.4, label="bond 0 (line)")
ax.semilogy(xs, Gs[1], "o", mfc="none", mec="tab:orange", ms=8, mew=1.3, label="bond 1 (open)")
ax.semilogy(xs, Gs[2], "s", mfc="none", mec="tab:green", ms=6.5, mew=1.3, label="bond 2 (open)")
ax.set_xlabel(r"Schmidt index $\alpha$"); ax.set_ylabel(r"$\lambda_\alpha$")
ax.set_xticks(xs); ax.legend(loc="upper right")
ax.set_title(r"(a) converged three-bond spectrum", fontsize=10.5)
ax.text(0.04, 0.08, r"$\max_\alpha|G_r-G_{r+1}|=2.1\times10^{-5}$",
        transform=ax.transAxes, fontsize=8.6, color="dimgray")

# (b) 纠缠谱
ax = axes[0, 1]
ax.plot(xs, ES[0], "-", color="tab:blue", lw=1.4, label="bond 0 (line)")
ax.plot(xs, ES[1], "o", mfc="none", mec="tab:orange", ms=8, mew=1.3, label="bond 1 (open)")
ax.plot(xs, ES[2], "s", mfc="none", mec="tab:green", ms=6.5, mew=1.3, label="bond 2 (open)")
ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"$-\ln\lambda_\alpha$")
ax.set_xticks(xs); ax.legend(loc="lower right")
ax.set_title(r"(b) entanglement spectrum", fontsize=10.5)

# (c) 谱的演化
ax = axes[1, 0]
cols = plt.cm.viridis(np.linspace(0.05, 0.85, 5))
for i, a in enumerate(range(1, 6)):
    ax.semilogy(sw_e, G0e[:, a], lw=1.2, color=cols[i], label=rf"$\lambda_{a+1}$")
ax.set_xscale("log")
ax.set_xlabel("sweep"); ax.set_ylabel(r"$\lambda_\alpha$ (bond 0)")
ax.set_title(r"(c) spectrum vs sweep, $\tau$ switches dotted", fontsize=10.5)
ax.legend(ncol=3, fontsize=8.4, loc="lower left")
for b in stage_bounds:
    ax.axvline(b, color="gray", ls=":", lw=0.9)

# (d) 键间谱差
ax = axes[1, 1]
ax.loglog(sw_e, np.maximum(bd, 1e-12), lw=1.1, color="tab:purple")
ax.axhline(1e-4, color="crimson", ls="--", lw=0.9)
ax.text(1.15, 1.3e-4, r"check-4 threshold $10^{-4}$", fontsize=8.4, color="crimson")
for b in stage_bounds:
    ax.axvline(b, color="gray", ls=":", lw=0.9)
ax.set_xlabel("sweep"); ax.set_ylabel(r"$\max_\alpha|G_r-G_{r+1}|$")
ax.set_title("(d) bond-to-bond spectral mismatch", fontsize=10.5)

fig.suptitle(r"3.3(b)(c): the three spectra, their evolution, and bond consistency "
             r"($g$=0.428, $D_s$=6)", fontsize=10.5)
overlap_check(fig, "fig7")
save(fig, "fig7_spectra_and_evolution_g0.428_Ds6.png")

print("ALL FIGURES DONE")
