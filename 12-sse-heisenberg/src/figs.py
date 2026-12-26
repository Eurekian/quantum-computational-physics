# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""All figures.  Each figure saves its plotted arrays to figs/data/*.npz so that
check_figs.py can verify data correctness independently. The separate check
script also performs a text-bounding-box audit.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import bonds  # noqa: E402
import ed  # noqa: E402

FIG = os.environ.get("QMC_FIG_DIR", os.path.join(ROOT, "figs"))
DAT = os.path.join(FIG, "data")
TAB = os.path.join(ROOT, "results", "tables")
for d in (FIG, DAT):
    os.makedirs(d, exist_ok=True)

BETHE = 0.25 - np.log(2.0)
# Shared temperature colors for the two N=32 correlation plots.
TEMP_COLORS = {0.5: "#005A9C", 0.25: "#A13300", 0.125: "#00664F", 0.0625: "#702A83"}
plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 11, "legend.fontsize": 8.5,
    "figure.dpi": 130, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.4,
})

with open(os.path.join(TAB, "summary.json")) as f:
    SUMMARY = json.load(f)


def save(fig, filename, **kw):
    metadata = {"CreationDate": None, "ModDate": None} if str(filename).endswith(".pdf") else None
    fig.savefig(filename, metadata=metadata, **kw)


def plot_uncertainty(ax, x, y, err, *, series, fmt="o-", **kwargs):
    """Draw unchanged ±err in data coordinates and keep its exact export values."""
    container = ax.errorbar(x, y, yerr=err, fmt=fmt, ms=2.6, mfc="none",
                            mew=0.85, capsize=2.2, capthick=0.85,
                            ecolor="#202020", elinewidth=0.85, zorder=3, **kwargs)
    for cap in container.lines[1]:
        cap.set_zorder(4)
    container.qmc_uncertainty = (series, np.array(err, copy=True))
    return container


def get(label):
    return SUMMARY.get(label)


def series(key, n):
    out = []
    for lab, p in SUMMARY.items():
        if lab.startswith(key):
            out.append(p)
    return out


def labels_for(prefix):
    return sorted([l for l in SUMMARY if l.startswith(prefix)],
                  key=lambda l: SUMMARY[l]["beta"])


def fig_energy():
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    labs = labels_for("chain32_")
    beta = np.array([SUMMARY[l]["beta"] for l in labs])
    E = np.array([SUMMARY[l]["E"] / SUMMARY[l]["N"] for l in labs])
    Ee = np.array([SUMMARY[l]["E_err"] / SUMMARY[l]["N"] for l in labs])
    T = 1.0 / beta
    plot_uncertainty(ax, T, E, Ee, series="E/N (N=32)", label="SSE, $N=32$")
    curves = {}
    for N, col, ls in ((8, "C0", "--"), (10, "C1", "-.")):
        b = bonds.chain(N)
        ev, _ = ed.full_spectrum(N, b)
        Ts = np.linspace(0.05, 4.0, 120)
        Es = np.array([ed.thermo(ev, 1 / t, N)["E"] / N for t in Ts])
        curves.update({f"T{N}": Ts, f"E{N}": Es})
        ax.plot(Ts, Es, color=col, ls=ls, lw=1.0, label=f"ED, $N={N}$")
    ax.axhline(BETHE, color="0.35", lw=1.0, ls=":", label=r"Bethe $1/4-\ln 2$")
    ax.set_xscale("log")
    ax.set_xlabel("$T$")
    ax.set_ylabel("$E/N$")
    ax.set_ylim(-0.48, 0.0)
    ax.legend(loc="upper left", frameon=False)
    ax.set_title(r"1D Heisenberg chain: energy", fontsize=10)
    save(fig, os.path.join(FIG, "fig1_energy_T.pdf"))
    save(fig, os.path.join(FIG, "fig1_energy_T.png"))
    np.savez(os.path.join(DAT, "fig1.npz"), T=T, E=E, Ee=Ee, Bethe=BETHE, **curves)
    return fig


def fig_cv():
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    labs = labels_for("chain32_")
    beta = np.array([SUMMARY[l]["beta"] for l in labs])
    cv = np.array([SUMMARY[l]["cv"] for l in labs])
    cve = np.array([SUMMARY[l]["cv_err"] for l in labs])
    T = 1.0 / beta
    plot_uncertainty(ax, T, cv, cve, series="c_v (N=32)", label="SSE, $N=32$")
    curves = {}
    for N, col, ls in ((8, "C0", "--"), (10, "C1", "-.")):
        b = bonds.chain(N)
        ev, _ = ed.full_spectrum(N, b)
        Ts = np.linspace(0.05, 4.0, 120)
        cvs = np.array([ed.thermo(ev, 1 / t, N)["cv"] for t in Ts])
        curves.update({f"T{N}": Ts, f"cv{N}": cvs})
        ax.plot(Ts, cvs, color=col, ls=ls, lw=1.0, label=f"ED, $N={N}$")
    ax.set_xscale("log")
    ax.set_xlabel("$T$")
    ax.set_ylabel("$c_v$ (per site)")
    ax.set_ylim(0, 0.45)
    ax.legend(frameon=False)
    ax.set_title(r"1D Heisenberg chain: specific heat", fontsize=10)
    save(fig, os.path.join(FIG, "fig2_cv_T.pdf"))
    save(fig, os.path.join(FIG, "fig2_cv_T.png"))
    np.savez(os.path.join(DAT, "fig2.npz"), T=T, cv=cv, cve=cve, **curves)
    return fig


def fig_nM():
    labs = labels_for("chain32_")
    beta = np.array([SUMMARY[l]["beta"] for l in labs])
    n = np.array([SUMMARY[l]["n"] for l in labs])
    ne = np.array([SUMMARY[l]["n_err"] for l in labs])
    M = np.array([SUMMARY[l]["M_final"] for l in labs])
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.0, 3.8))
    plot_uncertainty(a1, beta, n / (beta * 32), ne / (beta * 32),
                     series="mean n / (beta N)", label=r"$\langle n\rangle/(\beta N)$")
    a1.axhline(np.log(2), color="0.3", ls=":", lw=1.0, label=r"$\ln 2$")
    a1.set_xscale("log")
    a1.set_xlabel(r"$\beta$")
    a1.set_ylabel(r"$\langle n\rangle/(\beta N)$")
    a1.set_ylim(-0.02, 0.75)
    a1.legend(frameon=False)
    a1.set_title("operator density (ground-state limit $\\ln 2$)", fontsize=10)

    a2.plot(beta, M, "s-", ms=4, label="$M$ (max over replicas)")
    plot_uncertainty(a2, beta, 4 * n / 3, 4 * ne / 3, fmt="^--", lw=0.9,
                     series="4 mean n / 3", label=r"$4\langle n\rangle/3$")
    plot_uncertainty(a2, beta, n, ne, lw=0.8, series="mean n",
                     label=r"$\langle n\rangle$ (pooled)")
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlabel(r"$\beta$")
    a2.set_ylabel("operators")
    a2.legend(frameon=False, loc="lower right")
    a2.set_title("cut-off self-adjustment", fontsize=10)

    p16 = SUMMARY["chain32_b16"]
    sweeps = 1 + np.arange(len(p16["hist_M"])) * p16["hist_step"]
    a3.plot(sweeps, p16["hist_M"], lw=1.0, label="$M$")
    a3.plot(sweeps, p16["hist_n"], lw=0.8, alpha=0.8, label="$n$")
    a3.set_xlabel("sweep")
    a3.set_ylabel("operators")
    a3.legend(frameon=False)
    a3.set_title(r"$\beta=16$ cutoff tuning (replica 0)", fontsize=10)
    fig.tight_layout()
    save(fig, os.path.join(FIG, "fig3_nM.pdf"))
    save(fig, os.path.join(FIG, "fig3_nM.png"))
    np.savez(os.path.join(DAT, "fig3.npz"), beta=beta, n=n, ne=ne, M=M,
             four_thirds=4 * n / 3, density=n / (beta * 32),
             density_err=ne / (beta * 32), limit=np.log(2),
             sweeps=sweeps, hist_M=p16["hist_M"], hist_n=p16["hist_n"])
    return fig


def fig_Sq():
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    labs = [l for l in labels_for("chain32_") if "S_phys" in SUMMARY[l]]
    rows = []
    for l in labs:
        p = SUMMARY[l]
        half = p["N"] // 2 + 1
        q = np.array(p["q"][:half])
        S = np.array(p["S_phys"][:half])
        Se = np.array(p["S_phys_err"][:half])
        plot_uncertainty(ax, q, S, Se, lw=1.0, color=TEMP_COLORS[p["T"]],
                         series=f"S(q), T={p['T']:g}", label=f"$T={p['T']:.4g}$")
        rows.append((q, S, Se))
    # ED N=8 comparison at T=0.5 (beta=2), on its own momentum grid.
    b = bonds.chain(8)
    ev, V = ed.full_spectrum(8, b)
    _, S8 = ed.exact_corr(ev, V, 2.0, 8)
    q8 = np.arange(5) * 2 * np.pi / 8
    S8 = S8[:5]
    ax.plot(q8, S8, "k--", lw=1.0, label="ED $N=8$, $T=0.5$")
    ax.set_xlabel("$q$")
    ax.set_ylabel("$S(q)$")
    ax.set_xlim(-0.08, np.pi + 0.08)
    ax.set_xticks([0, np.pi / 2, np.pi])
    ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$"])
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    ax.set_title(r"structure factor, $N=32$ (AF peak at $q=\pi$)", fontsize=10)
    save(fig, os.path.join(FIG, "fig4_Sq.pdf"))
    save(fig, os.path.join(FIG, "fig4_Sq.png"))
    np.savez(os.path.join(DAT, "fig4.npz"),
             q=np.array([row[0] for row in rows]),
             S=np.array([row[1] for row in rows]),
             Se=np.array([row[2] for row in rows]),
             T=np.array([SUMMARY[l]["T"] for l in labs]),
             q8=q8, S8=S8, beta8=2.0)
    return fig


def fig_Sq_peak_zoom():
    """Appendix companion: four q=pi points on common, unscaled delta axes."""
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.15), sharex=True, sharey=True)
    B = [SUMMARY[l] for l in labels_for("chain32_") if "S_phys" in SUMMARY[l]]
    centers = np.array([p["S_phys"][p["N"] // 2] for p in B])
    errors = np.array([p["S_phys_err"][p["N"] // 2] for p in B])
    temps = np.array([p["T"] for p in B])
    xlim = np.pi + np.array([-1, 1]) * np.pi / 64
    ylim = (-0.003, 0.003)
    for ax, T, center, se in zip(axes.flat, temps, centers, errors):
        ax.set_title(rf"$T={T:g}$   |   peak mean = {center:.6f}", fontsize=10)
        ax.axhline(0, color="0.6", lw=0.75, ls=":")
        plot_uncertainty(ax, np.array([np.pi]), np.zeros(1), np.array([se]), fmt="o",
                         series=f"peak deviation, T={T:g}", color=TEMP_COLORS[T])
        ax.set(xlim=xlim, ylim=ylim, xticks=[np.pi], yticks=[-0.002, 0, 0.002])
        ax.set_xticklabels([r"$\pi$"])
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel(r"Momentum $q$ (zoomed around $\pi$)", fontsize=11)
    fig.supylabel(r"$S(q)-\widehat{S}(\pi)$ within each panel", fontsize=11)
    fig.tight_layout(pad=0.9, h_pad=1.25, w_pad=1.55)
    for ext in ("pdf", "png"):
        save(fig, os.path.join(FIG, "fig4_Sq_peak_zoom." + ext))
    np.savez(os.path.join(DAT, "fig4_peak_zoom.npz"), q=np.pi, T=temps,
             peak_mean=centers, deviation=np.zeros_like(centers), se=errors,
             xlim=xlim, ylim=ylim)
    return fig


def fig_Cr():
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    labs = [l for l in labels_for("chain32_") if "C" in SUMMARY[l]]
    rows = []
    for l in labs:
        p = SUMMARY[l]
        C = np.array(p["C"])
        Ce = np.array(p["C_err"])
        N = int(p["N"])
        r = np.arange(N // 2 + 1)          # independent half of the ring
        stag = ((-1.0) ** r) * C[:len(r)]
        seg = Ce[:len(r)]
        # Keep signed values at individually significant separations; NaNs break lines.
        keep = np.abs(stag) > 3 * seg
        plotted = np.where(keep, stag, np.nan)
        errors = np.where(keep, seg, np.nan)
        rows.append((stag, seg, keep, plotted, errors))
        plot_uncertainty(ax, r, plotted, errors, lw=1.0, color=TEMP_COLORS[p["T"]],
                         series=f"(-1)^r C(r), T={p['T']:g}", label=f"$T={p['T']:.4g}$")
    ax.set_yscale("symlog", linthresh=1e-5)
    ax.text(0.02, 0.03, r"Only $|C|>3\sigma$ shown", transform=ax.transAxes,
            fontsize=8, va="bottom")
    np.savez(os.path.join(DAT, "fig5.npz"), r=r,
             T=[SUMMARY[l]["T"] for l in labs], C=[row[0] for row in rows],
             Cerr=[row[1] for row in rows], keep=[row[2] for row in rows],
             plotted=[row[3] for row in rows], plotted_err=[row[4] for row in rows])
    ax.set_xlabel("$r$")
    ax.set_ylabel(r"$(-1)^r C(r)$")
    ax.legend(frameon=False)
    ax.set_title(r"staggered correlations $(-1)^r\langle S^z_0S^z_r\rangle$, $N=32$",
                 fontsize=10)
    save(fig, os.path.join(FIG, "fig5_Cr.pdf"))
    save(fig, os.path.join(FIG, "fig5_Cr.png"))
    return fig


def fig_square():
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))
    d = {}
    for ax, (pre, mark, name, ref, col) in zip(axes, (("sq4_", "o", "4x4", -0.701780, "C0"),
                                                      ("sq8_", "s", "8x8", -0.673, "C1"))):
        labs = labels_for(pre)
        beta = np.array([SUMMARY[l]["beta"] for l in labs])
        E = np.array([SUMMARY[l]["E"] / SUMMARY[l]["N"] for l in labs])
        Ee = np.array([SUMMARY[l]["E_err"] / SUMMARY[l]["N"] for l in labs])
        plot_uncertainty(ax, 1.0 / beta, E, Ee, fmt=mark + "-", color=col,
                         series=f"E/N ({name})", label=f"SSE {name}")
        ax.axhline(ref, color="0.3", lw=1.0, ls=":", label=(f"ED {ref:.6f}" if pre == "sq4_" else "Ref. approx. $-0.673$"))
        ax.set_xlabel(r"$1/\beta = T$")
        ax.set_ylabel("$E/N$")
        ax.legend(frameon=False, fontsize=8.5)
        ax.set_title(f"{name} lattice: low-temperature energy", fontsize=10)
        d[pre + "T"] = 1.0 / beta
        d[pre + "E"] = E
        d[pre + "Ee"] = Ee
        d[pre + "ref"] = ref
    fig.tight_layout()
    save(fig, os.path.join(FIG, "fig6_square.pdf"))
    save(fig, os.path.join(FIG, "fig6_square.png"))
    np.savez(os.path.join(DAT, "fig6.npz"), **d)
    return fig


def fig_accept():
    path = os.path.join(TAB, "acceptance.csv")
    if not os.path.exists(path):
        return None
    d = np.genfromtxt(path, delimiter=",", names=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    curves = {}
    Nb = 8
    for ax, (branch, M, beta, title) in zip(axes, ((0, 16, 0.5, "insertion"),
                                                   (1, 6, 2.0, "removal"))):
        sel = d["branch"] == branch
        nn = d["n"][sel].astype(int)
        att = (d["ins_att"] if branch == 0 else d["rem_att"])[sel]
        rate = (d["ins_rate"] if branch == 0 else d["rem_rate"])[sel]
        if branch == 0:
            nn_all = np.arange(0, M)
            curve = np.minimum(1.0, beta * Nb / (2 * (M - nn_all)))
        else:
            nn_all = np.arange(1, M + 1)
            curve = np.minimum(1.0, 2 * (M - nn_all + 1) / (beta * Nb))
        ax.plot(nn_all, curve, "k-", lw=1.2, label="formula")
        keep = (att >= 200) & np.isin(nn, nn_all)
        err = np.sqrt(np.clip(rate * (1 - rate), 0, None) / np.maximum(att, 1))
        plot_uncertainty(ax, nn[keep], rate[keep], err[keep], fmt="s", color="C3",
                         series=f"{title} acceptance", label="measured (attempts $\\geq$ 200)")
        curves.update({f"n{branch}": nn_all, f"formula{branch}": curve,
                       f"measured_n{branch}": nn[keep], f"measured_rate{branch}": rate[keep],
                       f"measured_err{branch}": err[keep]})
        ax.set_xlabel("$n$")
        ax.set_ylabel("acceptance")
        ax.set_title(f"{title}: $\\beta={beta}$, $M={M}$, $N_b={Nb}$", fontsize=10)
        ax.set_ylim(-0.03, 1.05)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, os.path.join(FIG, "fig7_acceptance.pdf"))
    save(fig, os.path.join(FIG, "fig7_acceptance.png"))
    np.savez(os.path.join(DAT, "fig7.npz"), n=d["n"], branch=d["branch"],
             rate=np.where(d["branch"] == 0, d["ins_rate"], d["rem_rate"]),
             att=np.where(d["branch"] == 0, d["ins_att"], d["rem_att"]), **curves)
    return fig


def main():
    figs = [fig_energy, fig_cv, fig_nM, fig_Sq, fig_Cr, fig_square, fig_accept,
            fig_Sq_peak_zoom]
    for fn in figs:
        f = fn()
        if f is not None:
            plt.close(f)
            print("ok", fn.__name__)


if __name__ == "__main__":
    main()
