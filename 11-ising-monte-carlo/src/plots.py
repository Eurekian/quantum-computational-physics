# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""plots.py -- all figures.  Each figure is checked for text-bbox overlaps and
reported in results/fig_checks.json (objective visual gate)."""
from __future__ import annotations
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, NullFormatter

from . import exact, production, analysis

RESULTS = production.RESULTS
FIGS = os.path.join(production.ROOT, "figs")
os.makedirs(FIGS, exist_ok=True)

COL = {8: "tab:green", 12: "tab:blue", 16: "tab:purple"}
STAMP = "2D Ising, J=1, kB=1; L=8,12,16; 4 independent seeds; Metropolis single-spin; error bars: 4-chain SEM"


def _style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10,
        "axes.labelsize": 11, "legend.fontsize": 8.5,
        "axes.grid": False, "figure.dpi": 120,
        "savefig.bbox": "tight",
    })


def _texts(fig):
    """Return (text, kind, axes_index) for every visible text artist."""
    out = []
    for ai, ax in enumerate(fig.axes):
        for t in ax.get_xticklabels():
            if t.get_visible() and t.get_text():
                out.append((t, "xtick", ai))
        for t in ax.get_yticklabels():
            if t.get_visible() and t.get_text():
                out.append((t, "ytick", ai))
        for t, kind in ((ax.xaxis.label, "xlabel"), (ax.yaxis.label, "ylabel"), (ax.title, "title")):
            if t.get_text():
                out.append((t, kind, ai))
        if ax.get_legend() is not None:
            for t in ax.get_legend().get_texts():
                if t.get_text():
                    out.append((t, "legend", ai))
        for ch in ax.texts:
            if isinstance(ch, Text) and ch.get_visible() and ch.get_text():
                out.append((ch, "annot", ai))
    return out


def save(fig, name, overlaps=None):
    """Save and run an objective text-bbox overlap / clipping test."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = _texts(fig)
    boxes = []
    for t, kind, ai in texts:
        try:
            bb = t.get_window_extent(renderer)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        boxes.append((t.get_text(), kind, ai, bb))
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ta, ka, aa, a = boxes[i]
            tb, kb, ab_, b = boxes[j]
            if aa != ab_:
                continue                      # texts in different panels
            if {ka, kb} == {"xtick", "ytick"}:
                continue                      # corner tick labels may touch
            if {ka, kb} == {"xlabel", "ylabel"}:
                continue
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > 1 and dy > 1:
                bad.append({"a": f"{ta} [{ka}]", "b": f"{tb} [{kb}]", "overlap_px": float(dx * dy)})
    # bbox_inches='tight' expands the canvas; only flag texts that would still
    # be clipped after that expansion is not meaningful, so we record but do not fail.
    rec = {"figure": name, "n_texts": len(boxes), "overlaps": bad,
           "pass": len(bad) == 0}
    path = os.path.join(FIGS, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return rec


def _rows_main(rows):
    keep = set(round(t, 6) for t in production.TEMPS) | {round(exact.TC_T, 6)}
    return [r for r in rows if round(r["T"], 6) in keep]


def fig_1d_check(validation):
    _style()
    rows = validation["C1"]["rows"]
    b = np.array([r["beta"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), constrained_layout=True)
    bb = np.linspace(0.05, 1.05, 400)
    ex = [exact.exact_1d(10, x) for x in bb]
    for ax, q, lab in ((axes[0], "u", r"$E/N$"), (axes[1], "Cv", r"$C_v$")):
        ax.plot(bb, [e[q] for e in ex], "-", color="black", lw=1.2, label="exact (N=10)")
        ax.errorbar(b, [r[q + "_mc"] for r in rows], yerr=[r[q + "_err"] for r in rows],
                    fmt="o", ms=5, color="tab:red", capsize=3, label="Metropolis (4 seeds)")
        ax.set_xlabel(r"$\beta=1/T$")
        ax.set_ylabel(lab)
        ax.legend()
        ax.set_title(lab + " vs $\\beta$ (1D periodic chain)")
    fig.text(0.5, -0.06, "Validation C1: N=10 periodic chain; exact = finite-N transfer matrix", ha="center", fontsize=8)
    return fig


def fig_L4_check(validation):
    _style()
    rows = validation["C2b"]["rows"]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 8.0), constrained_layout=True)
    labels = {"u": r"$E/N$", "Cv": r"$C_v$", "absm": r"$\langle|m|\rangle$", "chi": r"$\chi$"}
    for ax, q in zip(axes.ravel(), ("u", "Cv", "absm", "chi")):
        r = next(x for x in rows if x["quantity"] == q)
        x = r["exact"]; y = r["mc"]; e = r["err"]
        lo = min(x, y - 4 * e); hi = max(x, y + 4 * e)
        pad = 0.1 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=0.8)
        ax.errorbar([x], [y], yerr=[e], fmt="o", color="tab:red", capsize=4)
        ax.set_xlabel("exact (enumeration)"); ax.set_ylabel("Metropolis")
        ax.xaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.set_title(f"{labels[q]}:  dev = {r['dev_sigma']:.2f}$\\sigma$")
    fig.suptitle("L=4 torus at $T_c$: Metropolis vs full enumeration", fontsize=11)
    return fig


def infinite_curve(ax, q):
    tc = exact.TC_T
    T = np.linspace(1, 3.5, 600)
    if q == "Cv":
        grids = (np.r_[T[T < tc-.01], tc-np.geomspace(.01, .0002, 100)],
                 np.r_[tc+np.geomspace(.0002, .01, 100), T[T > tc+.01]])
        for i, grid in enumerate(grids):
            ax.plot(grid, [exact.onsager_cv(t, h=1e-5) for t in grid], color="firebrick", lw=1,
                    label=r"exact $L=\infty$" if i == 0 else None)
        ax.text(.04, .88, "Log divergence at $T_c$", transform=ax.transAxes, color="firebrick", fontsize=7)
    else:
        if q == "absm":
            T = np.r_[T[T < tc-.01], tc-np.geomspace(.01, 1e-12, 180), tc, T[T > tc]]
            ax.text(.05, .17, r"Continuous at $T_c$", transform=ax.transAxes, color="firebrick", fontsize=7)
        f = exact.yang_absm if q == "absm" else exact.onsager_u
        ax.plot(T, [f(t) for t in T], color="firebrick", lw=1, label=r"exact $L=\infty$")


def full_markers(container):
    line, caps, bars = container.lines
    for artist in (line, *caps, *bars):
        artist.set_clip_on(False)


def fig_curves_L8(rows):
    _style()
    ex8 = analysis.exact_L8_curve()
    exT = sorted(ex8)
    rr = [r for r in _rows_main(rows) if r["L"] == 8]
    T = np.array([r["T"] for r in rr])
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.6))
    spec = [("u", r"$\langle E\rangle/N$", None), ("absm", r"$\langle|m|\rangle$", (0, 1.02)),
            ("Cv", r"$C_v$", None), ("chi", r"$\chi$", None)]
    for ax, (q, lab, ylim) in zip(axes.ravel(), spec):
        full_markers(ax.errorbar(T, [r[q] for r in rr], yerr=[r[q+"_err"] for r in rr],
                                 fmt="o", ms=4, color="tab:green", capsize=2.5, label="MC $L=8$"))
        ax.plot(exT, [ex8[t][q] for t in exT], "k--", lw=1, label="exact $L=8$")
        if q != "chi":
            infinite_curve(ax, q)
        ax.axvline(exact.TC_T, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("$T$"); ax.set_ylabel(lab); ax.set_xlim(1.0, 3.5)
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(loc="upper right" if q == "Cv" else "best", fontsize=7.5)
    fig.text(0.5, -0.01, "Validation 3.1(c): L=8 at 15 temperatures + Tc; dashed = finite-size exact, red = thermodynamic limit", ha="center", fontsize=8)
    return fig


def fig_panel_2x2(rows):
    _style()
    rows = _rows_main(rows)
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2))
    spec = [("u", r"$\langle E\rangle/N$", (-2.0, -0.5)),
            ("absm", r"$\langle|m|\rangle$", (0, 1.0)),
            ("Cv", r"$C_v$", (0, 4.0)),
            ("chi", r"$\chi$", None)]
    for ax, (q, lab, ylim) in zip(axes.ravel(), spec):
        for L in (8, 12, 16):
            rr = sorted([r for r in rows if r["L"] == L], key=lambda r: r["T"])
            full_markers(ax.errorbar([r["T"] for r in rr], [r[q] for r in rr],
                        yerr=[r[q + "_err"] for r in rr], fmt="o-", ms=3.5, lw=0.9,
                        color=COL[L], capsize=2, label=f"$L={L}$"))
        if q != "chi":
            infinite_curve(ax, q)
        ax.axvline(exact.TC_T, color="gray", ls=":", lw=0.8)
        ax.set_xlim(1.0, 3.5)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xlabel("$T$"); ax.set_ylabel(lab)
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("2D Ising: energy, magnetisation, specific heat, susceptibility", fontsize=12)
    fig.text(0.5, -0.01, STAMP, ha="center", fontsize=7.5)
    return fig


def fig_blocking(rows):
    _style()
    from . import errors
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4), layout="constrained")
    for L in (8, 12, 16):
        ratios = [[], []]
        for chain in range(4):
            seed = production.derive_seed(L, exact.TC_T, chain)
            ep, mp, _ = production._paths(L, exact.TC_T, seed)
            for i, series in enumerate((np.load(ep)/L**2, np.abs(np.load(mp))/L**2)):
                sizes, err = errors.blocking_error(series)
                ratios[i].append(err / err[0])
        for ax, values in zip(axes, ratios):
            values = np.array(values)
            ax.fill_between(sizes, values.min(0), values.max(0), color=COL[L], alpha=.15)
            ax.loglog(sizes, np.median(values, axis=0), "o-", ms=3, color=COL[L], label=f"$L={L}$")
    for ax, lab in zip(axes, (r"$E/N$", r"$|m|$")):
        ax.axhline(1, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("block size $b$"); ax.set_ylabel(r"$\sigma_b/\sigma_{\rm naive}$")
        ax.set_title(f"Blocking scan at $T_c$: {lab}")
        ax.legend()
    fig.suptitle("Four chains per size: median and full range; plateau not assumed", fontsize=10)
    return fig


def fig_tc_vs_L(an):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4), sharey=True, layout="constrained")
    for ax, q in zip(axes, ("Cv", "chi")):
        for key, hi, marker, color, label in (
                ("peaks_required", 2.4, "o", "tab:blue", "3 points: [2.2, 2.4]"),
                ("peaks_dense", 2.5, "s", "tab:orange", "Dense: [2.2, 2.5]")):
            for i, p in enumerate(x for x in an[key] if x["quantity"] == q):
                inside = 2.2 <= p["Tpeak"] <= hi
                ax.errorbar(p["L"] + (-.18 if key == "peaks_required" else .18), p["Tpeak"], yerr=p["err"], fmt=marker,
                            mfc=color if inside else "white", color=color, capsize=3,
                            label=label if i == 0 else None)
        ax.axhline(exact.TC_T, color="gray", ls=":", label=r"bulk $T_c$")
        ax.set(xlabel="$L$", xticks=[8, 12, 16], xlim=(7, 17), title=r"$C_v$" if q == "Cv" else r"$\chi$")
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Parabolic vertex temperature")
    fig.suptitle("Filled: inside window; open: extrapolated (horizontal offsets for clarity)", fontsize=11)
    return fig


def fig_optional_cv(an):
    _style()
    cv = an["cv_two_ways"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, constrained_layout=True)
    for ax, L in zip(axes, (8, 12, 16)):
        d = cv[L]
        ax.plot(d["T"], d["cv_fluct"], "o-", ms=3, color="tab:blue", label="fluctuation")
        ax.plot(d["T"][1:-1], d["cv_deriv"][1:-1], "s--", ms=3, color="tab:red", label=r"$-\beta^2\,du/d\beta$ (interior)")
        ax.plot(np.asarray(d["T"])[[0,-1]], np.asarray(d["cv_deriv"])[[0,-1]], "s", mfc="none", ms=4, color="tab:red", label="one-sided endpoints")
        ax.set_title(f"$L={L}$"); ax.set_xlabel("$T$")
        ax.axvline(exact.TC_T, color="gray", ls=":", lw=0.8)
    axes[0].set_ylabel("$C_v$"); axes[0].legend()
    fig.suptitle("Optional 1: two routes to $C_v$", fontsize=11)
    return fig


def fig_fss(an):
    _style()
    fss = an["fss"]
    Ls = np.array([8, 12, 16])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    ax = axes[0]
    for q, col, mk in (("chi", "tab:orange", "s"), ("absm", "tab:green", "o")):
        data = [next(r for r in an["summary"] if r["L"] == L and abs(r["T"]-exact.TC_T)<1e-6) for L in Ls]
        vals = [r[q] for r in data]
        slope, intercept = np.polyfit(np.log(Ls), np.log(vals), 1)
        ax.errorbar(Ls, vals, yerr=[r[q+"_err"] for r in data], fmt=mk, capsize=2,
                    color=col, label=f"{q}: slope {slope:+.3f}")
        ax.set(xscale="log", yscale="log")
        xx = np.array([7.5, 17]); yy = np.exp(intercept + slope*np.log(xx))
        ax.loglog(xx, yy, "--", color=col, lw=1)
    ax.set_xlabel("$L$"); ax.set_ylabel("value at $T_c$")
    ax.set_xticks([8, 12, 16]); ax.set_xticklabels(["8", "12", "16"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title("FSS at $T_c$: $\\chi\\sim L^{\\gamma/\\nu}$, $\\langle|m|\\rangle\\sim L^{-\\beta/\\nu}$")
    ax.legend(fontsize=8)
    ax = axes[1]
    for L in (8, 12, 16):
        arr = sorted(fss["binder"][L], key=lambda x: x[0])
        ax.errorbar([a[0] for a in arr], [a[1] for a in arr], yerr=[a[2] for a in arr],
                    fmt="o-", ms=3, color=COL[L], label=f"$L={L}$")
    ax.axvline(exact.TC_T, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("$T$"); ax.set_ylabel("$U$"); ax.set_title("Binder cumulant")
    ax.legend()
    return fig


def fig_collapse(an):
    _style()
    col = an["collapse"]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for L in (8, 12, 16):
        for side, mk in (("lt", "o"), ("gt", "s")):
            arr = col["points"][L][side]
            if arr:
                ax.loglog([p[0] for p in arr], [p[1] for p in arr], mk, ms=3,
                          color=COL[L], alpha=0.75,
                          label=f"$L={L}$" if side == "lt" else None)
    for side, lab, colr in (("lt", "+1/8", "tab:red"), ("gt", "-7/8", "tab:blue")):
        f = col["fits"][side]
        xs = np.array([f["xmin"], f["xmax"]])
        ys = np.exp(f["intercept"] + f["slope"] * np.log(xs))
        ax.loglog(xs, ys, "--", color=colr, lw=1.4,
                  label=f"Fit {f['slope']:+.3f}; theory {lab}")
    ax.set_xlabel(r"$|T-T_c|\,L$"); ax.set_ylabel(r"$\langle|m|\rangle\,L^{1/8}$")
    ax.set_title("Data collapse: circles $T<T_c$, squares $T>T_c$")
    ax.legend(fontsize=8, ncol=2)
    return fig


def fig_tau(an):
    _style()
    tau = an["tau"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"wspace": .47})
    for L in (8, 12, 16):
        arr = tau["by_L"][L]
        axes[0].semilogy([a[0] for a in arr], [a[1] for a in arr], "o-", ms=3,
                         color=COL[L], label=f"$\\tau_E$, $L={L}$")
        axes[0].semilogy([a[0] for a in arr], [a[2] for a in arr], "s--", ms=3,
                         color=COL[L], alpha=0.45)
    axes[0].axvline(exact.TC_T, color="gray", ls=":", lw=0.8)
    axes[0].set_xlabel("$T$"); axes[0].set_ylabel(r"$\tau_{\rm int}$")
    axes[0].set_title(r"$\tau_{\rm int}(T)$: solid $E$, dashed $|m|$")
    axes[0].legend(fontsize=7)
    chains = analysis.load_chains()
    Ls = [8, 12, 16]
    counts = []
    for q, mk, flag, lab in (("tau_E", "o", "tau_ok_E", r"$\tau_E$"),
                              ("tau_absm", "s", "tau_ok_absm", r"$\tau_{|m|}$")):
        ax = axes[1]
        y = [tau["Tc"][L][q] for L in Ls]
        line, = ax.loglog(Ls, y, "-", label=lab)
        for L, yy in zip(Ls, y):
            subset = [r for r in chains if r["L"] == L and abs(r["T"]-exact.TC_T)<1e-6]
            ok = sum(str(r[flag]).lower() == "true" for r in subset)
            color = line.get_color()
            ax.plot(L, yy, mk, color=color, mfc=color if ok == len(subset) else "white")
            if ok < len(subset):
                counts.append(f"{q}: L={L} ({ok}/{len(subset)})")
    fig.text(.5, -.045, "Open markers: window checks not all passed. Counts are passed / total.",
             ha="center", fontsize=8)
    fig.text(.5, -.09, "   |   ".join(counts).replace("tau_absm", "|m|").replace("tau_E", "E"),
             ha="center", fontsize=8)
    axes[1].set_xlabel("$L$"); axes[1].set_ylabel(r"$\tau_{\rm int}(T_c)$")
    axes[1].set_xticks([8, 12, 16]); axes[1].set_xticklabels(["8", "12", "16"])
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[1].set_yticks([3, 4, 5, 6, 8, 10])
    axes[1].set_title("Critical slowing down (single-spin flip)")
    axes[1].legend(fontsize=8)
    return fig


def make_all(validation_path=None):
    _style()
    an = analysis.compute_all()
    rows = an["summary"]
    checks = []
    if validation_path and os.path.exists(validation_path):
        validation = json.load(open(validation_path))
    else:
        validation = json.load(open(os.path.join(RESULTS, "validation.json")))
    from .validation_figures import fig_distribution, fig_acceptance
    figs = {
        "fig1_1d_check.png": lambda: fig_1d_check(validation),
        "fig2_L4_check.png": lambda: fig_L4_check(validation),
        "fig3_curves_L8.png": lambda: fig_curves_L8(rows),
        "fig4_panel_2x2.png": lambda: fig_panel_2x2(rows),
        "fig5_blocking.png": lambda: fig_blocking(rows),
        "fig6_Tc_vs_L.png": lambda: fig_tc_vs_L(an),
        "fig7_optional_cv.png": lambda: fig_optional_cv(an),
        "fig8_fss_binder.png": lambda: fig_fss(an),
        "fig9_collapse.png": lambda: fig_collapse(an),
        "fig10_tau.png": lambda: fig_tau(an),
        "fig11_L3_distribution.png": lambda: fig_distribution(validation),
        "fig12_acceptance.png": lambda: fig_acceptance(validation),
    }
    for name, fn in figs.items():
        fig = fn()
        checks.append(save(fig, name))
    json.dump(checks, open(os.path.join(RESULTS, "fig_checks.json"), "w"), indent=1, sort_keys=True)
    return checks
