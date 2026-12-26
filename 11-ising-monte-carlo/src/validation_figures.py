# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Validation figures built from the C3 and C4 records in validation.json."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

__all__ = ["fig_distribution", "fig_acceptance"]

_INK = "#253241"
_MUTED = "#526274"
_MC = "#146F91"
_EXACT_FILL = "#E5EBF1"
_EXACT_EDGE = "#68788B"
_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.labelcolor": _INK,
    "axes.edgecolor": _EXACT_EDGE,
    "axes.linewidth": 0.7,
    "axes.facecolor": "white",
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": _INK,
    "xtick.color": _MUTED,
    "ytick.color": _MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.facecolor": "white",
}


def _y_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDE5EC", linewidth=0.65)
    ax.tick_params(length=3, width=0.7)


def _heading(fig, title):
    # Reserve separate figure-level space for the heading and shared legend.
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.85))
    fig.suptitle(title, y=0.985, fontsize=14, fontweight="bold").set_in_layout(False)


def _legend(fig, handles):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncols=2)


def fig_distribution(validation: dict) -> Figure:
    """Compare the stored C3 probability masses and show raw MC − exact residuals."""
    check = validation["C3"]
    with mpl.rc_context(_STYLE):
        fig = plt.figure(figsize=(8.2, 5.0), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=(2.3, 1))
        _heading(fig, r"C3  |  Equilibrium distributions on the $3 \times 3$ lattice at $T_c$")
        for col, (key, title, xlabel) in enumerate((
            ("E", "(a)  Energy", r"Total energy $E$"),
            ("M", "(b)  Magnetization", r"Total magnetization $M$"),
        )):
            rows = sorted(check[key]["rows"], key=lambda row: row["value"])
            x = np.array([row["value"] for row in rows])
            exact = np.array([row["p_exact"] for row in rows])
            mc = np.array([row["p_mc"] for row in rows])
            width = 0.34 * (min(np.diff(x)) if len(x) > 1 else 1)

            probability = fig.add_subplot(grid[0, col])
            residual = fig.add_subplot(grid[1, col], sharex=probability)
            bars_exact = probability.bar(x - width / 2, exact, width=width,
                                         color=_EXACT_FILL, edgecolor=_EXACT_EDGE,
                                         linewidth=0.8, label="Exact enumeration")
            bars_mc = probability.bar(x + width / 2, mc, width=width, color=_MC,
                                      label="Metropolis MC")
            if col == 0:
                _legend(fig, (bars_exact, bars_mc))
            probability.set_title(title, loc="left", fontweight="bold", pad=7)
            probability.set_ylabel("Probability mass")
            probability.set_ylim(bottom=0)
            probability.yaxis.set_major_locator(MaxNLocator(nbins=4))
            probability.tick_params(axis="x", labelbottom=False, bottom=False)

            residual.bar(x, 100 * (mc - exact), width=width, color=_MC, zorder=3)
            residual.axhline(0, color=_EXACT_EDGE, linewidth=0.8, zorder=2)
            low, high = residual.get_ylim()
            bound = max(abs(low), abs(high))
            residual.set_ylim(-bound, bound)
            residual.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
            residual.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
            residual.set_xticks(x)
            residual.set_xlabel(xlabel)
            residual.set_ylabel("MC − exact\n(percentage points)")
            residual.margins(x=0.05)

            for ax in (probability, residual):
                _y_grid(ax)

        return fig


def fig_acceptance(validation: dict) -> Figure:
    """Compare measured C4 log acceptance with parameter-free Metropolis theory."""
    check = validation["C4"]
    rows = sorted(check["rows"], key=lambda row: row["dE"])
    delta = np.array([row["dE"] for row in rows])
    acceptance = np.array([row["A"] for row in rows])
    measurable = acceptance > 0
    log_a = np.log(acceptance[measurable])
    beta_set = check["beta_set"]
    theory_delta = np.unique([min(0, *delta), 0, max(0, *delta)])

    with mpl.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
        _heading(fig, "C4  |  Metropolis acceptance by energy change")
        theory, = ax.plot(theory_delta, -beta_set * np.maximum(theory_delta, 0),
                          color=_INK, linewidth=1.5,
                          label=rf"Theory: $-\beta\max(0,\Delta E)$, $\beta={beta_set:.5f}$")
        measured, = ax.plot(delta[measurable], log_a, linestyle="none", marker="o",
                            markersize=6.2, markeredgewidth=1.5, markeredgecolor=_MC,
                            markerfacecolor="white", label=r"Measured $\ln A$", zorder=4)
        _legend(fig, (measured, theory))

        for d_e, y in zip(delta[measurable], log_a):
            if d_e > 0:
                ax.annotate(rf"$\beta_{{\mathrm{{point}}}}={-y / d_e:.5f}$", (d_e, y),
                            xytext=(9, 8), textcoords="offset points", fontsize=9, color=_MC)
        span = max(theory_delta[-1] - theory_delta[0], 1)
        ax.set_xlim(theory_delta[0] - 0.06 * span, theory_delta[-1] + 0.23 * span)
        ax.margins(y=0.12)
        ax.set_xticks(delta)
        ax.set_xlabel(r"Proposed energy change $\Delta E$")
        ax.set_ylabel(r"Log acceptance $\ln A$")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        _y_grid(ax)
        if not np.all(measurable):
            omitted = ", ".join(f"{x:g}" for x in delta[~measurable])
            fig.supxlabel(rf"No measured $\ln A$ at $\Delta E = {omitted}$ ($A=0$).",
                          fontsize=9, color=_MUTED)
        return fig
