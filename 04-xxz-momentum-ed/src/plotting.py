# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""All figures for this benchmark.  Hard rules (conventions / standard conventions):

  * the momentum axes use the folded Brillouin zone K in (-pi, pi] and are
    labelled in units of pi (not decimals);
  * discrete-momentum data (E0(k), ground momentum k(J2)) are drawn as
    markers; thin "guide" segments join ADJACENT allowed momenta only - a
    reading aid, never an interpolation (no smooth curves through the points);
  * continuous-scan data (m(h), E0(J2), C(r)) are legitimately joined.

Presentation revision (post visual audit): no annotation overlapping data,
tight y-ranges, pi-symbol ticks, h_sat values in a clear text box, the J2*
level crossing annotated on the scan figure.
"""

from __future__ import annotations

from fractions import Fraction

import matplotlib

matplotlib.use("Agg")  # headless: figures go to files only

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# one place so all six figures share the same look
plt.rcParams.update({
    "font.size": 11.0,
    "axes.titlesize": 11.5,
    "axes.labelsize": 11.5,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "savefig.dpi": 200,
})

__all__ = [
    "fold_k",
    "plot_ek",
    "plot_N8_spectrum",
    "plot_mh",
    "plot_correlators",
    "plot_J2scan",
]


def fold_k(k: np.ndarray, N: int) -> np.ndarray:
    """Fold integer momentum labels k=0..N-1 into K = 2*pi*k/N in (-pi, pi]."""
    K = 2 * np.pi * np.asarray(k, dtype=float) / N
    return np.where(K > np.pi, K - 2 * np.pi, K)


def _pi_ticks(ax, step: Fraction = Fraction(1, 4), lim: float = 1.0) -> None:
    """X ticks at multiples of pi, labelled 0, ±π/4, ±π/2, ... (not decimals)."""
    ticks, labels = [], []
    for v in (Fraction(int(round(s / float(step)))) * step
              for s in np.arange(-lim, lim + 1e-9, float(step))):
        if any(np.isclose(float(v) * np.pi, t) for t in ticks):
            continue
        ticks.append(float(v) * np.pi)
        if v == 0:
            labels.append("0")
            continue
        sign = "-" if v < 0 else ""
        v = abs(v)
        if v == 1:
            labels.append(rf"${sign}\pi$")
        elif v.numerator == 1:
            labels.append(rf"${sign}\pi/{v.denominator}$")
        else:
            labels.append(rf"${sign}{v.numerator}\pi/{v.denominator}$")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)


def plot_ek(k_grid, E0k_0, E0k_05, path) -> None:
    """E(k) of the lowest eigenvalue per block, J2=0 vs J2=0.5.

    Markers carry the physics; the thin guide line joins adjacent allowed
    momenta only (the symmetric zigzag), it does not interpolate.
    """
    N = len(k_grid)
    K = fold_k(np.asarray(k_grid, dtype=float), N)
    order = np.argsort(K)
    K = K[order]
    E0 = np.asarray(E0k_0, dtype=float)[order]
    E05 = np.asarray(E0k_05, dtype=float)[order]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(K, E0, "o-", color="#1f77b4", ms=6, lw=1.0,
            label=r"$J_2 = 0$")
    ax.plot(K, E05, "s--", color="#d62728", ms=6, mfc="none", lw=1.0,
            label=r"$J_2 = 0.5$ (MG)")

    # MG doublet: arrow to the degenerate minimum, text in the empty
    # lower-left corner (checked against the data range below)
    ax.annotate(r"MG point: $E_0(k{=}0) = E_0(k{=}\pi) = -6.0$"
                "\n" r"twofold dimer doublet",
                xy=(0.0, -6.0), xytext=(-0.97 * np.pi, min(E0.min(), E05.min()) + 0.02),
                fontsize=9.0, color="#d62728", va="bottom",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8))

    lo = min(E0.min(), E05.min())
    hi = max(E0.max(), E05.max())
    ax.set_ylim(lo - 0.18, hi + 0.18)
    _pi_ticks(ax, step=Fraction(1, 4), lim=1.0)
    ax.set_xlabel(r"$K = 2\pi k/N$  (folded to $(-\pi,\pi]$)")
    ax.set_ylabel(r"$E_0(k)$")
    ax.set_title(f"Dispersion: lowest eigenvalue per momentum block, N = {N} "
                 r"($S^z_{\rm tot}=0$)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_N8_spectrum(spec_by_k, path, ground_k=None) -> None:
    """Full N=8 spectrum as a function of k (all eigenvalues, markers)."""
    N = len(spec_by_k)
    K = fold_k(np.arange(N), N)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for k in range(N):
        ev = np.asarray(spec_by_k[k], dtype=float)
        ax.plot(np.full_like(ev, K[k]), ev, "o", ms=3.0, color="#1f77b4",
                alpha=0.8, label="block spectrum" if k == 0 else None)
    if ground_k is not None:
        gmin = min(np.min(np.asarray(spec_by_k[k])) for k in [ground_k])
        ax.plot([K[ground_k]], [gmin], "*", color="#d62728", ms=14,
                label=f"ground state (k = {ground_k}, K = {K[ground_k]/np.pi:+.2f}π)",
                zorder=5)
    # dispersion E(k) overlay: the lowest level of every block, joined by a
    # thin guide zigzag (adjacent allowed momenta only) - same convention as
    # fig_ek_N16, so the N = 8 zigzag is visible on the full spectrum too
    Korder = np.argsort(K)
    e0k = np.array([np.min(np.asarray(spec_by_k[k], dtype=float))
                    for k in range(N)])[Korder]
    ax.plot(K[Korder], e0k, "-", lw=1.2, color="#d62728", alpha=0.55,
            zorder=2, label=r"$E_0(k)$ (lowest per block)")
    _pi_ticks(ax, step=Fraction(1, 4), lim=1.0)
    ax.set_xlabel(r"$K = 2\pi k/N$")
    ax.set_ylabel("eigenvalue")
    ax.set_title(f"N = 8 momentum-resolved spectrum ($S^z_{{\\rm tot}}=0$), all blocks")
    ax.legend(loc="upper center", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_mh(h_grid, m_curves, hsat, path) -> None:
    """Magnetisation curve m(h) = Sz*(h)/N in [0, 1/2] with h_sat markers."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    colors = {"0.0": "#1f77b4", "0.5": "#d62728"}
    for key, m in m_curves.items():
        c = colors.get(str(key), None)
        ax.plot(h_grid, m, "-", lw=1.4, color=c, drawstyle="steps-post",
                label=rf"$J_2 = {key}$")
    # dashed verticals at the saturation fields; the numeric values live in a
    # text box in the empty upper-left corner so they never collide with the
    # curves or with each other
    for key, h in hsat.items():
        c = colors.get(str(key), None)
        ax.axvline(h, ls="--", lw=1.0, color=c)
    lines = [rf"$h_{{\rm sat}}(J_2={key}) = {h:.6f}$" for key, h in hsat.items()]
    ax.text(0.02, 0.97, "\n".join(lines), transform=ax.transAxes,
            va="top", ha="left", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="gray", alpha=0.9))
    ax.axhline(0.5, color="gray", lw=0.6, ls=":")
    ax.text(0.99, 0.505, r"$m = 1/2$ (saturation)", ha="right", va="bottom",
            fontsize=8.5, color="gray")
    ax.set_xlabel(r"field $h$")
    ax.set_ylabel(r"magnetisation $m = S^z_{\rm tot}(h)/N$")
    ax.set_ylim(-0.02, 0.58)
    ax.set_title("Magnetisation curve from sector ground energies\n"
                 r"$m(h) = \arg\min_{S_z} [E_0(S_z) - h S_z]/N$")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_correlators(r, C, szsz, q, S, path, title_suffix: str = "") -> None:
    """Two panels: C(r) with <SzSz> comparison, and S(q)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.4))
    ax1.plot(r, C, "o-", ms=4, lw=1.0, color="#1f77b4",
             label=r"$C(r) = \langle S_0 \cdot S_r\rangle$")
    ax1.plot(r, szsz, "s--", ms=4, mfc="none", lw=1.0, color="#d62728",
             label=r"$\langle S^z_0 S^z_r\rangle$")
    ax1.plot(r, np.asarray(C, dtype=float) / 3.0, ":", color="gray", lw=1.5,
             label=r"$C(r)/3$ (SU(2), $\Delta=1$)")
    ax1.axhline(0, color="gray", lw=0.5)
    ax1.set_xlabel(r"$r$")
    ax1.set_ylabel("correlation")
    ax1.set_title(f"C(r){title_suffix}")
    ax1.set_xlim(-0.3, max(r) + 0.3)
    ax1.legend(fontsize=8.5)

    ax2.plot(np.asarray(q, dtype=float) / np.pi, S, "o-", ms=4, lw=1.0,
             color="#2ca02c")
    ax2.axvline(1.0, ls=":", color="gray", lw=1.0)
    ax2.text(1.0, ax2.get_ylim()[1], r" $q=\pi$" + "\n" + r"(AF peak)",
             ha="left", va="top", fontsize=8.5, color="gray")
    ax2.set_xlabel(r"$q/\pi$")
    ax2.set_ylabel(r"$S(q)$")
    ax2.set_title("static structure factor")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_J2scan(J2_list, E0, k_ground, path, j2_star: float | None = None) -> None:
    """Two panels: E0(J2) and the ground-state momentum K(J2).

    The momentum panel uses markers only: k is a discrete label, and a
    connecting segment across the first-order jump would suggest momenta that
    never occur.  If the bisection crossing j2_star is given it is marked.
    """
    J2 = np.asarray(J2_list, dtype=float)
    E0 = np.asarray(E0, dtype=float)
    K = fold_k(np.asarray(k_ground, dtype=float), 16)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
    ax1.plot(J2, E0, "o-", ms=5, lw=1.0, color="#1f77b4")
    ax1.set_ylabel(r"$E_0(J_2)$")
    ax1.set_title(r"$J_2$ scan (N = 16, $S^z_{\rm tot}=0$): "
                  "ground energy and momentum")
    # guide segments join only scan points with the SAME ground momentum:
    # a segment across the first-order jump would fake an interpolation
    # through the transition, so the line breaks at every momentum change
    Kg = K / np.pi
    start = 0
    for i in range(1, len(J2) + 1):
        if i == len(J2) or Kg[i] != Kg[start]:
            ax2.plot(J2[start:i], Kg[start:i], "-", lw=1.0, color="#d62728")
            start = i
    ax2.plot(J2, Kg, "s", ms=6, color="#d62728")
    ax2.set_ylabel("ground-state\nmomentum $K$")
    ax2.set_xlabel(r"$J_2$")
    ax2.set_ylim(-0.12, 1.15)
    ax2.set_yticks([0.0, 1.0])
    ax2.set_yticklabels([r"$0$", r"$\pi$"])
    if j2_star is not None:
        for ax in (ax1, ax2):
            ax.axvline(j2_star, ls="--", lw=1.0, color="gray", alpha=0.8)
        ax2.annotate(rf"$J_2^* = {j2_star:.4f}$" "\n"
                     r"first-order crossing $k{=}0 \leftrightarrow k{=}\pi$",
                     xy=(j2_star, 0.55), xytext=(j2_star + 0.06, 0.42),
                     fontsize=9.0)
    ax1.axvline(0.5, ls=":", lw=0.8, color="gray")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
