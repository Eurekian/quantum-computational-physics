# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Optional item 2: finite-ring, equal-time AF second-moment length.

Run as a script to regenerate derived tables and figure; importing is inert.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
TAB = ROOT / "results" / "tables"
FIG = Path(os.environ.get("QMC_FIG_DIR", ROOT / "figs"))


def xi_from_S(S):
    """Second-moment length along a periodic even chain (lattice units).

    Accept spectra along the last axis. Undefined ratios return NaN rather
    than clipping negative radicands into apparently physical estimates.
    """
    S = np.asarray(S, dtype=float)
    N = S.shape[-1]
    if N < 4 or N % 2:
        raise ValueError("an even chain with N >= 4 is required")
    peak = S[..., N // 2]
    adjacent = (S[..., N // 2 - 1] + S[..., N // 2 + 1]) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = peak / adjacent - 1
        return np.where((adjacent > 0) & (ratio >= 0),
                        np.sqrt(ratio) / (2 * np.sin(np.pi / N)), np.nan)


def block_spectra(bins, N):
    """Recover S(q) per nonempty raw correlation bin, not per replica mean."""
    bins = np.asarray(bins, dtype=float)
    if bins.ndim != 2 or bins.shape[1] != N + 5:
        raise ValueError("unexpected raw bin shape")
    indices = np.flatnonzero(bins[:, 3] > 0)
    counts = bins[indices, 3]
    return bins[indices, 5:] / (N * counts[:, None]), counts, indices


def jackknife_xi(blocks):
    """Plug-in estimate and delete-one-block SE, preserving momentum covariance."""
    blocks = np.asarray(blocks, dtype=float)
    B = len(blocks)
    if blocks.ndim != 2 or B < 2:
        raise ValueError("at least two block spectra are required")
    xi = float(xi_from_S(blocks.mean(axis=0)))
    loo = xi_from_S((blocks.sum(axis=0) - blocks) / (B - 1))
    err = np.sqrt((B - 1) / B * np.sum((loo - loo.mean()) ** 2))
    return xi, float(err), loo


def direct_fourier(C):
    """Explicit Fourier sum, independent of the FFT used by summary generation."""
    C = np.asarray(C, dtype=float)
    N = C.shape[-1]
    q = 2 * np.pi * np.arange(N) / N
    return C @ np.exp(1j * np.outer(np.arange(N), q))


def analyze_point(label, point):
    N = int(point["N"])
    spectra, counts, replica_ids, bin_ids, files, seeds, hashes = [], [], [], [], [], [], []
    for path in sorted(RAW.glob(f"{label}_r*.json")):
        raw = json.loads(path.read_text())
        if raw["N"] != N or not np.isclose(raw["T"], point["T"]):
            raise ValueError(f"inconsistent raw metadata: {path}")
        S, cc, ids = block_spectra(raw["bins"], N)
        spectra.extend(S)
        counts.extend(cc)
        replica_ids.extend([raw["replica"]] * len(ids))
        bin_ids.extend(ids)
        files.append(str(path.relative_to(ROOT)))
        seeds.append(str(raw["seed"]))
        hashes.append(raw["params_hash"])
    blocks = np.asarray(spectra)
    counts = np.asarray(counts)
    if len(blocks) != point["nc"] or not len(counts) or not np.all(counts == counts[0]):
        raise ValueError(f"{label}: expected equal-sized blocks matching summary")
    mean = blocks.mean(axis=0)
    C = np.asarray(point["C"])
    fourier = direct_fourier(C)
    np.testing.assert_allclose(mean, point["S_phys"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(fourier, mean, atol=1e-12, rtol=1e-12)
    xi, err, loo = jackknife_xi(blocks)
    xi_direct = float(xi_from_S(fourier.real))
    np.testing.assert_allclose(xi_direct, xi, atol=1e-12, rtol=1e-12)
    return dict(N=N, T=point["T"], beta=point["beta"], xi=xi, xi_err=err,
                nblocks=len(blocks), q=2 * np.pi * np.arange(N) / N,
                block_S=blocks, block_counts=counts, block_replica=replica_ids,
                block_index=bin_ids, source_files=files, source_seeds=seeds,
                source_hashes=hashes, mean_S=mean, C=C, direct_S=fourier,
                xi_direct=xi_direct, fourier_max_error=np.max(np.abs(fourier - mean)),
                jackknife_xi=loo, peak_index=N // 2,
                adjacent_indices=[N // 2 - 1, N // 2 + 1])


LIMITATIONS = (
    "Equal-time second-moment length on finite periodic chains, not necessarily "
    "the exponential decay length. A smooth background and deviations from an "
    "Ornstein-Zernike line shape affect the three-momentum estimator. "
    "Raw equal-size bins are treated as independent blocks; residual serial "
    "correlations could underestimate errors. Fourier verification checks "
    "normalization/indexing, not independent Monte Carlo data. "
    "The reference 1/(4T) is the low-temperature continuum exponential-length "
    "scale (J=1), not an exact prediction for this estimator. "
    "A descriptive power fit across four temperatures omits finite-size and "
    "subleading/logarithmic corrections; these data cannot establish an "
    "asymptotic law or exclude alternative models."
)


def main(keep_figure=False, write_tables=True):
    from figs import plot_uncertainty, save
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

    summary = json.loads((TAB / "summary.json").read_text())
    labels = sorted((label for label, p in summary.items()
                     if label.startswith(("chain32_", "chain64_")) and "C" in p),
                    key=lambda label: (summary[label]["N"], summary[label]["T"]))
    points = [analyze_point(label, summary[label]) for label in labels]
    rows = np.array([[p[k] for k in ("N", "T", "xi", "xi_err", "nblocks")]
                     for p in points])
    if write_tables:
        np.savetxt(TAB / "xi.csv", rows, delimiter=",", comments="",
                   header="N,T,xi,xi_err,nblocks", fmt="%.10g")
    lines = ["xi = sqrt(S(pi)/mean(S(pi +/- 2pi/N)) - 1)/(2 sin(pi/N))",
             "Central estimates use pooled block means; errors are delete-one-block jackknife SE."]
    for p in points:
        lines.append(f"N={p['N']} T={p['T']:g} xi={p['xi']:.6f} +/- {p['xi_err']:.6f} "
                     f"xiT={p['xi']*p['T']:.6f} blocks={p['nblocks']} "
                     f"direct Fourier max |delta S|={p['fourier_max_error']:.3g}")
    differences = []
    for T in sorted(set(rows[:, 1])):
        a, b = [rows[(rows[:, 0] == N) & (rows[:, 1] == T)][0] for N in (32, 64)]
        delta, se = b[2] - a[2], np.hypot(a[3], b[3])
        differences.append([T, delta, se, delta / a[2], delta / se])
        lines.append(f"T={T:g}: xi64-xi32={delta:+.6f} +/- {se:.6f} "
                     f"({100*delta/a[2]:+.2f}%, {delta/se:+.2f} SE)")
    sel = rows[:, 0] == 64
    T, xi, err = rows[sel, 1:4].T
    fit, cov = np.polyfit(np.log(T), np.log(xi), 1, w=xi / err, cov="unscaled")
    lines.append(f"Descriptive N=64 fit xi=A*T^p: A={np.exp(fit[1]):.6f}, "
                 f"p={fit[0]:.6f} +/- {np.sqrt(cov[0, 0]):.6f} (statistical only).")
    lines.append(LIMITATIONS)
    report = "\n".join(lines) + "\n"
    if write_tables:
        (TAB / "xi_fit.txt").write_text(report)
    print(report, end="")

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.1), sharex=True, sharey=True,
                             layout="constrained")
    Ts = np.geomspace(rows[:, 1].min(), rows[:, 1].max(), 100)
    reference = 1 / (4 * Ts)
    fitted = np.exp(fit[1]) * Ts ** fit[0]
    xticks = [0.0625, 0.125, 0.25, 0.5]
    yticks = [0.5, 1, 2, 4, 8]
    for panel, (N, mark, color) in zip(axes, ((32, "s", "C0"), (64, "o", "C1"))):
        s = rows[:, 0] == N
        data = plot_uncertainty(panel, rows[s, 1], rows[s, 2], rows[s, 3],
                                fmt=mark + "-", color=color, series=f"xi_2 (N={N})",
                                label="SSE (jackknife SE)")
        ref, = panel.plot(Ts, reference, "k--", lw=1, label=r"Reference $1/(4T)$")
        handles = [data, ref]
        if N == 64:
            trend, = panel.plot(Ts, fitted, "k:", lw=1, label=rf"$N=64$ fit ($p={fit[0]:.2f}$)")
            handles.append(trend)
        panel.set(xscale="log", yscale="log", xlabel="$T/J$", title=f"$N={N}$")
        panel.grid(True, which="major", alpha=0.25)
        panel.legend(handles=handles, frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel(r"$\xi_2$ (lattice units)")
    for axis, ticks in ((axes[0].xaxis, xticks), (axes[0].yaxis, yticks)):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
        axis.set_minor_locator(NullLocator())
    fig.suptitle("Finite-chain AF second-moment length")
    for ext in ("pdf", "png"):
        save(fig, FIG / f"fig8_xi.{ext}", dpi=180)
    if not keep_figure:
        plt.close(fig)

    archive = dict(rows=rows, row_columns=["N", "T", "xi", "xi_err", "nblocks"],
                   labels=labels, finite_size_differences=np.asarray(differences),
                   difference_columns=["T", "xi64_minus_xi32", "se", "relative_to_xi32", "z"],
                   fit=fit, fit_cov=cov, fit_parameter_names=["p", "log_A"], fit_N=64,
                   curve_T=Ts, curve_reference=reference, curve_fit=fitted,
                   xticks=xticks, yticks=yticks, limitations=LIMITATIONS, report=report)
    for label, point in zip(labels, points):
        archive.update({f"{label}_{key}": value for key, value in point.items()})
    (FIG / "data").mkdir(exist_ok=True)
    np.savez(FIG / "data" / "fig8.npz", **archive)
    return fig


if __name__ == "__main__":
    main()
