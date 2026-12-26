# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Plotting utilities (Agg backend) with bbox overlap diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "logs"


def offset_points(ax, points):
    """Separate paired markers by a display-space offset, not a parameter shift."""
    return ax.transData + ScaledTranslation(points / 72, 0, ax.figure.dpi_scale_trans)


def include_series_bounds(ax, x, y, yerr):
    """Include error-bar endpoints when display offsets bypass autoscaling."""
    ax.update_datalim([(a, b + sign * e) for a, b, e in zip(x, y, yerr) for sign in (-1, 1)])
    ax.autoscale_view()


def _tick_outside_view(fig, t) -> bool:
    """True if t is an axis tick label whose tick lies outside the current view interval."""
    for ax in fig.axes:
        for labels, locs, lim in (
            (ax.get_xticklabels(), ax.get_xticks(), ax.get_xlim()),
            (ax.get_yticklabels(), ax.get_yticks(), ax.get_ylim()),
            (ax.get_xticklabels(minor=True), ax.get_xticks(minor=True), ax.get_xlim()),
            (ax.get_yticklabels(minor=True), ax.get_yticks(minor=True), ax.get_ylim()),
        ):
            for lab, loc in zip(labels, locs):
                if lab is t:
                    lo, hi = min(lim), max(lim)
                    return (loc < lo - 1e-9) or (loc > hi + 1e-9)
    return False


def _all_text_artists(fig):
    artists = []
    for t in fig.findobj(Text):
        if t.get_visible() and str(t.get_text()).strip() != "" and not _tick_outside_view(fig, t):
            artists.append(t)
    return artists


def check_bbox_overlaps(fig, name: str, tol_px: float = 1.0) -> dict[str, Any]:
    """Detect pairwise overlapping text bboxes and text clipped outside the figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox
    texts = _all_text_artists(fig)
    boxes = []
    for t in texts:
        try:
            bb = t.get_window_extent(renderer=renderer)
        except Exception:
            continue
        boxes.append((t, bb))
    overlaps = []
    clipped = []
    for i, (t1, b1) in enumerate(boxes):
        # clipping outside figure (allow 0.5 px rounding margin)
        if (b1.x0 < -0.5 or b1.y0 < -0.5 or b1.x1 > fig_bbox.x1 + 0.5 or b1.y1 > fig_bbox.y1 + 0.5):
            clipped.append({
                "text": str(t1.get_text()),
                "bbox": [float(b1.x0), float(b1.y0), float(b1.x1), float(b1.y1)],
            })
        for j in range(i + 1, len(boxes)):
            t2, b2 = boxes[j]
            ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ix > tol_px and iy > tol_px:
                overlaps.append({
                    "text1": str(t1.get_text()),
                    "text2": str(t2.get_text()),
                    "overlap_px": [float(ix), float(iy)],
                })
    ok = (len(overlaps) == 0) and (len(clipped) == 0)
    return {"figure": name, "ok": ok, "n_texts": len(boxes),
            "overlaps": overlaps, "clipped": clipped}


def _save_fig(fig, path: Path, name: str, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.08)
    info = check_bbox_overlaps(fig, name)
    report[name] = info
    plt.close(fig)


def plot_main_results(main_json_path: Path, outdir: Path = ROOT / "figures") -> dict[str, Any]:
    with open(main_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mus = sorted(float(k) for k in data["dqmc"].keys())
    sign_mean = [data["dqmc"][f"{mu:g}"]["sign"]["mean"] for mu in mus]
    sign_err = [data["dqmc"][f"{mu:g}"]["sign"]["err_bin"] for mu in mus]
    n_mean = [data["dqmc"][f"{mu:g}"]["dqmc"]["n"]["mean"] for mu in mus]
    n_err = [data["dqmc"][f"{mu:g}"]["dqmc"]["n"]["err_bin"] for mu in mus]
    n_ed = [data["ed_reference"][f"{mu:g}"]["n"] for mu in mus]
    E_dqmc = [data["dqmc"][f"{mu:g}"]["dqmc"]["E"]["mean"] for mu in mus]
    E_err = [data["dqmc"][f"{mu:g}"]["dqmc"]["E"]["err_bin"] for mu in mus]
    E_ed = [data["ed_reference"][f"{mu:g}"]["E"] for mu in mus]
    report: dict[str, Any] = {}
    outdir.mkdir(parents=True, exist_ok=True)

    # Combined sign & n vs mu
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.8, 8.6), sharex=True)
    ax1.errorbar(mus, sign_mean, yerr=sign_err, fmt="o", color="#1f77b4",
                 capsize=4, lw=1.6, ms=6, label="DQMC $\\langle \\mathrm{sign}\\rangle$")
    ax1.axhline(1.0, color="gray", ls="--", lw=1.0, label="Reference: sign = 1")
    ax1.set_ylabel(r"$\langle \mathrm{sign}\rangle$")
    ax1.set_title(r"1D Hubbard chain $N=4$, $U=4$, $\beta=4$, $\Delta\tau=0.125$")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", frameon=True)
    ax1.set_ylim(min(0.9, min(sign_mean) - 0.03), 1.02)
    ax1.annotate("exact 1 at $\\mu=0$", xy=(0.0, 1.0), xytext=(0.12, 0.985),
                 arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8)

    ax2.errorbar(mus, n_mean, yerr=n_err, fmt="o", color="#d62728",
                 capsize=4, lw=1.6, ms=6, label="DQMC (left)", transform=offset_points(ax2, -5))
    ax2.plot(mus, n_ed, "s", color="#2ca02c", ms=5, label="ED (right)", transform=offset_points(ax2, 5))
    include_series_bounds(ax2, mus, n_mean, n_err)
    include_series_bounds(ax2, mus, n_ed, [0] * len(mus))
    ax2.set_xlabel(r"chemical potential $\mu$")
    ax2.set_ylabel(r"$\langle \hat n\rangle=\langle \hat N\rangle/N$")
    ax2.set_xticks(mus)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", frameon=True)
    fig.tight_layout(pad=1.4, h_pad=2.4)
    _save_fig(fig, outdir / "sign_n_vs_mu.png", "sign_n_vs_mu", report)

    # Energy comparison
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.errorbar(mus, E_dqmc, yerr=E_err, fmt="o", color="#1f77b4", capsize=4,
                lw=1.6, ms=6, label="DQMC (left)", transform=offset_points(ax, -5))
    ax.plot(mus, E_ed, "s", color="#2ca02c", ms=5, label="ED (right)", transform=offset_points(ax, 5))
    include_series_bounds(ax, mus, E_dqmc, E_err)
    include_series_bounds(ax, mus, E_ed, [0] * len(mus))
    ax.set_xlabel(r"chemical potential $\mu$")
    ax.set_ylabel(r"energy $E$")
    ax.set_title(r"DQMC vs ED energy at $\Delta\tau=0.125$")
    ax.set_xticks(mus)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout(pad=1.5)
    _save_fig(fig, outdir / "energy_vs_mu.png", "energy_vs_mu", report)

    # save provenance and report
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    bbox_path = LOGS_DIR / "bbox_check.json"
    existing = {}
    if bbox_path.exists():
        try:
            with open(bbox_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}
    existing.update(report)
    with open(bbox_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(existing, f, indent=2, sort_keys=True)
        f.write("\n")
    prov = {
        "source": str(main_json_path.relative_to(ROOT) if main_json_path.is_relative_to(ROOT) else main_json_path),
        "mu": mus,
        "sign_mean": sign_mean, "sign_err": sign_err,
        "n_mean": n_mean, "n_err": n_err, "n_ed": n_ed,
        "E_dqmc": E_dqmc, "E_err": E_err, "E_ed": E_ed,
        "figures": ["figures/sign_n_vs_mu.png", "figures/energy_vs_mu.png"],
    }
    with open(LOGS_DIR / "plot_provenance_main.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(prov, f, indent=2, sort_keys=True)
        f.write("\n")
    return {
        "figures": prov["figures"],
        "bbox_ok": all(v["ok"] for v in report.values()),
        "bbox_report": report,
    }
