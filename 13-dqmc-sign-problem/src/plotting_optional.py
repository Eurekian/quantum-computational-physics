# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Optional-task figures with bbox overlap checks."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plotting import check_bbox_overlaps, include_series_bounds, offset_points

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "logs"


def _load(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(fig, path: Path, name: str, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.08)
    report[name] = check_bbox_overlaps(fig, name)
    plt.close(fig)


def plot_optional_results(outdir: Path, figdir: Path) -> dict[str, Any]:
    outdir = Path(outdir)
    figdir = Path(figdir)
    report: dict[str, Any] = {}

    # 1 Trotter convergence
    p1 = outdir / "optional_trotter.json"
    if p1.exists():
        d = _load(p1)
        rows = sorted(d["rows"], key=lambda r: r["dtau"])
        dt = [r["dtau"] for r in rows]
        dsl = [r["delta"] for r in rows]
        esl = [r["delta_err"] for r in rows]
        dta = [r["delta_timeavg"] for r in rows]
        eta = [r["delta_timeavg_err"] for r in rows]
        fig, ax = plt.subplots(figsize=(7.4, 4.9))
        ax.errorbar(dt, dta, yerr=eta, fmt="o", color="#1f77b4", capsize=3,
                    ms=6, label="time-slice average (left)", transform=offset_points(ax, -5))
        ax.errorbar(dt, dsl, yerr=esl, fmt="s", color="#b65316", capsize=3,
                    ms=5, label="slice 0 (right)", transform=offset_points(ax, 5))
        x = np.array(dt)
        # guide line proportional to dtau^2 anchored at finest timeavg point
        yref = dta[0] * (x / x[0]) ** 2
        ax.plot(x, yref, "k:", lw=1.2, label=r"$\Delta\tau^2$ reference (finest-step anchor)")
        if d.get("p_values"):
            txt = "; ".join(
                f"p({pv['dtau']:g}->{pv['dtau_half']:g})={pv['p']:.2f}+/-{pv['p_err']:.2f}"
                for pv in d["p_values"] if pv.get("p") is not None
            )
            ax.text(0.03, 0.95, txt, transform=ax.transAxes, fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        include_series_bounds(ax, dt, dta, eta)
        include_series_bounds(ax, dt, dsl, esl)
        ax.set_xticks(dt, [f"{v:g}" for v in dt])
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        ax.set_xlabel(r"$\Delta\tau$")
        ax.set_ylabel(r"$|E_{\rm DQMC}-E_{\rm ED}|$")
        ax.set_title(r"Trotter convergence ($N=4,U=4,\beta=4,\mu=0$)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout(pad=1.4)
        _save(fig, figdir / "optional_trotter.png", "optional_trotter", report)

    # 2 2D sign
    p2 = outdir / "optional_2d_sign.json"
    if p2.exists():
        d = _load(p2)
        mu_labels = ["0.0", "0.5"]
        one = d.get("rows_1d", {})
        two = {str(r["mu"]): r for r in d["rows_2d"]}
        vals1 = [one.get("0.0", {}).get("sign_mean", np.nan), one.get("0.5", {}).get("sign_mean", np.nan)]
        err1 = [one.get("0.0", {}).get("sign_err", 0.0), one.get("0.5", {}).get("sign_err", 0.0)]
        vals2 = [two[m]["sign_mean"] for m in mu_labels]
        err2 = [two[m]["sign_err"] for m in mu_labels]
        x = np.arange(2)
        fig, ax = plt.subplots(figsize=(7.0, 4.6))
        ax.errorbar(x - 0.09, vals1, yerr=err1, fmt="o", capsize=4, label="1D, N=4", color="#1f77b4")
        ax.errorbar(x + 0.09, vals2, yerr=err2, fmt="s", capsize=4, label="2D, 4x4 (N=16)", color="#d62728")
        ax.set_xticks(x); ax.set_xticklabels([r"$\mu=0$", r"$\mu=0.5$"])
        ax.set_ylim(min(0.9, min(vals1 + vals2) - 0.03), 1.02)
        ax.set_ylabel(r"$\langle \mathrm{sign}\rangle$")
        ax.axhline(1, color="gray", ls=":", zorder=0)
        ax.set_xlim(-0.32, 1.32)
        ax.set_title("Average sign at matched chemical potential")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
        fig.tight_layout(pad=1.4)
        _save(fig, figdir / "optional_sign_2d.png", "optional_sign_2d", report)

    # 3 fake sign
    p3 = outdir / "optional_fake_sign.json"
    if p3.exists():
        d = _load(p3)
        rows = sorted(d["rows"] + d.get("extra_rows", []), key=lambda r: r["beta"])
        betas = [r["beta"] for r in rows]
        naive_fail = [r["naive_mismatch_fraction"] for r in rows]
        slog_fail = [r["slogdet_mismatch_fraction"] for r in rows]
        logcond = [np.log10(max(r["max_cond"], 1.0)) for r in rows]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
        if naive_fail == slog_fail:
            ax1.plot(betas, naive_fail, "o", label="det and slogdet (same fractions)", color="#1f77b4")
        else:
            ax1.plot(betas, naive_fail, "o", label="det (left)", transform=offset_points(ax1, -5))
            ax1.plot(betas, slog_fail, "s", label="slogdet (right)", transform=offset_points(ax1, 5))
        ax1.set_ylabel("Recorded mismatch fraction")
        ax1.set_title("Recorded sign mismatches")
        ax1.set_xticks(betas)
        ax1.set_xlabel(r"$\beta$")
        ax2.set_title("Conditioning of the matrix product")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper left", fontsize=9)
        ax2.plot(betas, logcond, "o", color="#1f77b4")
        ax2.set_xticks(betas)
        ax2.set_xlabel(r"$\beta$")
        ax2.set_ylabel(r"$\log_{10} \max \mathrm{cond}(I+M)$")
        ax2.grid(True, alpha=0.3)
        fig.tight_layout(pad=1.4, h_pad=1.6)
        _save(fig, figdir / "optional_fake_sign.png", "optional_fake_sign", report)

    # 4 attractive
    p4 = outdir / "optional_attractive.json"
    if p4.exists():
        d = _load(p4)
        rows = sorted(d["rows"], key=lambda r: r["mu"])
        mus = [r["mu"] for r in rows]
        sign = [r["sign_mean"] for r in rows]
        signe = [r["sign_err"] for r in rows]
        n = [r["n"] for r in rows]
        ne = [r["n_err"] for r in rows]
        ned = [r["n_ed"] for r in rows]
        fig, (a,b,c) = plt.subplots(1,3,figsize=(10.4,3.25),
                                       gridspec_kw={"width_ratios":[.85,1,1.45]})
        teal, blue, orange = "#00766B", "#235A89", "#BE5216"
        a.axhline(1, color="0.5", ls="--", zorder=0)
        a.errorbar(mus,sign,yerr=signe,fmt="o",color=teal,capsize=3)
        a.set_ylim(.955,1.015)
        a.set_yticks([.96,.98,1])
        a.set_title("Mean sign")
        b.errorbar(mus,n,yerr=ne,fmt="o",color=blue,capsize=3,
                   label="DQMC",transform=offset_points(b,-4))
        b.plot(mus,ned,"s",color=orange,ms=5,label="ED",transform=offset_points(b,4))
        include_series_bounds(b,mus,n,ne)
        include_series_bounds(b,mus,ned,[0]*len(mus))
        lo,hi = b.get_ylim()
        if not all(lo <= min(x-e,y) and max(x+e,y) <= hi for x,e,y in zip(n,ne,ned)):
            raise ValueError("density markers or uncertainty bars outside plot")
        b.set_title("Density per site")
        b.legend(loc="upper left",frameon=False,fontsize=9)
        for ax in (a,b):
            ax.set_xticks(mus)
            ax.set_xlim(-.12,.92)
            ax.set_xlabel(r"$\mu$")
        # Pearson correlation of the pairs at each lag, excluding chain edges.
        for row,color in zip([r for r in rows if r["mu"]],(blue,orange)):
            for k,style in (("n","o-"),("d","s--")):
                x = np.array(row['traces'][k])
                lags = np.arange(1,13)
                rho = [np.corrcoef(x[:,:-h].ravel(),x[:,h:].ravel())[0,1] for h in lags]
                c.plot(lags,rho,style,color=color,ms=3.5,lw=1.35,
                       label=k+rf"$,\,\mu={row['mu']}$")
        c.set_title("Autocorrelation")
        c.axhline(0,color="0.45",lw=.8)
        c.set_xticks([1,3,6,9,12])
        c.set_ylim(-.12,.56)
        c.set_xlabel("Lag (sweeps)")
        c.legend(loc="upper right",frameon=False,fontsize=9)
        for ax in (a,b,c):
            ax.grid(axis="y",alpha=.23)
            ax.spines[["top","right"]].set_visible(False)
        fig.tight_layout(pad=1.15,w_pad=1.5)
        _save(fig, figdir / "optional_attractive.png", "optional_attractive", report)

    # 5 fast update error growth
    p5 = outdir / "optional_fast_update.json"
    if p5.exists():
        d = _load(p5)
        errs = d["error_profile_no_recompute"]["errors"]
        errs2 = d["error_profile_recompute_every_8"]["errors"]
        fig, ax = plt.subplots(figsize=(7.6, 5.0))
        ax.set_yscale("symlog", linthresh=1e-11)
        for profile, marker, color, label, shift in (
            (errs, "o", "#b65316", "No rebuild (left)", -3),
            (errs2, "s", "#1f77b4", "Rebuild every 8 slices (right)", 3),
        ):
            ax.plot([e["slice"] for e in profile], [e["max_abs_err"] for e in profile],
                    marker, ms=4, color=color, label=label, transform=offset_points(ax, shift))
        ax.axhline(1e-8, color="gray", ls="--", lw=1.0, label=r"$10^{-8}$ threshold")
        ax.set_ylim(-0.35e-11, 1e-4)
        ax.set_yticks([0, 1e-11, 1e-9, 1e-8, 1e-7, 1e-5, 1e-4],
                      ["0"] + [rf"$10^{{{e}}}$" for e in (-11, -9, -8, -7, -5, -4)])
        slices = [e["slice"] for profile in (errs, errs2) for e in profile]
        ax.set_xlim(min(slices) - 1, max(slices) + 1)
        ax.set_xlabel("Slice index")
        ax.set_ylabel(r"$\max_{ij}|G_{ij}-G_{\mathrm{direct},ij}|$")
        ax.set_title("Fast update vs direct recomputation")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8)
        fig.tight_layout(pad=1.4)
        _save(fig, figdir / "optional_fast_update.png", "optional_fast_update", report)

    # merge bbox report with existing main report
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    path = LOGS_DIR / "bbox_check.json"
    existing = {}
    if path.exists():
        try:
            existing = _load(path)
        except Exception:
            existing = {}
    existing.update(report)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(existing, f, indent=2, sort_keys=True)
        f.write("\n")
    figs = [f"figures/{name}.png" for name in report]
    return {"figures": figs, "bbox_ok": all(v["ok"] for v in report.values()), "report": report}
