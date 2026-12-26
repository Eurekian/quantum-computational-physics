# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Merge replicas, build all result tables (CSV + LaTeX-ready) and summary.json."""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import bonds  # noqa: E402
import ed  # noqa: E402
import stats  # noqa: E402
import run_production as prod

RAW = os.path.join(ROOT, "results", "raw")
TAB = os.path.join(ROOT, "results", "tables")
os.makedirs(TAB, exist_ok=True)

BETHE = 0.25 - np.log(2.0)
E_4x4 = -0.701780


def load_groups():
    groups = {}
    rev = prod.revision()
    for task in prod.tasks("all"):
        groups[task["label"]] = [prod.validate(*prod.point_paths(task, rep), task, rep,
                                                   prod.point_key(task, rep, rev))
                                 for rep in range(task["replicas"])]
    return groups


def merge_point(dicts):
    per = [stats.bin_means(np.array(d["bins"]), d["N"], d["beta"], d["nb"]) for d in dicts]
    m = stats.merge(per, N=dicts[0]["N"])
    d0 = dicts[0]
    series = np.load(os.path.join(RAW, d0["series_file"]))
    tau, tau_err = stats.tau_int(series)
    m.update({
        "label": d0["label"], "N": d0["N"], "nb": d0["nb"], "beta": d0["beta"],
        "T": d0["T"], "system": d0["system"], "L": d0.get("L"),
        "M_final": max(d["M_final"] for d in dicts),
        "nmeas": sum(d["nmeas"] for d in dicts),
        "replicas": len(dicts), "tau_int": tau, "tau_int_err": tau_err,
        "check_failures": sum(d["check_failures"] for d in dicts),
        "peak_fraction": max(d["peak_n"] / d["M_final"] for d in dicts),
        "cutoff_restarts": sum(len(d["cutoff_restarts"]) for d in dicts),
        "equi_sweeps": max(d["equi_sweeps"] for d in dicts),
        "hist_n": d0["hist_n"], "hist_M": d0["hist_M"], "hist_step": d0["hist_step"],
    })
    return m


def ed_spectra():
    out = {}
    for N in (8, 10):
        b = bonds.chain(N)
        ev, V = ed.full_spectrum(N, b)
        out[N] = (ev, V, b)
        np.save(os.path.join(TAB, f"ed_spectrum_N{N}.npy"), ev)
    return out


def main():
    groups = load_groups()
    pts = {k: merge_point(v) for k, v in groups.items()}
    spec = ed_spectra()
    summary = {}
    for k, p in pts.items():
        s = {kk: (vv if not isinstance(vv, np.ndarray) else vv.tolist())
             for kk, vv in p.items()}
        summary[k] = s
    with open(os.path.join(TAB, "summary.json"), "w") as f:
        json.dump(summary, f, sort_keys=True, allow_nan=False)

    # ---- table 1: ED vs SSE for N = 8, 10 --------------------------------
    rows = []
    for N in (8, 10):
        ev, V, b = spec[N]
        for beta in sorted(prod.BETA_GRID + (prod.BETA_HIGHT if N == 8 else [])):
            key = f"chain{N}_b{beta:g}"
            if key not in pts:
                continue
            p = pts[key]
            t = ed.thermo(ev, beta, N)
            dE = (p["E"] - t["E"])
            sE = dE / p["E_err"] if p["E_err"] > 0 else float("nan")
            dC = (p["cv"] - t["cv"])
            sC = dC / p["cv_err"] if p["cv_err"] > 0 else float("nan")
            rows.append([N, beta, 1.0 / beta, p["E"]/N, p["E_err"]/N, t["E"]/N, sE,
                         p["cv"], p["cv_err"], t["cv"], sC, p["n"], p["n_err"]])
    np.savetxt(os.path.join(TAB, "table_ed_vs_sse.csv"), np.array(rows), delimiter=",",
               header="N,beta,T,E_over_N_sse,E_over_N_err,E_over_N_ed,dev_sig_E,cv_sse,cv_err,cv_ed,dev_sig_cv,n,n_err",
               comments="", fmt="%.8g")

    # ---- table 2: high-T <n> ---------------------------------------------
    rows = []
    for beta in (0.05, 0.125, 0.25, 0.5, 1.0):
        key = f"chain8_b{beta:g}"
        if key not in pts:
            continue
        p = pts[key]
        exact = ed.thermo(spec[8][0], beta, 8)
        lead = beta * 8 / 4
        expect = lead * (1 + 3 * beta / 4)
        n_ed = beta * (2 - exact["E"])
        rows.append([beta, 1 / beta, p["n"], p["n_err"], expect, (p["n"] - expect) / expect,
                     p["E"], p["E_err"], lead, (p["n"] - lead) / lead,
                     n_ed, (p["n"] - n_ed) / p["n_err"], exact["E"],
                     -3 * 8 * beta / 16, p["cv"], p["cv_err"], exact["cv"], 3 * beta**2 / 16])
    np.savetxt(os.path.join(TAB, "table_hight.csv"), np.array(rows), delimiter=",",
               header="beta,T,n_sse,n_err,n_formula,rel_err,E_sse,E_err,n_leading,n_leading_rel,n_ed,n_ed_sigma,E_ed,E_leading,cv_sse,cv_err,cv_ed,cv_leading",
               comments="", fmt="%.8g")

    # ---- table 3: ground states ------------------------------------------
    rows = []
    for key, ref, name in [("chain32_b16", BETHE, "chain N=32"),
                           ("sq4_b6", E_4x4, "square 4x4"), ("sq4_b8", E_4x4, "square 4x4"),
                           ("sq4_b10", E_4x4, "square 4x4"), ("sq4_b12", E_4x4, "square 4x4")]:
        if key not in pts:
            continue
        p = pts[key]
        e = p["E"] / p["N"]
        rows.append([name, p["N"], p["nb"], p["beta"], e, p["E_err"] / p["N"], ref,
                     (e - ref) / abs(ref), p["n"] / (p["beta"] * p["N"])])
    for key in ("sq8_b8", "sq8_b10", "sq8_b12", "sq8_b16", "sq8_b20"):
        if key not in pts:
            continue
        p = pts[key]
        e = p["E"] / p["N"]
        rows.append(["square 8x8", p["N"], p["nb"], p["beta"], e, p["E_err"] / p["N"],
                     -0.673, (e + 0.673) / 0.673, p["n"] / (p["beta"] * p["N"])])
    with open(os.path.join(TAB, "table_ground.csv"), "w") as f:
        f.write("system,N,nb,beta,E_over_N,err,reference,rel_dev,n_over_betaN\n")
        for r in rows:
            f.write(",".join([str(r[0])] + [f"{v:.8g}" for v in r[1:]]) + "\n")

    # ---- table 4: sum rule + tau_int -------------------------------------
    rows = []
    for key, p in sorted(pts.items()):
        if "S_phys" not in p:
            continue
        S = np.array(p["S_phys"])
        rows.append([p["N"], p["beta"], float(S.mean()), float(S.mean(axis=0).mean()),
                     float(S.mean(axis=0).mean()) - 0.25, p["tau_int"]])
    if rows:
        np.savetxt(os.path.join(TAB, "table_sumrule.csv"), np.array(rows), delimiter=",",
                   header="N,beta,sumrule_per_sample,meanS,dev,tau_int",
                   comments="", fmt="%.8g")

    # ---- console summary --------------------------------------------------
    print(f"{'label':16s} {'T':>7s} {'E/N':>10s} {'+-':>8s} {'cv':>9s} {'+-':>8s} "
          f"{'n':>9s} {'M':>6s} {'tau':>5s} {'chk':>3s}")
    for key in sorted(pts):
        p = pts[key]
        print(f"{key:16s} {p['T']:7.4f} {p['E']/p['N']:10.5f} {p['E_err']/p['N']:8.5f} "
              f"{p['cv']:9.5f} {p['cv_err']:8.5f} {p['n']:9.2f} {p['M_final']:6d} "
              f"{p['tau_int']:5.2f} {p['check_failures']:3d}")


if __name__ == "__main__":
    main()
