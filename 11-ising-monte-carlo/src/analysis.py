# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""analysis.py -- summaries, accuracy, peak positions, FSS, collapse, optional tasks."""
from __future__ import annotations
import csv, json, os
import numpy as np

from . import exact, production

ROOT = production.ROOT
RESULTS = production.RESULTS
TC = exact.TC
TC_T = exact.TC_T
TEMPS_MAIN = list(production.TEMPS)


def load_summary():
    with open(os.path.join(RESULTS, "summary.json")) as f:
        rows = json.load(f)
    for r in rows:
        for k, v in list(r.items()):
            if k not in ("L",):
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
        r["L"] = int(r["L"])
    return sorted(rows, key=lambda r: (r["L"], r["T"]))


def summary_at(rows, L, T, tol=1e-6):
    for r in rows:
        if r["L"] == L and abs(r["T"] - T) < tol:
            return r
    raise KeyError((L, T))


def load_chains():
    out = []
    with open(os.path.join(RESULTS, "chains.csv")) as f:
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                if k == "mode":
                    d[k] = v
                else:
                    try:
                        d[k] = float(v)
                    except ValueError:
                        d[k] = v
            out.append(d)
    return out


def exact_L8_curve(temps=None):
    """Exact L=8 torus curve (cached JSON)."""
    temps = temps or sorted(set([t for t in TEMPS_MAIN] + [2.15, 2.25, 2.35, 2.45, TC_T]))
    path = os.path.join(RESULTS, "exact_L8.json")
    cache = {}
    if os.path.exists(path):
        cache = json.load(open(path))
    out = {}
    changed = False
    for T in temps:
        key = f"{T:.9f}"
        if key not in cache:
            o = exact.transfer_matrix(8, 1.0 / T, distribution=True)
            cache[key] = {k: float(o[k]) for k in ("u", "Cv", "absm", "chi", "U")}
            changed = True
        out[T] = cache[key]
    if changed:
        json.dump(cache, open(path, "w"), sort_keys=True, indent=1)
    return out


def exact_inf_curve(temps=None):
    temps = temps or sorted(set([t for t in TEMPS_MAIN] + [2.15, 2.25, 2.35, 2.45, TC_T]))
    return {T: {"u": exact.onsager_u(T), "Cv": exact.onsager_cv(T), "absm": exact.yang_absm(T)}
            for T in temps}


def accuracy_L8(rows):
    ex = exact_L8_curve()
    table = {}
    for T in TEMPS_MAIN:
        r = summary_at(rows, 8, T)
        e = ex[T]
        table[T] = {
            "u_mc": r["u"], "u_exact": e["u"], "u_rel": abs(r["u"] - e["u"]) / abs(e["u"]),
            "Cv_mc": r["Cv"], "Cv_exact": e["Cv"],
            "Cv_rel": abs(r["Cv"] - e["Cv"]) / abs(e["Cv"]),
            "absm_mc": r["absm"], "absm_exact": e["absm"],
            "absm_rel": abs(r["absm"] - e["absm"]) / abs(e["absm"]),
            "chi_mc": r["chi"], "chi_exact": e["chi"],
            "chi_rel": abs(r["chi"] - e["chi"]) / max(abs(e["chi"]), 1e-12),
        }
    tb = {"u": -1.491589, "Cv": 1.145559, "absm": 0.777331, "chi": 1.203502}
    rt = summary_at(rows, 8, TC_T)
    tc_row = {q: {"mc": rt[q], "err": rt[q + "_err"], "table": tb[q],
                  "rel": abs(rt[q] - tb[q]) / abs(tb[q])} for q in tb}
    max_u = max(v["u_rel"] for v in table.values())
    max_cv_hot = max(v["Cv_rel"] for T, v in table.items() if T >= 2.5)
    ok = max_u < 0.01 and max_cv_hot < 0.03 and tc_row["Cv"]["rel"] < 0.05 and tc_row["chi"]["rel"] < 0.05
    return {"rows": table, "Tc": tc_row, "max_u_rel": max_u, "max_Cv_rel_Tge2p5": max_cv_hot,
            "pass": bool(ok)}


# ---------------------------------------------------------------------------
# parabolic peak fits
# ---------------------------------------------------------------------------
def parabola_peak(Ts, ys, es=None):
    Ts = np.asarray(Ts, float); ys = np.asarray(ys, float)
    if es is None:
        es = np.ones_like(ys)
    es = np.maximum(np.asarray(es, float), 1e-12)
    X = np.vstack([np.ones_like(Ts), Ts, Ts ** 2]).T
    W = np.diag(1.0 / es ** 2)
    XtW = X.T @ W
    cov = np.linalg.inv(XtW @ X)
    coef = cov @ (XtW @ ys)
    a, b = coef[2], coef[1]
    diagnostics = {"window": [float(Ts.min()), float(Ts.max())],
                   "chi2": float(np.sum(((ys - X @ coef) / es) ** 2)),
                   "dof": len(Ts) - 3}
    if a >= 0 or not np.isfinite(a):
        return {"Tpeak": float("nan"), "err": float("nan"), "a": a, "b": b, "c": coef[0], "ok": False, "bracketed": False, **diagnostics}
    Tp = -b / (2 * a)
    g = np.array([0.0, -1.0 / (2 * a), b / (2 * a * a)])
    err = float(np.sqrt(max(g @ cov @ g, 0.0)))
    return {"Tpeak": float(Tp), "err": err, "a": float(a), "b": float(b), "c": float(coef[0]), "ok": True,
            "bracketed": bool(Ts.min() <= Tp <= Ts.max()), **diagnostics}


def peak_table(rows, dense=False):
    out = []
    for L in (8, 12, 16):
        Ts = [2.2, 2.3, 2.4]
        if dense:
            Ts = [2.2, 2.25, 2.3, 2.35, 2.4, 2.45, 2.5]
        for q in ("Cv", "chi"):
            rs = [summary_at(rows, L, T) for T in Ts]
            fit = parabola_peak(Ts, [r[q] for r in rs], [r[q + "_err"] for r in rs])
            out.append({"L": L, "quantity": q, "dense": dense, **fit})
    return out


def local_peak_table(rows):
    out = []
    for L in (8, 12, 16):
        rs = [summary_at(rows, L, T) for T in (2.2, 2.25, 2.3, 2.35, 2.4, 2.45, 2.5)]
        for q in ("Cv", "chi"):
            i = int(np.argmax([r[q] for r in rs]))
            if i in (0, len(rs) - 1):
                continue
            sub = rs[i-1:i+2]
            out.append({"L": L, "quantity": q, **parabola_peak(
                [r["T"] for r in sub], [r[q] for r in sub], [r[q+"_err"] for r in sub])})
    return out


# ---------------------------------------------------------------------------
# FSS and Binder
# ---------------------------------------------------------------------------
def fss_at_tc(rows, chains):
    Ls = [8, 12, 16]
    slopes = {}
    for q, want in (("chi", 1.75), ("absm", -0.125)):
        all_y = [summary_at(rows, L, TC_T)[q] for L in Ls]
        x = np.log(Ls); y = np.log(all_y)
        s_all = float(np.polyfit(x, y, 1)[0])
        per_chain = []
        for ci in range(4):
            yy = []
            for L in Ls:
                cs = sorted([c for c in chains if c["L"] == L and abs(c["T"] - TC_T) < 1e-6],
                            key=lambda c: c["seed"])
                yy.append(cs[ci][q])
            per_chain.append(float(np.polyfit(np.log(Ls), np.log(yy), 1)[0]))
        slopes[q] = {"slope": s_all, "want": want, "per_chain": per_chain,
                     "err": float(np.std(per_chain, ddof=1) / np.sqrt(len(per_chain)))}
    binder = {L: [(r["T"], r["U"], r["U_err"]) for r in rows if r["L"] == L] for L in Ls}
    return {"slopes": slopes, "binder": binder,
            "U_Tc": {L: summary_at(rows, L, TC_T)["U"] for L in Ls}}


# ---------------------------------------------------------------------------
# data collapse
# ---------------------------------------------------------------------------
def collapse(rows):
    pts = {L: {"lt": [], "gt": []} for L in (8, 12, 16)}
    for r in rows:
        L = r["L"]
        if abs(r["T"] - TC_T) < 1e-6:
            continue
        x = abs(r["T"] - TC_T) * L
        y = r["absm"] * L ** 0.125
        pts[L]["lt" if r["T"] < TC_T else "gt"].append((x, y, r["T"]))
    # theory-motivated windows: deep ordered side (T<=1.4) and far disordered
    # side (T>=2.7); closer to Tc the finite-size corrections bend the curves.
    fits = {}
    for side, keep, label in (("lt", lambda T: T <= 1.4, "T<=1.4"),
                              ("gt", lambda T: T >= 2.7, "T>=2.7")):
        allp = [(x, y, T) for L in (8, 12, 16) for (x, y, T) in pts[L][side] if keep(T)]
        xs = np.log([p[0] for p in allp]); ys = np.log([p[1] for p in allp])
        slope, intercept = np.polyfit(xs, ys, 1)
        per_L = {}
        for L in (8, 12, 16):
            sub = [(x, y) for (x, y, T) in pts[L][side] if keep(T)]
            if len(sub) >= 2:
                per_L[L] = float(np.polyfit(np.log([p[0] for p in sub]), np.log([p[1] for p in sub]), 1)[0])
        fits[side] = {"slope": float(slope), "intercept": float(intercept), "window": label,
                      "xmin": float(min(p[0] for p in allp)), "xmax": float(max(p[0] for p in allp)),
                      "per_L": per_L}
    return {"points": pts, "fits": fits}


# ---------------------------------------------------------------------------
# optional 1: Cv two ways
# ---------------------------------------------------------------------------
def cv_two_ways(rows):
    out = {}
    for L in (8, 12, 16):
        rs = sorted([r for r in rows if r["L"] == L and abs(r["T"] - TC_T) > 1e-9],
                    key=lambda r: r["T"])
        T = np.array([r["T"] for r in rs])
        u = np.array([r["u"] for r in rs])
        cv_fl = np.array([r["Cv"] for r in rs])
        beta = 1.0 / T
        cv_fd = -beta**2 * np.gradient(u, beta)
        rel = np.abs(cv_fd - cv_fl) / np.maximum(np.abs(cv_fl), 1e-12)
        out[L] = {"T": T.tolist(), "cv_fluct": cv_fl.tolist(), "cv_deriv": cv_fd.tolist(),
                  "rel": rel.tolist(),
                  "divergence_T": float(T[np.argmax(rel)]), "max_rel": float(rel.max())}
    return out


def tau_tables(rows, chains):
    by = {}
    for L in (8, 12, 16):
        by[L] = sorted([(r["T"], r["tau_E"], r["tau_absm"]) for r in rows if r["L"] == L])
    tc = {L: summary_at(rows, L, TC_T) for L in (8, 12, 16)}
    return {"by_L": by, "Tc": {L: {"tau_E": tc[L]["tau_E"], "tau_absm": tc[L]["tau_absm"]} for L in tc}}


def tc_extrapolation(peaks):
    """Fit Tc(L) = Tc + a/L (nu=1) to the Cv and chi peak positions."""
    out = {}
    for q in ("Cv", "chi"):
        ps = [p for p in peaks if p["quantity"] == q and not p["dense"]]
        L = np.array([p["L"] for p in ps], float)
        T = np.array([p["Tpeak"] for p in ps], float)
        e = np.array([max(p["err"], 1e-4) for p in ps], float)
        X = np.vstack([np.ones_like(L), 1.0 / L]).T
        W = np.diag(1.0 / e ** 2)
        cov = np.linalg.inv(X.T @ W @ X)
        coef = cov @ (X.T @ W @ T)
        out[q] = {"Tc_inf": float(coef[0]), "a": float(coef[1]),
                  "err": float(np.sqrt(cov[0, 0]))}
    return out


def compute_all():
    rows = load_summary()
    chains = load_chains()
    out = {
        "accuracy_L8": accuracy_L8(rows),
        "peaks_required": peak_table(rows, dense=False),
        "peaks_dense": peak_table(rows, dense=True),
        "peaks_local": local_peak_table(rows),
        "tc_extrap": tc_extrapolation(peak_table(rows, dense=False)),
        "fss": fss_at_tc(rows, chains),
        "collapse": collapse(rows),
        "cv_two_ways": cv_two_ways(rows),
        "tau": tau_tables(rows, chains),
        "exact_L8": {str(k): v for k, v in exact_L8_curve().items()},
        "exact_inf": {str(k): v for k, v in exact_inf_curve().items()},
        "summary": rows,
    }
    with open(os.path.join(RESULTS, "analysis.json"), "w") as f:
        json.dump(out, f, sort_keys=True, indent=1)
    return out
