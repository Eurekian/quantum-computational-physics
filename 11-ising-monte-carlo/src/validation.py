# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""validation.py -- the five compulsory validation checks (C1..C5) plus an
equilibration diagnostic.  Returns plain dicts; written to CSV by run_all.

Every check records: what is checked, expected, measured, conclusion and the
error class it targets (see conventions summary).
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from . import ising_core as core
from . import exact
from . import errors
from . import production

# ---- reference tables -------------------------------------------------------
TABLE_A = [  # beta, T, E/N, Cv
    (0.2, 5.000, -0.197376, 0.038442),
    (0.4407, 2.269, -0.414522, 0.161883),
    (0.8814, 1.135, -0.728550, 0.467251),
]
TABLE_B = {
    4: {"u": -1.565624, "Cv": 0.783267, "absm": 0.843860, "chi": 0.347321},
    8: {"u": -1.491589, "Cv": 1.145559, "absm": 0.777331, "chi": 1.203502},
}
TC_T = exact.TC_T


def _seeds(L, T, k=4, base=20261130):
    b = base + 100003 * L + int(round(T * 1000)) * 17
    return [b + i for i in range(k)]


def _ci_combine(per_chain):
    c = errors.combine_chains(per_chain)
    return c


# ---------------------------------------------------------------------------
# C1 -- 1D exact
# ---------------------------------------------------------------------------
def check_1d(n_sweeps: int = 100000, k: int = 4, mutant: str = "none") -> dict:
    rows = []
    ok_all = True
    for beta, T, u_tab, cv_tab in TABLE_A:
        est = []
        for sd in _seeds(10, T, k):
            r = core.run_chain_1d(10, T, n_sweeps, sd, mutant=mutant)
            d = errors.chain_error_1d(r.E, r.M, 10, beta)
            d["accept_rate"] = r.acceptance_rate
            est.append(d)
        c = _ci_combine(est)
        du = abs(c["u"] - u_tab)
        dc = abs(c["Cv"] - cv_tab)
        rel_u = du / abs(u_tab)
        rel_c = dc / abs(cv_tab)
        pass_u = du <= max(3 * c["u_err"], 1e-6) and (rel_u < 0.005 if beta <= 0.4407 else True)
        pass_c = dc <= max(3 * c["Cv_err"], 1e-6)
        ok = bool(pass_u and pass_c)
        ok_all &= ok
        rows.append({
            "beta": beta, "T": T, "u_exact": u_tab, "u_mc": c["u"], "u_err": c["u_err"],
            "u_rel": rel_u, "Cv_exact": cv_tab, "Cv_mc": c["Cv"], "Cv_err": c["Cv_err"],
            "Cv_rel": rel_c, "accept": c.get("accept_rate_mean", float("nan")),
            "pass": ok,
        })
    return {"check": "C1_1d_exact", "rows": rows, "pass": bool(ok_all)}


# ---------------------------------------------------------------------------
# C2 -- 2D small-lattice exact + L=8 table
# ---------------------------------------------------------------------------
def check_L4_enumeration() -> dict:
    ex = exact.enumerate_2d(4, exact.TC)
    tab = TABLE_B[4]
    diffs = {q: abs(ex[q] - tab[q]) for q in tab}
    return {"check": "C2a_L4_enumeration_vs_table", "exact": ex, "table": tab,
            "max_abs_diff": max(diffs.values()), "diffs": diffs,
            "pass": max(diffs.values()) < 1e-3}


def check_L4_mc(n_sweeps: int = 20000, k: int = 4) -> dict:
    ex = exact.enumerate_2d(4, exact.TC)
    est = []
    for sd in _seeds(4, TC_T, k):
        r = core.run_chain(4, TC_T, n_sweeps, sd)
        d = errors.chain_error(r.E, r.M, 4, r.beta)
        d["accept_rate"] = r.acceptance_rate
        est.append(d)
    c = _ci_combine(est)
    rows = []
    ok = True
    for q in ("u", "Cv", "absm", "chi"):
        dev = abs(c[q] - ex[q])
        sig = c[q + "_err"]
        p = dev <= max(4 * sig, 1e-6)
        ok &= bool(p)
        rows.append({"quantity": q, "exact": ex[q], "mc": c[q], "err": sig,
                     "dev": dev, "dev_sigma": dev / sig if sig else 0.0, "pass": p})
    return {"check": "C2b_L4_mc_vs_enumeration", "rows": rows, "pass": bool(ok)}


def check_L8_exact_vs_table() -> dict:
    ex = exact.transfer_matrix(8, exact.TC, distribution=True)
    tab = TABLE_B[8]
    rows = []
    ok = True
    for q, tol in (("u", 0.01), ("Cv", 0.05), ("absm", 0.05), ("chi", 0.05)):
        rel = abs(ex[q] - tab[q]) / abs(tab[q])
        p = rel < tol
        ok &= bool(p)
        rows.append({"quantity": q, "exact": ex[q], "table": tab[q], "rel": rel,
                     "tol": tol, "pass": p})
    return {"check": "C2c_L8_transfer_vs_table", "rows": rows, "pass": bool(ok)}


def check_L8_mc_at_Tc(n_sweeps: int = 100000, k: int = 4) -> dict:
    """M3 gate: first core physical quantity against table B."""
    ex = exact.transfer_matrix(8, exact.TC, distribution=True)
    est = []
    for sd in _seeds(8, TC_T, k):
        r = core.run_chain(8, TC_T, n_sweeps, sd)
        d = errors.chain_error(r.E, r.M, 8, r.beta)
        d["accept_rate"] = r.acceptance_rate
        est.append(d)
    c = _ci_combine(est)
    rows = []
    ok = True
    for q, tol in (("u", 0.01), ("Cv", 0.05), ("absm", 0.05), ("chi", 0.05)):
        ref = TABLE_B[8][q]
        rel = abs(c[q] - ref) / abs(ref)
        p = rel < tol
        ok &= bool(p)
        rows.append({"quantity": q, "table": ref, "mc": c[q], "err": c[q + "_err"],
                     "rel": rel, "tol": tol, "pass": p})
    return {"check": "M3_L8_mc_at_Tc", "rows": rows, "combined": c, "pass": bool(ok)}


# ---------------------------------------------------------------------------
# C3 -- configuration-level distribution at L=3 (random order, odd L)
# ---------------------------------------------------------------------------
def _distribution_bins(chains, values, probabilities, block_size=512) -> dict:
    """Compare bin indicator means using nonoverlapping within-chain blocks.

    The two preselected large scales guard against relying on a single batch
    size. Use the larger of the two SEMs, not a scalar ESS or a chi-square
    distribution. The max-|z| threshold is a diagnostic, not a p-value.
    """
    totals = [len(x) // block_size * block_size for x in chains]
    n_samples = sum(totals)
    scales = (block_size // 2, block_size)
    n_blocks = [n_samples // b for b in scales]
    unexpected = np.concatenate([x[~np.isin(x, values)] for x in chains]) if chains else np.array([])
    examples = np.unique(unexpected)[:8].astype(int).tolist()
    rows = []
    for v, p in zip(values, probabilities):
        indicators = [(x[:n] == v) for x, n in zip(chains, totals)]
        p_mc = sum(np.count_nonzero(x) for x in indicators) / n_samples if n_samples else None
        se = z = None
        status = "unresolved"
        if n_blocks[-1] >= 32 and all(t >= 2 * block_size for t in totals):
            scale_errors = []
            for b, nb in zip(scales, n_blocks):
                means = np.concatenate([x.reshape(-1, b).mean(axis=1) for x in indicators])
                scale_errors.append(float(means.std(ddof=1) / np.sqrt(nb)))
            se = max(scale_errors)
            if se > 0:
                z = float((p_mc - float(p)) / se)
                status = "pass" if abs(z) < 5 else "fail"
        rows.append({"value": int(v), "p_exact": float(p), "p_mc": p_mc,
                     "se": se, "z": z, "status": status})
    status = "fail" if unexpected.size else _diagnostic_status(rows)
    return {"method": "blocked_bin_max_abs_z", "maxz_limit": 5.0,
            "maxz": max((abs(r["z"]) for r in rows if r["z"] is not None), default=None),
            "block_sizes": list(scales), "n_blocks": n_blocks, "n_samples": n_samples,
            "unexpected_count": int(unexpected.size), "unexpected_values": examples,
            "rows": rows, "status": status,
            "pass": status == "pass"}


def _diagnostic_status(rows):
    if any(r["status"] == "fail" for r in rows):
        return "fail"
    if rows and all(r["status"] == "pass" for r in rows):
        return "pass"
    return "unresolved"


def check_L3_distribution(n_sweeps: int = 150000, k: int = 4, mutant: str = "none") -> dict:
    ex = exact.enumerate_2d(3, exact.TC, distributions=True)
    chains = [core.run_chain(3, TC_T, n_sweeps, sd, mutant=mutant)
              for sd in _seeds(3, TC_T, k)]
    if mutant == "none":
        assert all(r.mode == "random" for r in chains)
    E = _distribution_bins([r.E for r in chains], ex["E_values"], ex["P_E"])
    M = _distribution_bins([r.M for r in chains], ex["M_values"], ex["P_M"])
    status = _diagnostic_status([E, M])
    return {"check": "C3_L3_distribution", "E": E, "M": M,
            "n_samples": E["n_samples"], "status": status, "pass": status == "pass"}


# ---------------------------------------------------------------------------
# C3-aux -- equilibration diagnostic (ordered start, short run)
# ---------------------------------------------------------------------------
def check_equilibration(L: int = 8, T: float = TC_T, n_sweeps: int = 400,
                        seed: int = 777, mutant: str = "none") -> dict:
    """Deterministic bookkeeping check: the returned series must be exactly the
    tail of the un-cut chain, i.e. the first 10% is really discarded.

    This is the operational content of "initial state not equilibrated":
    a run that keeps its burn-in returns a different (longer) series and fails.
    A statistical two-initial-state comparison is reported separately.
    """
    full = core.run_chain(L, T, n_sweeps, seed, eq_frac=0.0)
    cut = core.run_chain(L, T, n_sweeps, seed, eq_frac=0.1, mutant=mutant)
    n_eq = int(0.1 * n_sweeps)
    same_shape = cut.E.size == n_sweeps - n_eq
    same_series = bool(
        same_shape and full.n_eq == 0 and cut.n_eq == n_eq
        and np.array_equal(cut.E, full.E[n_eq:])
        and np.array_equal(cut.M, full.M[n_eq:])
    )
    return {"check": "C3aux_equilibration_bookkeeping", "n_eq": cut.n_eq,
            "returned_len": int(cut.E.size), "cut_is_tail": same_series,
            "pass": bool(same_series)}


def check_two_initial_states(L: int = 8, T: float = TC_T, n_sweeps: int = 60000,
                             k: int = 4) -> dict:
    """Lecture prescription: ordered and random starts must give the same
    post-equilibration observables (informational, statistical)."""
    res = {}
    for init in ("random", "ordered"):
        est = []
        for sd in _seeds(L, T, k, base=55500000):
            r = core.run_chain(L, T, n_sweeps, sd, eq_frac=0.1, init=init)
            est.append(errors.chain_error(r.E, r.M, L, r.beta))
        res[init] = _ci_combine(est)
    z = {}
    for q in ("u", "absm"):
        d = res["random"][q] - res["ordered"][q]
        e = np.hypot(res["random"][q + "_err"], res["ordered"][q + "_err"])
        z[q] = float(d / e)
    return {"check": "C3aux_two_initial_states", "random": res["random"],
            "ordered": res["ordered"], "z": z,
            "pass": bool(abs(z["u"]) < 4 and abs(z["absm"]) < 4)}


# ---------------------------------------------------------------------------
# C4 -- acceptance probability vs Delta E
# ---------------------------------------------------------------------------
def check_acceptance(L: int = 8, T: float = TC_T, n_sweeps: int = 20000,
                     seed: int = 424242, mutant: str = "none") -> dict:
    r = core.run_chain_acceptance(L, T, n_sweeps, seed, eq_frac=0.0, mutant=mutant)
    beta = 1.0 / T
    required = {-8, -4, 0, 4, 8}
    hist = r.acceptance_hist
    missing = sorted(int(dE) for dE in required if dE not in hist or hist[dE][0] <= 0)
    unexpected = sorted(int(dE) for dE in hist.keys() - required)
    rows = []
    xs, ys, ws = [], [], []
    per_point = {}
    for dE in sorted(required | hist.keys()):
        att, acc = map(int, hist.get(dE, (0, 0)))
        A = acc / att if att > 0 else None
        p = float(np.exp(-beta * max(0, dE)))
        beta_point = p_value = None
        if dE not in required or not 0 <= acc <= att:
            status = "invalid"
        elif not att:
            status = "missing"
        elif dE <= 0:
            status = "pass" if acc == att else "fail"
        else:
            p_value = float(binomtest(acc, att, p).pvalue)
            if acc:
                beta_point = float(-np.log(A) / dE)
                per_point[int(dE)] = beta_point
                # Inverse delta-method variance of log(A), evaluated under H0.
                xs.append(dE)
                ys.append(np.log(A))
                ws.append(att * p / (1.0 - p))
            if acc in (0, att) or p_value < 0.001:
                status = "fail"
            elif att * min(p, 1.0 - p) < 10:
                status = "insufficient_attempts"
            else:
                status = "pass"
        rows.append({"dE": int(dE), "attempts": att, "accepted": acc, "A": A,
                     "A_expected": p, "beta_point": beta_point, "p_value": p_value,
                     "status": status, "pass": status == "pass"})
    beta_fit = None
    if len(xs) == 2:
        # Weighted fit through the origin: ln A = -beta dE.
        xs, ys, ws = map(np.asarray, (xs, ys, ws))
        beta_fit = float(-np.sum(ws * xs * ys) / np.sum(ws * xs * xs))
    rel = abs(beta_fit - beta) / beta if beta_fit is not None else None
    ok = not missing and not unexpected and all(row["pass"] for row in rows) and rel is not None and rel < 0.02
    return {"check": "C4_acceptance", "beta_set": beta, "beta_fit": beta_fit,
            "rel": rel, "rows": rows, "per_point": per_point,
            "missing_bins": missing, "unexpected_bins": unexpected,
            "all_nonpositive_accept": all(row["pass"] for row in rows if row["dE"] in (-8, -4, 0)),
            "pass": bool(ok)}


# ---------------------------------------------------------------------------
# C5 -- autocorrelation / blocking error
# ---------------------------------------------------------------------------
def _blocking_rows(E, M, L, seed, *, mutant="none"):
    """Per-chain diagnostic; also exercised on independent synthetic fixtures."""
    d = errors.chain_error(E, M, L, exact.TC, mutant=mutant)
    rows = []
    for q in ("u", "absm"):
        naive, corr, blk, tau = (d[f"{q}_{v}"] for v in ("naive", "corrected", "blocking", "tau"))
        window = d[q + "_window"]
        plateau = d["block"][q]["plateau"]
        pred = float(np.sqrt(2.0 * tau))
        ratio = blk / naive if naive > 0 else None
        gap_rel = abs(blk / corr - 1) if corr > 0 and np.isfinite(blk) else None
        if not window["ok"] or not np.isfinite(naive) or naive <= 0:
            correction_status = "unresolved"
        else:
            correction_status = "pass" if np.isclose(corr, naive * pred, rtol=1e-10, atol=0) else "fail"
        gap_status = "unresolved"
        if correction_status == "pass" and plateau["ok"] and gap_rel is not None:
            gap_status = "pass" if gap_rel <= 0.25 else "disagreement"
        # A measurable mismatch is distinguished from an inconclusive estimate.
        status = "unresolved"
        if correction_status == "fail" or gap_status == "disagreement":
            status = "fail"
        elif gap_status == "pass":
            status = "pass"
        rows.append({"L": L, "seed": seed, "quantity": q, "n": d["n"],
                     "naive": _finite_or_none(naive), "corrected": _finite_or_none(corr),
                     "blocking": _finite_or_none(blk), "tau": _finite_or_none(tau),
                     "W": window["W"], "sqrt2tau": _finite_or_none(pred),
                     "block_over_naive": _finite_or_none(ratio), "gap_rel": gap_rel,
                     "window_status": window["status"], "plateau_status": plateau["status"],
                     "plateau_ok": plateau["ok"], "blocking_is_plateau": plateau["ok"],
                     "plateau_sizes": plateau["sizes"], "gap_status": gap_status,
                     "correction_status": correction_status, "status": status, "pass": status == "pass"})
    return rows


def _finite_or_none(x):
    return float(x) if x is not None and np.isfinite(x) else None


def check_blocking(*, raw_dir: str | Path | None = None) -> dict:
    """Diagnose production Tc chains read-only; no simulated substitute.

    Missing or unreadable records are unresolved. A finite fallback error at
    the largest block is diagnostic only unless a plateau is established.
    """
    raw_dir = Path(production.RAW if raw_dir is None else raw_dir)
    rows = []
    for L in production.LS:
        for i in range(4):
            seed = production.derive_seed(L, TC_T, i)
            e_path, m_path, meta_path = production._paths(L, TC_T, seed, raw_dir)
            try:
                meta = production._read_chain(meta_path, raw_dir)
                if (abs(meta["T"] - TC_T) > 1e-12
                        or meta["n_sweeps"] != production.n_sweeps_for(TC_T)):
                    raise ValueError("not a production Tc chain")
                n = meta["n_meas"]
                E = production._read_npy(e_path, n, "int32")
                M = production._read_npy(m_path, n, "int16")
            except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
                for q in ("u", "absm"):
                    row = dict.fromkeys(("n", "naive", "corrected", "blocking", "tau", "W",
                                         "sqrt2tau", "block_over_naive", "gap_rel", "plateau_sizes"))
                    row.update(L=L, seed=seed, quantity=q, status="unresolved", plateau_ok=False,
                               blocking_is_plateau=False, window_status="unavailable",
                               plateau_status="unavailable", gap_status="unresolved",
                               correction_status="unresolved", archive_error=type(exc).__name__)
                    row["pass"] = False
                    rows.append(row)
            else:
                rows.extend(_blocking_rows(E, M, L, seed))
    status = _diagnostic_status(rows)
    return {"check": "C5_blocking", "source": "production_archive", "T": TC_T,
            "sizes": list(production.LS), "rows": rows, "status": status, "pass": status == "pass"}
