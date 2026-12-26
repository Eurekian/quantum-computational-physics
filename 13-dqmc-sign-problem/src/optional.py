# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Optional tasks 1-5 for benchmark suite."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .attractive import sample as sample_attractive
from .checks import _base_check, check_ratio_formula, validate_mutant
from .dqmc import (
    DQMCParams,
    analyze_reweighted,
    diagnose_conditioning,
    green_from_M,
    green_slice,
    green_slices_all,
    observable_from_G,
    prepare_context,
    ratio_formula,
    run_dqmc,
    sweep_full_recompute,
    weight_from_context,
)
from .ed import ed_thermo
from .model import B_list, B_slice, hs_lambda, make_chain, make_square_2d, product_B, transfer_matrix

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        if np.isnan(obj):
            return "NaN"
        if np.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return float(obj)
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_jsonable(obj), f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")


# ---------------------------------------------------------------------------
# Optional 1: Trotter convergence with time-slice averaged energy
# ---------------------------------------------------------------------------

def run_time_averaged(
    params: DQMCParams,
    n_therm: int,
    n_meas: int,
    n_bins: int = 20,
    seed: int = 1,
    param_stamp: str = "",
) -> dict[str, Any]:
    """DQMC run measuring observables averaged over all L equal-time slices.

    Valid because the Trotterized action is cyclic in imaginary time; reduces
    statistical variance (used for optional 1 at mu=0 where sign=1).
    """
    ctx = prepare_context(params)
    L, N = params.L, params.lat.N
    A = ctx["A"]
    lam = ctx["lam"]
    rng = np.random.default_rng(seed)
    s = (rng.integers(0, 2, size=(L, N)).astype(float) * 2.0 - 1.0)
    cached = weight_from_context(ctx, s)
    accepted = 0
    tried = 0
    for _ in range(n_therm):
        cached, acc = sweep_full_recompute(s, cached, ctx, rng)
        accepted += acc
        tried += L * N
    keys = ("K", "V", "N", "n", "d", "E")
    obs = {k: np.zeros(n_meas) for k in keys}
    signs = np.zeros(n_meas, dtype=int)
    for m in range(n_meas):
        cached, acc = sweep_full_recompute(s, cached, ctx, rng)
        accepted += acc
        tried += L * N
        signs[m] = int(cached["sign"])
        Bs_up = B_list(A, lam, s, +1, params.U)
        Bs_dn = B_list(A, lam, s, -1, params.U)
        Gs_up = green_slices_all(Bs_up)
        Gs_dn = green_slices_all(Bs_dn)
        acc_obs = {k: 0.0 for k in keys}
        for l in range(L):
            o = observable_from_G(
                Gs_up[l], Gs_dn[l], params.lat, params.mu, params.t, params.U
            )
            for k in keys:
                acc_obs[k] += o[k]
        for k in keys:
            obs[k][m] = acc_obs[k] / L
    anal = analyze_reweighted(obs, signs, n_bins)
    return {
        "param_stamp": param_stamp,
        "N": N,
        "L": L,
        "U": params.U,
        "beta": params.beta,
        "dtau": params.dtau,
        "mu": params.mu,
        "n_therm": n_therm,
        "n_meas": n_meas,
        "n_bins": n_bins,
        "seed": seed,
        "acceptance_rate": float(accepted / tried),
        "sign": anal["sign"],
        "dqmc": anal["observables"],
    }


def _fast_sweep(
    s: np.ndarray,
    G_up: np.ndarray,
    G_dn: np.ndarray,
    ctx: dict[str, Any],
    rng: np.random.Generator,
    recompute_every: int = 4,
    collect_obs: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None, int]:
    """One systematic fast-update sweep with rank-one updates, propagation, and periodic rebuild.

    At mu=0 the sign is exactly +1; caller is responsible for that (checked in run_time_averaged_fast).
    Returns updated (s, G_up_next_l0, G_dn_next_l0, obs dict or None, accepted).
    If collect_obs, obs contains 'slice0' (Eq. (5)) and 'timeavg' dicts.
    """
    A, lam, U = ctx["A"], ctx["lam"], ctx["U"]
    lat = ctx["lat"]
    L, N = s.shape
    keys = ("K", "V", "N", "n", "d", "E")
    acc_avg = {k: 0.0 for k in keys} if collect_obs else None
    obs0: dict[str, float] | None = None
    accepted = 0
    for l in range(L):
        for i in range(N):
            s_old = float(s[l, i])
            f_up = float(math.exp(-2.0 * (+1) * lam * s_old) - 1.0)
            f_dn = float(math.exp(-2.0 * (-1) * lam * s_old) - 1.0)
            R_up = 1.0 + f_up * G_up[i, i]
            R_dn = 1.0 + f_dn * G_dn[i, i]
            if rng.random() < min(1.0, abs(R_up * R_dn)):
                s[l, i] = -s[l, i]
                G_up, _ = fast_update_formula(G_up, i, f_up)
                G_dn, _ = fast_update_formula(G_dn, i, f_dn)
                accepted += 1
        if collect_obs:
            o = observable_from_G(G_up, G_dn, lat, 0.0, ctx["t"], U)
            if l == 0:
                obs0 = o
            for k in keys:
                acc_avg[k] += o[k]
        if l < L - 1:
            B_up = B_slice(A, lam, s[l], +1)
            B_dn = B_slice(A, lam, s[l], -1)
            G_up = B_up @ G_up @ np.linalg.inv(B_up)
            G_dn = B_dn @ G_dn @ np.linalg.inv(B_dn)
            if recompute_every > 0 and ((l + 1) % recompute_every == 0):
                Bs_up = B_list(A, lam, s, +1, U)
                Bs_dn = B_list(A, lam, s, -1, U)
                G_up = green_slice(Bs_up, l + 1)
                G_dn = green_slice(Bs_dn, l + 1)
        else:
            # wrap from slice L-1 to slice 0 and rebuild exactly
            Bs_up = B_list(A, lam, s, +1, U)
            Bs_dn = B_list(A, lam, s, -1, U)
            G_up = green_from_M(product_B(Bs_up))
            G_dn = green_from_M(product_B(Bs_dn))
    obs_out = None
    if collect_obs:
        obs_out = {"slice0": obs0, "timeavg": {k: acc_avg[k] / L for k in keys}}
    return s, G_up, G_dn, obs_out, accepted


def run_time_averaged_fast(
    params: DQMCParams,
    n_therm: int,
    n_meas: int,
    n_bins: int = 20,
    seed: int = 1,
    recompute_every: int = 4,
    param_stamp: str = "",
) -> dict[str, Any]:
    """Stabilized fast-update DQMC run (mu=0). Measures slice-0 (algorithm step and time-average."""
    if params.mu != 0.0 or params.U <= 0 or np.any(params.lat.K[::2, ::2]) or np.any(params.lat.K[1::2, 1::2]):
        raise ValueError("run_time_averaged_fast requires mu=0, U>0 and even/odd bipartite site numbering")
    ctx = prepare_context(params)
    L, N = params.L, params.lat.N
    rng = np.random.default_rng(seed)
    s = (rng.integers(0, 2, size=(L, N)).astype(float) * 2.0 - 1.0)
    cached = weight_from_context(ctx, s)
    G_up = green_from_M(cached["M_up"])
    G_dn = green_from_M(cached["M_dn"])
    accepted = 0
    tried = 0
    for _ in range(n_therm):
        s, G_up, G_dn, _, acc = _fast_sweep(
            s, G_up, G_dn, ctx, rng, recompute_every=recompute_every, collect_obs=False
        )
        accepted += acc
        tried += L * N
    keys = ("K", "V", "N", "n", "d", "E")
    obs0 = {k: np.zeros(n_meas) for k in keys}
    obsavg = {k: np.zeros(n_meas) for k in keys}
    for m in range(n_meas):
        s, G_up, G_dn, o, acc = _fast_sweep(
            s, G_up, G_dn, ctx, rng, recompute_every=recompute_every, collect_obs=True
        )
        accepted += acc
        tried += L * N
        for k in keys:
            obs0[k][m] = o["slice0"][k]
            obsavg[k][m] = o["timeavg"][k]
    signs = np.ones(n_meas, dtype=int)
    anal0 = analyze_reweighted(obs0, signs, n_bins)
    analavg = analyze_reweighted(obsavg, signs, n_bins)
    return {
        "param_stamp": param_stamp,
        "N": N, "L": L, "U": params.U, "beta": params.beta,
        "dtau": params.dtau, "mu": params.mu,
        "n_therm": n_therm, "n_meas": n_meas, "n_bins": n_bins, "seed": seed,
        "recompute_every": recompute_every,
        "acceptance_rate": float(accepted / tried),
        "sign": anal0["sign"],
        "dqmc": anal0["observables"],
        "dqmc_timeavg": analavg["observables"],
    }


def trotter_scan(
    dtaus: tuple[float, ...] = (0.25, 0.125, 0.0625),
    n_meas_map: dict[float, int] | None = None,
    n_therm_map: dict[float, int] | None = None,
    seed_base: int = 31000,
    beta: float = 4.0,
    U: float = 4.0,
    mu: float = 0.0,
) -> dict[str, Any]:
    lat = make_chain(4)
    ed_ref = ed_thermo(lat, U=U, beta=beta, mu=mu)["E"]
    if n_meas_map is None:
        n_meas_map = {0.25: 10000, 0.125: 20000, 0.0625: 40000}
    if n_therm_map is None:
        n_therm_map = {0.25: 400, 0.125: 400, 0.0625: 600}
    rows = []
    for idx, dtau in enumerate(dtaus):
        L = int(round(beta / dtau))
        if abs(L * dtau - beta) > 1e-9:
            raise ValueError(f"beta not multiple of dtau={dtau}")
        n_meas = n_meas_map.get(dtau, 2000)
        n_therm = n_therm_map.get(dtau, 400)
        params = DQMCParams(
            lat=lat, t=1.0, U=U, beta=beta, dtau=dtau, mu=mu,
            n_therm=n_therm, n_meas=n_meas, n_bins=20,
            seed=seed_base + idx,
            param_stamp=f"opt1-trotter-N4-U{U:g}-beta{beta:g}-dtau{dtau}-L{L}-nmeas{n_meas}-seed{seed_base+idx}",
        )
        res = run_time_averaged_fast(
            params, n_therm=n_therm, n_meas=n_meas, n_bins=20,
            seed=seed_base + idx, recompute_every=8,
            param_stamp=params.param_stamp,
        )
        E_mean = res["dqmc"]["E"]["mean"]
        E_err = res["dqmc"]["E"]["err_bin"]
        delta = abs(E_mean - ed_ref)
        rows.append({
            "dtau": dtau, "L": L, "n_therm": n_therm, "n_meas": n_meas,
            "seed": seed_base + idx,
            "E_dqmc": E_mean, "E_err": E_err, "E_ed": ed_ref,
            "E_timeavg": res["dqmc_timeavg"]["E"]["mean"],
            "E_timeavg_err": res["dqmc_timeavg"]["E"]["err_bin"],
            "sampler": "stabilized fast update (recompute_every=8); observables at slice 0 (Eq. (5))",
            "signed_diff": E_mean - ed_ref, "delta": delta,
            "delta_err": E_err,
            "n_dqmc": res["dqmc"]["n"]["mean"],
            "d_dqmc": res["dqmc"]["d"]["mean"],
            "acceptance_rate": res["acceptance_rate"],
        })
    rows.sort(key=lambda r: -r["dtau"])  # descending dtau: 0.25,0.125,0.0625
    for r in rows:
        r["delta_timeavg"] = abs(r["E_timeavg"] - ed_ref)
        r["delta_timeavg_err"] = r["E_timeavg_err"]

    def _p_list(key, err_key):
        vals = []
        for i in range(len(rows) - 1):
            r1, r2 = rows[i], rows[i + 1]
            if r1["dtau"] / r2["dtau"] != 2.0:
                continue
            d1, d2 = r1[key], r2[key]
            e1, e2 = r1[err_key], r2[err_key]
            if d1 <= 0 or d2 <= 0:
                p = None
                p_err = None
            else:
                p = math.log(d1 / d2) / math.log(2.0)
                p_err = math.sqrt((e1 / d1) ** 2 + (e2 / d2) ** 2) / math.log(2.0)
            vals.append({
                "dtau": r1["dtau"], "dtau_half": r2["dtau"],
                "delta": d1, "delta_half": d2, "p": p, "p_err": p_err,
                "ratio": (d1 / d2) if d2 > 0 else None,
            })
        return vals

    # Primary: time-slice averaged estimator (variance reduced; still O(dtau^2))
    p_values = _p_list("delta_timeavg", "delta_timeavg_err")
    p_values_slice0 = _p_list("delta", "delta_err")
    passed = True
    for pv in p_values:
        p0, e0 = pv["p"], pv["p_err"]
        if p0 is None or e0 is None:
            passed = False
        else:
            passed = passed and (abs(p0 - 2.0) <= max(0.35, 2.0 * e0))
    return {
        "param_stamp": "opt1-trotter-v1",
        "U": U, "beta": beta, "mu": mu, "ed_E": ed_ref,
        "sampler": "stabilized fast update (recompute_every=8); time-slice average is primary variance-reduced estimator, slice-0 (Eq. (5)) also recorded",
        "rows": rows,
        "p_values": p_values,
        "p_values_slice0": p_values_slice0,
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# Optional 2: 2D 4x4 sign problem vs 1D
# ---------------------------------------------------------------------------

def sign_2d_compare(
    n_therm: int = 300,
    n_meas: int = 800,
    seed_2d_mu0: int = 320000,
    seed_2d_mu05: int = 320005,
) -> dict[str, Any]:
    lat2 = make_square_2d(4, 4)
    rows = []
    for mu, seed in ((0.0, seed_2d_mu0), (0.5, seed_2d_mu05)):
        params = DQMCParams(
            lat=lat2, t=1.0, U=4.0, beta=4.0, dtau=0.125, mu=mu,
            n_therm=n_therm, n_meas=n_meas, n_bins=20, seed=seed,
            param_stamp=f"opt2-2d4x4-mu{mu}-ntherm{n_therm}-nmeas{n_meas}-seed{seed}",
        )
        res = run_dqmc(params)
        rows.append({
            "mu": mu, "N": lat2.N, "bonds": len(lat2.bonds),
            "n_therm": n_therm, "n_meas": n_meas, "seed": seed,
            "sign_mean": res["sign"]["mean"],
            "sign_err": res["sign"]["err_bin"],
            "n": res["dqmc"]["n"]["mean"],
            "n_err": res["dqmc"]["n"]["err_bin"],
            "E": res["dqmc"]["E"]["mean"],
            "E_err": res["dqmc"]["E"]["err_bin"],
            "d": res["dqmc"]["d"]["mean"], "d_err": res["dqmc"]["d"]["err_bin"],
            "acceptance_rate": res["acceptance_rate"],
        })
    # read 1D main results for comparison
    main_path = RESULTS_DIR / "main_results.json"
    one_d = {}
    if main_path.exists():
        with open(main_path, "r", encoding="utf-8") as f:
            main = json.load(f)
        for mu in (0.0, 0.5):
            key = f"{mu:g}"
            d = main["dqmc"][key]
            one_d[mu] = {
                "sign_mean": d["sign"]["mean"], "sign_err": d["sign"]["err_bin"],
                "n": d["dqmc"]["n"]["mean"], "n_err": d["dqmc"]["n"]["err_bin"],
            }
    passed = True
    r0 = [r for r in rows if r["mu"] == 0.0][0]
    r5 = [r for r in rows if r["mu"] == 0.5][0]
    if abs(r0["sign_mean"] - 1.0) > 1e-12 or r0["sign_err"] != 0.0:
        passed = False
    # Record the observed difference separately from numerical validity.
    if 0.5 not in one_d or not (-1 <= r5["sign_mean"] <= 1 and math.isfinite(r5["sign_err"])):
        passed = False
    if 0.5 in one_d:
        diff = one_d[0.5]["sign_mean"] - r5["sign_mean"]
        comb_err = math.sqrt(one_d[0.5]["sign_err"] ** 2 + r5["sign_err"] ** 2)
        r5["difference_gt_3_combined_se"] = bool(diff > 3.0 * comb_err)
        r5["comparison_1d_minus_2d"] = diff
        r5["comparison_combined_err"] = comb_err
    return {
        "param_stamp": "opt2-2d-sign-v1",
        "lattice_2d": "square2d_4x4",
        "N_2d": 16,
        "bonds_2d": len(lat2.bonds),
        "rows_2d": rows,
        "rows_1d": {str(k): v for k, v in one_d.items()},
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# Optional 3: fake sign problem at larger beta
# ---------------------------------------------------------------------------

def _mpmath_det_signs(
    s: np.ndarray, dtau: float, U: float, mu: float, K: np.ndarray, dps: int = 50
) -> dict[str, Any]:
    """High-precision determinant signs for a configuration (mpmath)."""
    import mpmath as mp
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        N = K.shape[0]
        K_mp = mp.matrix([[mp.mpf(float(K[i, j])) for j in range(N)] for i in range(N)])
        A = mp.expm(-mp.mpf(dtau) * (K_mp - mp.mpf(mu) * mp.eye(N)))
        lam = mp.acosh(mp.exp(mp.mpf(dtau) * abs(mp.mpf(U)) / 2))
        I = mp.eye(N)
        signs = []
        for sigma in (+1, -1):
            M = mp.eye(N)
            for l in range(s.shape[0] - 1, -1, -1):
                d = [mp.exp(mp.mpf(sigma) * lam * mp.mpf(float(s[l, i]))) for i in range(N)]
                B = A * mp.diag(d)
                M = M * B
            det = mp.det(I + M)
            signs.append(1 if det > 0 else (-1 if det < 0 else 0))
        return {"sign_up": signs[0], "sign_dn": signs[1], "sign_product": signs[0] * signs[1]}
    finally:
        mp.mp.dps = old_dps


def _fake_sign_trajectory(
    beta: float,
    n_therm: int = 400,
    n_meas: int = 1000,
    seed: int = 33000,
    U: float = 4.0,
    mu: float = 0.0,
    n_bins: int = 20,
) -> dict[str, Any]:
    if mu != 0 or U <= 0:
        raise ValueError("half-filled repulsive model required for the sign reference")
    lat = make_chain(4)
    params = DQMCParams(
        lat=lat, t=1.0, U=U, beta=beta, dtau=0.125, mu=mu,
        n_therm=n_therm, n_meas=n_meas, n_bins=n_bins, seed=seed,
        param_stamp=f"opt3-fakesign-beta{beta}-L{int(beta/0.125)}-nmeas{n_meas}-seed{seed}",
    )
    ctx = prepare_context(params)
    L, N = params.L, params.lat.N
    rng = np.random.default_rng(seed)
    s = (rng.integers(0, 2, size=(L, N)).astype(float) * 2.0 - 1.0)
    cached = weight_from_context(ctx, s)
    for _ in range(n_therm):
        cached, _ = sweep_full_recompute(s, cached, ctx, rng)
    I = np.eye(N)
    slogdet_signs = []
    naive_signs = []
    conds = []
    log10_dets = []
    log10_det_products = []
    sample_idx = {max(1, n_meas // 4), max(1, n_meas // 2), max(1, (3 * n_meas) // 4)} if n_meas >= 4 else set()
    sample_states = []
    sample_double = []
    for m in range(n_meas):
        cached, _ = sweep_full_recompute(s, cached, ctx, rng)
        Mu, Md = cached["M_up"], cached["M_dn"]
        du = float(np.linalg.det(I + Mu))
        dd = float(np.linalg.det(I + Md))
        prod = du * dd
        naive_sign = int(np.sign(prod)) if prod != 0 else 0
        naive_signs.append(naive_sign)
        # slogdet sign from weight_from_context (still double precision LU!)
        slogdet_signs.append(int(cached["sign"]))
        cond = float(max(np.linalg.cond(I + Mu), np.linalg.cond(I + Md)))
        conds.append(cond)
        log10_dets.append([math.log10(max(abs(du), 1e-300)), math.log10(max(abs(dd), 1e-300))])
        log10_det_products.append(math.log10(max(abs(prod), 1e-300)) if prod != 0 else -300.0)
        if (m + 1) in sample_idx or (m == 0):
            sample_states.append(s.copy())
            sample_double.append({
                "step": m + 1, "naive_sign": naive_sign, "slogdet_sign": int(cached["sign"]),
                "cond": cond, "det_product": prod,
            })
    exact_sign = 1.0  # exact particle-hole theorem at mu=0
    ns = np.asarray(naive_signs)
    ss = np.asarray(slogdet_signs)
    # high precision check on the sampled configurations
    mp_checks = []
    try:
        for st, dbg in zip(sample_states, sample_double):
            mp_res = _mpmath_det_signs(st, params.dtau, U, mu, lat.K, dps=50)
            mp_checks.append({**dbg, **mp_res})
    except Exception as exc:
        mp_checks = [{"error": repr(exc)}]
    def _err_slices(vals):
        arr = np.asarray(vals, dtype=float)
        means = [np.mean(arr[idx]) for idx in np.array_split(np.arange(n_meas), n_bins)]
        return float(np.std(means, ddof=1) / math.sqrt(n_bins))
    return {
        "param_stamp": params.param_stamp,
        "beta": beta, "L": L, "N": N, "U": U, "mu": mu, "n_therm": n_therm,
        "n_meas": n_meas, "seed": seed,
        "exact_sign_theorem": exact_sign,
        "naive_sign_mean": float(np.mean(ns)),
        "naive_sign_err": _err_slices(ns),
        "naive_mismatch_err": _err_slices(ns != 1),
        "naive_mismatch_fraction": float(np.mean(ns != 1)),
        "naive_negative_fraction": float(np.mean(ns < 0)),
        "slogdet_sign_mean": float(np.mean(ss)),
        "slogdet_sign_err": _err_slices(ss),
        "slogdet_mismatch_err": _err_slices(ss != 1),
        "slogdet_mismatch_fraction": float(np.mean(ss != 1)),
        "slogdet_negative_fraction": float(np.mean(ss < 0)),
        "max_cond": float(np.max(conds)),
        "median_cond": float(np.median(conds)),
        "min_log10_abs_det_single": float(np.min(log10_dets)),
        "max_log10_abs_det_single": float(np.max(log10_dets)),
        "min_log10_abs_det_product": float(np.min(log10_det_products)),
        "max_log10_abs_det_product": float(np.max(log10_det_products)),
        "high_precision_checks": mp_checks,
        "high_precision_all_positive": bool(
            mp_checks and all("error" not in x and x.get("sign_product") == 1 for x in mp_checks)
        ),
    }


def fake_sign_scan(
    betas: tuple[float, ...] = (6.0, 8.0),
    n_therm: int = 300,
    n_meas: int = 800,
    seed_base: int = 33000,
    extra_if_no_failure: bool = True,
) -> dict[str, Any]:
    rows = []
    for idx, beta in enumerate(betas):
        rows.append(_fake_sign_trajectory(beta, n_therm=n_therm, n_meas=n_meas, seed=seed_base + idx))
    # if no naive failure at beta=8, probe higher beta to bracket onset
    onset_beta = None
    for r in rows:
        if r["naive_mismatch_fraction"] > 0 or r["naive_negative_fraction"] > 0 or r["slogdet_mismatch_fraction"] > 0:
            onset_beta = r["beta"]
            break
    extra_rows = []
    if onset_beta is None and extra_if_no_failure:
        for beta in (10.0, 12.0):
            r = _fake_sign_trajectory(beta, n_therm=n_therm, n_meas=n_meas, seed=seed_base + 10 + int(beta))
            extra_rows.append(r)
            if r["naive_mismatch_fraction"] > 0 or r["naive_negative_fraction"] > 0 or r["slogdet_mismatch_fraction"] > 0:
                onset_beta = beta
                break
    all_rows = rows + extra_rows
    # Exact theorem at mu=0 says sign=+1; high precision checks confirm it on sampled configs.
    exact_ok = all(r["high_precision_all_positive"] for r in all_rows)
    # failure observed only due to double-precision ill-conditioning, and onset bracketed
    passed = bool(exact_ok and (onset_beta is not None))
    return {
        "param_stamp": "opt3-fake-sign-v1",
        "rows": rows,
        "extra_rows": extra_rows,
        "onset_beta_naive_det_failure": onset_beta,
        "exact_theorem_sign": 1,
        "high_precision_confirms_exact_sign": bool(exact_ok),
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# Optional 4: attractive interaction U=-4
# ---------------------------------------------------------------------------

def attractive_hs_identity(dtau: float = 0.125, U: float = -4.0) -> dict[str, Any]:
    a = dtau * abs(U)
    lam = hs_lambda(U, dtau)
    nup = np.array([0.0, 1.0, 0.0, 1.0])
    ndn = np.array([0.0, 0.0, 1.0, 1.0])
    lhs = np.exp(+a * (nup - 0.5) * (ndn - 0.5))
    rhs = np.zeros(4)
    for s in (+1, -1):
        rhs += 0.5 * np.exp(-a / 4.0) * np.exp(lam * s * (nup + ndn - 1.0))
    dev = float(np.max(np.abs(lhs - rhs)))
    return {"max_dev": dev, "a": a, "lambda": lam, "passed": bool(dev < 1e-14)}


def attractive_run(
    mus: tuple[float, ...] = (0.0, 0.5, 0.8),
    n_therm: int = 600,
    n_meas: int = 2000,
    seed_base: int = 34000,
) -> dict[str, Any]:
    lat = make_chain(4)
    U = -4.0
    beta = 4.0
    dtau = 0.125
    hs = attractive_hs_identity(dtau, U)
    rows = []
    for idx, mu in enumerate(mus):
        params = DQMCParams(
            lat=lat, t=1.0, U=U, beta=beta, dtau=dtau, mu=mu,
            n_therm=n_therm, n_meas=n_meas, n_bins=20, seed=seed_base + idx,
            param_stamp=f"opt4-attractive-U-4-mu{mu}-ntherm{n_therm}-nmeas{n_meas}-seed{seed_base+idx}",
        )
        res = sample_attractive(params)
        ed = ed_thermo(lat, U=U, beta=beta, mu=mu)
        row = dict(mu=mu, N=lat.N, t=params.t, seed=params.seed, n_chains=4,
                   n_therm=n_therm, n_meas=n_meas, n_bins=params.n_bins, **res)
        for k, stat in res["stats"].items():
            row[k], row[k+"_err"] = stat["mean"], stat["err"]
            row[k+"_ed"], row["d"+k] = ed[k], row[k]-ed[k]
        rows.append(row)
    all_sign_one = all(r["sign_all_one"] for r in rows)
    passed = bool(hs["passed"] and all_sign_one and
                  all(r["max_cyclic_density_spread"] < 1e-7 for r in rows))
    return {
        "param_stamp": "opt4-attractive-blocks-v2",
        "schedule": {"full_slots":16, "short_slots":4, "short_blocks":4,
                     "weights_per_sweep":128, "measurement_origins":32,
                     "initial_states":["minus","plus","random","random"]},
        "U": U, "beta": beta, "dtau": dtau,
        "hs_identity": hs,
        "rows": rows,
        "all_sign_one": bool(all_sign_one),
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Optional 5: fast update and its cost
# ---------------------------------------------------------------------------

def fast_update_formula(
    G: np.ndarray, i: int, f: float
) -> tuple[np.ndarray, float]:
    """Rank-one update of G for a single spin after flipping site i.

    G' = G + f/(1 + f G_ii) (G e_i)(e_i^T - G_{i,:}).
    """
    N = G.shape[0]
    R = 1.0 + f * G[i, i]
    if R == 0.0:
        raise ZeroDivisionError("ratio R=0 in rank-one update")
    e = np.zeros(N)
    e[i] = 1.0
    G_new = G + (f / R) * np.outer(G[:, i], e - G[i, :])
    return G_new, float(R)


def check_fast_update_formula(
    dtau: float = 0.125, U: float = 4.0, mu: float = 0.3, seed: int = 555,
    L: int = 32,
) -> dict[str, Any]:
    if U <= 0 or L <= 5:
        raise ValueError("spin-channel benchmark requires U>0 and L>=6")
    lat = make_chain(4)
    beta = L * dtau
    params = DQMCParams(lat=lat, t=1.0, U=U, beta=beta, dtau=dtau, mu=mu,
                        n_therm=0, n_meas=2, n_bins=2, seed=seed)
    ctx = prepare_context(params)
    A, lam = ctx["A"], ctx["lam"]
    rng = np.random.default_rng(seed)
    s = (rng.integers(0, 2, size=(L, 4)).astype(float) * 2.0 - 1.0)
    l, i = 5, 2
    Bs_up = B_list(A, lam, s, +1, U)
    Bs_dn = B_list(A, lam, s, -1, U)
    G_up_old = green_slice(Bs_up, l)
    G_dn_old = green_slice(Bs_dn, l)
    s_old = float(s[l, i])
    s_new = s.copy()
    s_new[l, i] = -s_new[l, i]
    Bs_up_new = B_list(A, lam, s_new, +1, U)
    Bs_dn_new = B_list(A, lam, s_new, -1, U)
    G_up_brute = green_slice(Bs_up_new, l)
    G_dn_brute = green_slice(Bs_dn_new, l)
    f_up = float(math.exp(-2.0 * (+1) * lam * s_old) - 1.0)
    f_dn = float(math.exp(-2.0 * (-1) * lam * s_old) - 1.0)
    G_up_fast, R_up = fast_update_formula(G_up_old, i, f_up)
    G_dn_fast, R_dn = fast_update_formula(G_dn_old, i, f_dn)
    err_up = float(np.max(np.abs(G_up_fast - G_up_brute)))
    err_dn = float(np.max(np.abs(G_dn_fast - G_dn_brute)))
    # det-ratio identity was already tested in check_ratio_formula; here only rank-one G update is checked.
    tol = 1e-8
    passed = max(err_up, err_dn) < tol
    return {
        "max_dev": max(err_up, err_dn),
        "err_up": err_up,
        "err_dn": err_dn,
        "R_up": R_up,
        "R_dn": R_dn,
        "passed": bool(passed),
        "tolerance": tol,
    }


def _M_from_Bs(Bs: list[np.ndarray]) -> np.ndarray:
    M = Bs[-1]
    for b in Bs[-2::-1]:
        M = M @ b
    return M


def _fast_update_error_profile(
    params: DQMCParams,
    seed: int,
    recompute_every: int | None = None,
) -> dict[str, Any]:
    """One systematic fast-update sweep; compare carried G_l with brute G_l."""
    ctx = prepare_context(params)
    A, lam, U = ctx["A"], ctx["lam"], params.U
    L, N = params.L, params.lat.N
    rng = np.random.default_rng(seed)
    s = (rng.integers(0, 2, size=(L, N)).astype(float) * 2.0 - 1.0)
    # exact starting G_0
    Bs_up = B_list(A, lam, s, +1, U)
    Bs_dn = B_list(A, lam, s, -1, U)
    G_up = green_from_M(_M_from_Bs(Bs_up))
    G_dn = green_from_M(_M_from_Bs(Bs_dn))
    slice_errors = []
    accepted = 0
    for l in range(L):
        for i in range(N):
            s_old = float(s[l, i])
            f_up = float(math.exp(-2.0 * (+1) * lam * s_old) - 1.0)
            f_dn = float(math.exp(-2.0 * (-1) * lam * s_old) - 1.0)
            R_up = 1.0 + f_up * G_up[i, i]
            R_dn = 1.0 + f_dn * G_dn[i, i]
            if rng.random() < min(1.0, abs(R_up * R_dn)):
                s[l, i] = -s[l, i]
                G_up, _ = fast_update_formula(G_up, i, f_up)
                G_dn, _ = fast_update_formula(G_dn, i, f_dn)
                accepted += 1
        if l < L - 1:
            # propagate to slice l+1 using updated B_l
            B_up = B_slice(A, lam, s[l], +1)
            B_dn = B_slice(A, lam, s[l], -1)
            G_up = B_up @ G_up @ np.linalg.inv(B_up)
            G_dn = B_dn @ G_dn @ np.linalg.inv(B_dn)
            if recompute_every is not None and ((l + 1) % recompute_every == 0):
                Bs_up_c = B_list(A, lam, s, +1, U)
                Bs_dn_c = B_list(A, lam, s, -1, U)
                G_up = green_slice(Bs_up_c, l + 1)
                G_dn = green_slice(Bs_dn_c, l + 1)
            Bs_up_c = B_list(A, lam, s, +1, U)
            Bs_dn_c = B_list(A, lam, s, -1, U)
            G_up_exact = green_slice(Bs_up_c, l + 1)
            G_dn_exact = green_slice(Bs_dn_c, l + 1)
            err = float(max(np.max(np.abs(G_up - G_up_exact)),
                            np.max(np.abs(G_dn - G_dn_exact))))
            slice_errors.append({"slice": l + 1, "max_abs_err": err})
    return {
        "errors": slice_errors,
        "accepted": accepted,
        "first_slice_err_gt_1e-8": next(
            (e["slice"] for e in slice_errors if e["max_abs_err"] > 1e-8), None
        ),
        "max_err": max((e["max_abs_err"] for e in slice_errors), default=0.0),
        "final_err": slice_errors[-1]["max_abs_err"] if slice_errors else 0.0,
    }


def _time_fast_vs_full(params: DQMCParams, seed: int, repeats: int = 3) -> dict[str, Any]:
    """Measure wall-clock speedup of one fast-update sweep vs full recompute sweep."""
    ctx = prepare_context(params)
    A, lam, U = ctx["A"], ctx["lam"], params.U
    L, N = params.L, params.lat.N
    rng = np.random.default_rng(seed)
    s_full = (rng.integers(0, 2, size=(L, N)).astype(float) * 2.0 - 1.0)
    cached = weight_from_context(ctx, s_full)
    t_full = 0.0
    for _ in range(repeats):
        r2 = np.random.default_rng(seed + 1)
        t0 = time.perf_counter()
        cached, _ = sweep_full_recompute(s_full, cached, ctx, r2)
        t_full += time.perf_counter() - t0
    t_full /= repeats
    t_fast = 0.0
    for _ in range(repeats):
        r3 = np.random.default_rng(seed + 2)
        s = (r3.integers(0, 2, size=(L, N)).astype(float) * 2.0 - 1.0)
        Bs_up = B_list(A, lam, s, +1, U)
        Bs_dn = B_list(A, lam, s, -1, U)
        G_up = green_from_M(_M_from_Bs(Bs_up))
        G_dn = green_from_M(_M_from_Bs(Bs_dn))
        t0 = time.perf_counter()
        for l in range(L):
            for i in range(N):
                s_old = float(s[l, i])
                f_up = float(math.exp(-2.0 * (+1) * lam * s_old) - 1.0)
                f_dn = float(math.exp(-2.0 * (-1) * lam * s_old) - 1.0)
                R_up = 1.0 + f_up * G_up[i, i]
                R_dn = 1.0 + f_dn * G_dn[i, i]
                if r3.random() < min(1.0, abs(R_up * R_dn)):
                    s[l, i] = -s[l, i]
                    G_up, _ = fast_update_formula(G_up, i, f_up)
                    G_dn, _ = fast_update_formula(G_dn, i, f_dn)
            if l < L - 1:
                B_up = B_slice(A, lam, s[l], +1)
                B_dn = B_slice(A, lam, s[l], -1)
                G_up = B_up @ G_up @ np.linalg.inv(B_up)
                G_dn = B_dn @ G_dn @ np.linalg.inv(B_dn)
        t_fast += time.perf_counter() - t0
    t_fast /= repeats
    return {
        "full_sweep_seconds": t_full,
        "fast_sweep_seconds": t_fast,
        "speedup": float(t_full / t_fast) if t_fast > 0 else float("inf"),
        "repeats": repeats,
    }


def fast_update_run(
    dtau: float = 0.125,
    U: float = 4.0,
    mu: float = 0.3,
    L: int = 32,
    seed: int = 44000,
    recompute_every: int = 8,
) -> dict[str, Any]:
    if U <= 0 or L <= 5:
        raise ValueError("spin-channel benchmark requires U>0 and L>=6")
    lat = make_chain(4)
    beta = L * dtau
    params = DQMCParams(
        lat=lat, t=1.0, U=U, beta=beta, dtau=dtau, mu=mu,
        n_therm=0, n_meas=2, n_bins=2, seed=seed,
        param_stamp=f"opt5-fast-update-N4-U{U:g}-mu{mu}-L{L}-seed{seed}",
    )
    if recompute_every <= 0:
        raise ValueError("recompute_every must be positive")
    single = check_fast_update_formula(dtau=dtau, U=U, mu=mu, seed=seed, L=L)
    prof = _fast_update_error_profile(params, seed=seed, recompute_every=None)
    prof_recomp = _fast_update_error_profile(params, seed=seed, recompute_every=recompute_every)
    timing = _time_fast_vs_full(params, seed=seed, repeats=3)
    perf_path = LOGS_DIR / "optional_perf.json"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    if perf_path.exists():
        try:
            with open(perf_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}
    existing["fast_update_timing"] = timing
    with open(perf_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_jsonable(existing), f, indent=2, sort_keys=True)
        f.write("\n")
    improvement = (prof["max_err"] / prof_recomp["max_err"]) if prof_recomp["max_err"] > 0 else float("inf")
    passed = bool(
        single["passed"]
        and prof["max_err"] > 1e-8  # distortion appears without recompute
        and prof_recomp["max_err"] < prof["max_err"] / 50.0  # periodic rebuild strongly suppresses it
    )
    return {
        "param_stamp": params.param_stamp,
        "single_step_check": single,
        "error_profile_no_recompute": prof,
        f"error_profile_recompute_every_{recompute_every}": prof_recomp,
        "recompute_every": recompute_every,
        "improvement_factor_periodic_recompute": improvement,
        "passed": passed,
    }


def run_optional_all(outdir: Path = RESULTS_DIR) -> dict[str, Any]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    results: dict[str, Any] = {}
    t0 = time.perf_counter()

    opt1 = trotter_scan()
    _write_json(outdir / "optional_trotter.json", opt1)
    results["trotter"] = opt1
    summary["opt1_trotter"] = {"passed": opt1["passed"], "p_values": opt1["p_values"]}
    print("optional1 trotter done in", round(time.perf_counter() - t0, 1), "s", flush=True)

    t = time.perf_counter()
    opt2 = sign_2d_compare()
    _write_json(outdir / "optional_2d_sign.json", opt2)
    results["2d_sign"] = opt2
    summary["opt2_2d_sign"] = {
        "passed": opt2["passed"],
        "rows_2d": [{k: r[k] for k in ("mu", "sign_mean", "sign_err")} for r in opt2["rows_2d"]],
        "rows_1d": opt2["rows_1d"],
    }
    print("optional2 2D sign done in", round(time.perf_counter() - t, 1), "s", flush=True)

    t = time.perf_counter()
    opt3 = fake_sign_scan()
    _write_json(outdir / "optional_fake_sign.json", opt3)
    results["fake_sign"] = opt3
    summary["opt3_fake_sign"] = {
        "passed": opt3["passed"],
        "onset_beta_naive_det_failure": opt3["onset_beta_naive_det_failure"],
        "high_precision_confirms_exact_sign": opt3["high_precision_confirms_exact_sign"],
        "rows": [{k: r.get(k) for k in ("beta", "L", "naive_mismatch_fraction",
                                        "naive_negative_fraction", "slogdet_mismatch_fraction",
                                        "slogdet_negative_fraction", "max_cond",
                                        "max_log10_abs_det_product", "high_precision_all_positive")}
                 for r in opt3["rows"] + opt3["extra_rows"]],
    }
    print("optional3 fake sign done in", round(time.perf_counter() - t, 1), "s", flush=True)

    t = time.perf_counter()
    cpu_start = time.process_time()
    opt4 = attractive_run()
    _write_json(LOGS_DIR / "attractive_perf.json", {
        "scope":"attractive_run, three mu, including ED",
        "cpu_seconds":time.process_time()-cpu_start,
        "wall_seconds":time.perf_counter()-t,
    })
    _write_json(outdir / "optional_attractive.json", opt4)
    results["attractive"] = opt4
    summary["opt4_attractive"] = {
        "passed": opt4["passed"],
        "all_sign_one": opt4["all_sign_one"],
        "rows": [{k:v for k,v in r.items() if k not in ("stats","traces")} for r in opt4["rows"]],
    }
    print("optional4 attractive done in", round(time.perf_counter() - t, 1), "s", flush=True)

    t = time.perf_counter()
    opt5 = fast_update_run()
    _write_json(outdir / "optional_fast_update.json", opt5)
    results["fast_update"] = opt5
    summary["opt5_fast_update"] = {
        "passed": opt5["passed"],
        "single_step_max_dev": opt5["single_step_check"]["max_dev"],
        "first_slice_err_gt_1e-8": opt5["error_profile_no_recompute"]["first_slice_err_gt_1e-8"],
        "max_err_no_recompute": opt5["error_profile_no_recompute"]["max_err"],
        "max_err_recompute_every_8": opt5["error_profile_recompute_every_8"]["max_err"],
    }
    print("optional5 fast update done in", round(time.perf_counter() - t, 1), "s", flush=True)

    total_seconds = time.perf_counter() - t0
    # optional figures (details go to logs; summary data file stays deterministic)
    try:
        from .plotting_optional import plot_optional_results
        plots = plot_optional_results(outdir, ROOT / "figures")
        if not plots["bbox_ok"] or len(plots["figures"]) != 5:
            raise RuntimeError("incomplete optional plots or invalid text layout")
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("optional plot error") from exc
    summary_final = build_summary_from_files(outdir)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(LOGS_DIR / "perf_optional.json", {"optional_total_seconds": total_seconds})
    return {"summary": summary_final, "results": results}


def build_summary_from_files(outdir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Rebuild optional_summary.json from existing optional result files."""
    outdir = Path(outdir)
    def load(name):
        with open(outdir / name, "r", encoding="utf-8") as f:
            return json.load(f)
    opt1 = load("optional_trotter.json")
    opt2 = load("optional_2d_sign.json")
    opt3 = load("optional_fake_sign.json")
    opt4 = load("optional_attractive.json")
    opt5 = load("optional_fast_update.json")
    summary: dict[str, Any] = {
        "opt1_trotter": {"passed": opt1["passed"], "p_values": opt1["p_values"]},
        "opt2_2d_sign": {
            "passed": opt2["passed"],
            "rows_2d": [{k: r[k] for k in ("mu", "sign_mean", "sign_err")} for r in opt2["rows_2d"]],
            "rows_1d": opt2["rows_1d"],
        },
        "opt3_fake_sign": {
            "passed": opt3["passed"],
            "onset_beta_naive_det_failure": opt3["onset_beta_naive_det_failure"],
            "high_precision_confirms_exact_sign": opt3.get("high_precision_confirms_exact_sign"),
            "rows": [{k: r.get(k) for k in ("beta", "L", "naive_mismatch_fraction",
                                            "naive_negative_fraction", "slogdet_mismatch_fraction",
                                            "slogdet_negative_fraction", "max_cond",
                                            "max_log10_abs_det_product", "high_precision_all_positive")}
                     for r in opt3["rows"] + opt3.get("extra_rows", [])],
        },
        "opt4_attractive": {
            "passed": opt4["passed"],
            "all_sign_one": opt4["all_sign_one"],
            "rows": [{k:v for k,v in r.items() if k not in ("stats","traces")} for r in opt4["rows"]],
        },
        "opt5_fast_update": {
            "passed": opt5["passed"],
            "single_step_max_dev": opt5["single_step_check"]["max_dev"],
            "first_slice_err_gt_1e-8": opt5["error_profile_no_recompute"]["first_slice_err_gt_1e-8"],
            "max_err_no_recompute": opt5["error_profile_no_recompute"]["max_err"],
            "max_err_recompute_every_8": opt5["error_profile_recompute_every_8"]["max_err"],
        },
    }
    summary["all_passed"] = all(summary[k].get("passed", False) for k in
                                ("opt1_trotter", "opt2_2d_sign", "opt3_fake_sign",
                                 "opt4_attractive", "opt5_fast_update"))
    bbox_path = LOGS_DIR / "bbox_check.json"
    figs = []
    if bbox_path.exists():
        try:
            with open(bbox_path, "r", encoding="utf-8") as f:
                bb = json.load(f)
            figs = [k for k in sorted(bb.keys()) if k.startswith("optional_")]
        except Exception:
            figs = []
    summary["figures"] = figs
    _write_json(outdir / "optional_summary.json", summary)
    return summary
