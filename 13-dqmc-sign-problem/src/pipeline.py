# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""One-click pipeline for the benchmark suite (main tasks + checks)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .checks import (
    check_ed_baseline,
    check_ed_comparison,
    check_fock_trace,
    check_half_filling,
    check_hs_identity,
    check_ratio_formula,
    check_u0_dqmc,
    check_u0_weight,
    run_mutant_suite,
)
from .dqmc import DQMCParams, analyze_reweighted, run_dqmc
from .ed import ed_thermo
from .model import make_chain

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"
FIGURES_DIR = ROOT / "figures"
DOCS_DIR = ROOT / "docs"

MUS = [0.0, 0.5, 0.8, 1.2]
MAIN_SEEDS = {0.0: 202600, 0.5: 202605, 0.8: 202608, 1.2: 202612}
CODE_VERSION = "qmc13-v1.0"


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
    if isinstance(obj, Path):
        return str(obj)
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


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def run_ed_reference(lat=None) -> dict[float, dict[str, Any]]:
    if lat is None:
        lat = make_chain(4)
    out: dict[float, dict[str, Any]] = {}
    for mu in MUS:
        res = ed_thermo(lat, U=4.0, beta=4.0, mu=mu)
        # drop large eigvals from serialized output
        res = {k: v for k, v in res.items() if k != "eigvals"}
        out[mu] = res
    return out


def run_main_dqmc(lat=None, collect_trace: bool = True) -> tuple[dict[float, dict[str, Any]], dict[float, dict[str, Any]]]:
    if lat is None:
        lat = make_chain(4)
    results: dict[float, dict[str, Any]] = {}
    reweight_diag: dict[float, dict[str, Any]] = {}
    for mu in MUS:
        params = DQMCParams(
            lat=lat, t=1.0, U=4.0, beta=4.0, dtau=0.125, mu=mu,
            n_therm=600, n_meas=2000, n_bins=20,
            seed=MAIN_SEEDS[mu],
            param_stamp=f"main-N4-U4-beta4-dtau0.125-mu{mu:g}-seed{MAIN_SEEDS[mu]}-v1.0",
        )
        res = run_dqmc(params, collect_trace=collect_trace)
        if collect_trace:
            samples = res.pop("samples")
            signs = np.asarray(samples["signs"], dtype=float)
            obs = {k: np.asarray(samples[k], dtype=float) for k in ("E", "n", "d")}
            rw = analyze_reweighted(obs, signs, 20)
            naive = analyze_reweighted(obs, signs, 20, mutant="no_reweight")
            diag = {
                "sign_mean": float(np.mean(signs)),
                "E_reweighted": rw["observables"]["E"]["mean"],
                "E_naive": naive["observables"]["E"]["mean"],
                "n_reweighted": rw["observables"]["n"]["mean"],
                "n_naive": naive["observables"]["n"]["mean"],
                "d_reweighted": rw["observables"]["d"]["mean"],
                "d_naive": naive["observables"]["d"]["mean"],
                "abs_diff_E": abs(rw["observables"]["E"]["mean"] - naive["observables"]["E"]["mean"]),
                "abs_diff_n": abs(rw["observables"]["n"]["mean"] - naive["observables"]["n"]["mean"]),
                "abs_diff_d": abs(rw["observables"]["d"]["mean"] - naive["observables"]["d"]["mean"]),
            }
            reweight_diag[mu] = diag
        results[mu] = res
    return results, reweight_diag


def run_checks_suite(
    dqmc_by_mu: dict[float, dict[str, Any]],
    ed_by_mu: dict[float, dict[str, Any]],
    run_mutants: bool = True,
) -> dict[str, Any]:
    lat = make_chain(4)
    lat_dimer = make_chain(2)
    checks: dict[str, Any] = {}
    checks["check_hs_identity"] = check_hs_identity(0.125, 4.0)
    checks["check_fock_trace"] = check_fock_trace()
    p_u0_0 = DQMCParams(lat=lat, t=1.0, U=0.0, beta=4.0, dtau=0.125, mu=0.0,
                        n_therm=0, n_meas=2, n_bins=2, seed=202601, param_stamp="u0-weight-mu0")
    p_u0_08 = DQMCParams(lat=lat, t=1.0, U=0.0, beta=4.0, dtau=0.125, mu=0.8,
                         n_therm=0, n_meas=2, n_bins=2, seed=202601, param_stamp="u0-weight-mu0.8")
    checks["check_u0_weight_mu0"] = check_u0_weight(p_u0_0)
    checks["check_u0_weight_mu0.8"] = check_u0_weight(p_u0_08)
    p_u0_dqmc = DQMCParams(lat=lat, t=1.0, U=0.0, beta=4.0, dtau=0.125, mu=0.0,
                           n_therm=10, n_meas=40, n_bins=20, seed=202699,
                           param_stamp="u0-dqmc-check")
    checks["check_u0_dqmc"] = check_u0_dqmc(p_u0_dqmc)
    checks["check_ed_baseline"] = check_ed_baseline(lat_dimer, lat, beta=4.0)
    checks["check_ratio_formula"] = check_ratio_formula()
    checks["check_half_filling"] = check_half_filling(dqmc_by_mu[0.0])
    checks["check_ed_comparison"] = check_ed_comparison(dqmc_by_mu, ed_by_mu)
    if run_mutants:
        checks["mutant_suite"] = run_mutant_suite()
    # overall summary
    result_checks = [
        "check_hs_identity", "check_fock_trace", "check_u0_weight_mu0",
        "check_u0_weight_mu0.8", "check_u0_dqmc", "check_ed_baseline",
        "check_ratio_formula", "check_half_filling", "check_ed_comparison",
    ]
    checks["summary"] = {
        "all_passed": all(bool(checks[k]["passed"]) for k in result_checks)
        and (not run_mutants or bool(checks["mutant_suite"]["all_targeted_checks_sensitive"])),
        "required_checks": {
            "check1_hs_identity": checks["check_hs_identity"]["passed"],
            "check2_u0_free_fermion": checks["check_u0_dqmc"]["passed"]
            and checks["check_u0_weight_mu0"]["passed"]
            and checks["check_u0_weight_mu0.8"]["passed"],
            "check3_ed_comparison": checks["check_ed_comparison"]["passed"]
            and checks["check_ed_baseline"]["passed"],
            "check4_half_filling": checks["check_half_filling"]["passed"],
            "check5_ratio": checks["check_ratio_formula"]["passed"],
        },
    }
    return checks


def _comparison_rows(
    dqmc_by_mu: dict[float, dict[str, Any]],
    ed_by_mu: dict[float, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for mu in sorted(ed_by_mu):
        d = dqmc_by_mu[mu]
        e = ed_by_mu[mu]
        rows.append({
            "mu": mu,
            "E_dqmc": d["dqmc"]["E"]["mean"],
            "E_err": d["dqmc"]["E"]["err_bin"],
            "E_ed": e["E"],
            "dE": d["dqmc"]["E"]["mean"] - e["E"],
            "n_dqmc": d["dqmc"]["n"]["mean"],
            "n_err": d["dqmc"]["n"]["err_bin"],
            "n_ed": e["n"],
            "dn": d["dqmc"]["n"]["mean"] - e["n"],
            "d_dqmc": d["dqmc"]["d"]["mean"],
            "d_err": d["dqmc"]["d"]["err_bin"],
            "d_ed": e["d"],
            "dd": d["dqmc"]["d"]["mean"] - e["d"],
            "sign_mean": d["sign"]["mean"],
            "sign_err": d["sign"]["err_bin"],
            "acceptance_rate": d["acceptance_rate"],
        })
    return rows


def run_main(outdir: Path = RESULTS_DIR, do_plot: bool = True, run_mutants: bool = True) -> dict[str, Any]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    lat = make_chain(4)
    ed_by_mu = run_ed_reference(lat)
    t_ed = time.perf_counter() - t0
    t1 = time.perf_counter()
    dqmc_by_mu, reweight_diag = run_main_dqmc(lat)
    t_dqmc = time.perf_counter() - t1
    checks = run_checks_suite(dqmc_by_mu, ed_by_mu, run_mutants=run_mutants)
    rows = _comparison_rows(dqmc_by_mu, ed_by_mu)

    main_payload = {
        "param_stamp": "main-v1.0-N4-U4-t1-beta4-dtau0.125-L32-mu0,0.5,0.8,1.2-ntherm600-nmeas2000-nbins20",
        "code_version": CODE_VERSION,
        "conventions": "standard Hubbard conventions",
        "conventions_model": "H = K + V - mu*N (Eq. (1)); K_ij=-t; V=U sum (n_up-1/2)(n_down-1/2); G=M(I+M)^-1; <c^dag_i c_j>=G_ji",
        "ed_reference": {f"{mu:g}": ed_by_mu[mu] for mu in MUS},
        "dqmc": {f"{mu:g}": dqmc_by_mu[mu] for mu in MUS},
        "reweight_diagnostics": {f"{mu:g}": reweight_diag[mu] for mu in MUS},
        "comparison_rows": rows,
    }
    _write_json(outdir / "main_results.json", main_payload)
    _write_json(outdir / "ed_reference.json", {f"{mu:g}": ed_by_mu[mu] for mu in MUS})
    _write_csv(
        outdir / "comparison_table.csv",
        rows,
        ["mu", "E_dqmc", "E_err", "E_ed", "dE", "n_dqmc", "n_err", "n_ed", "dn",
         "d_dqmc", "d_err", "d_ed", "dd", "sign_mean", "sign_err", "acceptance_rate"],
    )
    _write_json(outdir / "checks.json", checks)
    _write_json(outdir / "ratio_verification.json", {
        "candidate_max_dev": checks["check_ratio_formula"]["measured"]["candidate_max_dev"],
        "selected_dev": checks["check_ratio_formula"]["measured"]["selected_dev"],
        "min_wrong_candidate_dev": checks["check_ratio_formula"]["measured"]["min_wrong_candidate_dev"],
        "determined_X": checks["check_ratio_formula"]["measured"]["determined_X"],
        "n_trials": checks["check_ratio_formula"]["measured"]["n_trials"],
        "trials": checks["check_ratio_formula"]["measured"]["trials"],
    })
    _write_json(outdir / "mutants.json", checks.get("mutant_suite", {}))
    # timing/memory log (not part of deterministic data files)
    perf = {
        "main_ed_seconds": t_ed,
        "main_dqmc_seconds": t_dqmc,
        "main_total_seconds": time.perf_counter() - t0,
        "ru_maxrss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "platform": sys.platform,
        "cpu_count": os.cpu_count(),
    }
    _write_json(LOGS_DIR / "perf_main.json", perf)
    if do_plot:
        try:
            from .plotting import plot_main_results
            figures = plot_main_results(outdir / "main_results.json", FIGURES_DIR)
            if not figures["bbox_ok"]:
                raise RuntimeError("invalid main plot layout")
            perf["figures"] = figures
            _write_json(LOGS_DIR / "perf_main.json", perf)
        except Exception as exc:  # pragma: no cover
            perf["plot_error"] = repr(exc)
            _write_json(LOGS_DIR / "perf_main.json", perf)
            raise
    return {
        "ed": ed_by_mu,
        "dqmc": dqmc_by_mu,
        "checks": checks,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="module determinant QMC pipeline")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--skip-optional", "--main-only", action="store_true",
                       help="run only main tasks and checks")
    modes.add_argument("--optional-only", action="store_true",
                       help="run only optional tasks using an existing passing main run")
    parser.add_argument("--no-plot", action="store_true", help="skip main figure generation")
    args = parser.parse_args(argv)
    if args.optional_only:
        try:
            with (RESULTS_DIR / "checks.json").open(encoding="utf-8") as f:
                passing_main = json.load(f)["summary"]["all_passed"] is True
        except (OSError, ValueError, KeyError, TypeError):
            passing_main = False
        if not passing_main or not (RESULTS_DIR / "main_results.json").is_file():
            print("optional-only requires existing main results and passing main checks", file=sys.stderr)
            return 1
    if not args.optional_only:
        res = run_main(RESULTS_DIR, do_plot=not args.no_plot)
        print("main checks all_passed =", res["checks"]["summary"]["all_passed"])
        for r in res["rows"]:
            print(
                f"mu={r['mu']}: E={r['E_dqmc']:.5f}+/-{r['E_err']:.5f} "
                f"(ED {r['E_ed']:.5f}, dE={r['dE']:+.5f}); "
                f"n={r['n_dqmc']:.5f} (ED {r['n_ed']:.5f}, dn={r['dn']:+.5f}); "
                f"d={r['d_dqmc']:.5f} (ED {r['d_ed']:.5f}, dd={r['dd']:+.5f}); "
                f"sign={r['sign_mean']:.5f}+/-{r['sign_err']:.5f}"
            )
        if not res["checks"]["summary"]["all_passed"]:
            print("main checks failed", file=sys.stderr)
            return 1
    if not args.skip_optional:
        from .optional import run_optional_all

        opt = run_optional_all(RESULTS_DIR)
        print("optional summary:", opt["summary"])
        if not opt["summary"]["all_passed"]:
            print("optional checks failed", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
