# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Produce the five mandatory checks (1-5) as machine-readable data + markdown."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import bonds  # noqa: E402
import sse_ctypes as sc  # noqa: E402

TAB = os.path.join(ROOT, "results", "tables")


def acceptance(beta, M, nsweeps=40000, seed=11):
    N = 8
    eng = sc.SSEEngine(N, bonds.chain(N), beta, M0=M, seed=seed)
    eng.set_adjust(False)
    for _ in range(300):
        eng.sweep()
    eng.probe_on()
    for _ in range(nsweeps):
        eng.sweep()
    ia, na, ra, da = eng.probe_get()
    eng.probe_off()
    return ia, na, ra, da


def main():
    checks = {}
    def grid(data, fields, expect):
        return len(data) == len(expect) and set(zip(*(data[k] for k in fields))) == set(expect)

    # ---- check 1: high-T occupation (from production table) --------------
    d = np.genfromtxt(os.path.join(TAB, "table_hight.csv"), delimiter=",", names=True)
    rows = []
    for rec in d:
        ok = abs(float(rec["rel_err"])) < 0.02
        rows.append(dict(T=float(rec["T"]), n=float(rec["n_sse"]), n_err=float(rec["n_err"]),
                         formula=float(rec["n_formula"]), rel_err=float(rec["rel_err"]),
                         n_ed=float(rec["n_ed"]), n_ed_sigma=float(rec["n_ed_sigma"]),
                         n_leading=float(rec["n_leading"]), pass_=bool(ok and abs(rec["n_ed_sigma"]) < 3)))
    rows_ht = [r for r in rows if r["T"] >= 4.0]
    checks["C1_hight"] = dict(rows=rows,
                              verdict="PASS" if grid(d, ("T",), [(t,) for t in (1, 2, 4, 8, 20)]) and all(r["pass_"] for r in rows_ht) else "FAIL",
                              criterion="|rel_err| < 2% for T = 4, 8, 20 "
                                        "and |n−n_ED| < 3 SE; T = 1, 2 for context")

    # ---- check 2: ED comparison ------------------------------------------
    d = np.genfromtxt(os.path.join(TAB, "table_ed_vs_sse.csv"), delimiter=",", names=True)
    sel = d["T"] >= 0.5
    devE = np.abs(d["dev_sig_E"][sel])
    devC = np.abs(d["dev_sig_cv"][sel])
    checks["C2_ED"] = dict(
        n_points=int(sel.sum()),
        max_dev_sig_E=float(devE.max()), max_dev_sig_cv=float(devC.max()),
        n_within3E=int((devE < 3).sum()), n_within3cv=int((devC < 3).sum()),
        verdict="PASS" if (grid(d, ("N", "T"), [(N, t) for N in (8, 10) for t in
                  ([20, 8] if N == 8 else []) + [4, 2, 1, .5, .25, .125, .0625]])
                  and np.isfinite(devE).all() and np.isfinite(devC).all()
                  and devE.max() < 3 and devC.max() < 3) else "FAIL",
        criterion="T >= 0.5: |E_SSE-E_ED| and |cv_SSE-cv_ED| within 3 sigma")

    # ---- check 3: loop invariants ---------------------------------------
    eng = sc.SSEEngine(8, bonds.chain(8), 2.5, M0=16, seed=4)
    for _ in range(400):
        eng.sweep()
    dn_max = 0
    n2_vals = set()
    check_fail = 0
    for _ in range(300):
        n0 = eng.n
        eng.update_loop()
        dn_max = max(dn_max, abs(eng.n - n0))
        n2_vals.add(eng.n2)
        rc, msg = eng.check()
        if rc:
            check_fail += 1
    # negative control: disable the spin update
    bad = sc.SSEEngine(8, bonds.chain(8), 2.5, M0=16, seed=4, mutant="no_spin_update")
    fail_bad = 0
    for _ in range(300):
        bad.sweep()
        if bad.check()[0] != 0:
            fail_bad += 1
            break
    checks["C3_loop"] = dict(delta_n_max=int(dn_max), n2_distinct=int(len(n2_vals)),
                             closure_failures=int(check_fail),
                             negative_control_detected=bool(fail_bad > 0),
                             verdict="PASS" if (dn_max == 0 and check_fail == 0 and len(n2_vals) > 1 and fail_bad) else "FAIL",
                             criterion="d n = 0; n2 moves; closure + antiparallel hold; "
                                       "disabling the spin update is detected")

    # ---- check 4: detailed-balance acceptance rates ----------------------
    rows = []
    ia, na, _, _ = acceptance(0.5, 16)
    for n in range(16):
        p = min(1.0, 0.5 * 8 / (2 * (16 - n)))
        if ia[n] > 0:
            rows.append(dict(branch=0, n=n, att=int(ia[n]), acc=int(na[n]),
                             rate=float(na[n] / ia[n]), formula=p))
    _, _, ra, da = acceptance(2.0, 6, seed=12)
    for n in range(1, 7):
        p = min(1.0, 2.0 * (6 - n + 1) / (2 * 8))
        if ra[n] > 0:
            rows.append(dict(branch=1, n=n, att=int(ra[n]), acc=int(da[n]),
                             rate=float(da[n] / ra[n]), formula=p))
    with open(os.path.join(TAB, "acceptance.csv"), "w") as f:
        f.write("branch,n,ins_att,ins_rate,rem_att,rem_rate\n")
        for r in rows:
            ia_ = r["att"] if r["branch"] == 0 else 0
            ir_ = r["rate"] if r["branch"] == 0 else 0
            ra_ = r["att"] if r["branch"] == 1 else 0
            rr_ = r["rate"] if r["branch"] == 1 else 0
            f.write(f"{r['branch']},{r['n']},{ia_},{ir_:.6f},{ra_},{rr_:.6f}\n")
    eligible = [r for r in rows if r["att"] >= 200]
    worst = max((abs(r["rate"] - r["formula"]) for r in eligible), default=1.0)
    coverage = [sum(r["branch"] == b and r["formula"] < 1 for r in eligible) for b in (0, 1)]
    boundary = any(r["branch"] == 1 and r["n"] == 6 for r in eligible)
    checks["C4_acceptance"] = dict(rows=rows, max_dev=float(worst),
                                   coverage=coverage, removal_at_M=boundary,
                                   verdict="PASS" if worst < 0.06 and min(coverage) >= 2 and boundary else "FAIL",
                                   criterion="measured rate follows min(1, ...) for both branches")

    # ---- check 5: ground states -----------------------------------------
    d = np.genfromtxt(os.path.join(TAB, "table_ground.csv"), delimiter=",", names=True,
                      dtype=None, encoding="utf-8")
    rows = []
    for rec in d:
        tol = 0.005 if "chain" in rec[0] else 0.01
        rows.append(dict(system=rec[0], beta=float(rec[3]), e=float(rec[4]),
                         err=float(rec[5]), ref=float(rec[6]),
                         rel_dev=float(rec[7]), pass_=bool(abs(float(rec[7])) < tol)))
    checks["C5_ground"] = dict(rows=rows,
                               verdict="PASS" if (grid(d, ("system", "beta"), [("chain N=32",16)] + [("square 4x4",b) for b in (6,8,10,12)] + [("square 8x8",b) for b in (8,10,12,16,20)]) and
                                          all(r["pass_"] for r in rows if "8x8" not in r["system"])) else "FAIL",
                               criterion="N=32: <0.5% from -0.443147; 4x4: <1% from -0.701780; optional 8x8: approximate literature reference -0.673 (context only)")

    with open(os.path.join(TAB, "checks.json"), "w") as f:
        json.dump(checks, f, indent=1, allow_nan=False)

    lines = ["# 核心校检结果（自动生成）", ""]
    for k, v in checks.items():
        lines += [f"## {k}: {v['verdict']}", "", f"判据：{v['criterion']}", ""]
        for key in ("rows",):
            if key in v:
                for r in v[key]:
                    lines.append(f"- {r}")
        for key, val in v.items():
            if key not in ("rows", "verdict", "criterion"):
                lines.append(f"- {key} = {val}")
        lines.append("")
    with open(os.path.join(TAB, "checks.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return int(any(v["verdict"] != "PASS" for v in checks.values()))


if __name__ == "__main__":
    sys.exit(main())
