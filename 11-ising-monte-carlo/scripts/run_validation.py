# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Run numerical validation and generate the milestone M3 gate."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src import production as P, validation as V

HARD_CHECKS = ("C1", "C2a", "C2b", "C2c", "C3", "C3aux", "C3two", "C4")


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "acf"}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def write_m3():
    """Build M3 from verified production metadata or the same seeded runs."""
    results = Path(P.RESULTS)
    archive, records = P.checked_archive()
    tasks = [(8, P.TC, P.derive_seed(8, P.TC, i), P.n_sweeps_for(P.TC)) for i in range(4)]
    chains = []
    for task in tasks:
        if task in archive:
            chains.append(archive[task])
        elif any(path.name in records for path in P._paths(*task[:3])):
            raise P.ArchiveError(f"M3 run plan conflicts with archived chain {task}")
        else:
            # No production output is written by validation. The historical
            # gate and grid used the same seed, sweep count, and warmup.
            chains.append(P.simulate_chain(task)[0])
    combined = {k: v for k, v in P.errors.combine_chains(chains).items() if not k.endswith("_chain")}
    rows = []
    for quantity, tol in (("u", 0.01), ("Cv", 0.05), ("absm", 0.05), ("chi", 0.05)):
        ref = V.TABLE_B[8][quantity]
        mc = combined[quantity]
        rel = abs(mc - ref) / abs(ref)
        rows.append({"quantity": quantity, "table": ref, "mc": mc,
                     "err": combined[f"{quantity}_err"], "rel": rel,
                     "tol": tol, "pass": rel < tol})
    gate = {"rows": rows, "combined": combined, "pass": all(row["pass"] for row in rows)}
    results.mkdir(parents=True, exist_ok=True)
    P.write_json(results / "m3_gate.json", strip(gate))
    print("M3", "PASS" if gate["pass"] else "FAIL (hard gate)")
    return gate


def write_c5(out):
    """Update the persisted validation with C5 on verified production raw."""
    results = Path(P.RESULTS)
    P.checked_archive()
    out["C5"] = V.check_blocking(raw_dir=P.RAW)
    c5 = out["C5"]
    status = c5["status"]
    print("C5", status.upper(), "(diagnostic, not a hard failure)" if status == "unresolved" else "")
    P.write_json(results / "validation.json", strip(out))
    return 1 if status == "fail" else 0


def hard_failures(out):
    return [name for name in HARD_CHECKS if not out.get(name, {}).get("pass")]


def finish_c5():
    with (Path(P.RESULTS) / "validation.json").open() as f:
        return write_c5(json.load(f))


def main(*, defer_c5=False):
    t0 = time.monotonic()
    results = Path(P.RESULTS)
    results.mkdir(parents=True, exist_ok=True)
    checks = {
        "C1": lambda: V.check_1d(n_sweeps=200000, k=4),
        "C2a": V.check_L4_enumeration,
        "C2b": lambda: V.check_L4_mc(n_sweeps=20000, k=4),
        "C2c": V.check_L8_exact_vs_table,
        "C3": lambda: V.check_L3_distribution(n_sweeps=150000, k=4),
        "C3aux": V.check_equilibration,
        "C3two": lambda: V.check_two_initial_states(n_sweeps=60000, k=4),
        "C4": lambda: V.check_acceptance(n_sweeps=20000),
    }
    out = {}
    for name, check in checks.items():
        out[name] = check()
        print(name, "PASS" if out[name]["pass"] else "FAIL (hard gate)")
    P.write_json(results / "validation.json", strip(out))
    failures = hard_failures(out)
    try:
        c5_status = write_c5(out) if not defer_c5 else 0
        if failures:
            print("Hard validation failures:", ", ".join(failures), file=sys.stderr)
            return 1
        gate = write_m3()
    except P.ArchiveError as exc:
        print(exc, file=sys.stderr)
        return 1
    ok = gate["pass"] and c5_status == 0
    print("Hard validation gates", "PASS" if ok else "FAIL",
          "%.1fs" % (time.monotonic() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
