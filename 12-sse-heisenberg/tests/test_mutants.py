# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Mutant kill matrix: each injected defect must trip at least one check.

Each detector returns a *score*; the check fires when score > threshold.
Sampling runs use a frozen, generous M so an injected defect cannot make the
cutoff grow without bound (the engine also has a hard cap).
"""
import csv
import os

import numpy as np

import bonds
import ed
import sse_ctypes as sc
import stats

ENGINE_MUTANTS = ["ins_no_Nb", "swap_ins_rem", "no_spin_update", "leg0_null",
                  "intra_before_link", "no_loop", "beta_as_T",
                  "insert_parallel_ok", "corr_no_1_over_n",
                  "ins_literal_beta_Nb", "ins_no_half"]
ANALYSIS_MUTANTS = ["omit_Nb4", "cv_no_minus_n", "corr_extra_stagger"]
ALL_MUTANTS = ENGINE_MUTANTS + ANALYSIS_MUTANTS

N = 8
NB = N
B = bonds.chain(N)
EV, VEC = ed.full_spectrum(N, B)
ED1 = ed.thermo(EV, 1.0, N)
ED2 = ed.thermo(EV, 2.0, N)
C_ED2, _ = ed.exact_corr(EV, VEC, 2.0, N)
M_FIX = 256

THRESH = {"C2_highT": 0.02, "C3_ED": 0.05, "C3_cv": 0.02, "C4_loop": 0.5,
          "C5_accept": 0.06, "C7_sumrule": 0.02, "C8_corr": 0.02}


def _engine(mutant):
    return mutant if mutant in ENGINE_MUTANTS else None


def _analysis(mutant):
    return mutant if mutant in ANALYSIS_MUTANTS else None


def _point(beta, nmeas=100000, want_corr=False, mutant=None, seed=31):
    eng = sc.SSEEngine(N, B, beta, M0=M_FIX, seed=seed, mutant=_engine(mutant))
    eng.set_adjust(False)
    for _ in range(1200):
        eng.sweep()
    eng.reset_meas(20, nmeas, want_corr=want_corr, corr_stride=2)
    for _ in range(nmeas):
        eng.sweep()
        eng.measure_thermo()
        if want_corr:
            eng.measure_corr()
    return stats.bin_means(eng.bins(), N, beta, NB, mutant=_analysis(mutant))


def sc_hight(mutant):
    an = _point(0.25, mutant=mutant)
    expect = 0.25 * NB * (0.25 + 3 * 0.25 / 16)
    return abs(an["n"].mean() / expect - 1)


def sc_ed_energy(mutant):
    an = _point(2.0, mutant=mutant)
    return abs(an["E"].mean() - ED2["E"])


def sc_cv(mutant):
    an = _point(1.0, mutant=mutant)
    return abs(an["cv"].mean() - ED1["cv"])


def sc_loop(mutant):
    eng = sc.SSEEngine(N, B, 2.0, M0=16, seed=5, mutant=_engine(mutant))
    for _ in range(300):
        eng.sweep()
    n0 = eng.n
    if eng.update_loop() != n0:
        return 1.0
    n2_seen = set()
    for _ in range(200):
        eng.update_loop()
        n2_seen.add(eng.n2)
        if eng.check()[0] != 0:
            return 1.0
    return 1.0 if len(n2_seen) < 2 else 0.0


def _probe_run(beta, M, mutant, nsweeps=20000, seed=6):
    eng = sc.SSEEngine(N, B, beta, M0=M, seed=seed, mutant=_engine(mutant))
    eng.set_adjust(False)
    for _ in range(200):
        eng.sweep()
    eng.probe_on()
    for _ in range(nsweeps):
        eng.sweep()
    ia, na, ra, da = eng.probe_get()
    eng.probe_off()
    return ia, na, ra, da


def sc_accept(mutant):
    """Worst deviation of the measured acceptance rate from the formula.
    Insertion branch: beta small.  Removal branch: M close to saturation."""
    worst = 0.0
    ia, na, _, _ = _probe_run(0.5, 16, mutant)
    for n in range(16):
        if ia[n] >= 100:
            p = min(1.0, 0.5 * NB / (2.0 * (16 - n)))
            if p < 0.99:
                worst = max(worst, abs(na[n] / ia[n] - p))
    _, _, ra, da = _probe_run(2.0, 6, mutant, seed=7)
    for n in range(7):
        if ra[n] >= 100:
            p = min(1.0, 2.0 * (6 - n + 1) / (2.0 * NB))
            if p < 0.99:
                worst = max(worst, abs(da[n] / ra[n] - p))
    return worst


def sc_sumrule(mutant):
    an = _point(2.0, nmeas=20000, want_corr=True, mutant=mutant)
    return abs(an["S_phys"].mean() - 0.25)


def sc_corr(mutant):
    an = _point(2.0, nmeas=20000, want_corr=True, mutant=mutant)
    return float(np.max(np.abs(an["C"].mean(axis=0) - C_ED2)))


SCORERS = {"C2_highT": sc_hight, "C3_ED": sc_ed_energy, "C3_cv": sc_cv,
           "C4_loop": sc_loop, "C5_accept": sc_accept,
           "C7_sumrule": sc_sumrule, "C8_corr": sc_corr}


def test_exact_insertion_mutants_trigger_acceptance():
    # Require finite rate evidence, not a crash or an unrelated detector.
    for mutant in ("ins_literal_beta_Nb", "ins_no_half"):
        ia, na, _, _ = _probe_run(0.5, 16, mutant)
        eligible = [n for n in range(16) if ia[n] >= 100 and 0.5 * NB / (2 * (16-n)) < 0.99]
        assert eligible, mutant
        worst = max(abs(na[n] / ia[n] - 0.5 * NB / (2 * (16-n))) for n in eligible)
        assert worst > THRESH["C5_accept"], mutant
        assert sc_accept(mutant) > THRESH["C5_accept"], mutant


def test_mutants_all_killed():
    table = {}
    for mut in ALL_MUTANTS:
        row = {}
        for name, fn in SCORERS.items():
            try:
                row[name] = float(fn(mut))
            except Exception:
                row[name] = float("inf")      # a crash also counts as detection
        table[mut] = row
    healthy = {name: float(fn(None)) for name, fn in SCORERS.items()}

    def hits(row):
        return [k for k in SCORERS if row[k] > THRESH[k]]

    for mut, row in table.items():
        print(f"{mut:22s} " + " ".join(f"{k}={row[k]:.4g}" for k in SCORERS) + f"  -> {hits(row)}")
    print("healthy               " + " ".join(f"{k}={healthy[k]:.4g}" for k in SCORERS) + f"  -> {hits(healthy)}")

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results", "tables", "mutant_kill_matrix.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mutant"] + list(SCORERS) + ["thresholds"])
        w.writerow(["threshold"] + [THRESH[k] for k in SCORERS] + [""])
        for mut, row in table.items():
            w.writerow([mut] + [f"{row[k]:.6g}" for k in SCORERS] + [";".join(hits(row))])
        w.writerow(["none(healthy)"] + [f"{healthy[k]:.6g}" for k in SCORERS] + [";".join(hits(healthy))])

    undetected = [m for m, r in table.items() if not hits(r)]
    assert not undetected, f"undetected mutants: {undetected}"
    assert not hits(healthy), f"false positives in healthy run: {healthy}"
