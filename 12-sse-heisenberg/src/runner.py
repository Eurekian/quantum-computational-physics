# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""One Monte Carlo point = equilibration + measurement (drives the C++ core)."""
from __future__ import annotations

import time

import numpy as np

from sse_ctypes import SSEEngine


def run_point(N, bonds, beta, nmeas, nbin=20, nequi=2000, seed=0, want_corr=False,
              corr_stride=10, check_every=50, M0=16, mutant=None, max_equi=40000,
              equil_stable=200, verbose=False):
    """Publish only complete fixed-cutoff measurements with observed headroom."""
    if not (0 < nbin <= nmeas and nmeas % nbin == 0 and 0 < nequi <= max_equi):
        raise ValueError("invalid equilibration or bin schedule")
    hist_n, hist_M, rejected = [], [], []
    equi_time = meas_time = 0.0

    def check(eng):
        if eng.err:
            raise RuntimeError(f"SSE core error {eng.err}")
        rc, msg = eng.check()
        if rc:
            raise RuntimeError(f"SSE invariant {rc}: {msg}")

    # Start every attempt from the same registered seed and an empty string,
    # but with a larger initial M when the previous attempt lacked headroom.
    for _ in range(5):
        t0 = time.perf_counter()
        eng = SSEEngine(N, bonds, beta, M0=M0, seed=seed, mutant=mutant)
        stable = 0
        for it in range(1, max_equi + 1):
            prev = eng.M
            eng.sweep()
            hist_n.append(eng.n)
            hist_M.append(eng.M)
            stable = stable + 1 if eng.M == prev else 0
            if check_every and it % check_every == 0:
                check(eng)
            if it >= nequi and stable >= equil_stable:
                break
        else:
            raise RuntimeError("cutoff failed to stabilize during equilibration")
        check(eng)
        M = eng.M
        # Add 25% capacity after adaptation, then equilibrate at fixed M.
        # A fresh empty string avoids padding a sampled string nonuniformly.
        M = max(M + 16, (5 * M + 3) // 4)
        eng = SSEEngine(N, bonds, beta, M0=M, seed=seed, mutant=mutant)
        eng.set_adjust(False)
        limit = (7 * M) // 8
        peak = 0
        for k in range(nequi):
            eng.sweep()
            peak = max(peak, eng.sweep_peak)
            if peak > limit:
                break
            if check_every and (k + 1) % check_every == 0:
                check(eng)
        check(eng)
        equi_time += time.perf_counter() - t0
        t1 = time.perf_counter()
        if peak <= limit:
            eng.reset_meas(nbin, nmeas, want_corr=want_corr, corr_stride=corr_stride)
            for k in range(nmeas):
                eng.sweep()
                peak = max(peak, eng.sweep_peak)
                if peak > limit:
                    break
                eng.measure_thermo()
                if want_corr:
                    eng.measure_corr()
                if check_every and k % check_every == 0:
                    check(eng)
        check(eng)
        meas_time += time.perf_counter() - t1
        if peak <= limit:
            break
        rejected.append({"M": M, "peak_n": peak})
        M0 = M
    else:
        raise RuntimeError(f"cutoff headroom exhausted: {rejected}")

    bins, series = eng.bins(), eng.series()
    if (eng.M != M or len(series) != nmeas or not np.isfinite(bins).all()
            or not np.all(bins[:, 4] == nmeas // nbin)
            or (want_corr and np.any(bins[:, 3] <= 0))):
        raise RuntimeError("invalid or incomplete fixed-cutoff measurement")
    return {
        "N": int(N), "nb": int(len(bonds)), "beta": float(beta), "T": float(1.0 / beta),
        "nmeas": int(nmeas), "nbin": int(nbin), "seed": int(seed),
        "M_final": M, "n_final": eng.n, "n2_final": eng.n2,
        "equi_sweeps": len(hist_n) + nequi, "fixed_equi_sweeps": nequi,
        "peak_n": peak, "headroom_limit": limit, "cutoff_restarts": rejected,
        "check_failures": 0, "check_msg": "", "err": 0,
        "equi_time_s": equi_time, "meas_time_s": meas_time,
        "bins": bins, "series": series,
        "hist_n": np.asarray(hist_n, dtype=np.int32),
        "hist_M": np.asarray(hist_M, dtype=np.int32),
    }


def acceptance_probe(N, bonds, beta, M0, nsweeps, seed=0, mutant=None):
    """Measure insertion/removal acceptance rates per current n (check C5)."""
    eng = SSEEngine(N, bonds, beta, M0=M0, seed=seed, mutant=mutant)
    # short burn-in without probe
    for _ in range(max(50, nsweeps // 50)):
        eng.sweep()
    eng.probe_on()
    for _ in range(nsweeps):
        eng.sweep()
    ia, na, ra, da = eng.probe_get()
    eng.probe_off()
    return {"ins_att": ia, "ins_acc": na, "rem_att": ra, "rem_acc": da,
            "M": eng.M, "beta": float(beta), "nb": int(len(bonds))}
