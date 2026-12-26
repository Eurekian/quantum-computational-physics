# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Production driver: runs all (system, beta, replica) points in parallel.

Usage:
    python3 src/run_production.py --job all      # full set (default)
    python3 src/run_production.py --job fast     # quick smoke set
    python3 src/run_production.py --job n32
Resume: a finished point is skipped if results/raw/<label>.json exists with the
same parameter hash (pass --force to rerun).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import bonds  # noqa: E402
import runner  # noqa: E402
import sse_ctypes  # noqa: E402

RAW = os.path.join(ROOT, "results", "raw")
os.makedirs(RAW, exist_ok=True)

# measurement counts per algorithm step
def nmeas_for(beta):
    if beta <= 0.5:
        return 100_000
    if beta <= 2.0:
        return 200_000
    return 400_000


T_GRID = [4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625]
BETA_GRID = [1.0 / T for T in T_GRID]          # 0.25 .. 16
BETA_HIGHT = [1.0 / 8.0, 1.0 / 20.0]           # high-T extra checks


def tasks(job):
    out = []
    if job in ("all", "fast", "one"):
        for N in (8, 10):
            betas = BETA_GRID + (BETA_HIGHT if N == 8 else [])
            for beta in betas:
                corr = beta in (1.0, 2.0, 4.0)
                out.append(dict(label=f"chain{N}_b{beta:g}", system="chain", N=N,
                                beta=beta, nmeas=30000 if job == "fast" else nmeas_for(beta),
                                replicas=1 if job == "fast" else 4,
                                want_corr=corr, corr_stride=2 if corr else 1))
    if job in ("all", "n32"):
        for beta in BETA_GRID:
            corr = beta in (2.0, 4.0, 8.0, 16.0)
            out.append(dict(label=f"chain32_b{beta:g}", system="chain", N=32,
                            beta=beta, nmeas=nmeas_for(beta), replicas=4,
                            want_corr=corr, corr_stride=10 if corr else 1))
    if job in ("all", "sq"):
        for L in (4,):
            for beta in (4.0, 6.0, 8.0, 10.0, 12.0):
                out.append(dict(label=f"sq{L}_b{beta:g}", system="square", L=L,
                                beta=beta, nmeas=200_000, replicas=2,
                                want_corr=False, corr_stride=1))
    if job in ("all", "xi"):
        for beta in (2.0, 4.0, 8.0, 16.0):
            out.append(dict(label=f"chain64_b{beta:g}", system="chain", N=64,
                            beta=beta, nmeas=100_000, replicas=2,
                            want_corr=True, corr_stride=5))
    if job in ("all", "sq8"):
        for beta in (8.0, 10.0, 12.0, 16.0, 20.0):
            out.append(dict(label=f"sq8_b{beta:g}", system="square", L=8,
                            beta=beta, nmeas=150_000, replicas=2,
                            want_corr=False, corr_stride=1))
    return out


def _lattice(t):
    if t["system"] == "chain":
        return t["N"], bonds.chain(t["N"])
    L = t["L"]
    return L * L, bonds.square(L)


SETTINGS = dict(nbin=20, nequi=2000, check_every=5000, max_equi=40000,
                M0=16, equil_stable=200)
SEED_SCHEME = "qmc-hw12-fixed-v1"


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def point_seed(t, rep):
    """Freeze the stream assignment independently of cache and source hashes."""
    h = hashlib.sha256(f"{SEED_SCHEME}|{t['label']}|{rep}".encode()).digest()
    return int.from_bytes(h[:8], "little")


def revision():
    h = hashlib.sha256()
    for name in ("sse_core.cpp", "sse_core.h", "sse_ctypes.py", "runner.py", "bonds.py"):
        h.update((Path(HERE) / name).read_bytes())
    return h.hexdigest()


def point_key(t, rep, rev):
    N, b = _lattice(t)
    params = dict(task={k: v for k, v in t.items() if k != "replicas"},
                  settings=SETTINGS, N=N, bonds=np.asarray(b).tolist(),
                  replica=rep, seed=point_seed(t, rep), revision=rev)
    return hashlib.sha256(canonical(params).encode()).hexdigest()


def validate(path, npy, t, rep, key):
    d = json.loads(Path(path).read_text())
    N, b = _lattice(t)
    bins = np.asarray(d["bins"])
    series = np.load(npy, allow_pickle=False)
    if (d["params_hash"] != key or d["seed"] != point_seed(t, rep)
            or (d["label"], d["replica"], d["N"], d["nb"], d["beta"], d["nmeas"])
            != (t["label"], rep, N, len(b), t["beta"], t["nmeas"])
            or d["series_file"] != Path(npy).name
            or d["err"] or d["check_failures"]
            or series.shape != (t["nmeas"],) or series.dtype != np.int32
            or not 0 <= series.min() <= series.max() <= d["peak_n"]
                      <= d["headroom_limit"] == 7 * d["M_final"] // 8
            or bins.shape != (SETTINGS["nbin"], 5 + N)
            or not np.isfinite(bins).all()
            or not np.all(bins[:, 4] == t["nmeas"] // SETTINGS["nbin"])
            or (t["want_corr"] and not np.all(bins[:, 3] > 0))
            or hashlib.sha256(Path(npy).read_bytes()).hexdigest() != d["series_sha256"]):
        raise ValueError(f"invalid raw artifact: {path}")
    return d


def point_paths(t, rep):
    stem = Path(RAW) / f"{t['label']}_r{rep}"
    return stem.with_suffix(stem.suffix + '.json'), stem.parent / (stem.name + '_series.npy')


def run_one(args):
    t, rep, rev, force = args
    key = point_key(t, rep, rev)
    path, npy = point_paths(t, rep)
    if not force:
        try:
            validate(path, npy, t, rep, key)
            return str(path), None
        except (OSError, ValueError, EOFError, KeyError, TypeError):
            pass
    # A JSON file is the commit marker. Invalidate before replacing either file.
    path.unlink(missing_ok=True)
    npy.unlink(missing_ok=True)
    N, b = _lattice(t)
    t0 = time.perf_counter()
    r = runner.run_point(N, b, t['beta'], nmeas=t['nmeas'], seed=point_seed(t, rep),
                         want_corr=t['want_corr'], corr_stride=t['corr_stride'], **SETTINGS)
    series, hist_n, hist_M = (r.pop(k) for k in ('series', 'hist_n', 'hist_M'))
    timing = {k: r.pop(k) for k in ('equi_time_s', 'meas_time_s')}
    step = max(1, len(hist_n) // 4000)
    ntmp, jtmp = (p.with_name(p.name + '.tmp') for p in (npy, path))
    try:
        with ntmp.open('wb') as f:
            np.save(f, series.astype(np.int32), allow_pickle=False)
        r.update(label=t['label'], system=t['system'], L=t.get('L'), replica=rep,
                 params_hash=key, bins=r['bins'].tolist(), hist_step=step,
                 hist_n=hist_n[::step].tolist(), hist_M=hist_M[::step].tolist(),
                 series_file=npy.name, series_sha256=hashlib.sha256(ntmp.read_bytes()).hexdigest())
        jtmp.write_text(canonical(r) + '\n')
        os.replace(ntmp, npy)
        validate(jtmp, npy, t, rep, key)
        os.replace(jtmp, path)
    finally:
        ntmp.unlink(missing_ok=True)
        jtmp.unlink(missing_ok=True)
        if not path.exists():
            npy.unlink(missing_ok=True)
    timing.update(total_s=time.perf_counter() - t0)
    return str(path), timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="all", choices=("all", "fast", "one", "n32", "sq", "xi", "sq8"))
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ts = tasks(a.job)
    rev = revision()
    jobs = [(t, rep, rev, a.force) for t in ts for rep in range(t["replicas"])]
    sse_ctypes.build()
    print(f"{len(jobs)} replicas, {a.procs} procs, revision {rev}")
    t0 = time.perf_counter()
    timings = {}
    with Pool(a.procs) as pool:
        for done, (path, timing) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            name = os.path.basename(path)
            timings[name] = timing
            print(f"[{done}/{len(jobs)}] {'skip' if timing is None else 'done'} {name}", flush=True)
    wall = time.perf_counter() - t0
    target = Path(ROOT) / 'results' / 'timing'
    target.mkdir(exist_ok=True)
    (target / f'{a.job}.json').write_text(canonical(dict(wall_s=wall, procs=a.procs, replicas=timings)) + '\n')
    print(f"wall {wall:.3f}s")


if __name__ == '__main__':
    main()
