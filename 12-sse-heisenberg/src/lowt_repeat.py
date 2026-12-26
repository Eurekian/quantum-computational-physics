# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Targeted, separate same-kernel Monte Carlo repeat; no production writes."""
import hashlib
import json
from pathlib import Path

import numpy as np

from sse_ctypes import SSEEngine

ROOT = Path(__file__).resolve().parents[1]
N, BETA, M = 32, 16.0, 1024
REPLICAS, EQUIL, MEASURE = 4, 10000, 400000
SIZES = (1000, 5000, 20000, 50000)
NAMESPACE = "qmc-hw12-lowt-fixed-M-repeat-v1"


def main():
    # Fixed before looking at repeat results; no seed retries or point selection.
    seeds = [int.from_bytes(hashlib.sha256(f"{NAMESPACE}|{r}".encode()).digest()[:8], "little")
             for r in range(REPLICAS)]
    prod = [json.loads(p.read_text()) for p in sorted((ROOT / "results/raw").glob("chain32_b16_r*.json"))]
    assert len(prod) == REPLICAS and set(seeds).isdisjoint(d["seed"] for d in prod)
    assert M > max(d["M_final"] for d in prod)
    ref = json.loads((ROOT / "results/tables/summary.json").read_text())["chain32_b16"]
    ring = [(i, (i+1) % N) for i in range(N)]
    peak, series = [], []
    for seed in seeds:
        eng = SSEEngine(N, ring, BETA, M0=M, seed=seed)
        eng.set_adjust(False)
        eng.reset_meas(MEASURE // SIZES[0], MEASURE)
        max_n = 0
        for k in range(EQUIL + MEASURE):
            eng.sweep()
            max_n = max(max_n, eng.sweep_peak)
            if k % 5000 == 0 or k in (EQUIL-1, EQUIL+MEASURE-1):
                rc, msg = eng.check()
                if eng.M != M or eng.err or rc or max_n > 7*M//8:
                    raise RuntimeError(f"fixed-M diagnostic failed: {seed=}, {k=}, {max_n=}, {msg}")
            if k >= EQUIL:
                eng.measure_thermo()
        peak.append(max_n)
        series.append(eng.series())
    arr = np.asarray(series, dtype=np.int32)
    out = ROOT / "results/diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "chain32_b16_fixedM_series.npy", arr, allow_pickle=False)

    rows = []
    for length in SIZES:
        assert MEASURE % length == 0  # never form a block across replicas
        blocks = arr.reshape(-1, length).astype(float)
        x, y = blocks.mean(axis=1), (blocks**2).mean(axis=1)
        k = len(x)
        m1, m2 = x.mean(), y.mean()
        left_x, left_y = (x.sum()-x)/(k-1), (y.sum()-y)/(k-1)
        cv = (m2-m1*m1-m1)/N
        se = np.sqrt(k-1) * np.std((left_y-left_x**2-left_x)/N)
        energy = 0.25-m1/(BETA*N)
        ese = x.std(ddof=1)/np.sqrt(k)/(BETA*N)
        rows.append(dict(block_sweeps=length, blocks=k, cv=cv, cv_se=se,
                         z_vs_production=(cv-ref["cv"])/np.hypot(se, ref["cv_err"]),
                         energy_per_site=energy, energy_se=ese,
                         energy_z_vs_production=(energy-ref["E"]/N)/np.hypot(ese, ref["E_err"]/N)))
    record = dict(N=N, beta=BETA, M=M, seed_namespace=NAMESPACE, seeds=seeds,
                  equilibration_per_replica=EQUIL, measurements_per_replica=MEASURE,
                  peak_n=peak, max_peak_fraction=max(peak)/M,
                  production_cv=ref["cv"], production_cv_se=ref["cv_err"],
                  production_energy_per_site=ref["E"]/N, production_energy_se=ref["E_err"]/N,
                  block_sensitivity=rows)
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (out / "chain32_b16_fixedM.json").write_text(text)
    r = next(row for row in rows if row["block_sweeps"] == 20000)
    errors = [row["cv_se"] for row in rows]
    (out / "chain32_b16_fixedM.tex").write_text(
        rf"诊断复测：固定 $M={M}$（生产最大为 {max(d['M_final'] for d in prod)}），"
        rf"4 个新随机流各平衡 $10^4$ 步、测量 $4\times10^5$ 步；峰值 $n/M={max(peak)/M:.3f}$。"
        rf"比热为 ${r['cv']:.5f}\pm{r['cv_se']:.5f}$（每箱 20000 步），"
        rf"比生产高 ${r['z_vs_production']:.2f}$ 个合并标准误。箱长 $10^3$、5000、20000、50000 步，"
        rf"标准误为 ${min(errors):.4f}$ 至 ${max(errors):.4f}$。"
        r"这只是同内核的独立随机流诊断；不替换生产，也不能由此分辨截断与随机波动。" + "\n",
        encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
