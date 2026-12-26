# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Audit recorded sweeps without rerunning a Markov chain or pooling chain edges."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.attractive import diagnostics


def audit():
    records = []
    rows = json.loads((ROOT/'results/optional_attractive.json').read_text())['rows']
    finite = json.loads((ROOT/'logs/finite_step.json').read_text())['attractive']
    for row, check in zip(rows,finite,strict=True):
        assert row['mu'] == check['mu'] and row['sign_all_one']
        assert (row['n_therm'],row['n_meas'],row['n_bins']) == (600,2000,20)
        assert row['spawn_keys'] == [[4],[5],[6],[7]]
        for k in ('E','n','d'):
            x = np.array(row['traces'][k])
            assert x.shape == (4,500) and np.isfinite(x).all()
            d = diagnostics(x)
            assert d == row['stats'][k]
            bins = np.array([t.mean() for chain in x for t in np.split(chain,5)])
            assert abs(bins.mean()-row[k]) < 1e-12
            assert abs(bins.std(ddof=1)/np.sqrt(20)-row[k+'_err']) < 1e-12
            assert abs(d['se_by_block_size']['100']-row[k+'_err']) < 1e-12
            target = check['finite'][k]
            z = (row[k]-target)/row[k+'_err']
            assert abs(z-check['residual_in_bin_se'][k]) < 1e-10
            # Same count and bin width as the historical 1000-measurement run.
            early = diagnostics(x[:,:250])
            records.append(dict(mu=row['mu'],seed=row['seed'],observable=k,
                                finite=target,z=z,first_250_per_chain={
                                    a:early[a] for a in ('mean','lag1','err')},**d))
    (ROOT/'logs/attractive_bins.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    audit()
