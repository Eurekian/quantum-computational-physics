# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Forensics only: replay the archived single-flip runs, without changing results."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.attractive import measure, log_weights
from src.dqmc import (DQMCParams, prepare_context, weight_from_context,
                      sweep_full_recompute, green_from_M, observable_from_G)
from src.model import make_chain


def check_worst(p,s,idx,old_log,old_n):
    """50-digit direct product at the largest observed log-weight discrepancy."""
    import mpmath as mp
    ctx = prepare_context(p)
    ctx["K"] = p.lat.K
    with mp.workdps(50):
        h = mp.mpf(str(p.dtau))
        lam = mp.acosh(mp.exp(h*abs(p.U)/2))
        A = mp.expm(-h*(mp.matrix(p.lat.K.tolist())-mp.mpf(str(p.mu))*mp.eye(4)))
        M = mp.eye(4)
        for row in s:
            M = A*mp.diag([mp.exp(lam*int(x)) for x in row])*M
        D = mp.eye(4)+M
        exact_log = float(2*mp.log(abs(mp.det(D)))-lam*int(s.sum()))
        G = mp.eye(4)-D**-1
        exact_n = float(sum(G[i,i] for i in range(4))/2)
    a = abs(log_weights(ctx,s[None])[0]-exact_log)
    b = abs(measure(ctx,s)[1]-exact_n)
    assert a < 1e-7 and b < 1e-7
    return dict(measurement=idx,old_log_error=abs(old_log-exact_log),split_log_error=a,
                old_n_error=abs(old_n-exact_n),split_n_error=b)


def replay(mu,seed):
    p = DQMCParams(make_chain(4), U=-4., mu=mu, seed=seed,
                   n_therm=400, n_meas=1000)
    ctx = prepare_context(p)
    ctx["K"] = p.lat.K
    rng = np.random.default_rng(p.seed)
    s = rng.integers(2, size=(p.L,4)).astype(float)*2-1
    cached = weight_from_context(ctx,s)
    trace = []
    worst = -1
    accepted = 0
    keys = ['E','n','d']
    for i in range(p.n_therm+p.n_meas):
        cached, n = sweep_full_recompute(s,cached,ctx,rng)
        accepted += n
        if i < p.n_therm:
            continue
        G = green_from_M(cached["M_up"])
        o = observable_from_G(G,G,p.lat,p.mu,p.t,p.U)
        cyc = measure(ctx,s)
        trace.append([*(o[k] for k in keys), *cyc[:3], s.mean(),
                      log_weights(ctx,s[None])[0]-cached["logabs"]])
        if abs(trace[-1][-1]) > worst:
            worst = abs(trace[-1][-1])
            inputs = s.copy(),len(trace),cached["logabs"],o["n"]
    data = np.array(trace)
    # Rebuild the single-site control directly from its schedule, without archived data.
    acceptance = accepted/((p.n_therm+p.n_meas)*p.L*4)
    errors = {k:float(data[:,j].reshape(20,50).mean(axis=1).std(ddof=1)/np.sqrt(20))
              for j,k in enumerate(keys)}
    field = data[:,6]
    n = data[:,1]
    return dict(mu=p.mu,seed=p.seed,acceptance=acceptance,
                n_therm=p.n_therm, n_meas=p.n_meas, n_bins=20, bin_se=errors,
                lag1_d=np.corrcoef(data[1:,2],data[:-1,2])[0,1],
                worst_log_weight_vs_50_digits=check_worst(p,*inputs),
                corr_field_density=np.corrcoef(field,n)[0,1],
                lag1_field=np.corrcoef(field[1:],field[:-1])[0,1],
                lag1_n=np.corrcoef(n[1:],n[:-1])[0,1],
                lag1_n_cyclic=np.corrcoef(data[1:,4],data[:-1,4])[0,1],
                max_abs_log_weight_change=np.max(np.abs(data[:,7])),
                max_abs_density_change=np.max(np.abs(n-data[:,4])),
                slice0={k:data[:,j].mean() for j,k in enumerate(keys)},
                cyclic={k:data[:,j+3].mean() for j,k in enumerate(keys)})


if __name__ == '__main__':
    out = [replay(mu,seed) for mu,seed in [(0.5,34001),(0.8,34002)]]
    (ROOT/'logs').mkdir(exist_ok=True)
    (ROOT/'logs/attractive_replay.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
