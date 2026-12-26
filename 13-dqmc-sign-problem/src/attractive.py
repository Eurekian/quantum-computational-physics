# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Density-channel DQMC with conditional resampling of time blocks.

No ED or finite-step averages enter the kernel. One sweep visits each site
once for the entire column and once for each of its four cyclic quarters.
"""
from __future__ import annotations
import numpy as np
from .dqmc import DQMCParams, prepare_context
from .model import hopping_matrix


def proposal_table(length, lam):
    """Three equally likely tilts: empty, singly occupied, doubly occupied."""
    tilt = lam * np.arange(-1., 2.)
    p = (1 + np.tanh(tilt)) / 2
    k = np.arange(length + 1)[:, None]
    log_q = np.log(np.mean(p**k * (1-p)**(length-k), axis=1))
    return p, log_q  # probability of the ordered string, no binomial factor


def _product(B):
    """Balanced latest-left product for each batch member."""
    while B.shape[1] > 1:
        if B.shape[1] % 2:
            B = np.concatenate((B[:, 1::2] @ B[:, :-1:2], B[:, -1:]), axis=1)
        else:
            B = B[:, 1::2] @ B[:, ::2]
    return B[:, 0]


def split_matrix(P, Q):
    """Schur complement I+PQ, without explicitly multiplying the two halves."""
    n = P.shape[-1]
    out = np.empty((*P.shape[:-2], 2*n, 2*n))
    out[..., :n, :n] = out[..., n:, n:] = np.eye(n)
    out[..., :n, n:] = P
    out[..., n:, :n] = -Q
    return out


def log_weights(ctx, states):
    """Full attractive weights for a batch of candidates including the old one."""
    L = ctx["L"]
    B = ctx["A"] * np.exp(ctx["lam"] * states[:, :, None, :])
    P, Q = _product(B[:, L//2:]), _product(B[:, :L//2])
    _, logdet = np.linalg.slogdet(split_matrix(P, Q))
    return 2*logdet - ctx["lam"]*states.sum(axis=(1, 2))


def selection(ctx, states, strings, log_q):
    """Normalize w/q over labeled candidates. Repeated strings keep multiplicity."""
    counts = np.count_nonzero(strings > 0, axis=1)
    score = log_weights(ctx, states) - log_q[counts]
    if not np.isfinite(score.max()):
        raise FloatingPointError("invalid candidate pool")
    weights = np.exp(score - score.max())
    return weights / weights.sum()


def resample(ctx, s, rng, site, times, size, table):
    p, log_q = table
    tilt = rng.integers(3, size=size-1)
    draws = rng.random((size-1, len(times))) < p[tilt, None]
    states = np.repeat(s[None], size, axis=0)
    states[1:, times, site] = 2*draws - 1
    strings = states[:, times, site]
    prob = selection(ctx, states, strings, log_q)
    j = min(int(np.searchsorted(prob.cumsum(), rng.random(), side="right")), size-1)
    changed = not np.array_equal(strings[0], strings[j])
    s[times, site] = strings[j]
    return int(changed)


def measure(ctx, s):
    """Average all cyclic origins of one completed sweep, not independent draws."""
    L, N = s.shape
    B = ctx["A"] * np.exp(ctx["lam"] * s[:, None, :])
    # H[l] propagates from l through l+L/2-1; use binary doubling.
    H, length = B, 1
    while length < L//2:
        H = np.roll(H, -length, axis=0) @ H
        length *= 2
    D = split_matrix(np.roll(H, -L//2, axis=0), H)
    sign, logdet = np.linalg.slogdet(D[0])
    if not np.isfinite(logdet) or sign == 0:
        raise FloatingPointError("zero or invalid sampled determinant")
    G = np.eye(N) - np.linalg.inv(D)[:, :N, :N]
    n = 2*np.diagonal(G, axis1=1, axis2=2).mean(axis=1)
    d = (np.diagonal(G, axis1=1, axis2=2)**2).mean(axis=1)
    K = 2*np.einsum("ij,lji->l", ctx["K"], G)
    E = K + ctx["U"]*N*(d - n/2 + .25) - ctx["mu"]*N*n
    return np.array([E.mean(), n.mean(), d.mean(), sign*sign, np.ptp(n)])


def diagnostics(x, n_bins=20):
    """Equal-length chains. Blocks and lagged pairs never cross chain boundaries."""
    m, length = x.shape
    if n_bins % m or length % (n_bins//m) or length % 2:
        raise ValueError("need equal bins and even chain lengths")
    blocks = x.reshape(m, n_bins//m, -1).mean(axis=2)
    z = x.reshape(2*m, length//2)
    W = z.var(axis=1, ddof=1).mean()
    B_over_n = z.mean(axis=1).var(ddof=1)
    rhat = np.sqrt((1-1/z.shape[1]) + B_over_n/W)
    centered = x - x.mean(axis=1, keepdims=True)
    var = np.sum(centered**2)
    acf = np.array([(centered[:, :length-j]*centered[:, j:]).sum()/var
                    for j in range(min(length, 102))])
    # Initial positive sequence of adjacent autocorrelation pairs.
    pairs = acf[::2] + acf[1::2]
    positive = np.minimum.accumulate(pairs)
    ineff = max(1., 2*positive[positive>0].sum()-1.)
    se = {str(b):float(x.reshape(-1,b).mean(axis=1).std(ddof=1)/np.sqrt(x.size//b))
          for b in (1,10,25,50,100,250) if length % b == 0}
    return dict(mean=float(x.mean()), err=float(blocks.std(ddof=1)/np.sqrt(n_bins)),
                chain_means=x.mean(axis=1).tolist(), bin_means=blocks.tolist(),
                lag1=float(np.corrcoef(x[:,:-1].ravel(), x[:,1:].ravel())[0,1]),
                split_rhat=float(rhat), ess=float(x.size/ineff),
                se_by_block_size=se, acf=acf[:31].tolist())


def sample(params: DQMCParams, *, pilot=False):
    """Aggregate budgets over four independent child RNG streams."""
    L, N = params.L, params.lat.N
    if params.U >= 0 or L != 32 or N != 4:
        raise ValueError("this block schedule is for U<0, N=4, L=32")
    if params.n_therm % 4 or params.n_meas % 4 or params.n_meas % params.n_bins:
        raise ValueError("four equal chains required")
    ctx = prepare_context(params)
    ctx["K"] = hopping_matrix(N, params.lat.bonds, params.t)
    # The pilot (two halves) and production (four quarters) use disjoint streams.
    short = 16 if pilot else 8
    children = np.random.SeedSequence(params.seed).spawn(8)
    streams = children[:4] if pilot else children[4:]
    tables = {l:proposal_table(l,ctx["lam"]) for l in (L,short)}
    warm, count = params.n_therm//4, params.n_meas//4
    measurements = np.empty((4,count,5))
    changes = np.zeros(2, int)
    times = np.arange(L)
    for c, child in enumerate(streams):
        rng = np.random.default_rng(child)
        s = (np.full((L,N),2*c-1) if c < 2 else 2*rng.integers(2,size=(L,N))-1)
        for sweep in range(warm+count):
            offset = rng.integers(L)
            segments = ((times+offset)%L).reshape(-1,short)
            for i in rng.permutation(N):
                changes[0] += resample(ctx,s,rng,i,times,16,tables[L])
                for segment in segments:
                    changes[1] += resample(ctx,s,rng,i,segment,short//2,tables[short])
            if sweep >= warm:
                measurements[c,sweep-warm] = measure(ctx,s)
    stats = {k:diagnostics(measurements[:,:,j],params.n_bins) for j,k in enumerate(('E','n','d'))}
    sign_bins = measurements[:,:,3].reshape(params.n_bins,-1).mean(axis=1)
    return dict(stats=stats, spawn_keys=[list(child.spawn_key) for child in streams],
                short_block_length=short, sign_all_one=bool(np.all(measurements[:,:,3]==1)),
                sign_mean=float(measurements[:,:,3].mean()), sign_err=float(sign_bins.std(ddof=1)/np.sqrt(params.n_bins)),
                max_cyclic_density_spread=float(measurements[:,:,4].max()),
                change_rates=(changes/((params.n_meas+params.n_therm)*N*np.array([1,L//short]))).tolist(),
                traces={k:measurements[:,:,j].tolist() for j,k in enumerate(('E','n','d'))})

