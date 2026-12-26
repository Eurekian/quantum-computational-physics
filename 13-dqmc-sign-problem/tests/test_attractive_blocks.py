# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Independent checks of the attractive kernel and cyclic estimators."""
from itertools import product

import numpy as np
import pytest
import independent_ref as ref
from src.attractive import (log_weights, measure, proposal_table, selection,
                            diagnostics, sample)
from src.dqmc import DQMCParams, prepare_context
from src.model import make_chain


def test_exact_balance_of_candidate_resampling():
    # Enumerate the whole 2-slice column of a dimer, keeping the other site fixed.
    # A small pool of three slots already includes repeated draws and self-loops.
    p = DQMCParams(make_chain(2), U=-4, beta=.25, mu=.5)
    ctx = prepare_context(p)
    strings = np.array(list(product((-1,1), repeat=2)))
    states = np.empty((4,2,2))
    states[:,:,0] = strings
    states[:,:,1] = [1,-1]
    w = np.array([ref.ref_weight(p.lat.K,p.U,p.mu,p.dtau,s)['w'] for s in states])
    assert np.max(np.abs(log_weights(ctx,states) - np.log(w))) < 1e-12
    pi = w / w.sum()
    prob, logq = proposal_table(2, ctx['lam'])
    q = np.array([np.mean(np.prod(np.where(x[:,None]>0,prob,1-prob),axis=0))
                  for x in strings])
    assert np.sum(q) == pytest.approx(1)
    assert np.allclose(np.exp(logq[np.sum(strings>0,axis=1)]), q)
    for corrected in (True,False):
        P = np.zeros((4,4))
        for i,j,k in product(range(4), repeat=3):
            ids = [i,j,k]
            probs = selection(ctx,states[ids],strings[ids],logq if corrected else np.zeros(3))
            np.add.at(P[i],ids,q[j]*q[k]*probs)
        flux = pi[:,None]*P
        err = np.max(abs(flux - flux.T))
        assert np.allclose(P.sum(axis=1),1)
        if corrected:
            assert err < 1e-13
        else:
            assert err > 1e-4


@pytest.mark.parametrize('mu',[0.,.5,.8])
def test_cyclic_estimators_vs_direct(mu):
    p = DQMCParams(make_chain(4), U=-4, mu=mu)
    ctx = prepare_context(p)
    ctx['K'] = p.lat.K
    rng = np.random.default_rng(12371)
    states = rng.choice([-1,1],size=(3,32,4))
    logs = log_weights(ctx,states)
    for j,s in enumerate(states):
        assert abs(logs[j]-np.log(ref.ref_weight(p.lat.K,p.U,mu,p.dtau,s)['w'])) < 1e-6
        ref_obs = []
        for l in range(32):
            G = ref.ref_green_slice(p.lat.K,p.U,mu,p.dtau,s,l,1)
            r = ref.ref_observables(G,G,4,p.lat.bonds,mu,p.t,p.U)
            ref_obs.append([r['E'],r['n'],r['d']])
        value = measure(ctx,s)
        assert np.max(abs(value[:3]-np.mean(ref_obs, axis=0))) < 1e-6
        assert value[3] == 1 and value[4] < 1e-8


def test_chain_budget_and_replay():
    p = DQMCParams(make_chain(4), U=-4, mu=.5, n_therm=8, n_meas=80)
    out = sample(p)
    assert out == sample(p)
    assert out['spawn_keys'] == [[4],[5],[6],[7]]
    assert out['short_block_length'] == 8
    for k,vals in out['traces'].items():
        x = np.array(vals)
        assert x.shape == (4,20)
        d = diagnostics(x)
        assert d['err'] == pytest.approx(np.std(x.reshape(20,4).mean(axis=1),ddof=1)/np.sqrt(20))

def test_exact_sum_over_all_dimer_fields():
    """No stochastic estimate: all 16 HS fields vs an independent many-body trace."""
    from scipy.linalg import expm
    p = DQMCParams(make_chain(2), U=-4, beta=.25, mu=.5)
    ctx = prepare_context(p)
    ctx["K"] = p.lat.K
    fields = np.array(list(product((-1,1), repeat=4))).reshape(-1,2,2)
    w = np.exp(log_weights(ctx,fields))
    obs = np.array([measure(ctx,s)[:3] for s in fields])
    ops = ref.ref_build_operators(2, [(0,1)])
    K = ops["H_K"] - p.mu*ops["Nop"]
    V = p.U * ops["V0"]
    T = expm(-p.dtau*K) @ expm(-p.dtau*V)
    rho = T @ T
    Z = np.trace(rho).real
    assert abs(w.sum()*(.5*np.exp(p.dtau*p.U/4))**4-Z) < 1e-11
    expected = [np.trace(O@rho).real/Z for O in (K+V,ops["Nop"]/2,ops["Dsum"]/2)]
    assert np.max(abs(np.average(obs,weights=w,axis=0)-expected)) < 1e-12
