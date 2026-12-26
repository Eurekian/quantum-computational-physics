# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Independent thermodynamic and sign checks for the report, outside the Markov chains."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from independent_ref import ref_build_operators, ref_chain_bonds
from src.dqmc import DQMCParams, weight_and_sign
from src.model import make_square_2d
from src.optional import _mpmath_det_signs


def sectors():
    """Diagonalize the mu=0 Hamiltonian in sectors of total number (both spins)."""
    ops = ref_build_operators(4,ref_chain_bonds(4))
    H = (ops['H_K'] + 4*ops['V0']).real
    q = ops['Nop'].diagonal().real
    assert np.max(np.abs((q[:,None]-q[None,:])*H)) < 1e-13
    levels = [np.linalg.eigvalsh(H[np.ix_(q==n,q==n)]) for n in range(9)]
    counts = [len(x) for x in levels]
    assert counts == [1,8,28,56,70,56,28,8,1]
    return np.concatenate(levels), np.repeat(np.arange(9),counts)


def thermal(basis,mu):
    levels, q = basis
    grand = levels - mu*q
    p = np.exp(-4*(grand-grand.min()))
    p /= p.sum()
    mean = q@p
    return dict(mu=mu,E=grand@p,n=mean/4,variance=((q-mean)**2)@p,
                p4=p[q==4].sum(),sectors=np.bincount(q,weights=p).tolist())


def square_check():
    lat = make_square_2d(4,4)
    modes = np.arange(4)*np.pi/2
    spectrum = -2*(np.cos(modes[:,None])+np.cos(modes))
    dev = np.max(abs(np.linalg.eigvalsh(lat.K)-np.sort(spectrum.ravel())))
    assert dev < 1e-12
    # Seed selected to give a negative example. Not a frequency estimate.
    s = np.random.default_rng(47).choice([-1,1],size=(32,16))
    signs = []
    for mu in (0.,.5):
        p = DQMCParams(lat,mu=mu)
        expected = _mpmath_det_signs(s,p.dtau,p.U,mu,lat.K,dps=50)
        got = weight_and_sign(p,s)['sign']
        assert got == expected['sign_product']
        signs.append(dict(mu=mu,double=got,**expected))
    assert [a['double'] for a in signs] == [1,-1]
    return dict(spectrum_error=dev,seed=47,signs=signs)


def check_step_results(step):
    """Gross-discrepancy guard, not a confidence interval or proof of convergence."""
    z = [v for g in ('main','attractive') for r in step[g]
         for v in r['residual_in_bin_se'].values() if v is not None]
    z += [r['residual_in_bin_se'] for r in step['trotter']]
    if any(not np.isfinite(v) or abs(v)>5 for v in z):
        raise ValueError('examine sampling or estimators: anomalous finite-step residual')
    return max(map(abs,z))


def step_and_pilot_checks(step):
    """Hold beta fixed for exact traces. Keep development data out of the final means."""
    from finite_step import trace_values
    from src.attractive import sample
    from src.model import make_chain
    ops = ref_build_operators(4, ref_chain_bonds(4))
    rows = []
    for row in (step['main'][0], step['main'][-1]):
        mu = row['mu']
        fine = trace_values(ops,4,mu,.0625)
        bias = {k:fine[k]-row['ED'][k] for k in 'End'}
        ratios = {}
        for k,b in bias.items():
            if not mu and k=='n':
                assert max(abs(b),abs(row['bias'][k])) < 1e-12
                continue
            ratios[k] = row['bias'][k]/b
            # Local diagnostic for these two known four-site cases.
            assert 3.8 < ratios[k] < 4.1
        rows.append(dict(mu=mu,dtau=.0625,bias=bias,halving_ratios=ratios))
    a = step['attractive'][1]
    assert a['mu']==.5
    p = DQMCParams(make_chain(4),U=-4.,mu=.5,seed=34001,n_therm=600,n_meas=2000,n_bins=20)
    control = sample(p,pilot=True)
    assert control['spawn_keys']==[[0],[1],[2],[3]] and control['sign_all_one']
    E = control['stats']['E']
    return dict(halving=rows, pilot=dict(mu=.5, seed=34001, spawn_keys=control['spawn_keys'],
                n_meas=2000, n_therm=600, n_bins=20, E=E['mean'], SE=E['err'],
                z=(E['mean']-a['finite']['E'])/E['err']))



def audit():
    def load(file):
        return json.loads((ROOT/file).read_text())
    main = load('results/main_results.json')
    step = load('logs/finite_step.json')
    bins = load('logs/attractive_bins.json')
    basis = sectors()
    rows = []
    for r in main['comparison_rows']:
        mu = r['mu']
        row = thermal(basis,mu)
        eps = 1e-5
        derivative = (thermal(basis,mu+eps)['n']-thermal(basis,mu-eps)['n'])/(2*eps)
        row.update(dn_dmu=derivative, slope_error=abs(derivative-row['variance']))
        assert row['slope_error'] < 1e-8  # beta/N = 1
        assert abs(row['n']-r['n_ed']) < 1e-10 and abs(row['E']-r['E_ed']) < 1e-10
        rw = main['reweight_diagnostics'][f'{mu:g}']
        row['naive_minus_corrected'] = {k:rw[k+'_naive']-rw[k+'_reweighted'] for k in 'End'}
        rows.append(row)
    dual = []
    for key in ('ED','finite'):
        a,b=(step[group][0][key] for group in ('main','attractive'))
        error = max(abs(a['E']-b['E']),abs(a['d']+b['d']-.5))
        assert error < 1e-10
        dual.append(dict(theory=key, E_plus=a['E'],E_minus=b['E'],d_plus=a['d'],
                         d_minus=b['d'],error=error))
    tr = step['trotter']
    scan = load('results/optional_trotter.json')['rows']
    extra = []
    for j in (0,1):
        c,f = scan[j:j+2]
        assert c['dtau']==2*f['dtau'] and c['seed']!=f['seed']
        expol = (4*tr[j+1]['E']-tr[j]['E'])/3
        mc = (4*f['E_timeavg']-c['E_timeavg'])/3
        se = np.hypot(4*f['E_timeavg_err'],c['E_timeavg_err'])/3
        extra.append(dict(fine_step=f['dtau'],exact=expol,bias=expol-c['E_ed'],mc=mc,se=se))
    # Averages use equal bins within each chain. Acyclic lag pairs never cross chains.
    old = load('logs/attractive_replay.json')
    comparison = []
    for a in old:
        for name in ('n','d'):
            b, = (s for s in bins if s['mu']==a['mu'] and s['observable']==name)
            comparison.append(dict(mu=a['mu'],name=name,old_lag=a['lag1_'+name],
                                   lag=b['lag1'],old_se=a['bin_se'][name],
                                   equal_se=b['first_250_per_chain']['err'],se=b['err']))
    return dict(max_abs_residual_se=check_step_results(step),fluctuations=rows,duality=dual,richardson=extra,
                sampler_comparison=comparison,square=square_check(),
                controls=step_and_pilot_checks(step))


if __name__=='__main__':
    path=ROOT/'logs/extensions.json'
    path.write_text(json.dumps(audit(),indent=2,allow_nan=False)+'\n')
    print('wrote',path)
