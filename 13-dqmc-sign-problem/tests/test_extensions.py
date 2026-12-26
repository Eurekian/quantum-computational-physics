# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Unusual parameters and falsifiable checks for the additional results."""
import numpy as np
import pytest
from extensions import sectors, thermal, square_check, check_step_results
from src.single import run
from src.model import make_chain
from src.dqmc import DQMCParams
from src.checks import check_u0_dqmc
from src.optional import fast_update_formula


def test_free_six_site_input():
    args = '--N 6 --U 0 --beta 1.5 --dtau 0.25 --mu -0.3 --t 0.7 --warmup 2 --measure 20 --bins 4'
    got = run(args.split())['dqmc']
    assert got['L']==6 and got['N']==6 and got['seed']==2026
    eps = -.7*2*np.cos(2*np.pi*np.arange(6)/6)+.3
    occ = 1/(1+np.exp(1.5*eps))
    assert abs(got['dqmc']['E']['mean'] - 2*eps@occ) < 1e-10
    assert abs(got['dqmc']['n']['mean'] - 2*occ.mean()) < 1e-10
    p = DQMCParams(make_chain(6),t=.7,U=0,beta=1.5,dtau=.25,mu=-.3,n_therm=2,n_meas=20,n_bins=4)
    assert not check_u0_dqmc(p,mutant='missing_mu_in_energy')['passed']


def test_nonstandard_interaction_and_ed():
    args = '--N 2 --U 2.7 --beta 0.8 --dtau 0.2 --mu 0.35 --ed --warmup 2 --measure 12 --bins 3'
    out = run(args.split())
    assert out['ed']['dim']==16
    assert out['dqmc']['L']==4 and out['dqmc']['U']==2.7
    assert out['dqmc']['n_bins']==3 and out['dqmc']['mu']==.35
    from independent_ref import ref_ed_thermo
    ref = ref_ed_thermo(2,2.7,.35,[(0,1)],.8)
    assert max(abs(out['ed'][k]-ref[k]) for k in ('E','n','d')) < 1e-11


def test_sector_probabilities_and_wrong_ensemble():
    basis = sectors()
    a,b = thermal(basis,0),thermal(basis,1.2)
    assert np.allclose(a['sectors'],a['sectors'][::-1],atol=1e-13,rtol=0)
    assert abs(a['n']-1)<1e-12 and a['variance']>0
    assert abs(b['n']-1)>.1  # canonical four-particle projection would give 1
    assert abs(b['n']+thermal(basis,-1.2)['n']-2)<1e-12


def test_2d_sign_cannot_be_forced_positive():
    v = square_check()
    assert [s['sign_product'] for s in v['signs']] == [1,-1]
    assert abs(v['signs'][1]['double']) != v['signs'][1]['sign_product']


def test_step_check_rejects_spurious_agreement():
    good = {'main':[{'residual_in_bin_se':{'E':1.0,'n':None}}],
            'attractive':[], 'trotter':[{'residual_in_bin_se':0.1}]}
    check_step_results(good)
    good['trotter'][0]['residual_in_bin_se'] = 9.
    with pytest.raises(ValueError):
        check_step_results(good)


def test_wrong_rank_one_sign_is_detected():
    C = np.array([[1.5,.4],[.2,.7]])
    I = np.eye(2)
    G = I - np.linalg.inv(I+C)
    updated,_ = fast_update_formula(G,0,.5)
    direct = I - np.linalg.inv(I+C@np.diag([1.5,1.]))
    assert np.max(abs(updated-direct)) < 1e-13
    assert np.max(abs(2*G-updated-direct)) > .01
