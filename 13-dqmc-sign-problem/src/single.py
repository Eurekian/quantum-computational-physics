# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""One periodic chain with caller-specified parameters. Prints JSON to stdout."""
from __future__ import annotations
import argparse
import json
from .dqmc import DQMCParams, run_dqmc
from .ed import ed_thermo
from .model import make_chain
from .pipeline import _jsonable


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, kind in [('N',int), ('U',float), ('beta',float), ('dtau',float), ('mu',float)]:
        parser.add_argument('--'+name, type=kind, required=True)
    for name,kind,value in [('t',float,1.), ('warmup',int,600), ('measure',int,2000),
                            ('bins',int,20), ('seed',int,2026)]:
        parser.add_argument('--'+name, type=kind, default=value)
    parser.add_argument('--ed', action='store_true',
                        help='also run dense grand-canonical ED (small chains only, dimension 4**N)')
    a = parser.parse_args(argv)
    if a.bins < 2 or a.measure % a.bins:
        parser.error('use at least two equal-sized bins')
    lat = make_chain(a.N, t=a.t)
    params = DQMCParams(lat,t=a.t,U=a.U,beta=a.beta,dtau=a.dtau,mu=a.mu,
                        n_therm=a.warmup,n_meas=a.measure,n_bins=a.bins,seed=a.seed,
                        param_stamp=f'chain-N{a.N}-U{a.U}-beta{a.beta}-dtau{a.dtau}-mu{a.mu}')
    out = {}
    if a.ed:
        ref = ed_thermo(lat, a.U, a.beta, a.mu, a.t)
        out['ed'] = {k:ref[k] for k in ('E','n','d','dim')}
    # General single-site algorithm. The specific blocked experiment is in optional.py.
    out['dqmc'] = run_dqmc(params)
    return _jsonable(out)


if __name__ == '__main__':
    print(json.dumps(run(),ensure_ascii=False,allow_nan=False,indent=2))
