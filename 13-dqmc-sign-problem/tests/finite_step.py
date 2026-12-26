# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Independent 4-site Fock traces at finite step. Run python3 tests/finite_step.py."""
from pathlib import Path
import json
import math

import numpy as np
from scipy.linalg import expm

from independent_ref import ref_build_operators, ref_chain_bonds

ROOT = Path(__file__).resolve().parents[1]


def trace_values(ops, u, mu, h, beta=4.):
    """Compute Tr[O T^L]/Tr[T^L] at the same boundary as G_0, without HS."""
    n = ops["Nop"].real
    k = ops["H_K"].real - mu * n
    v = u * ops["V0"].real
    H = k + v
    if h:
        L = round(beta / h)
        assert np.isclose(L * h, beta)
        T = expm(-h * k) * np.exp(-h * v.diagonal())[None, :]
        rho = np.linalg.matrix_power(T, L)
    else:
        rho = expm(-beta * H)
    rho /= np.trace(rho)
    return {name: float(np.sum(op.T * rho)) for name, op in
            (("E", H), ("n", n / 4), ("d", ops["Dsum"].real / 4))}


def audit():
    def load(name):
        return json.loads((ROOT / 'results' / name).read_text())
    main = load('main_results.json')
    attr = load('optional_attractive.json')
    scan = load('optional_trotter.json')
    ops = ref_build_operators(4, ref_chain_bonds(4))
    out = dict(main=[], attractive=[], trotter=[], beta=4, N=4, t=1)
    for case, u, rows in [('main', 4, main['comparison_rows']), ('attractive', -4, attr['rows'])]:
        for row in rows:
            mu = row["mu"]
            ref = trace_values(ops, u, mu, 0)
            step = trace_values(ops, u, mu, .125)
            se = {}
            for key in ref:
                assert abs(ref[key] - row[key+'_ed']) < 1e-10
                x = row[key+'_dqmc' if u > 0 else key]
                # Half filling in the spin channel has no sampling variance in n.
                se[key] = None if u > 0 and key == 'n' and not mu else (x-step[key])/row[key+'_err']
            out[case].append(dict(mu=mu, U=u, dtau=.125, ED=ref, finite=step,
                                  bias={k: step[k]-ref[k] for k in ref}, residual_in_bin_se=se))
    ref = out['main'][0]['ED']['E']
    for row in scan["rows"]:
        h = row['dtau']
        energy = trace_values(ops, 4., 0., h)['E']
        diff = energy-ref
        out['trotter'].append(dict(dtau=h, E=energy, difference=diff,
             residual_in_bin_se=(row['E_timeavg']-energy)/row['E_timeavg_err']))
    for a,b in zip(out['trotter'], out['trotter'][1:]):
        a['p'] = math.log2(abs(a['difference']/b['difference']))
    return out


if __name__ == '__main__':
    path = ROOT / 'logs' / 'finite_step.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(audit(), indent=2, allow_nan=False)+'\n')
    print('wrote', path)
