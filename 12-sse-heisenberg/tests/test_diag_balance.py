# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Check C5: measured insertion/removal acceptance rates vs the 3.1(a) formulas."""
import numpy as np
import pytest

import bonds
import sse_ctypes as sc


def _probe(beta, M, nsweeps=60000, seed=7, N=8):
    eng = sc.SSEEngine(N, bonds.chain(N), beta, M0=M, seed=seed)
    eng.set_adjust(False)                      # pin M so both branches are visible
    for _ in range(300):
        eng.sweep()
    eng.probe_on()
    for _ in range(nsweeps):
        eng.sweep()
    ia, na, ra, da = eng.probe_get()
    eng.probe_off()
    return dict(ins_att=ia, ins_acc=na, rem_att=ra, rem_acc=da, M=M, beta=beta, nb=N)


def _compare(att, acc, pred, min_att=80):
    """|rate - pred| < 4 sigma + 0.03 for every well-sampled bin."""
    checked = 0
    for n in range(len(att)):
        if att[n] < min_att:
            continue
        rate = acc[n] / att[n]
        p = pred(n)
        sig = np.sqrt(max(rate * (1 - rate), 1e-12) / att[n])
        assert abs(rate - p) < 4 * sig + 0.03, (n, rate, p, sig, att[n])
        checked += 1
    assert checked >= 2, "not enough populated n-bins"


def test_removal_rate_formula():
    """beta*Nb large enough that 2(M-n+1)/(beta Nb) < 1 is reachable."""
    d = _probe(beta=2.0, M=6)
    M, nb, beta = d["M"], d["nb"], d["beta"]
    _compare(d["rem_att"], d["rem_acc"], lambda n: min(1.0, 2.0 * (M - n + 1) / (beta * nb)))
    assert d["rem_att"][M] > 200
    assert 0 < d["rem_acc"][M] < d["rem_att"][M]
    # the rejected branch must actually be populated
    assert any(d["rem_att"][n] > 200 and 2.0 * (M - n + 1) / (beta * nb) < 1.0
               for n in range(M + 1))


def test_insertion_rate_formula():
    """beta small so beta*Nb/(2(M-n)) < 1 over most of the accessible n range."""
    d = _probe(beta=0.1, M=8)
    M, nb, beta = d["M"], d["nb"], d["beta"]
    _compare(d["ins_att"], d["ins_acc"], lambda n: min(1.0, beta * nb / (2.0 * (M - n))))
    assert any(d["ins_att"][n] > 200 and beta * nb / (2.0 * (M - n)) < 1.0
               for n in range(M))


def test_insertion_depends_on_Nb():
    """At fixed beta, M and n=0, doubling Nb doubles conditional acceptance."""
    rates = []
    for N in (8, 16):
        d = _probe(beta=0.1, M=8, N=N)
        att, acc = d["ins_att"][0], d["ins_acc"][0]
        assert att > 500
        p = 0.1 * N / 16
        assert abs(acc / att - p) < 4 * np.sqrt(p * (1 - p) / att)
        rates.append(acc / att)
    assert rates[1] > rates[0]
