# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Self-calibration of the independent test reference implementation on analytic answers."""
import math
import numpy as np

import independent_ref as ref


def test_ref_hs_identity_analytic():
    a = 0.5
    lam = math.acosh(math.exp(0.5 * a))
    nup = np.array([0.0, 1.0, 0.0, 1.0])
    ndn = np.array([0.0, 0.0, 1.0, 1.0])
    lhs = np.exp(-a * (nup - 0.5) * (ndn - 0.5))
    rhs = np.zeros(4)
    for s in (1, -1):
        rhs += 0.5 * math.exp(-a / 4) * np.exp(lam * s * (nup - ndn))
    assert np.max(np.abs(lhs - rhs)) < 1e-15


def test_ref_dimer_ground_energy_analytic():
    # single bond dimer, U=4, t=1
    e = ref.ref_ground_energy(2, 4.0, 0.0, [(0, 1)], t=1.0)
    ref_e = -math.sqrt(16.0 / 4.0 + 4.0)
    assert abs(e - ref_e) < 1e-10, (e, ref_e)
    # trap: double-counted bond would give -sqrt(4+16)
    assert abs(e - (-math.sqrt(20.0))) > 1.0


def test_ref_free_fermion_thermal_analytic():
    N = 4
    beta = 4.0
    mu = 0.0
    t = 1.0
    e_formula = 0.0
    for k in range(N):
        eps = -2 * t * math.cos(2 * math.pi * k / N) - mu
        nf = 1.0 / (math.exp(beta * eps) + 1.0)
        e_formula += 2 * eps * nf
    assert abs(e_formula - (-3.997317198956268)) < 1e-12
    res = ref.ref_ed_thermo(N, 0.0, mu, ref.ref_chain_bonds(N), beta, t)
    assert abs(res["E"] - e_formula) < 1e-9, (res["E"], e_formula)
    assert abs(res["n"] - 1.0) < 1e-12
    assert res["herm_err"] < 1e-12
    print("independent ref free fermion E=", res["E"])


def test_ref_single_site_hubbard_analytic():
    # N=1, U=4, beta=4, mu=0: energies +1 (n=0,2; 4 states? n=0 one, n=2 one -> 2 states)
    # n=1 (two states) energy -1; Z = 2 e^{-beta} + 2 e^{+beta}
    N, U, beta, mu = 1, 4.0, 4.0, 0.0
    bonds = []
    H, _ = ref.ref_hubbard_hamiltonian(N, U, mu, bonds, t=1.0)
    assert H.shape == (4, 4)
    ev = np.linalg.eigvalsh(H)
    ref_ev = np.array([-1.0, -1.0, 1.0, 1.0])
    assert np.allclose(ev, ref_ev, atol=1e-12)
    e_ref = (-2 * math.exp(beta) + 2 * math.exp(-beta)) / (
        2 * math.exp(beta) + 2 * math.exp(-beta)
    )
    res = ref.ref_ed_thermo(N, U, mu, bonds, beta, t=1.0)
    assert abs(res["E"] - e_ref) < 1e-10
