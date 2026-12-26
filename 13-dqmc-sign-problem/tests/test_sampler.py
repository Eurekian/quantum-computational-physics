# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import numpy as np
import pytest

import independent_ref as ref
from src.dqmc import (
    DQMCParams,
    prepare_context,
    run_dqmc,
    sweep_full_recompute,
    weight_from_context,
)
from src.model import make_chain


def test_exact_stationary_distribution_small_system():
    """N=2, L=2 -> 16 configurations; compare Metropolis histogram to exact |w|/Z."""
    N, L = 2, 2
    lat = make_chain(N)
    dtau = 0.25
    params = DQMCParams(lat=lat, U=2.0, beta=L * dtau, dtau=dtau, mu=0.2,
                        n_therm=0, n_meas=2, n_bins=2, seed=7)
    ctx = prepare_context(params)
    exact_states, exact_probs = ref.exact_enumeration(
        lat.K, 2.0, 0.2, dtau, L, N, lat.bonds, t=1.0
    )
    index = {tuple(np.asarray(st).astype(int).ravel()): k for k, st in enumerate(exact_states)}
    # verify src weight against independent ref for a few configs
    for st in exact_states[:5]:
        got = weight_from_context(ctx, np.asarray(st, dtype=float))
        rw = ref.ref_weight(lat.K, 2.0, 0.2, dtau, np.asarray(st, dtype=float), t=1.0)
        assert abs(got["abs_w"] - rw["abs_w"]) < 1e-12
    rng = np.random.default_rng(123)
    s = np.ones((L, N), dtype=float)
    cached = weight_from_context(ctx, s)
    for _ in range(300):
        cached, _ = sweep_full_recompute(s, cached, ctx, rng)
    counts = np.zeros(len(exact_states), dtype=int)
    n_sweeps = 60000
    for _ in range(n_sweeps):
        cached, _ = sweep_full_recompute(s, cached, ctx, rng)
        counts[index[tuple(s.astype(int).ravel())]] += 1
    emp = counts / counts.sum()
    tv = 0.5 * np.sum(np.abs(emp - exact_probs))
    # Monte Carlo TV error ~ sqrt(K/(n_sweeps)) ~ sqrt(16/60000)=0.016; threshold 0.05
    assert tv < 0.05, (tv, emp, exact_probs)
    # all 16 states visited (ergodicity)
    assert np.all(counts > 0)
    print("small-system TV distance =", tv)


def test_run_dqmc_determinism():
    lat = make_chain(4)
    params = DQMCParams(lat=lat, U=4.0, beta=4.0, dtau=0.125, mu=0.3,
                        n_therm=2, n_meas=6, n_bins=3, seed=42, param_stamp="det")
    r1 = run_dqmc(params)
    r2 = run_dqmc(params)
    for key in ("dqmc", "sign", "acceptance_rate"):
        assert r1[key] == r2[key], key


def test_run_dqmc_unknown_mutant_raises():
    lat = make_chain(4)
    params = DQMCParams(lat=lat, U=4.0, beta=0.5, dtau=0.125, mu=0.0,
                        n_therm=0, n_meas=2, n_bins=2, seed=1)
    with pytest.raises(ValueError):
        run_dqmc(params, mutant="invalid_mutant")
