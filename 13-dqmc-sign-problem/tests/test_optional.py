# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import math
import numpy as np

from src.dqmc import (
    DQMCParams,
    green_from_M,
    green_slice,
    green_slices_all,
    prepare_context,
)
from src.model import B_list, make_chain, product_B
from src.optional import (
    attractive_hs_identity,
    check_fast_update_formula,
    fast_update_formula,
)


def test_green_slices_all_matches_green_slice():
    lat = make_chain(4)
    p = DQMCParams(lat=lat, U=4.0, beta=4.0, dtau=0.125, mu=0.3,
                   n_therm=0, n_meas=2, n_bins=2, seed=3)
    ctx = prepare_context(p)
    rng = np.random.default_rng(4)
    s = (rng.integers(0, 2, size=(32, 4)).astype(float) * 2.0 - 1.0)
    Bs = B_list(ctx["A"], ctx["lam"], s, +1, 4.0)
    Gs = green_slices_all(Bs)
    for l in (0, 1, 7, 31):
        assert np.max(np.abs(Gs[l] - green_slice(Bs, l))) < 1e-9
    assert np.max(np.abs(Gs[0] - green_from_M(product_B(Bs)))) < 1e-9


def test_attractive_hs_identity():
    res = attractive_hs_identity(0.125, -4.0)
    assert res["passed"], res
    assert res["max_dev"] < 1e-14


def test_fast_update_single_step_formula():
    res = check_fast_update_formula(seed=555)
    assert res["passed"], res
    assert res["max_dev"] < 1e-8
    # direct algebra check with a simple 2x2 matrix
    G = np.array([[0.4, 0.1], [0.2, 0.6]])
    G2, R = fast_update_formula(G, 0, 0.5)
    assert abs(R - (1 + 0.5 * 0.4)) < 1e-14
    # diagonal element update: G'_00 = (1 + f) G_00 / (1 + f G_00)
    # from formula G + f/R * G[:,0]*(e0 - G[0,:])_0
    expected00 = G[0, 0] + 0.5 / R * G[0, 0] * (1 - G[0, 0])
    assert abs(G2[0, 0] - expected00) < 1e-14
