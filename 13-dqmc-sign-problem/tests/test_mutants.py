# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import pytest

from src.checks import run_mutant_suite


def test_mutant_suite_required_and_extra():
    res = run_mutant_suite(seed=4242, include_short_dqmc_runs=True)
    assert res["all_targeted_checks_sensitive"], res
    cases = res["cases"]
    for name in (
        "flip_spin_lam_sign_one_spin",
        "drop_mu_from_B",
        "ratio_one_minus_G",
        "ratio_missing_factor2",
        "ratio_wrong_slice_G0",
        "hs_drop_quarter",
        "green_transpose",
        "missing_mu_in_energy",
        "no_reweight",
        "unknown_mutant_raises",
    ):
        assert cases[name]["failed_as_expected"], (name, cases[name])
    # both spins flipped is a pure relabeling s -> -s: observables invariant
    assert cases["both_spins_flip_invariant"]["invariant_as_expected"], cases["both_spins_flip_invariant"]
    assert cases["both_spins_flip_invariant"]["relative_change"] < 1e-12


def test_unknown_mutant_everywhere_raises():
    from src.checks import check_hs_identity, check_ratio_formula, check_u0_weight
    from src.dqmc import DQMCParams, analyze_reweighted, observable_from_G, ratio_formula, weight_and_sign
    from src.model import make_chain
    import numpy as np

    lat = make_chain(4)
    p = DQMCParams(lat=lat, U=4.0, beta=0.5, dtau=0.125, mu=0.0,
                   n_therm=0, n_meas=2, n_bins=2, seed=1)
    s = np.ones((4, 4))
    with pytest.raises(ValueError):
        weight_and_sign(p, s, mutant="bad_name")
    with pytest.raises(ValueError):
        check_hs_identity(mutant="bad_name")
    with pytest.raises(ValueError):
        check_ratio_formula(mutant="bad_name")
    with pytest.raises(ValueError):
        ratio_formula(0.5, 1, 0.7, 1.0, mutant="bad_name")
    with pytest.raises(ValueError):
        observable_from_G(np.eye(4) * 0.5, np.eye(4) * 0.5, lat, 0.0, 1.0, 4.0, mutant="bad_name")
    with pytest.raises(ValueError):
        analyze_reweighted({"E": np.ones(4)}, np.ones(4), 2, mutant="bad_name")
