# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import pytest

from src.checks import check_hs_identity


def test_hs_identity_passes():
    res = check_hs_identity(0.125, 4.0)
    assert res["passed"], res
    assert res["max_dev"] < 1e-14
    assert res["measured"]["same_sign_counterexample_dev"] > 1e-2


@pytest.mark.parametrize("mutant", ["hs_exp_lambda", "hs_drop_quarter", "hs_same_spin_sign"])
def test_hs_mutants_fail(mutant):
    res = check_hs_identity(0.125, 4.0, mutant=mutant)
    assert not res["passed"], (mutant, res)
    assert res["max_dev"] > 1e-2


def test_hs_unknown_mutant_raises():
    with pytest.raises(ValueError):
        check_hs_identity(0.125, 4.0, mutant="not_a_mutant")
