# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import pytest

from src.checks import build_fock_bilinear, check_fock_trace
from src.model import make_chain


def test_fock_trace_and_peierls_index_passes():
    res = check_fock_trace()
    assert res["passed"], res
    assert res["measured"]["trace_eig_dev"] < 1e-12
    assert res["measured"]["trace_dev"] < 1e-12
    assert res["measured"]["green_dev_vs_Gji"] < 1e-12
    assert res["measured"]["discriminator_max_G_minus_GT"] > 1e-2


def test_fock_transpose_mutant_fails():
    res = check_fock_trace(mutant="green_transpose")
    assert not res["passed"]
    assert res["measured"]["green_dev_vs_Gji"] > 1e-2


def test_fock_unknown_mutant_raises():
    with pytest.raises(ValueError):
        check_fock_trace(mutant="unknown_x")
