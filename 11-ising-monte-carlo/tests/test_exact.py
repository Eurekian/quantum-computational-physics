# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import numpy as np
import pytest
from src import exact


def test_exact_1d_table_A():
    tab = [(0.2, -0.197376, 0.038442),
           (0.4407, -0.414522, 0.161883),
           (0.8814, -0.728550, 0.467251)]
    for b, u, cv in tab:
        out = exact.exact_1d(10, b)
        assert out["u"] == pytest.approx(u, abs=5e-6)
        assert out["Cv"] == pytest.approx(cv, abs=5e-6)


def test_enumeration_table_B_L4():
    tab = dict(u=-1.565624, Cv=0.783267, absm=0.843860, chi=0.347321)
    out = exact.enumerate_2d(4, exact.TC)
    for q, v in tab.items():
        assert out[q] == pytest.approx(v, abs=1e-6)


def test_transfer_table_B_L8():
    tab = dict(u=-1.491589, Cv=1.145559, absm=0.777331)
    out = exact.transfer_matrix(8, exact.TC, distribution=True)
    for q, v in tab.items():
        assert out[q] == pytest.approx(v, abs=1e-5)
    # table chi differs by 8e-5 (documented in conventions); independent value adopted
    assert out["chi"] == pytest.approx(1.203405, abs=1e-5)
    assert out["U"] == pytest.approx(0.61305, abs=1e-4)


def test_transfer_vs_enumeration_L4():
    ex = exact.transfer_matrix(4, exact.TC, distribution=True)
    en = exact.enumerate_2d(4, exact.TC)
    for q in ("u", "Cv", "absm", "chi", "U"):
        assert ex[q] == pytest.approx(en[q], rel=1e-4, abs=1e-5)


def test_distribution_normalisation():
    out = exact.transfer_matrix(8, exact.TC, distribution=True)
    assert out["P_M"].sum() == pytest.approx(1.0, abs=1e-10)
    assert np.all(out["P_M"] >= 0)
    en = exact.enumerate_2d(4, exact.TC, distributions=True)
    assert en["P_E"].sum() == pytest.approx(1.0, abs=1e-12)
    assert en["P_M"].sum() == pytest.approx(1.0, abs=1e-12)


def test_onsager_yang_limits():
    assert exact.onsager_u(3.5) == pytest.approx(-0.660122, abs=1e-5)
    assert exact.onsager_u(1.0) == pytest.approx(-1.997160, abs=1e-5)
    assert exact.yang_absm(1.0) == pytest.approx(0.9992758, abs=1e-6)
    assert exact.yang_absm(3.5) == 0.0
    assert 1 / exact.TC == pytest.approx(2.2691853142, abs=1e-9)
    assert exact.TC == pytest.approx(0.4406867935, abs=1e-10)
    # high-T leading behaviour u -> -2 beta (qualitative, 15% off at T=3.5)
    assert abs(exact.onsager_u(3.5) - (-2 / 3.5)) / 0.5714 < 0.2
