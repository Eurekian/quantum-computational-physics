# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""M5 测试：三个拓展——编织相位、boundary MPS、4^g 规范论计数。"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src import optional_braid, optional_bmps, optional_gauge, peps


def test_braid_phase():
    r = optional_braid.braid_experiment()
    assert r["enclosing_small_loop"]["is_minus_one"] is True
    assert r["enclosing_small_loop"]["crossings_with_x_string"] == 1
    assert r["not_enclosing_loop"]["is_plus_one"] is True
    assert r["not_enclosing_loop"]["crossings_with_x_string"] == 0
    assert r["enclosing_rect_loop"]["is_minus_one"] is True       # 形状无关（拓扑）
    assert abs(r["enclosing_rect_loop"]["crossings_with_x_string"] - 1) == 0


def test_braid_mutant_wrong_loop():
    r = optional_braid.braid_experiment(mutate="wrong_loop")
    assert r["enclosing_small_loop"]["is_plus_one"] is True       # 假回路不再给 -1


def test_braid_mutant_raises():
    try:
        optional_braid.braid_experiment(mutate="bogus")
        raise AssertionError("应 raise")
    except ValueError:
        pass


def test_boundary_mps():
    rep = optional_bmps.optional2_report()
    assert rep["consistency_Nexact_equals_loopsq"] is True
    assert abs(rep["exact_boundary"]["N"] - 1024.0) < 1e-9
    for chi in (2, 4, 8):
        assert rep["chi_table"][f"chi{chi}"]["rel_err"] < 1e-12, chi
    assert rep["chi_table"]["chi1"]["rel_err"] > 1e-2            # χ=1 必失败
    # 两个不同的 χ：态沿切口 Schmidt 秩 vs 边界 MPS 虚拟维数
    assert rep["state_schmidt_ranks_vertical_cuts"] == {
        "cut_after_col_0": 32, "cut_after_col_1": 32}
    assert rep["exact_boundary"]["transfer_dim_z2"] == 8          # Z2 对角扇区 D^Lx
    assert rep["exact_boundary"]["nominal_double_layer_D2Lx"] == 64
    maxb = max(max(r) for r in rep["exact_boundary"]["bond_ranks_untruncated"])
    assert maxb <= 8


def test_gauge_4pwer_g():
    r = optional_gauge.optional3_report()
    assert r["genus1"]["pass"] and r["genus1"]["degeneracy"] == 4
    assert r["genus2"]["pass"] and r["genus2"]["degeneracy"] == 16
    assert r["genus2"]["euler"] == -2 and r["genus2"]["V"] == 14
    assert r["genus2"]["E"] == 32 and r["genus2"]["F"] == 16
    assert r["genus2"]["homology_dim"] == 4                      # 2g
