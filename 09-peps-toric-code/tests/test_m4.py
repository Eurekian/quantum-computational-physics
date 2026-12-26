# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""M4 测试：3.4 拓扑纠缠熵——七熵、γ=ln2、平移不变、次可加性（校检5/6）、疑义A 裁决。"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src import entropy, ground, lattice, peps
from ref import ref_entropy

LN2 = float(np.log(2))
TOL = 1e-12


def _states():
    psi_peps = peps.build_peps_state(3, 3, True)[0]
    G, _ = ground.ground_states_W(3, 3)
    S = ground.sector_states(3, 3)
    return {
        "|G++> (PEPS)": psi_peps,
        "|G+->": G[(1, -1)],
        "|G-+>": G[(-1, 1)],
        "|G-->": G[(-1, -1)],
        "(|G++>+|G+->)/sqrt2": (G[(1, 1)] + G[(1, -1)]) / np.sqrt(2.0),
        "Phi": ground.phi_four(G),
        "|S00>": S[(0, 0)],
        "|S11>": S[(1, 1)],
    }


def test_seven_entropies_match_reference():
    """标准构造 数值表：S_A=S_B=S_C=2ln2, S_AB=S_BC=S_AC=4ln2, S_ABC=5ln2。"""
    psi = peps.build_peps_state(3, 3, True)[0]
    r = entropy.kitaev_preskill(psi, 3, 3)
    for k, mult in [("A", 2), ("B", 2), ("C", 2), ("AB", 4), ("BC", 4), ("AC", 4),
                    ("ABC", 5)]:
        assert abs(r["S"][k] - mult * LN2) < TOL, (k, r["S"][k], mult * LN2)


def test_gamma_ln2_all_ground_states_and_shift():
    """校检5：单个基态与四态叠加均 γ=ln2；且对一切基态子空间态、平移区域后仍 ln2。

    这同时裁决疑义A：可缩 KP 区域上所有基态的 ρ 相同 → 标准构造"单扇区 γ=0"的
    说法不适用于本题区域划分（该表的七熵数值本身正确）。
    """
    for name, psi in _states().items():
        for shift in [(0, 0), (1, 1), (2, 2)]:
            r = entropy.kitaev_preskill(psi, 3, 3, shift=shift)
            assert r["dev_from_ln2"] < TOL, (name, shift, r["gamma"])


def test_Phi_equals_sector_state_again():
    G, _ = ground.ground_states_W(3, 3)
    S = ground.sector_states(3, 3)
    assert np.max(np.abs(ground.phi_four(G) - S[(0, 0)])) < 1e-14


def test_subadditivity_C6():
    """校检6：不相交区域 S_AB <= S_A + S_B（对多个基态与区域对成立）。"""
    psi = peps.build_peps_state(3, 3, True)[0]
    regs = entropy.kp_regions(3, 3)
    for (a, b) in [("A", "B"), ("A", "C"), ("B", "C"), ("AB", "C")]:
        r = entropy.subadditivity(psi, regs[a], regs[b])
        assert r["holds"], (a, b, r)
        assert r["slack"] > -1e-12


def test_schmidt_spectrum_flatness():
    """谱平坦性：S_ABC 的 Schmidt 谱 = 均匀 1/sqrt(32)（抓归一化/相位类错误）。"""
    psi = peps.build_peps_state(3, 3, True)[0]
    for region, rank in [("ABC", 32), ("AB", 16), ("A", 4)]:
        _, sv = entropy.schmidt(psi, entropy.kp_regions(3, 3)[region])
        assert int(np.sum(sv > 1e-12)) == rank, (region, np.sum(sv > 1e-12))
        assert entropy.schmidt_spectrum_flatness(sv) < 1e-12, region


def test_entropy_ref_cross_check():
    """src(SVD) 与 ref(eigh) 两条独立代码路径对拍。"""
    psi = peps.build_peps_state(3, 3, True)[0]
    regs = entropy.kp_regions(3, 3)
    for region in ["A", "AB", "ABC"]:
        s_src, _ = entropy.schmidt(psi, regs[region])
        s_ref, _ = ref_entropy.entropy_eig(psi, regs[region])
        assert abs(s_src - s_ref) < 1e-13, (region, s_src, s_ref)


def test_mutant_log2_caught():
    psi = peps.build_peps_state(3, 3, True)[0]
    r = entropy.kitaev_preskill(psi, 3, 3, mutate="log2")
    assert abs(r["gamma"] - 1.0) < 1e-12 and r["dev_from_ln2"] > 1e-3   # γ=1 bit≠ln2


def test_mutant_gamma_sign_caught():
    psi = peps.build_peps_state(3, 3, True)[0]
    r = entropy.kitaev_preskill(psi, 3, 3, mutate="gamma_sign")
    assert abs(r["gamma"] + LN2) < 1e-12


def test_mutant_region_mismatch_caught():
    psi = peps.build_peps_state(3, 3, True)[0]
    r = entropy.kitaev_preskill(psi, 3, 3, mutate="region_mismatch")
    assert r["dev_from_ln2"] > 1e-3


def test_mutant_unknown_raises():
    try:
        entropy.kitaev_preskill(np.zeros(8), 2, 2, mutate="bogus")
        raise AssertionError("应 raise")
    except ValueError:
        pass
