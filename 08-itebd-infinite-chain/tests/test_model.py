# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""src itebd.model 对拍 ref_impl（C9 独立互验）+ mutant 退化点语义锁定。"""

import numpy as np
import pytest
from scipy.linalg import expm

itebd = pytest.importorskip("itebd")

import ref_impl
import srchook

GS = [0.0, 0.428, 1.0]


@pytest.mark.parametrize("variant", list(ref_impl.VARIANTS))
@pytest.mark.parametrize("g", GS)
def test_local_h_matches_ref(variant, g):
    """src local_h 与 ref_local_h（算符作用路线）逐元素差 <1e-14。"""
    local_h = srchook.get_fn("local_h")
    h_src = local_h(g, variant)
    h_ref = ref_impl.ref_local_h(g, variant)
    assert h_src.shape == (8, 8)
    assert np.max(np.abs(h_src - h_ref)) < 1e-14


@pytest.mark.parametrize("g", GS)
def test_local_h_default_variant_is_divided(g):
    """默认 variant 必须是主线 'divided'。"""
    local_h = srchook.get_fn("local_h")
    assert np.max(np.abs(local_h(g) - local_h(g, "divided"))) == 0.0


def test_local_h_unknown_variant_raises():
    local_h = srchook.get_fn("local_h")
    with pytest.raises(ValueError):
        local_h(0.5, "bogus")
    with pytest.raises(ValueError):
        local_h(0.5, "")


@pytest.mark.parametrize("variant", list(ref_impl.VARIANTS))
def test_local_h_hermitian(variant):
    local_h = srchook.get_fn("local_h")
    h = local_h(0.428, variant)
    assert np.max(np.abs(h - h.conj().T)) < 1e-14


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("tau", [0.01, 0.05, 0.1])
def test_gate_matches_expm(g, tau):
    """src gate（eigh 谱分解）与 scipy.linalg.expm(−τh) 差 <1e-12（锁定#8：无 i）。"""
    local_h = srchook.get_fn("local_h")
    gate = srchook.get_fn("gate")
    h8 = local_h(g)
    U = gate(h8, tau)
    assert U.shape == (8, 8)
    assert np.max(np.abs(U - expm(-tau * h8))) < 1e-12


@pytest.mark.parametrize("g", GS)
def test_rotation_sum_identity_with_src(g):
    """校检 3.1(a)(c)：Σ_r R_r·ĥ(src) == ref_h_pbc3(g) 逐元素 <1e-13。

    旋转用 ref_impl 的显式指标置换，ĥ 用 src 的 divided。
    """
    local_h = srchook.get_fn("local_h")
    h8 = local_h(g, "divided")
    hsum = np.zeros((8, 8))
    for r in range(3):
        hsum += ref_impl.ref_rotate_window(h8, r)
    assert np.max(np.abs(hsum - ref_impl.ref_h_pbc3(g))) < 1e-13


def test_mutant_degenerate_points_lock_semantics():
    """mutant 退化点语义锁定（src 与 ref 同义；test_mutants.py 选点依据）：

    - mut_no3body @ g=0 == divided @ g=0（三体系数 ∝ g）；
    - mut_g_moved @ g=1 == divided @ g=1（g=1 下系数挪动无差）；
    - mut_div2 @ g=0 != divided @ g=0（一体项除数错，差 O(0.1)）。
    """
    local_h = srchook.get_fn("local_h")
    assert np.max(np.abs(local_h(0.0, "mut_no3body") - local_h(0.0, "divided"))) < 1e-14
    assert np.max(np.abs(local_h(1.0, "mut_g_moved") - local_h(1.0, "divided"))) < 1e-14
    assert np.max(np.abs(local_h(0.0, "mut_div2") - local_h(0.0, "divided"))) > 1e-2


def test_sigma_constants():
    """锁定#2：SIGMA_X/SIGMA_Z 矩阵定义唯一权威。"""
    assert hasattr(itebd, "SIGMA_X") and hasattr(itebd, "SIGMA_Z")
    assert np.array_equal(np.asarray(itebd.SIGMA_X), np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert np.array_equal(np.asarray(itebd.SIGMA_Z), np.diag([1.0, -1.0]))
