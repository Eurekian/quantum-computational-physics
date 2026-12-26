# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""校检的校检（C8/C13）：每个 mutant 必须使至少一条校检失败。

规划表（STEP1 §4）承诺的完整 mutant 矩阵集中在此，避免散落在各测试文件里被遗漏。
"""
import numpy as np
import pytest

from src import ed, mpo, mps
from src.lattops import SX


# ---------------- MPO mutant：C1 必红 ----------------
@pytest.mark.parametrize("mutant", ["drop3", "gshift", "dup"])
def test_mpo_mutants_break_c1(mutant):
    N, g = 6, 0.3
    H_bad = mpo.mpo_to_dense(mpo.build_mpo(N, g, mutant=mutant))
    H_ref = ed.build_h_dense(N, g)
    assert np.abs(H_bad - H_ref).max() > 1e-6


# ---------------- flip mutant：约定翻转，C1 必红、且 X H X = H(-g) ----------------
def test_flip_mutant_is_convention_flip():
    N, g = 6, 0.3
    H_flip = mpo.mpo_to_dense(mpo.build_mpo(N, g, mutant="flip"))
    X = np.asarray(ed.obs_X(N).todense())
    # σˣ 共轭 ≡ 自旋翻转；对实 H 有 X H(g) X = H(-g)
    assert np.abs(H_flip - X @ ed.build_h_dense(N, g) @ X).max() < 1e-13
    assert np.abs(H_flip - ed.build_h_dense(N, -g)).max() < 1e-13
    # 与原始 H(g) 的差 = -2g ΣZZZ ≠ 0（三体项暴露约定错误）
    assert np.abs(H_flip - ed.build_h_dense(N, g)).max() == pytest.approx(
        g * (N - 2) / 4, abs=1e-12)
    # N=2 时三体求和为空 → flip 不改变 H（两体项全盲）
    H2 = mpo.mpo_to_dense(mpo.build_mpo(2, g, mutant="flip"))
    assert np.abs(H2 - ed.build_h_dense(2, g)).max() < 1e-14


# ---------------- MPS mutant：C5/C4 必红 ----------------
def test_nocanon_breaks_residuals():
    Ws = mpo.build_mpo(6, 0.3)
    T = mps.random_mps(6, 3, seed=11)
    T2 = [t.copy() for t in T]
    mps.canonicalize(T2, 3, mutant="nocanon")
    lres, _ = mps.canonical_residuals(T2, 3)
    assert lres > 1e-6


def test_notrunc_grows_bond():
    Ws = mpo.build_mpo(8, 0.3)
    out = mps.sweep_2site(Ws, mps.dimer_mps(8), chimax=2, nsweep=1, tol=0,
                          mutant="notrunc")
    assert max(out["bond_dims"]) > 2


# ---------------- 未知取值一律 raise ----------------
def test_unknown_mutants_raise_everywhere():
    with pytest.raises(ValueError):
        mpo.build_mpo(4, 0.3, mutant="bogus")
    with pytest.raises(ValueError):
        mps.canonicalize([np.zeros((1, 2, 1))], 0, mutant="bogus")
    with pytest.raises(ValueError):
        mps.sweep_1site([], [], nsweep=1, mutant="bogus")
    with pytest.raises(ValueError):
        mps.sweep_2site([], [], chimax=2, nsweep=1, mutant="bogus")
