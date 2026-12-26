# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""MPS/states/schmidt 测试（校检 C-F/C-G/C-H/C-I/C-J；锚点来自 conventions 基准表）。"""
import numpy as np
import pytest

from src.states import make_state, random_state
from src.mps import (left_canonicalize, reconstruct, left_isometry_residual,
                     entropy_from_svals, truncate_fidelity)
from src.schmidt import state_schmidt, operator_schmidt_rank
from src.basis import int_array_to_tensor_flat
from src.ed import dense_h
from src.mpo import xxz_mpo
from src.mpo_ops import contract_dense

LN2 = float(np.log(2.0))


class TestStates:
    def test_ghz_w_norm_and_support(self):
        ghz = make_state("ghz", 10)
        assert abs(np.linalg.norm(ghz) - 1) < 1e-14
        assert np.count_nonzero(ghz) == 2 and ghz[0] == pytest.approx(1 / np.sqrt(2))
        w = make_state("w", 10)
        assert np.count_nonzero(w) == 10
        assert np.allclose(w[np.nonzero(w)], 1 / np.sqrt(10))
        # W 的非零分量恰在 2^j（单激发）
        assert set(np.nonzero(w)[0]) == {1 << j for j in range(10)}

    def test_neel_dimer(self):
        neel = make_state("neel", 10)
        assert np.count_nonzero(neel) == 1
        assert neel[sum(1 << j for j in range(0, 10, 2))] == pytest.approx(1.0)
        dimer = make_state("dimer", 10)
        assert abs(np.linalg.norm(dimer) - 1) < 1e-14
        assert np.count_nonzero(dimer) == 2**5          # 每个 singlet 2 个分量

    def test_random_seed_deterministic(self):
        a = random_state(8, 20261027)
        b = random_state(8, 20261027)
        c = random_state(8, 20261028)
        assert np.array_equal(a, b) and not np.array_equal(a, c)

    def test_validation(self):
        with pytest.raises(ValueError):
            make_state("ghz", 1)
        with pytest.raises(ValueError):
            make_state("bogus", 4)
        with pytest.raises(ValueError):
            make_state("random", 4)                     # 缺 seed
        with pytest.raises(ValueError):
            make_state("dimer", 5)


class TestLeftCanonical:
    ANCHORS = {
        "ghz": ([1] + [2] * 9 + [1], LN2),
        "w": ([1] + [2] * 9 + [1], LN2),
        "neel": ([1] * 11, 0.0),
        "dimer": ([1, 2] * 5 + [1], LN2),               # 键 l: 奇数键在二聚体内=2
        "random": ([1, 2, 4, 8, 16, 32, 16, 8, 4, 2, 1], None),
    }

    @pytest.mark.parametrize("name", ["ghz", "w", "neel", "dimer", "random"])
    def test_bond_dims_and_mid_entropy(self, name):
        N = 10
        psi_int = make_state(name, N, seed=20261027) if name == "random" \
            else make_state(name, N)
        psi_tf = int_array_to_tensor_flat(psi_int, N)
        cm = left_canonicalize(psi_tf, N)
        dims_exp, S_exp = self.ANCHORS[name]
        assert list(cm.bond_dims) == dims_exp, (name, cm.bond_dims)
        # 重构（C-G）与等距（C-F）
        assert np.linalg.norm(reconstruct(cm.As) - psi_tf) <= 1e-13
        assert left_isometry_residual(cm.As) <= 1e-13
        # 中点熵（C-H：SVD 扫描口径）
        s_mid = cm.cut_sv[5]
        if S_exp is not None:
            assert abs(entropy_from_svals(s_mid) - S_exp) <= 1e-12
        # C-H 第二口径：密度矩阵法（整数基）
        s2, S2 = state_schmidt(psi_int, N, 5)
        assert np.max(np.abs(s2[: len(s_mid)] - s_mid)) <= 1e-12
        assert abs(S2 - entropy_from_svals(s_mid)) <= 1e-12

    def test_random_state_entropy_page_ballpark(self):
        # 随机态中点熵接近 Page 值 ln32-1/2（量级检查，容差 0.15）
        psi_int = make_state("random", 10, seed=20261027)
        _, S = state_schmidt(psi_int, 10, 5)
        assert abs(S - (np.log(32) - 0.5)) < 0.15


class TestTruncation:
    @pytest.mark.parametrize("chi,expect_zero", [(64, True)])
    def test_chi64_exact(self, chi, expect_zero):
        psi_int = make_state("random", 12, seed=20261027)
        psi_tf = int_array_to_tensor_flat(psi_int, 12)
        r = truncate_fidelity(psi_tf, 12, chi)
        if expect_zero:
            assert r["one_minus_overlap"] <= 1e-12
            assert max(r["discarded_by_cut"].values()) <= 1e-12

    def test_monotone(self):
        psi_int = make_state("random", 12, seed=20261027)
        psi_tf = int_array_to_tensor_flat(psi_int, 12)
        errs = [truncate_fidelity(psi_tf, 12, c)["one_minus_overlap"]
                for c in (2, 4, 8, 16, 32, 64)]
        assert all(errs[i] >= errs[i + 1] - 1e-15 for i in range(len(errs) - 1)), errs
        assert errs[0] > 0.5                            # χ=2 丢掉绝大部分


class TestOperatorSchmidt:
    def test_rank_5_and_8(self):
        H0 = contract_dense(xxz_mpo(8, kind="nn"))
        assert operator_schmidt_rank(H0, 8, 4) == 5
        for J2 in (0.3, 0.5):
            H = contract_dense(xxz_mpo(8, J2=J2, kind="minimal"))
            for cut in (2, 3, 4, 5, 6):
                assert operator_schmidt_rank(H, 8, cut) == 8, (J2, cut)

    def test_edge_cut_lower(self):
        # 端点切口秩更小（左块只有 1-2 个格点）：J2!=0, cut=1 -> {1,S_0^a}=4
        H = contract_dense(xxz_mpo(8, J2=0.5, kind="minimal"))
        assert operator_schmidt_rank(H, 8, 1) == 4
