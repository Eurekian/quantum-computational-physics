# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""AKLT 测试（校检 C-K/C-L/C-M；锚点：D1-D7）。"""
import numpy as np
import pytest

from src.aklt import (spin1_ops, aklt_tensors, aklt_state, sdot_matrix,
                      projector_S, parent_hamiltonian_sparse, bond_weights,
                      ground_space_and_s2, local_bond_expectation)


class TestProjectors:
    def test_sd_eigenvalues(self):
        ev = np.round(np.linalg.eigvalsh(sdot_matrix()), 10)
        assert sorted(ev.tolist()) == [-2.0, -1.0, -1.0, -1.0,
                                       1.0, 1.0, 1.0, 1.0, 1.0]

    def test_P2_formula_matches_lecture(self):
        x = sdot_matrix()
        P_lecture = x @ x / 6 + x / 2 + np.eye(9) / 3
        assert np.max(np.abs(P_lecture - projector_S(2))) <= 1e-14

    @pytest.mark.parametrize("S", [0, 1, 2])
    def test_projector_idempotent(self, S):
        P = projector_S(S)
        assert np.max(np.abs(P @ P - P)) <= 1e-13
        assert np.max(np.abs(P - P.conj().T)) <= 1e-14

    def test_spectra(self):
        # Π^{S} 的本征值 1 重数 = 自旋 S 子空间维数 2S+1；Π^{S=2} 的零空间 4 维（S=0,1）
        for S, deg in ((0, 1), (1, 3), (2, 5)):
            ev = np.linalg.eigvalsh(projector_S(S))
            assert int(np.sum(np.abs(ev - 1) < 1e-10)) == deg
            assert int(np.sum(np.abs(ev) < 1e-10)) == 9 - deg
        assert np.max(np.abs(sum(projector_S(S) for S in (0, 1, 2)) - np.eye(9))) <= 1e-13


class TestAKLTState:
    @pytest.mark.parametrize("N", [2, 4, 6, 8])
    def test_pi2_kills_state(self, N):
        psi = aklt_state(N)
        P2 = parent_hamiltonian_sparse(N)              # = Σ_j Π^{S=2}_j
        res = np.linalg.norm(P2 @ psi)
        assert res <= 1e-13, (N, res)

    def test_state_normalized(self):
        for N in (2, 4):
            assert abs(np.linalg.norm(aklt_state(N)) - 1) <= 1e-14

    def test_bond_weights_w2_zero_and_sum(self):
        for N in (4, 6, 8):
            psi = aklt_state(N)
            for j in (N // 2 - 1, 0, N - 2):
                w = bond_weights(psi, N, j)
                assert abs(w[2]) <= 1e-12               # w2 严格为 0
                assert abs(sum(w.values()) - 1.0) <= 1e-12
                assert all(v >= -1e-12 for v in w.values())

    def test_sdot_in_bounds_and_limit(self):
        # ⟨S·S⟩ = -1-w0 ∈ [-2,-1]；随 N 收敛到 -4/3
        vals = {}
        for N in (2, 4, 6, 8):
            psi = aklt_state(N)
            e = local_bond_expectation(psi, N, N // 2 - 1)
            assert -2.0 - 1e-12 <= e <= -1.0 + 1e-12
            vals[N] = e
        assert abs(vals[8] + 4 / 3) < 2e-3
        assert abs(vals[8] + 4 / 3) < abs(vals[4] + 4 / 3) < abs(vals[2] + 4 / 3) - 0.2


class TestParentH:
    @pytest.mark.parametrize("N", [4, 6, 8])
    def test_e0_zero_degeneracy_4_and_s2(self, N):
        deg, s2, V = ground_space_and_s2(N)
        assert deg == 4
        # S²_tot 本征值 {0, 2,2,2}：S=0(1重) + S=1(3重) -> 简并度 1+3
        ev = np.round(np.sort(s2), 8)
        assert ev.tolist() == [0.0, 2.0, 2.0, 2.0]

    def test_aklt_in_ground_space(self):
        N = 4
        _, _, V = ground_space_and_s2(N)
        psi = aklt_state(N)
        assert np.linalg.norm(V.conj().T @ psi) >= 1 - 1e-12
