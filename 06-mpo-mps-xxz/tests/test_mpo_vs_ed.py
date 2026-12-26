# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""MPO 构造与收缩的正确性测试（校检 C-A/C-B/C-C/C-D 与标准校准例）。"""
import numpy as np
import pytest

from src.mpo import xxz_mpo, ising_mpo_W, tfim_mpo_W, pbc_mpo, trace_form_dense
from src.mpo_ops import contract_dense, hermiticity_violation, mpo_apply, mpo_expectation
from src.paths import enumerate_paths, count_paths_transfer, term_strings
from src.ed import dense_h

# 参考值（conventions 基准表）
E0_OBC_J2_0 = {4: -1.6160254037844386, 6: -2.493577133887925, 8: -3.374932598687893}
E0_PBC_J2_0_N8 = -3.651093408937174
MG_REF = {4: -1.5, 6: -2.25, 8: -3.0, 10: -3.75}


def _e0(H):
    return float(np.linalg.eigvalsh(H)[0])


class TestCalibration:
    """标准构造/p24 两个自动机作为机器校准（B6/B7）。"""

    def test_ising_w_structure_and_paths(self):
        # H = Σ_j SxSx，D=3；路径数 N-1
        from src.mpo import Edge, MPO
        ops_W = ising_mpo_W()
        edges = [Edge(0, 0, "I", 1.0), Edge(0, 1, "Sx", 1.0),
                 Edge(1, 2, "Sx", 1.0), Edge(2, 2, "I", 1.0)]
        for N in (4, 6):
            m = MPO(Ws=[ops_W] * N, D=3, state_labels=["s", "w", "e"], edges=edges)
            assert len(enumerate_paths(m)) == N - 1
            assert count_paths_transfer(m) == N - 1
            H = contract_dense(m)
            # 与稠密 Σ SxSx 对拍
            from src.ed import _op_at
            from src.basis import spin_half_ops
            Sx = spin_half_ops()["Sx"]
            Href = sum(_op_at(Sx, j, N) @ _op_at(Sx, j + 1, N) for j in range(N - 1))
            assert np.max(np.abs(H - Href)) <= 1e-13

    def test_tfim_w_paths(self):
        from src.mpo import Edge, MPO
        g = 0.7
        W = tfim_mpo_W(g)
        edges = [Edge(0, 0, "I", 1.0), Edge(0, 1, "Sz", -1.0), Edge(0, 2, "Sx", g),
                 Edge(1, 2, "Sz", 1.0), Edge(2, 2, "I", 1.0)]
        for N in (4, 6):
            m = MPO(Ws=[W] * N, D=3, state_labels=["s", "w", "e"], edges=edges)
            assert count_paths_transfer(m) == 2 * N - 1   # 标准构造: N-1 个 zz + N 个单点
            assert len(enumerate_paths(m)) == 2 * N - 1


class TestStructure:
    def test_D_values_and_labels(self):
        assert xxz_mpo(6, kind="nn").D == 5
        assert xxz_mpo(6, J2=0.3, kind="naive").D == 11
        assert xxz_mpo(6, J2=0.3, kind="minimal").D == 8
        m = xxz_mpo(6, kind="nn")
        assert m.state_labels[0] == "start" and m.state_labels[-1] == "end"
        assert len(m.state_labels) == m.D

    def test_W_shape(self):
        m = xxz_mpo(6, J2=0.5, kind="minimal")
        for W in m.Ws:
            assert W.shape == (8, 2, 2, 8)

    def test_nn_matches_canonical_fsm_structure(self):
        """J1=Δ=1 时 nn 的 W 非零元与标准构造 完全一致（核心实验 1 对照）。"""
        m = xxz_mpo(6, kind="nn")
        W = m.Ws[0]
        expect = {(0, 0), (0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4), (4, 4)}
        got = {(a, b) for a in range(5) for b in range(5)
               if np.any(np.abs(W[a, :, :, b]) > 0)}
        assert got == expect

    def test_validation(self):
        with pytest.raises(ValueError):
            xxz_mpo(6, J2=0.3, kind="nn")
        with pytest.raises(ValueError):
            xxz_mpo(6, kind="bogus")
        with pytest.raises(ValueError):
            xxz_mpo(6, mutant="bogus")
        with pytest.raises(ValueError):
            xxz_mpo(6, J2=0.3, mutant="pbc")
        with pytest.raises(ValueError):
            xxz_mpo(1)


class TestPathCounts:
    """校检3：J2=0 -> 3(N-1)；J2!=0 -> 3(N-1)+3(N-2)。"""

    @pytest.mark.parametrize("N", [4, 6, 8, 10])
    def test_j2_zero(self, N):
        m = xxz_mpo(N, kind="nn")
        assert len(enumerate_paths(m)) == 3 * (N - 1)
        assert count_paths_transfer(m) == 3 * (N - 1)

    @pytest.mark.parametrize("N", [4, 6, 8, 10])
    @pytest.mark.parametrize("kind", ["naive", "minimal"])
    def test_j2_nonzero(self, N, kind):
        m = xxz_mpo(N, J2=0.3, kind=kind)
        expect = 3 * (N - 1) + 3 * (N - 2)
        assert len(enumerate_paths(m)) == expect
        assert count_paths_transfer(m) == expect

    def test_terms_match_hamiltonian(self, ):
        """N=4 minimal(J2=0.3)：路径项串 == 9+6 个键算符乘积，一一对应。"""
        m = xxz_mpo(4, J2=0.3, kind="minimal")
        ts = sorted(term_strings(m))
        expect = sorted(
            [f"S{a}@{j} S{a}@{j+1}" for a in "xyz" for j in range(3)]
            + [f"S{a}@{j} S{a}@{j+2}" for a in "xyz" for j in range(2)])
        assert ts == expect

    def test_pbc_paths(self):
        m = xxz_mpo(4, kind="nn", mutant="pbc")
        assert count_paths_transfer(m) == 3 * 4          # 3 分量 × 4 键（含回绕）
        m2 = pbc_mpo(4)
        assert count_paths_transfer(m2) == 3 * 4


class TestAgainstED:
    """C-A：MPO 收缩 vs src 稠密 ED 逐元素；C-B 厄米性；C-D 能量锚点。"""

    @pytest.mark.parametrize("N", [4, 6, 8])
    @pytest.mark.parametrize("J2", [0.0, 0.3, 0.5])
    def test_elementwise_vs_ed(self, N, J2):
        kinds = ["nn"] if J2 == 0.0 else ["naive", "minimal"]
        Href = dense_h(N, J2=J2)
        for kind in kinds:
            m = xxz_mpo(N, J2=J2, kind=kind)
            H = contract_dense(m)
            dev = float(np.max(np.abs(H - Href)))
            assert dev <= 1e-13, f"N={N} J2={J2} kind={kind}: {dev}"
            assert hermiticity_violation(H) == 0.0

    @pytest.mark.parametrize("N,ref", sorted(E0_OBC_J2_0.items()))
    def test_e0_anchors_obc(self, N, ref):
        H = contract_dense(xxz_mpo(N, kind="nn"))
        assert abs(_e0(H) - ref) <= 1e-10

    @pytest.mark.parametrize("N,ref", sorted(MG_REF.items()))
    def test_e0_anchors_mg(self, N, ref):
        H = contract_dense(xxz_mpo(N, J2=0.5, kind="minimal"))
        assert abs(_e0(H) - ref) <= 1e-12

    def test_e0_pbc_wrap(self):
        m = xxz_mpo(8, kind="nn", mutant="pbc")
        H = contract_dense(m)
        assert abs(_e0(H) - E0_PBC_J2_0_N8) <= 1e-10
        Href = dense_h(8, pbc=True)
        assert np.max(np.abs(H - Href)) <= 1e-13

    def test_pbc_mpo_full(self):
        for N in (4, 6, 8):
            m = pbc_mpo(N)
            H = contract_dense(m)
            Href = dense_h(N, pbc=True)
            assert np.max(np.abs(H - Href)) <= 1e-13


class TestApplyExpectation:
    def test_apply_vs_dense(self):
        rng = np.random.default_rng(20261026)
        N, J2 = 8, 0.3
        psi = rng.standard_normal(2**N) + 1j * rng.standard_normal(2**N)
        psi /= np.linalg.norm(psi)
        m = xxz_mpo(N, J2=J2, kind="minimal")
        H = dense_h(N, J2=J2)
        dev = float(np.max(np.abs(mpo_apply(m, psi) - H @ psi)))
        assert dev <= 1e-12, dev

    def test_expectation_two_routes(self):
        rng = np.random.default_rng(20261026)
        N, J2 = 6, 0.5
        psi = rng.standard_normal(2**N) + 1j * rng.standard_normal(2**N)
        psi /= np.linalg.norm(psi)
        m = xxz_mpo(N, J2=J2, kind="minimal")
        H = dense_h(N, J2=J2)
        e1 = mpo_expectation(m, psi)
        from src.mpo_ops import expectation_network
        e2 = expectation_network(m, psi)
        e3 = complex(psi.conj() @ H @ psi)
        assert abs(e1 - e2) <= 1e-12
        assert abs(e1 - e3) <= 1e-12

    def test_imag_is_zero(self):
        rng = np.random.default_rng(7)
        psi = rng.standard_normal(64) + 1j * rng.standard_normal(64)
        psi /= np.linalg.norm(psi)
        m = xxz_mpo(6, J2=0.3, kind="minimal")
        assert abs(mpo_expectation(m, psi).imag) <= 1e-12


class TestTraceForm:
    def test_trace_gives_only_constant(self):
        """拓展实验 1 靶子：trace 形式对单向自动机只给常数（标准构造）。"""
        H = trace_form_dense(4)
        assert np.max(np.abs(H - 2.0 * np.eye(16))) <= 1e-13
        H6 = trace_form_dense(6)
        assert np.max(np.abs(H6 - 2.0 * np.eye(64))) <= 1e-13
