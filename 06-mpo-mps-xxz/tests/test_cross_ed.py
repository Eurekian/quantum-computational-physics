# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""src ↔ ref 交叉对拍（校检 C-A / C-D / C-P 的交叉部分）。

本文件同时 import src 与 ref：src 的张量平铺序 dense_h 经 src.basis.s_array
置换到整数基后与 ref 整数基直装矩阵逐元素比对；扇区 ED 基态能量/波函数对拍；
两侧独立实现的 int↔tensor 置换互为逆且逐元素一致。

容差（规格）：矩阵逐元 <= 1e-13；E0 <= 1e-10；置换逐元素严格相等。
"""

import numpy as np
import pytest

from src.basis import s_array, tensor_flat_to_int_array, int_array_to_tensor_flat
from src.ed import dense_h, dense_h_int_order, ground_state
from ref.ref_perm import int_of_flat, flat_of_int, to_int, to_tensor
from ref.ref_ed import ref_dense_h_int, ref_ground_state_int

# 双源黄金值（conventions 0.2：A1-A3/A7/A9 与 MG 解析）
E0_OBC_J2_0 = {4: -1.6160254037844386, 6: -2.493577133887925,
               8: -3.374932598687893, 10: -4.258035207282882,
               12: -5.142090632840529}

J2_GRID = [0.0, 0.3, 0.5]
PBC_GRID = [False, True]


def _cases_dense():
    for N in (4, 6, 8):
        for J2 in J2_GRID:
            for pbc in PBC_GRID:
                if pbc and J2 != 0.0 and N < 4:   # 锁定约定：跳过
                    continue
                yield N, J2, pbc


class TestDenseCross:
    @pytest.mark.parametrize("N,J2,pbc", list(_cases_dense()))
    def test_dense_h_vs_ref_int(self, N, J2, pbc):
        """src dense_h（张量平铺）--s_array-->整数基，vs ref 整数基直装。"""
        H_src = dense_h(N, 1.0, J2, 1.0, pbc=pbc)
        perm = s_array(N)
        H_src_int = H_src[np.ix_(perm, perm)]
        H_ref = ref_dense_h_int(N, 1.0, J2, 1.0, pbc=pbc)
        dev = float(np.max(np.abs(H_src_int - H_ref)))
        assert dev <= 1e-13, f"N={N} J2={J2} pbc={pbc}: max|ΔH|={dev:.3e}"

    @pytest.mark.parametrize("N,J2,pbc", list(_cases_dense()))
    def test_dense_h_int_order_vs_ref(self, N, J2, pbc):
        """src 自带的整数基 dense（dense_h_int_order）vs ref 直装，逐元素。"""
        H_src = dense_h_int_order(N, 1.0, J2, 1.0, pbc=pbc)
        H_ref = ref_dense_h_int(N, 1.0, J2, 1.0, pbc=pbc)
        dev = float(np.max(np.abs(H_src - H_ref)))
        assert dev <= 1e-13, f"N={N} J2={J2} pbc={pbc}: max|ΔH|={dev:.3e}"

    @pytest.mark.parametrize("N", [2, 3])
    def test_dense_small_pbc_j2_zero(self, N):
        """小 N PBC J2=0（含 N=2 双键计两次约定、N=3 三角环）。"""
        H_src = dense_h(N, 1.0, 0.0, 1.0, pbc=True)
        perm = s_array(N)
        H_ref = ref_dense_h_int(N, 1.0, 0.0, 1.0, pbc=True)
        dev = float(np.max(np.abs(H_src[np.ix_(perm, perm)] - H_ref)))
        assert dev <= 1e-13, f"N={N}: max|ΔH|={dev:.3e}"
        if N == 2:  # 键 (0,1) 计两次 -> 2 S·S -> Sz=0 基态 -3/2（手算）
            w = np.linalg.eigvalsh(H_ref)
            assert abs(w[0] - (-1.5)) <= 1e-13


class TestGroundStateCross:
    """src 扇区 ED（ground_state）↔ ref 扇区 ED。

    【缺陷闭环记录 D-T01】独立实现 src/ed.py:87 `H += Jz*(sz[:,a]*sz[:,b])`
    把对角向量广播到整列（扇区矩阵非对称，eigh 静默取下三角给错 E0），当时以
    xfail(strict=True) 哨兵钉住；主控已修复（改为对角索引赋值，见 conventions），
    本组对拍恢复常绿并作为永久回归测试。
    """

    @pytest.mark.parametrize("N", [4, 6, 8, 10, 12])
    @pytest.mark.parametrize("J2", [0.0, 0.5])
    def test_ref_e0_anchors_independent_of_src(self, N, J2):
        """ref 侧扇区 ED 对黄金值（此断言与 src 缺陷无关，保持常绿）。"""
        E_ref, psi_ref = ref_ground_state_int(N, 1.0, J2, 1.0)
        anchor = E0_OBC_J2_0[N] if J2 == 0.0 else -3.0 * N / 8.0
        assert abs(E_ref - anchor) <= 1e-10
        assert abs(np.linalg.norm(psi_ref) - 1.0) <= 1e-12

    @pytest.mark.parametrize("N", [4, 6, 8, 10, 12])
    @pytest.mark.parametrize("J2", [0.0, 0.5])
    def test_e0_and_overlap(self, N, J2):
        """src ground_state vs ref_ground_state_int：E0 与（唯一）基态波函数。"""
        E_src, psi_src = ground_state(N, 1.0, J2, 1.0)
        E_ref, psi_ref = ref_ground_state_int(N, 1.0, J2, 1.0)
        dE = abs(E_src - E_ref)
        assert dE <= 1e-10, f"N={N} J2={J2}: |ΔE0|={dE:.3e}"
        ov = abs(np.vdot(psi_src, psi_ref))
        assert ov >= 1.0 - 1e-10, f"N={N} J2={J2}: |<src|ref>|={ov:.12f}"
        anchor = E0_OBC_J2_0[N] if J2 == 0.0 else -3.0 * N / 8.0
        assert abs(E_src - anchor) <= 1e-10   # src 侧也应命中黄金值

    def test_sector_matrix_symmetric(self):
        """D-T01 永久哨兵：扇区装配必须对称（曾因对角广播被破坏）。"""
        from src.ed import _sector_hamiltonian, _bond_list
        from src.basis import sector_basis
        for N, J2 in ((4, 0.0), (6, 0.5)):
            basis = sector_basis(N, N // 2)
            H = _sector_hamiltonian(N, 1.0, J2, 1.0, False, basis)
            assert np.max(np.abs(H - H.T)) == 0.0

    def test_pbc_n8_e0(self):
        E_src, _ = ground_state(8, 1.0, 0.0, 1.0, pbc=True)
        E_ref, _ = ref_ground_state_int(8, 1.0, 0.0, 1.0, pbc=True)
        assert abs(E_src - E_ref) <= 1e-10
        assert abs(E_src - (-3.651093408937174)) <= 1e-10    # A5

    def test_pbc_n8_ref_anchor_and_dense_crosscheck(self):
        """不受缺陷影响的 PBC 校核：ref 扇区 vs ref/ src dense 全空间谱。"""
        E_ref, _ = ref_ground_state_int(8, 1.0, 0.0, 1.0, pbc=True)
        assert abs(E_ref - (-3.651093408937174)) <= 1e-10    # A5
        E_src_dense = float(np.linalg.eigvalsh(dense_h(8, pbc=True))[0])
        assert abs(E_src_dense - E_ref) <= 1e-10             # src dense 无缺陷


class TestPermutationCross:
    @pytest.mark.parametrize("N", range(2, 11))
    def test_tables_identical_and_mutually_inverse(self, N):
        """src s_array 与 ref int_of_flat 逐元素一致；flat_of_int 为其逆。"""
        perm_src = s_array(N)
        perm_ref = int_of_flat(N)
        assert np.array_equal(perm_src, perm_ref)
        inv_ref = flat_of_int(N)
        assert np.array_equal(inv_ref[perm_src], np.arange(2**N))
        assert np.array_equal(perm_src[inv_ref], np.arange(2**N))

    @pytest.mark.parametrize("N", [2, 5, 8, 10])
    def test_state_conversion_agrees_on_random_vector(self, N):
        """非翻转对称的随机向量（D005 族哨兵）：两侧 to_int/to_tensor 逐位一致。"""
        rng = np.random.default_rng(9000 + N)
        psi = rng.standard_normal(2**N) + 1j * rng.standard_normal(2**N)
        assert np.array_equal(to_int(psi, N), tensor_flat_to_int_array(psi, N))
        assert np.array_equal(to_tensor(psi, N), int_array_to_tensor_flat(psi, N))
        # src 的整数基向量经 ref 回张量侧应复原
        psi_int = tensor_flat_to_int_array(psi, N)
        assert np.array_equal(to_tensor(psi_int, N), psi)
