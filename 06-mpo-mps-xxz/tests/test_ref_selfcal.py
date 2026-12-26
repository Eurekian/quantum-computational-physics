# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""ref 自校准（tester 侧第一步）：全部断言只依赖解析可验小体系与锁定约定。

不 import src —— 自校准阶段 ref 必须独立成立（测试代码本身也可能错，
故先在 N=2 谱、N=4 解析 E0、MG 严格值、PBC N=4 精确值、GHZ 熵=ln2、
N=3 手工置换表这些"已知答案"上校准，再投入 src↔ref 对拍）。

锚点来源：conventions 0.2 基准表 A1/A4/A5/A9/A13、C2 与规格解析值。
"""

import numpy as np
import pytest

from ref.ref_perm import int_of_flat, flat_of_int, to_int, to_tensor
from ref.ref_ed import ref_dense_h_int, ref_ground_state_int

LN2 = float(np.log(2.0))


# ---------------- 置换表：N=3 全 8 个 f 手工列表 ----------------
# 手工推导（f 的二进制 σ0 σ1 σ2，σ0=最高位=格点0；s=Σ(1-σ_j)2^j）：
#   f=0(000)->b=111->s=7   f=1(001)->b=110->s=3   f=2(010)->b=101->s=5
#   f=3(011)->b=100->s=1   f=4(100)->b=011->s=6   f=5(101)->b=010->s=2
#   f=6(110)->b=001->s=4   f=7(111)->b=000->s=0
PERM_N3_MANUAL = {0: 7, 1: 3, 2: 5, 3: 1, 4: 6, 5: 2, 6: 4, 7: 0}


class TestPermSelfcal:
    def test_n3_full_table_manual(self):
        tab = int_of_flat(3)
        for f in range(8):
            assert int(tab[f]) == PERM_N3_MANUAL[f], f"f={f}"

    def test_inverse_tables_compose_to_identity(self):
        for N in (2, 3, 5, 8):
            perm, inv = int_of_flat(N), flat_of_int(N)
            assert np.array_equal(inv[perm], np.arange(2**N))
            assert np.array_equal(perm[inv], np.arange(2**N))

    @pytest.mark.parametrize("N", [1, 2, 5, 10])
    def test_roundtrip_random_exact(self, N):
        rng = np.random.default_rng(7000 + N)
        psi = rng.standard_normal(2**N) + 1j * rng.standard_normal(2**N)
        assert np.array_equal(to_tensor(to_int(psi, N), N), psi)
        assert np.array_equal(to_int(to_tensor(psi, N), N), psi)

    def test_to_int_places_single_site_states(self):
        # 张量侧 f=0（全 σ=0=全 ↑）-> 整数 s=2^N-1（全 b=1）
        N = 4
        e0 = np.zeros(2**N); e0[0] = 1.0
        out = to_int(e0, N)
        assert out[2**N - 1] == 1.0 and np.count_nonzero(out) == 1


class TestAnalyticSpectra:
    def test_n2_bond_spectrum(self):
        """两自旋 S·S 谱：单态 -3/4 ×1，三重态 +1/4 ×3（A13）。"""
        w = np.linalg.eigvalsh(ref_dense_h_int(2, 1.0, 0.0, 1.0))
        expect = np.array([-0.75, 0.25, 0.25, 0.25])
        assert np.max(np.abs(w - expect)) <= 1e-13

    def test_n4_obc_e0_analytic(self):
        """OBC Heisenberg N=4：E0 = -(3+2√3)/4（A1，解析可推）。"""
        exact = -(3.0 + 2.0 * np.sqrt(3.0)) / 4.0
        E0_sec, _ = ref_ground_state_int(4, 1.0, 0.0, 1.0)
        assert abs(E0_sec - exact) <= 1e-12
        E0_den = float(np.linalg.eigvalsh(ref_dense_h_int(4, 1.0, 0.0, 1.0))[0])
        assert abs(E0_den - exact) <= 1e-12

    @pytest.mark.parametrize("N", [4, 6, 8])
    def test_mg_point_exact(self, N):
        """MG 点 J2=0.5：E0 严格 = -3N/8（A4，投影算符下界+二聚体达界）。"""
        E0, _ = ref_ground_state_int(N, 1.0, 0.5, 1.0)
        assert abs(E0 - (-3.0 * N / 8.0)) <= 1e-12

    def test_pbc_n4_e0_exact(self):
        """PBC N=4 J2=0：E0 = -2.0（4 环，2×2 有效块可手解）。"""
        E0, _ = ref_ground_state_int(4, 1.0, 0.0, 1.0, pbc=True)
        assert abs(E0 - (-2.0)) <= 1e-12
        E0_den = float(np.linalg.eigvalsh(
            ref_dense_h_int(4, 1.0, 0.0, 1.0, pbc=True))[0])
        assert abs(E0_den - (-2.0)) <= 1e-12

    @pytest.mark.parametrize("N,ref_e0", [
        (6, -2.493577133887925),    # A2
        (8, -3.374932598687893),    # A3
        (10, -4.258035207282882),   # A9（本模块双源黄金值）
        (12, -5.142090632840529),   # A7
    ])
    def test_obc_golden_anchors(self, N, ref_e0):
        E0, psi = ref_ground_state_int(N, 1.0, 0.0, 1.0)
        assert abs(E0 - ref_e0) <= 1e-10
        assert abs(np.linalg.norm(psi) - 1.0) <= 1e-12

    def test_pbc_n8_golden_anchor(self):
        E0, _ = ref_ground_state_int(8, 1.0, 0.0, 1.0, pbc=True)   # A5
        assert abs(E0 - (-3.651093408937174)) <= 1e-10


class TestSchmidtSelfcal:
    def test_ghz_midpoint_entropy_ln2(self):
        """GHZ(N=10) 中点 Schmidt 熵 = ln2（C2）。整数基下 reshape 左块=低 5 位。"""
        N = 10
        # 张量侧构造（局域 0=↑：全↑ -> f=0，全↓ -> f=2^N-1），经 to_int 进整数基
        ghz_t = np.zeros(2**N, dtype=np.complex128)
        ghz_t[0] = ghz_t[2**N - 1] = 1.0 / np.sqrt(2.0)
        ghz_i = to_int(ghz_t, N)
        # 整数基直构应逐元素一致（GHZ 支撑 {0, 2^N-1}，置换下不动点）
        ghz_direct = np.zeros(2**N, dtype=np.complex128)
        ghz_direct[0] = ghz_direct[2**N - 1] = 1.0 / np.sqrt(2.0)
        assert np.array_equal(ghz_i, ghz_direct)
        # C-order reshape (2^5, 2^5)：行=低 5 位（格点 0..4=左块），列=高 5 位
        M = ghz_i.reshape(2**5, 2**5)
        assert M[0, 0] == pytest.approx(1 / np.sqrt(2))   # s=0
        assert M[31, 31] == pytest.approx(1 / np.sqrt(2))  # s=1023=低全1|高全1
        svals = np.linalg.svd(M, compute_uv=False)
        assert np.allclose(svals[:2], [1 / np.sqrt(2)] * 2, atol=1e-14)
        rho = svals[svals > 1e-12] ** 2     # 丢弃数值零（N4 锁定阈值），避免 0·log0
        S = float(-np.sum(rho * np.log(rho)))
        assert abs(S - LN2) <= 1e-12


class TestValidation:
    def test_bad_inputs_raise(self):
        with pytest.raises(ValueError):
            ref_dense_h_int(1)                       # N 太小
        with pytest.raises(ValueError):
            ref_dense_h_int(True)                    # bool 非 int
        with pytest.raises(ValueError):
            ref_dense_h_int(2, 1.0, 0.5, 1.0, pbc=True)   # PBC+J2 且 N<4
        with pytest.raises(ValueError):
            ref_dense_h_int(2, delta=0.5 + 0.5j)     # 非实数
        with pytest.raises(ValueError):
            ref_ground_state_int(5)                  # 奇数 N 无 Sz=0 扇区
        with pytest.raises(ValueError):
            ref_ground_state_int(14)                 # 超出 N<=12 预算
        with pytest.raises(ValueError):
            int_of_flat(0)
        with pytest.raises(ValueError):
            to_int(np.zeros(7), 3)                   # 形状不符

    def test_hermitian_and_real_spectrum(self):
        H = ref_dense_h_int(6, 1.0, 0.3, 1.0)
        assert np.max(np.abs(H - H.conj().T)) == 0.0
        assert np.max(np.abs(H.imag)) <= 1e-15       # σ^z 基下矩阵元为实
