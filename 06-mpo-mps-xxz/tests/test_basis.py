# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""basis.py 单元测试（校检 C-P 的 src 侧：置换幂等+抽样对定义式）。"""
import numpy as np
import pytest

from src.basis import (spin_half_ops, int_to_sigma, sigma_to_int, s_array,
                       tensor_flat_to_int_array, int_array_to_tensor_flat,
                       sector_basis)


class TestSpinOps:
    def test_sz_diag(self):
        ops = spin_half_ops()
        assert np.allclose(ops["Sz"], np.diag([0.5, -0.5]))

    def test_sp_raises_down(self):
        ops = spin_half_ops()
        # S+|↓> = |↑>: 局域 0=↑,1=↓
        assert ops["Sp"][0, 1] == 1 and np.count_nonzero(ops["Sp"]) == 1

    def test_commutators(self):
        ops = spin_half_ops()
        Sz, Sp, Sm = ops["Sz"], ops["Sp"], ops["Sm"]
        assert np.allclose(Sz @ Sp - Sp @ Sz, Sp)
        assert np.allclose(Sz @ Sm - Sm @ Sz, -Sm)
        assert np.allclose(Sp @ Sm - Sm @ Sp, 2 * Sz)
        assert np.allclose(ops["Sx"] @ ops["Sx"] + ops["Sy"] @ ops["Sy"]
                           + ops["Sz"] @ ops["Sz"], 0.75 * np.eye(2))


class TestPermutation:
    @pytest.mark.parametrize("N", [1, 2, 3, 5, 8, 10])
    def test_roundtrip_idempotent_random(self, N):
        rng = np.random.default_rng(1000 + N)
        psi = rng.standard_normal(2**N) + 1j * rng.standard_normal(2**N)
        back = int_array_to_tensor_flat(tensor_flat_to_int_array(psi, N), N)
        assert np.max(np.abs(back - psi)) <= 1e-15

    @pytest.mark.parametrize("N", [2, 4, 7])
    def test_spot_check_definitions(self, N):
        """抽样 100 个 f：手工按位计算 s，与 s_array 对（C-P 定义式比对）。"""
        rng = np.random.default_rng(2000 + N)
        tab = s_array(N)
        for f in rng.integers(0, 2**N, size=100):
            f = int(f)
            sig = [(f >> (N - 1 - j)) & 1 for j in range(N)]   # 张量轴 j=格点 j
            s_manual = sum((1 - sig[j]) << j for j in range(N))
            assert tab[f] == s_manual
            assert int_to_sigma(s_manual, N) == tuple(sig)
            assert sigma_to_int(sig) == s_manual

    def test_example_n2(self):
        # N=2: f=0b10（格点0=最高位=1=↓, 格点1=0=↑）-> b=(0,1) -> s=0*1+1*2=2
        assert s_array(2)[0b10] == 2
        # f=0b01（格点0=0=↑, 格点1=1=↓）-> b=(1,0) -> s=1
        assert s_array(2)[0b01] == 1

    def test_shape_and_validation(self):
        with pytest.raises(ValueError):
            tensor_flat_to_int_array(np.zeros(7), 3)
        with pytest.raises(ValueError):
            int_to_sigma(4, 2)
        with pytest.raises(ValueError):
            int_to_sigma(1.0, 3)   # 非 int
        with pytest.raises(ValueError):
            sigma_to_int((0, 2))
        with pytest.raises(ValueError):
            s_array(0)


class TestSector:
    def test_popcount(self):
        b = sector_basis(4, 2)
        assert all(bin(int(x)).count("1") == 2 for x in b)
        assert len(b) == 6
        assert list(b) == sorted(b)

    def test_sz0_middle(self):
        b = sector_basis(6, 3)
        assert len(b) == 20

    def test_validation(self):
        with pytest.raises(ValueError):
            sector_basis(4, 5)
        with pytest.raises(ValueError):
            sector_basis(True, 2)
