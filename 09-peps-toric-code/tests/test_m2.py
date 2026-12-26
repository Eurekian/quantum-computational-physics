# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""M2 测试：3.2 拓扑简并——W 表、简并度、(3,4)、错误标记负向测试。"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src import ground, lattice, ops
from ref import ref_bruteforce, ref_dense_ed


def test_W_table_four_ground_states():
    G, info = ground.ground_states_W(3, 3)
    w = lattice.w_loop_masks(3, 3)
    base = np.arange(2 ** 18, dtype=np.int64)
    table = {}
    for (p, q), psi in G.items():          # 键 (p,q) = (<W_y>, <W_x>)，见 ground.py 文档
        wx = float(np.dot(psi, psi[base ^ np.int64(w["Wx"])]))
        wy = float(np.dot(psi, psi[base ^ np.int64(w["Wy"])]))
        table[(q, p)] = (wx, wy)           # 报告口径：(⟨W_x⟩,⟨W_y⟩)
        assert abs(wx - q) < 1e-14 and abs(wy - p) < 1e-14
        assert abs(ops.energy(psi, 3, 3, True) - (-18.0)) < 1e-12
    assert sorted(table.keys()) == sorted([(a, b) for a in (1, -1) for b in (1, -1)])
    # 两两正交
    keys = sorted(G)
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1:]:
            assert abs(float(np.dot(G[k1], G[k2]))) < 1e-14


def test_degeneracy_3x4():
    # 式(5)与简并度：src GF(2) 与 ref 暴力枚举一致
    n, nv, _ = lattice.counts(3, 4, True)
    assert n == 24 and nv == 12
    assert ground.cycle_space_dim(3, 4, True) == n - nv + 1 == 13
    r = ref_bruteforce.count_and_sectors(3, 4, True)
    assert r["closed"] == 8192
    assert r["n_sectors"] == 4
    assert set(r["sectors"].values()) == {2048}      # 四扇区等大
    # OBC 3x4（疑义B：公式同样适用）
    assert ground.cycle_space_dim(3, 4, False) == 17 - 12 + 1 == 6
    assert ref_bruteforce.count_and_sectors(3, 4, False)["closed"] == 64


def test_wrong_marked_states_negative():
    """规格 3.2(b) 警告：σx 圈宇称分类的类态不是基态：⟨ΣB_p⟩=1，E=−10。"""
    C, S = ground.bad_sigma_x_marked_states(3, 3)
    for k in sorted(C):
        av = ops.expect_Av(C[k], 3, 3, True)
        bp = ops.expect_Bp(C[k], 3, 3, True)
        assert abs(sum(av.values()) - 9.0) < 1e-12    # A_v 条件仍满足（都是闭圈叠加）
        assert abs(sum(bp.values()) - 1.0) < 1e-12, \
            f"⟨ΣB_p⟩ 应为 1，实测 {sum(bp.values())}"
        assert abs(ops.energy(C[k], 3, 3, True) - (-10.0)) < 1e-12
    # 非本征态的直接证据：B_p 作用后不平行于原态
    psi = C[(0, 0)]
    masks = ops.operator_masks(3, 3, True)
    base = np.arange(psi.size, dtype=np.int64)
    flipped = psi[base ^ np.int64(masks["Bp"][0])]
    assert abs(float(np.dot(psi, flipped)) - 1.0) > 1e-10   # <B_p>≠±1 → 非本征态
    # 符号态补充：全加号态意外等于正确基态，其余不是
    for k in sorted(S):
        e = ops.energy(S[k], 3, 3, True)
        if k == (0, 0):
            assert abs(e + 18.0) < 1e-12
        else:
            assert abs(e + 18.0) > 1e-6


def test_Phi_equals_single_sector():
    """四态等权和 Phi = |S_00>（推导：仅全 + 号存活）。"""
    G, _ = ground.ground_states_W(3, 3)
    S = ground.sector_states(3, 3)
    phi = ground.phi_four(G)
    assert np.max(np.abs(phi - S[(0, 0)])) < 1e-14


def test_sectors_equal_size_3x3():
    S = ground.sector_states(3, 3)
    assert all(int(np.sum(v != 0)) == 256 for v in S.values())
    assert sum(int(np.sum(v != 0)) for v in S.values()) == 1024
