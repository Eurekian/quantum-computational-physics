# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""ED 模块测试：conventions 表 A 锚点复现（C10 的 ED 部分）。"""
import numpy as np
import pytest

from src import ed
from tests import ref_impl as R


# ---------------- A1/A9：基态能量锚点 ----------------
ANCHORS = [
    (2, 0.0, -0.7500000000),
    (4, 0.0, -1.6160254038),
    (6, 0.0, -2.4935771339),
    (8, 0.0, -3.3749325988),
    (10, 0.0, -4.2580352073),
    (8, 0.3, -3.3775801250),
    (10, 0.3, -4.2611155643),
    (8, 0.5, -3.3822792862),
    (10, 0.5, -4.2665824502),
    (12, 0.3, -5.1455425715),
]


@pytest.mark.parametrize("N,g,E0", ANCHORS)
def test_e0_anchors(N, g, E0):
    w, _ = ed.ed_ground(N, g)
    assert w[0] == pytest.approx(E0, abs=1e-9), (N, g)


def test_e0_sparse_matches_dense():
    w1, _ = ed.ed_ground(12, 0.3)                    # 走稀疏分支（dim=4096）
    w2, _ = ed.ed_ground(12, 0.3, n_up=6)            # 扇区稠密分支
    assert w1[0] == pytest.approx(w2[0], abs=1e-9)
    assert w1[0] == pytest.approx(-5.1455425715, abs=1e-8)


# ---------------- A4：全空间 == Sz=0 扇区 ----------------
@pytest.mark.parametrize("N", [8, 10])
@pytest.mark.parametrize("g", [0.3, 0.5])
def test_full_equals_sector(N, g):
    wf, _ = ed.ed_ground(N, g)
    ws, _ = ed.ed_ground(N, g, n_up=N // 2)
    assert wf[0] == pytest.approx(ws[0], abs=1e-12)


# ---------------- A3/A10：⟨X⟩ ----------------
@pytest.mark.parametrize("N,sign", [(6, -1), (8, +1), (10, -1), (12, +1)])
def test_X_parity_g0(N, sign):
    w, v = ed.ed_ground(N, 0.0)
    x = float(np.real(v[:, 0] @ (ed.obs_X(N) @ v[:, 0])))
    assert x == pytest.approx(sign, abs=1e-9)


def test_X_values_g_nonzero():
    for g, val in [(0.3, 0.9946884686), (0.5, 0.9853496416)]:
        w, v = ed.ed_ground(8, g)
        x = float(np.real(v[:, 0] @ (ed.obs_X(8) @ v[:, 0])))
        assert x == pytest.approx(val, abs=1e-8)
    # 谱对称：g=±0.3 的 ⟨X⟩ 完全相同（核心步骤 说法）
    vals = []
    for g in (0.3, -0.3):
        w, v = ed.ed_ground(8, g)
        vals.append(float(np.real(v[:, 0] @ (ed.obs_X(8) @ v[:, 0]))))
    assert vals[0] == pytest.approx(vals[1], abs=1e-10)


# ---------------- B3 替代：⟨ZZZ⟩ 随 g 变号 ----------------
def test_ZZZ_sign():
    ZZZ = ed.obs_ZZZ(8)
    vals = []
    for g in (0.3, -0.3):
        w, v = ed.ed_ground(8, g)
        vals.append(float(np.real(v[:, 0] @ (ZZZ @ v[:, 0]))))
    assert vals[0] == pytest.approx(-0.0176399769, abs=1e-8)
    assert vals[1] == pytest.approx(+0.0176399769, abs=1e-8)


# ---------------- A2：N=8 g=0 扇区最低四能级 ----------------
def test_sector_levels_g0():
    w, _ = ed.ed_ground(8, 0.0, n_up=4, k=4)
    for got, ref in zip(w, [-3.3749, -2.9822, -2.5037, -2.3338]):
        assert got == pytest.approx(ref, abs=2e-4)


# ---------------- A8：g=0 纠缠熵 ----------------
def test_schmidt_g0():
    w, v = ed.ed_ground(10, 0.0)
    s = ed.schmidt_spectrum(v[:, 0], 10, 5)
    p = s**2 / (s**2).sum()
    S = float(-(p[p > 1e-12] * np.log(p[p > 1e-12])).sum())
    assert S == pytest.approx(0.7378694354, abs=1e-8)
    assert int((p > 1e-12).sum()) == 26


# ---------------- A7：二聚体能量 ----------------
def test_dimer_energy():
    v = ed.dimer_vec(8)
    E = v @ ed.build_h_dense(8, 0.3) @ v
    assert E == pytest.approx(-3.0, abs=1e-12)


# ---------------- A5：XHX = H(−g) ----------------
def test_XHX():
    H = ed.build_h_dense(6, 0.3)
    X = np.asarray(ed.obs_X(6).todense())
    assert np.abs(X @ H @ X - ed.build_h_dense(6, -0.3)).max() < 1e-13


# ---------------- C4 解析式：max|[H,X]| = g(N−2)/4 ----------------
@pytest.mark.parametrize("N,g", [(6, 0.3), (6, 0.5), (8, 0.3)])
def test_commutator_formula(N, g):
    """max|[H,X]| = g(N-2)/4；标准表 0.300/0.500 即 N=6 的值。"""
    H = ed.build_h_dense(N, g)
    X = np.asarray(ed.obs_X(N).todense())
    assert np.abs(X @ H - H @ X).max() == pytest.approx(g * (N - 2) / 4, abs=1e-12)


# ---------------- src ED vs 独立参考 ED（C10） ----------------
@pytest.mark.parametrize("N,g", [(6, 0.3), (8, 0.0), (8, 0.5), (10, 0.3)])
def test_src_ed_vs_ref(N, g):
    H1 = ed.build_h_dense(N, g)
    H2 = R.ref_build_h_dense(N, g)
    assert np.abs(H1 - H2).max() < 1e-13


# ---------------- B5：扇区交叉（只测 N=8，扫描较慢） ----------------
def test_sector_crossing_n8():
    gstar = ed.sector_crossing(8, 0.5, 2.0, 0.02)
    assert gstar is not None
    assert gstar == pytest.approx(1.05, abs=0.02)
