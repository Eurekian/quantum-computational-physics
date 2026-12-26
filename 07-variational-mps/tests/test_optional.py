# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""拓展模块测试（C14–C17 + 各自的解析锚点）。"""
import numpy as np
import pytest

from src import ed, mps, mpo
from src.optional import compress, excited, idmrg, pbc


# ---------------- C14：PBC 去重陷阱与盲区 ----------------
def test_pbc_dedup_traps():
    """基准实验拓展实验 1：不去重时 N=2 偏差 0.5、N=3 偏差 0.075。"""
    d2 = np.abs(pbc.pbc_h_dense(2, 0.0, dedup=True) - pbc.pbc_h_dense(2, 0.0, dedup=False)).max()
    d3 = np.abs(pbc.pbc_h_dense(3, 0.3, dedup=True) - pbc.pbc_h_dense(3, 0.3, dedup=False)).max()
    assert d2 == pytest.approx(0.5, abs=1e-12)
    assert d3 == pytest.approx(0.075, abs=1e-12)


def test_pbc_n6_blindness():
    """N=6 的 PBC 在 Sz=0 扇区三体算符恒零；N=8 不然。"""
    assert pbc.pbc_zzz_diag_zero_in_sector(6, 3)
    assert not pbc.pbc_zzz_diag_zero_in_sector(8, 4)
    e6_0 = float(pbc.pbc_ground_ed(6, 0.0, n_up=3)[0][0])
    e6_3 = float(pbc.pbc_ground_ed(6, 0.3, n_up=3)[0][0])
    assert abs(e6_3 - e6_0) < 1e-12
    e8_0 = float(pbc.pbc_ground_ed(8, 0.0, n_up=4)[0][0])
    e8_3 = float(pbc.pbc_ground_ed(8, 0.3, n_up=4)[0][0])
    assert abs(e8_3 - e8_0) > 1e-5


def test_pbc_generalized_vs_ed():
    """χ=16（N=8 PBC 的精确秩）应达到 ED 精度；N_eff≠I。"""
    N, g = 8, 0.3
    H = pbc.pbc_h_dense(N, g)
    E_ed = float(pbc.pbc_ground_ed(N, g)[0][0])
    out = pbc.pbc_sweep(pbc.pbc_random_mps(N, 16, seed=7), H, nsweep=15, tol=1e-13)
    assert out["E"] - E_ed == pytest.approx(0.0, abs=1e-10)
    assert max(out["cond_Neff"]) > 1e3          # N_eff 非单位阵
    # 忽略 N_eff 会明显错
    out2 = pbc.pbc_sweep(pbc.pbc_random_mps(N, 8, seed=7), H, nsweep=15,
                         tol=1e-13, use_neff=False)
    assert out2["E"] - E_ed > 0.1


# ---------------- C15：压缩 ----------------
def test_vec_to_mps_roundtrip():
    v = ed.ed_ground(8, 0.3)[1][:, 0]
    T = compress.vec_to_mps(v, 8, 16)
    assert np.abs(mps.mps_to_vec(T) - v).max() < 1e-12


def test_variational_not_worse_than_svd():
    """变分压缩（凸）不差于顺序 SVD（逐切口最优）：ΔE 与 1-F 均如此。"""
    N, g = 10, 0.0
    vecA = ed.ed_ground(N, g)[1][:, 0]
    H = ed.build_h_dense(N, g)
    E0 = float(ed.ed_ground(N, g)[0][0])
    TA = compress.vec_to_mps(vecA, N, 32)
    for chip in (4, 8):
        TBs = compress.svd_compress(TA, chip)
        var = compress.variational_compress(vecA, compress.vec_to_mps(vecA, N, chip),
                                            chip, nsweep=6)
        def dE(TB):
            v = mps.mps_to_vec(TB)
            v /= np.linalg.norm(v)
            return abs(float(np.real(np.vdot(v, H @ v))) - E0)
        assert dE(var["T"]) <= dE(TBs) + 1e-12
        vB = mps.mps_to_vec(TBs)
        f_svd = 1 - abs(np.vdot(vecA, vB)) ** 2 / (
            np.vdot(vecA, vecA).real * np.vdot(vB, vB).real)
        assert var["1-F"] <= f_svd + 1e-12


def test_evd_equivalence():
    TA = compress.vec_to_mps(ed.ed_ground(10, 0.0)[1][:, 0], 10, 32)
    r = compress.evd_equivalence_check(TA, 5)
    assert r["max_abs_diff"] < 1e-14
    assert r["S2_max_abs_diff"] < 1e-14
    assert r["trace_rho"] == pytest.approx(1.0, abs=1e-12)


# ---------------- C16：第一激发态 ----------------
def test_first_excited_n8():
    N, g = 8, 0.3
    Ws = mpo.build_mpo(N, g)
    H = ed.build_h_dense(N, g)
    w, V = ed.ed_ground(N, g, k=2)
    T0 = mps.sweep_2site(Ws, mps.dimer_mps(N), chimax=16, nsweep=12, tol=0)["T"]
    psi0 = mps.mps_to_vec(T0)
    psi0 /= np.linalg.norm(psi0)
    out = excited.first_excited(psi0, T0, H, chimax=16, nsweep=8)
    assert out["E"] - float(w[1]) == pytest.approx(0.0, abs=1e-9)
    assert out["overlap0"] < 1e-10


# ---------------- C17：转移矩阵能量公式 ----------------
def test_transfer_energy_product_states():
    up = np.zeros((1, 2, 1)); up[0, 1, 0] = 1.0
    dn = np.zeros((1, 2, 1)); dn[0, 0, 0] = 1.0
    assert idmrg.energy_per_site([up, dn] * 3, 0.0)["E_per_site"] == pytest.approx(-0.25, abs=1e-12)
    assert idmrg.energy_per_site([up, up] * 3, 0.0)["E_per_site"] == pytest.approx(0.25, abs=1e-12)
    # Néel 态上三体项交替抵消
    assert idmrg.energy_per_site([up, dn] * 3, 1.0)["E_per_site"] == pytest.approx(-0.25, abs=1e-12)
