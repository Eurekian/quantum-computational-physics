# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""MPS 核心测试：C5（正则形式）、C6/C6'（期望值恒等式与归一化）、C7（N=2 逐元素 +
维数边界）、B1/B3/B4（方法学锚点）、mutant 破坏实验、观测量。"""
import numpy as np
import pytest

from src import ed, mpo, mps
from src.lattops import SX

SEED = 20261102


# ---------------- 基础：dimer_mps 与 ED 二聚体矢量一致 ----------------
def test_dimer_mps_matches_ed_vector():
    T = mps.dimer_mps(8)
    v1 = mps.mps_to_vec(T)
    v2 = ed.dimer_vec(8)
    assert abs(abs(np.vdot(v1, v2)) - 1.0) < 1e-12   # 允许整体相位
    assert np.abs(np.vdot(v1, v1) - 1).max() < 1e-12


# ---------------- C5：正则化不改态 + 残差机器精度 ----------------
def test_canonicalization_gauge_invariance():
    T = mps.random_mps(8, 4, seed=SEED)
    Ws = mpo.build_mpo(8, 0.3)
    E0 = mps.energy(T, Ws)
    v0 = mps.mps_to_vec(T)
    for center in (0, 3, 7):
        T2 = [t.copy() for t in T]
        mps.canonicalize(T2, center)
        assert mps.energy(T2, Ws) == pytest.approx(E0, abs=1e-13)
        v2 = mps.mps_to_vec(T2)
        assert abs(abs(np.vdot(v0, v2)) - np.vdot(v0, v0)) < 1e-12
        lres, rres = mps.canonical_residuals(T2, center)
        assert lres < 1e-13 and rres < 1e-13


def test_scale_gauge_invariance():
    T = mps.random_mps(6, 3, seed=7)
    Ws = mpo.build_mpo(6, 0.3)
    E = mps.energy(T, Ws)
    T[3] = T[3] * 2.5
    assert mps.energy(T, Ws) == pytest.approx(E, abs=1e-13)


# ---------------- C6/C6'：⟨θ|H_eff|θ⟩ = ⟨ψ|H|ψ⟩（无条件）与归一化比值（仅正则） ----------------
@pytest.mark.parametrize("center", [0, 2, 4, 6])
def test_theta_expectation_identity_canonical(center):
    N = 8
    T = mps.random_mps(N, 3, seed=SEED)
    mps.canonicalize(T, center)
    Ws = mpo.build_mpo(N, 0.3)
    HL, HR = mps.init_environments(Ws, T)
    v = mps.mps_to_vec(T)
    H = ed.build_h_dense(N, 0.3)
    full_num = np.real(np.vdot(v, H @ v))
    theta = T[center]
    loc = mps.theta_expect(HL[center], [Ws[center]], HR[center], theta, two_site=False)
    assert loc == pytest.approx(full_num, rel=1e-12, abs=1e-13)


def test_theta_expectation_identity_broken_gauge():
    """非正则姿态（只左正则化）：恒等式仍成立（两边未归一化）。"""
    N = 8
    T = mps.random_mps(N, 3, seed=SEED)
    for j in range(N - 1):                      # 只做左正则化，中心在 N-1
        mps._qr_push_right(T, j)
    Ws = mpo.build_mpo(N, 0.3)
    HL, HR = mps.init_environments(Ws, T)
    v = mps.mps_to_vec(T)
    H = ed.build_h_dense(N, 0.3)
    full_num = np.real(np.vdot(v, H @ v))
    j = 4
    loc = mps.theta_expect(HL[j], [Ws[j]], HR[j], T[j], two_site=False)
    assert loc == pytest.approx(full_num, rel=1e-12, abs=1e-13)


def test_normalized_ratio_only_in_canonical():
    """⟨θ|H_eff|θ⟩/⟨θ|θ⟩ vs ⟨ψ|H|ψ⟩/⟨ψ|ψ⟩：正则时相等；破坏正则后明显偏离。"""
    N = 8
    Ws = mpo.build_mpo(N, 0.3)
    H = ed.build_h_dense(N, 0.3)
    j = 4

    def ratios(T):
        HL, HR = mps.init_environments(Ws, T)
        v = mps.mps_to_vec(T)
        num = np.real(np.vdot(v, H @ v))
        den = np.real(np.vdot(v, v))
        loc = mps.theta_expect(HL[j], [Ws[j]], HR[j], T[j], two_site=False)
        lden = float(np.real(np.vdot(T[j].reshape(-1), T[j].reshape(-1))))
        return loc / lden, num / den

    T = mps.random_mps(N, 3, seed=SEED)
    mps.canonicalize(T, j)
    r_loc, r_full = ratios(T)
    assert r_loc == pytest.approx(r_full, rel=1e-12)

    T2 = mps.random_mps(N, 3, seed=SEED)     # 未正则化（random_mps 只右正则）
    T2[j] = T2[j] * 3.0                       # 破坏：中心范数失配
    r_loc2, r_full2 = ratios(T2)
    assert abs(r_loc2 - r_full2) > 1e-3      # 明显不等


# ---------------- C7：N=2 逐元素 + 维数边界表 ----------------
def test_heff_equals_dense_h_N2():
    """N=2、χ=1：2-site H_eff 恰为整条链的 H（4×4），逐元素相等。"""
    T = mps.random_mps(2, 1, seed=3)
    Ws = mpo.build_mpo(2, 0.3)
    HL, HR = mps.init_environments(Ws, T)
    H2 = mps.heff_dense(HL[0], [Ws[0], Ws[1]], HR[1], two_site=True)
    Href = ed.build_h_dense(2, 0.3)
    assert H2.shape == (4, 4)
    assert np.abs(H2 - Href).max() < 1e-13


def test_heff_dimensions_table():
    """dim H_eff 与 dim H 的边界（核心步骤：χ=1 时 1-site 维数 χ²d=2、2-site χ²d²=4）。

    dim H_eff 只依赖局域键维（K8），与 N 无关；dim H = 2^N 指数增长。
    """
    rows = []
    for N in (2, 3, 4):
        T = [np.ones((1, 2, 1)) / np.sqrt(2) for _ in range(N)]
        Ws = mpo.build_mpo(N, 0.3)
        HL, HR = mps.init_environments(Ws, T)
        d1 = mps.heff_dense(HL[1], [Ws[1]], HR[1], two_site=False).shape[0]
        d2 = mps.heff_dense(HL[0], [Ws[0], Ws[1]], HR[1], two_site=True).shape[0]
        rows.append((N, d1, d2, 2**N))
    assert rows == [(2, 2, 4, 4), (3, 2, 4, 8), (4, 2, 4, 16)]


# ---------------- B1：幻灯片演示复现（N=6 Heisenberg χ=4 1-site） ----------------
def test_sweep_smoke():
    Ws = mpo.build_mpo(6, 0.0)
    T = mps.random_mps(6, 4, seed=SEED)
    out = mps.sweep_1site(Ws, T, nsweep=40, tol=1e-12)
    assert out["E"] == pytest.approx(-2.4925417895, abs=1e-7)
    assert out["E"] >= -2.4935771339 - 1e-10        # 变分上界（校检3）


# ---------------- B3/B4：N=8 g=0.3 二聚体初态 ----------------
def test_dimer_initial_energy():
    T = mps.dimer_mps(8)
    Ws = mpo.build_mpo(8, 0.3)
    assert mps.energy(T, Ws) == pytest.approx(-3.0, abs=1e-12)


def test_1site_stagnation():
    """1-site 卡在 χ=2 流形，且结果依赖张量代表（1-site 是张量空间的坐标下降）。

    (a) 规范形式（通用轨迹）：→ -3.2108099（与教师参考解 -3.211 一致）；
        中间有一个假平台 -3.10687（第 1–12 轮），1e-12 判据会在此误停；
    (b) 手写张量代表（同一物理态）：→ -3.0033667（对称鞍点）。
    两者都远高于 E0，键维恒为 2。
    """
    Ws = mpo.build_mpo(8, 0.3)
    E0 = -3.3775801250
    hist = []
    out = mps.sweep_1site(Ws, mps.dimer_mps(8), nsweep=200, tol=1e-14, E_hist=hist)
    assert out["E"] == pytest.approx(-3.2108099, abs=1e-6)
    assert max(out["bond_dims"]) == 2
    assert out["E"] > E0 + 0.1
    assert any(abs(e + 3.10687) < 2e-5 for e in hist)   # 假平台确实存在

    out_h = mps.sweep_1site(Ws, mps.dimer_mps(8, gauge="hand"), nsweep=60, tol=1e-14)
    assert out_h["E"] == pytest.approx(-3.0033667456, abs=1e-6)

    out_r = mps.sweep_1site(Ws, mps.random_mps(8, 2, seed=123), nsweep=200, tol=1e-14)
    assert out_r["E"] == pytest.approx(-3.2108, abs=2e-3)


@pytest.mark.parametrize("chimax,Eref,tol", [
    (2, -3.1896254953, 2e-3),
    (4, -3.3744029838, 2e-4),
    (8, -3.3775769190, 2e-5),
    (16, -3.3775801250, 1e-9),
])
def test_2site_table(chimax, Eref, tol):
    Ws = mpo.build_mpo(8, 0.3)
    T = mps.dimer_mps(8)
    out = mps.sweep_2site(Ws, T, chimax=chimax, nsweep=12, tol=0)
    assert out["E"] == pytest.approx(Eref, abs=tol), f"χmax={chimax}: {out['E']}"
    assert max(out["bond_dims"]) <= chimax
    assert out["E"] >= -3.3775801250 - 1e-9


def test_2site_bond_growth():
    """2-site 确实增大键维：χmax=16 时中间键达到 16。"""
    Ws = mpo.build_mpo(8, 0.3)
    T = mps.dimer_mps(8)
    out = mps.sweep_2site(Ws, T, chimax=16, nsweep=12, tol=0)
    assert max(out["bond_dims"]) == 16


# ---------------- 观测量（校检2 的 MPS 侧） ----------------
def test_ground_state_observables():
    Ws = mpo.build_mpo(8, 0.3)
    T = mps.dimer_mps(8)
    out = mps.sweep_2site(Ws, T, chimax=16, nsweep=12, tol=0)
    Tg = out["T"]
    Wx = [SX.reshape(1, 2, 1, 2).astype(complex) for _ in range(8)]
    Wz = mpo.build_mpo_zzz(8)               # 纯 Σ S^zS^zS^z（不含两体）
    assert mps.expect_mpo(Tg, Wx) == pytest.approx(0.9946884686, abs=1e-9)
    assert mps.expect_mpo(Tg, Wz) == pytest.approx(-0.0176399769, abs=1e-9)
    # Schmidt 熵与 ED 一致（N=8 中切：左侧格点 0..3）
    s_ED = ed.schmidt_spectrum(ed.ed_ground(8, 0.3)[1][:, 0], 8, 4)
    _, S_mps = mps.schmidt_mps(Tg, 4)
    p = s_ED**2 / (s_ED**2).sum()
    S_ED = float(-(p[p > 1e-14] * np.log(p[p > 1e-14])).sum())
    assert S_mps == pytest.approx(S_ED, abs=1e-8)


def test_mps_vec_ground_state_overlap():
    Ws = mpo.build_mpo(8, 0.3)
    T = mps.dimer_mps(8)
    out = mps.sweep_2site(Ws, T, chimax=16, nsweep=12, tol=0)
    v = mps.mps_to_vec(out["T"])
    _, vED = ed.ed_ground(8, 0.3)
    assert abs(abs(np.vdot(vED, v)) - 1.0) < 1e-7


# ---------------- mutant 破坏实验（C8） ----------------
def test_mutant_nocanon_breaks_canonicality():
    Ws = mpo.build_mpo(6, 0.3)
    T = mps.random_mps(6, 3, seed=11)
    T2 = [t.copy() for t in T]
    mps.canonicalize(T2, 3, mutant="nocanon")     # 等于没正则化
    lres, _ = mps.canonical_residuals(T2, 3)
    # random_mps 只右正则：中心 3 左侧应有大残差
    assert lres > 1e-6


def test_mutant_notrunc_grows_bond():
    Ws = mpo.build_mpo(8, 0.3)
    T = mps.dimer_mps(8)
    out = mps.sweep_2site(Ws, T, chimax=2, nsweep=1, tol=0, mutant="notrunc")
    assert max(out["bond_dims"]) > 2


def test_unknown_mutants_raise():
    with pytest.raises(ValueError):
        mps.sweep_1site([], [], nsweep=1, mutant="bogus")
    with pytest.raises(ValueError):
        mps.sweep_2site([], [], chimax=2, nsweep=1, mutant="bogus")


def test_nconlite_matches_heff():
    """用 nconlite 按文献的指标表组装 1-site H_eff，与 heff_dense 对拍。"""
    from src.nconlite import ncon
    N = 6
    Ws = mpo.build_mpo(N, 0.3)
    T = mps.random_mps(N, 3, seed=SEED)
    mps.canonicalize(T, 2)
    HL, HR = mps.init_environments(Ws, T)
    A = mps.heff_dense(HL[2], [Ws[2]], HR[2], two_site=False)
    B = ncon([HL[2], Ws[2], HR[2]], [[-1, 1, -4], [1, -5, 2, -2], [-6, 2, -3]])
    # NCon 输出序为 (-1,-2,...,-6) = (l,t,q,p,s,r)；H_eff 约定行=(l,s,r)、列=(p,t,q)
    B = B.transpose(0, 4, 5, 3, 1, 2).reshape(A.shape)
    assert np.abs(A - B).max() < 1e-14
