# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""DMRG 核心测试（主控所有）。

覆盖校检矩阵：#10（不截断=ED）、#11（χ=exact 重构波函数与 ED 重叠）、#13（χ=32 对拍
ED + sweep 单调）、#15（ε 语义）、#17（确定性）、#18（真截断维数不变量）——即两条
核验不变式（真截断、报 discarded weight）的机器验证。
"""
import numpy as np
import pytest

from src.block import initial_block
from src.dmrg import finite_dmrg, infinite_dmrg, single_dmrg_step
from src.ed import ground_state
from src.measure import measurement_sweep
from src.params import ModelParams
from src.schmidt import entropy_profile
from src.spinops import sm, sp, sz
from src.xxz_chain import hamiltonian_dense, hamiltonian_sector


def _ed_energy_full(N, J1, J2, delta):
    return float(ground_state(hamiltonian_dense(N, J1, J2, delta))[0])


def _ed_energy_sector(N, J1, J2, delta):
    return float(ground_state(hamiltonian_sector(N, J1, J2, delta))[0])


# ---------- 入口防御 ----------

def test_single_step_rejects_bad_args():
    p = ModelParams(N=4)
    s = e = initial_block()
    with pytest.raises(ValueError):
        single_dmrg_step(s, e, 16, p, keep="left")      # 未知 keep
    with pytest.raises(ValueError):
        single_dmrg_step(s, e, 0, p)                    # chi<1
    with pytest.raises(ValueError):
        infinite_dmrg(5, 16)                            # 奇数 N


# ---------- 校检 #10：不截断的 DMRG 链 == ED（核心实验 1 内核） ----------

@pytest.mark.parametrize("N", [4, 6, 8, 10])
@pytest.mark.parametrize("J2", [0.0, 0.3, 0.5])
def test_infinite_no_truncation_matches_ed(N, J2):
    """chi 超过一切块维数 → 无截断：每步超块能量 == 该尺寸开链 ED 精确基态能。"""
    p = ModelParams(N=N, J2=J2)
    res = infinite_dmrg(N, chi=10**6, params=p)
    for rec in res.records:
        n = rec["n"]
        e_ed = _ed_energy_full(n, 1.0, J2, 1.0)
        assert rec["E"] == pytest.approx(e_ed, abs=1e-10), (N, J2, n)
        assert rec["dw"] == pytest.approx(0.0, abs=1e-13)   # 无截断 → ε=0（校检 #15）


# ---------- 校检 #11：χ=exact 时重构波函数与 ED 重叠=1（转置/共轭类错误哨兵） ----------

def _grow_to_psi(N, J2):
    """手动跑 warmup 步（公开 API），返回最终超块平铺基态与两侧块。"""
    p = ModelParams(N=N, J2=J2)
    sys_b = env_b = initial_block()
    res = None
    while 2 * sys_b.length + 2 <= N:
        res = single_dmrg_step(sys_b, env_b, 10**6, p, keep="both", psi0=None if res is None else res.psi)
        sys_b, env_b = res.new_sys, res.new_env
    return res.psi, sys_b, env_b


@pytest.mark.parametrize("J2", [0.0, 0.3])
def test_wavefunction_reconstruction_overlap(J2):
    """N=8 无截断：DMRG 平铺态与 ED 态在比特反转置换下重叠=1。
    DMRG 平铺序 = sys_enl⊗env_enl，flat = Σ_k b_k·2^{N−1−k}；ED 整数序 s = Σ_k b_k·2^k。"""
    N = 8
    psi_dmrg, _, _ = _grow_to_psi(N, J2)
    psi_ed = ground_state(hamiltonian_dense(N, 1.0, J2, 1.0))[1]
    ov = 0.0
    for flat in range(2 ** N):
        s = sum(((flat >> (N - 1 - k)) & 1) << k for k in range(N))
        ov += psi_ed[s] * psi_dmrg[flat]
    assert abs(ov) >= 1.0 - 1e-10, f"重叠 {ov!r}"


# ---------- 校检 #18 + 不变式：必须真截断 ----------

def test_real_truncation_dimension_invariant():
    N, chi = 16, 4
    res = infinite_dmrg(N, chi, ModelParams(N=N))
    for rec in res.records:
        assert max(rec["chi_sys"], rec["chi_env"]) <= chi       # 维数不增长
        if rec["n"] >= 6:                                        # ℓ≥3 → 2^ℓ>4，必然发生截断
            assert rec["dw"] > 1e-12, "发生截断的步骤 ε 必须非零"
        else:
            assert rec["dw"] == pytest.approx(0.0, abs=1e-13)
    e0 = _ed_energy_sector(N, 1.0, 0.0, 1.0)
    assert res.records[-1]["E"] >= e0 - 1e-12                    # 变分性：截断能量偏高
    assert res.records[-1]["E"] > e0 + 1e-6                      # χ=4 确实截掉了东西


# ---------- 校检 #13：χ=32 对拍 ED（M3 闸门内核） ----------

def test_infinite_chi32_vs_ed_n16():
    N = 16
    e0 = _ed_energy_sector(N, 1.0, 0.0, 1.0)
    res = infinite_dmrg(N, 32, ModelParams(N=N))
    assert res.records[-1]["E"] == pytest.approx(e0, abs=1e-8)
    assert res.records[-1]["dw"] < 1e-8


def test_finite_mg_point_exact():
    """MG 点 N=16：E0 = −3/8·16 = −6.0（精确解，DMRG 应到机器精度）。"""
    res = finite_dmrg(16, 32, ModelParams(N=16, J2=0.5), nsweeps=4)
    assert res.energy == pytest.approx(-6.0, abs=1e-10)
    assert res.converged


def test_finite_n12_monotone_and_variational():
    N = 12
    e0 = _ed_energy_full(N, 1.0, 0.0, 1.0)
    res = finite_dmrg(N, 32, ModelParams(N=N), nsweeps=6)
    assert res.energy == pytest.approx(e0, abs=1e-9)
    emins = [r["E_min"] for r in res.sweep_records]
    assert all(emins[i + 1] <= emins[i] + 1e-11 for i in range(len(emins) - 1)), emins
    assert res.energy <= res.warmup_energy + 1e-12        # finite ≤ infinite（核心实验 4性质）
    assert res.discarded_weight < 1e-8


# ---------- 校检 #17：确定性 ----------

def test_bitwise_determinism():
    kw = dict(nsweeps=3)
    r1 = finite_dmrg(10, 6, ModelParams(N=10, J2=0.3), **kw)
    r2 = finite_dmrg(10, 6, ModelParams(N=10, J2=0.3), **kw)
    assert r1.sweep_records == r2.sweep_records            # 浮点逐位相等
    for j in r1.psi_by_pos:
        assert np.array_equal(r1.psi_by_pos[j], r2.psi_by_pos[j])


# ---------- 测量遍：键强 + 熵剖面（含强恒等式 Σ<S·S> = E @ J2=0） ----------

def test_measurement_sum_rule_and_entropy():
    N = 12
    p = ModelParams(N=N)
    fin = finite_dmrg(N, 32, p, nsweeps=4)
    m = measurement_sweep(fin.left_blocks, fin.right_blocks, N, 32, p, fin.psi_by_pos)
    # 1) J2=0 时 H = Σ_j S_j·S_{j+1} → Σ 键强 == 全链能量（强恒等式）
    assert float(m.bond_ss.sum()) == pytest.approx(fin.energy, abs=1e-8)
    # 2) 各位置超块能量一致（同一变分态的不同观察窗口）
    assert np.ptp(m.energies) < 1e-8
    # 3) 熵剖面：反射对称 + 与 ED 口径一致
    S = m.S_profile
    assert np.allclose(S, S[::-1], atol=1e-9)
    psi_ed = ground_state(hamiltonian_dense(N, 1.0, 0.0, 1.0))[1]
    assert np.allclose(S, entropy_profile(psi_ed, N), atol=1e-8)
    # 4) 首键与 ED 逐键值一致（抽查）：键 (0,1) 的 S·S 嵌入 = kron(键4x4, I_{2^(N-2)})
    bond4 = 0.5 * (np.kron(sp(), sm()) + np.kron(sm(), sp())) + np.kron(sz(), sz())
    op = np.kron(bond4, np.eye(2 ** (N - 2)))
    assert float(psi_ed @ (op @ psi_ed)) == pytest.approx(m.bond_ss[0], abs=1e-8)
