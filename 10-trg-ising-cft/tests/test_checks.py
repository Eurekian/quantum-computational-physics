# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""校检 1-5 + M1/M2 闸门 + 独立参考对拍（pytest）。

每条测试注明：校什么 / 期望 / 针对的错误类型（与 conventions 校检矩阵对应）。
运行：cd 10-trg-ising-cft && python -m pytest tests/ -v
"""
import sys
import os
import math

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from trg.model import BETA_C, initial_tensor                      # noqa: E402
from trg.exact import (brute_force_partition, contract_torus_exact,  # noqa: E402
                       onsager_free_energy)
from trg import rg as RG                                            # noqa: E402
from trg import transfer as XF                                      # noqa: E402
import ref_ising as REF                                             # noqa: E402


# ---------------------------------------------------------------- 独立参考
def test_tensor_two_constructions_agree():
    """校什么：式(2) 16 分量硬编码 == 解析式 e^{β(σu+σd)(σl+σr)}。
    期望：逐元素相等（1e-12）。针对：张量定义抄写错误（错误类 A）。"""
    for b in (0.01, 0.3, BETA_C, 0.6):
        assert np.allclose(initial_tensor(b), REF.tensor_analytic(b), atol=1e-12)


def test_brute_two_paths_agree():
    """校什么：位枚举暴力 vs 行转移暴力（两条独立代码路径）。
    期望：相对差 <1e-12。针对：暴力实现自身笔误（错误类 I）。"""
    for L in (2, 3, 4):
        for b in (0.3, BETA_C):
            z1 = brute_force_partition(L, b)
            z2 = REF.brute_Z_transfer(L, b)
            assert abs(z1 / z2 - 1) < 1e-12, (L, b, z1, z2)


def test_tn_contraction_two_paths_agree():
    """校什么：src 行转移收缩 vs 独立逐点枚举收缩（用独立构造的张量）。
    期望：相对差 <1e-12。针对：收缩顺序/连边错误（错误类 A）。"""
    for L in (2, 3):
        for b in (0.3, BETA_C):
            z1 = contract_torus_exact(L, b)
            z2 = REF.tn_contract_sitechain(L, b)
            assert abs(z1 / z2 - 1) < 1e-12


def test_onsager_two_paths_agree():
    """校什么：中点网格 vs scipy 自适应积分。
    期望：差 <1e-6。针对：积分实现错误（错误类 B）。"""
    for b in (0.3, BETA_C, 0.6):
        assert abs(onsager_free_energy(b) - REF.onsager_dblquad(b)) < 1e-6


# ---------------------------------------------------------------- 校检 1
def test_check1_small_lattice():
    """校检1：Z_TN/Z_Ising 开 N 次方随 L 收敛；L=2 β=0.3 比值≈20.239（标准构造）。
    针对：式(2)指标写反、环面连边错（错误类 A）。"""
    prev = {}
    for L in (2, 3, 4):
        for b in (0.3, 0.44, 0.6):
            r = contract_torus_exact(L, b) / brute_force_partition(L, b)
            rn = r ** (1.0 / (L * L))
            assert abs(rn - 1.0) > 1e-6          # 比值本身不是 1
            if b in prev:
                # 相邻 L 的每格点常数变化有界且收敛（不指数增长）；
                # beta=0.3 的 L2->L3 有 ~0.05 的有限尺寸跳变
                assert abs(rn - prev[b]) < 0.06, (L, b, rn, prev[b])
            prev[b] = rn
    r2 = contract_torus_exact(2, 0.3) / brute_force_partition(2, 0.3)
    assert abs(r2 - 20.239) < 0.02


# ---------------------------------------------------------------- 校检 2
def test_check2_high_temp():
    """校检2：β=0.01 精确解给 0.69325（低温展开版会给 0.3466）。
    针对：自由能公式用错（错误类 B）。"""
    fe = onsager_free_energy(0.01)
    assert abs(fe - 0.69325) < 2e-4
    assert abs(fe - math.log(2)) < 1e-3


# ---------------------------------------------------------------- 校检 3
def test_check3_lambda_sequence():
    """校检3：ln λ_k 首轮大、k≥3 稳定于 −0.64±0.02；张量范数有界。
    针对：忘记重整化、除数用错（错误类 C）。"""
    res = RG.trg_iterate(BETA_C, 16, 12)
    assert res.ln_trM[0] > 5                        # 首轮很大（未归一初态）
    tail = np.array(res.ln_trM[2:])
    assert np.all(np.abs(tail + 0.64) < 0.02), tail
    # 第 1 轮除法前 max|T'|~37 属正常（初态未归一），此后应 O(1)
    assert all(np.isfinite(m) for m in res.max_abs)
    assert max(res.max_abs[1:]) < 10


def test_check3_mutant_overflow():
    """mutant：renorm=False 时应在 ~10 轮内 max|T| 爆炸（标准：约第 7 轮 inf）。"""
    res = RG.trg_iterate(BETA_C, 16, 12, renorm=False)
    assert max(res.max_abs) > 1e100 or not all(np.isfinite(res.max_abs))


# ---------------------------------------------------------------- M1 闸门
def test_m1_free_energy_vs_onsager():
    """M1：式(3) 自由能 vs Onsager（D=16 全曲线抽样）。期望：相对误差 <1e-3。
    针对：TRG 三步任何数值错误、记账错误（错误类 C/D）。"""
    for b in (0.2, 0.35, BETA_C, 0.55, 0.75):
        res = RG.trg_iterate(b, 16, 25)
        fe = res.free_energy_hw
        fon = onsager_free_energy(b)
        assert abs(fe - fon) / max(abs(fon), 1e-9) < 1e-3, (b, fe, fon)


def test_m1_exact_rg_map():
    """RG 映射精确性：L=2（一步）与 L=4（两步）环面上 Z 不变（含记账），1e-12。"""
    for beta in (0.3, BETA_C):
        # L=2: 一步, 剩 2 个粗格点(交叉互连)
        Z0 = contract_torus_exact(2, beta)
        Tp, grades1 = RG.trg_step(initial_tensor(beta), None, 4)
        g = np.trace(RG.build_M_uniform(Tp)) ** 0.25
        Z1 = float(np.einsum("abcd,cdab->", Tp / g, Tp / g))
        assert abs(g ** 2 * Z1 / Z0 - 1) < 1e-12
        # L=4: 两步, 剩 4 个粗格点 = 旋转系 2x2 环面(行转移收缩)
        Z04 = contract_torus_exact(4, beta)
        T1 = Tp / g
        Tp2, _ = RG.trg_step(T1, grades1, 16)
        g2 = np.trace(RG.build_M_uniform(Tp2)) ** 0.25
        Zfin = contract_torus_exact(2, beta, T=Tp2 / g2)
        rec = (g ** 8) * (g2 ** 4) * Zfin
        assert abs(rec / Z04 - 1) < 1e-12, (beta, rec, Z04)


def test_transfer_R_is_strip_transfer():
    """R 的正确性：tr(R^L) = Z_TN(2xL)（L=1..3），1e-12。针对：M/R 组装腿序错（错误类 D）。"""
    from trg.exact import contract_torus_exact_w
    T = initial_tensor(BETA_C)
    R = XF.row_transfer(T)
    for L in (1, 2, 3):
        trRL = float(np.trace(np.linalg.matrix_power(R, L)))
        Ztn = contract_torus_exact_w(2, L, BETA_C)
        assert abs(trRL / Ztn - 1) < 1e-12


# ---------------------------------------------------------------- 校检 4 + M2
def test_check4_central_charge():
    """校检4：D≥16 时第 5–10 轮 c ∈ 0.50±0.01（用 c=(6/π)(lnλ0−lnλnorm) 口径）。
    针对：λ_norm 取错轮次、M 组装错误（错误类 D）。"""
    for Dcut in (16, 32):
        T = initial_tensor(BETA_C); grades = None
        cs = []
        for k in range(1, 11):
            Tp, grades = RG.trg_step(T, grades, Dcut)
            ln_trM_raw = math.log(float(np.trace(RG.build_M_uniform(Tp))))
            T = Tp / math.exp(ln_trM_raw / 4)
            if 5 <= k <= 10:
                d = XF.cft_data(T, grades, n_eig=30, ln_trM_raw=ln_trM_raw)
                cs.append(d["c_variants"]["cC_full"])
        assert all(abs(c - 0.5) < 0.01 for c in cs), (Dcut, cs)


def test_m2_cft_reference_values():
    """M2：D=32 第 7 轮 c=0.4995±0.005、Δσ=0.125±0.001、Δε=1.000±0.01（规格参考值）。"""
    T = initial_tensor(BETA_C); grades = None
    for k in range(1, 8):
        Tp, grades = RG.trg_step(T, grades, 32)
        ln_trM_raw = math.log(float(np.trace(RG.build_M_uniform(Tp))))
        T = Tp / math.exp(ln_trM_raw / 4)
    d = XF.cft_data(T, grades, n_eig=30, ln_trM_raw=ln_trM_raw)
    assert abs(d["c_variants"]["cC_full"] - 0.4995) < 0.005
    assert abs(d["Delta_odd"][0] - 0.125) < 0.001
    assert abs(d["Delta_even"][1] - 1.0) < 0.01
    assert abs(d["Delta_even"][0]) < 1e-9            # 恒等算符


# ---------------------------------------------------------------- 校检 5
def test_check5_spectrum_completeness():
    """校检5：本征值个数 = min(块维数, 30)；第 1 轮（D=4）恰为 8；偶块最低 Δ=0。
    针对：奇偶分块取错、本征值截断过狠（错误类 E）。"""
    T = initial_tensor(BETA_C); grades = None
    for k in range(1, 7):
        Tp, grades = RG.trg_step(T, grades, 32)
        ln_trM_raw = math.log(float(np.trace(RG.build_M_uniform(Tp))))
        T = Tp / math.exp(ln_trM_raw / 4)
        d = XF.cft_data(T, grades, n_eig=30)
        assert d["n_even"] == min(d["dim_even"], 30)
        assert d["n_odd"] == min(d["dim_odd"], 30)
        assert d["leakage"] < 1e-10
        assert abs(d["Delta_even"][0]) < 1e-9
        if k == 1:
            assert Tp.shape[0] == 4
            assert d["dim_even"] == 8 and d["n_even"] == 8


# ---------------------------------------------------------------- 接口约定
def test_unknown_kwargs_raise():
    """接口接口约定 未知取值必须 raise（用户纪律：测试钩子白名单）。"""
    with pytest.raises(ValueError):
        initial_tensor(0.4, mutant="nonexistent")
    with pytest.raises(ValueError):
        RG.trg_step(np.ones((2, 2, 2, 2)), None, 4, mode="bogus")
    with pytest.raises(ValueError):
        RG.svd_split(np.eye(4), 2, mode="wild")
