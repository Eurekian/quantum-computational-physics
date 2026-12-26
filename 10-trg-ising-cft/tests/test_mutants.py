# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""mutant 注入测试：故意把代码改错，校检必须失败（基准实验 §2.4 的"非平凡性自检"）。

每个 mutant 对应规格列出的错误类型：
- swap_lr_pattern : 式(2) 指标写反
- wrong_sign_diag : 对角符号错
- renorm=False    : 去掉第 3 步重整化
- mode='naive'    : 去掉简并处理/宇称纯化
"""
import sys
import os
import math

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from trg.model import BETA_C, initial_tensor                      # noqa: E402
from trg.exact import brute_force_partition, contract_torus_exact  # noqa: E402
from trg import rg as RG                                           # noqa: E402
from trg import transfer as XF                                      # noqa: E402


def ratio_L2(beta, mutant=None):
    Tn = contract_torus_exact(2, beta, T=initial_tensor(beta, mutant=mutant))
    return Tn / brute_force_partition(2, beta)


def test_mutant_swap_indices_breaks_check1():
    """注入式(2)指标写反 → 校检1 的 L=2 比值必须显著偏离 20.239。"""
    r_good = ratio_L2(0.3)
    r_bad = ratio_L2(0.3, mutant="swap_lr_pattern")
    assert abs(r_good - 20.239) < 0.02
    assert abs(r_bad - 20.239) > 0.5, r_bad


def test_mutant_sign_breaks_check1():
    r_good = ratio_L2(0.44)
    r_bad = ratio_L2(0.44, mutant="wrong_sign_diag")
    assert abs(r_good / r_bad - 1) > 0.05, (r_good, r_bad)


def test_mutant_no_renorm_overflows():
    """去掉重整化 → max|T| 指数增长（校检3 失效方式）。"""
    res = RG.trg_iterate(BETA_C, 16, 10, renorm=False)
    # 第 7 轮 max|T| ~1e103, 第 9 轮 inf（与标准"约第7轮"一致）
    assert max(res.max_abs) > 1e100 or not all(np.isfinite(res.max_abs))
    res2 = RG.trg_iterate(BETA_C, 16, 12)
    assert all(np.isfinite(res2.max_abs)) and max(res2.max_abs[1:]) < 10


def test_mutant_wrong_divisor_breaks_free_energy():
    """除数用 λ 而非 λ^{1/4}（校检3 列出的错误）→ 自由能错。
    模拟方式：直接用错误的记账公式。"""
    res = RG.trg_iterate(BETA_C, 16, 20)
    fe_wrong = sum(l / 2.0 ** k for k, l in enumerate(res.ln_trM, 1)) / 4.0  # 少除一次4
    fe_right = res.free_energy_hw
    from trg.exact import onsager_free_energy
    fon = onsager_free_energy(BETA_C)
    assert abs(fe_right - fon) < 1e-3
    assert abs(fe_wrong - fon) > 1e-3      # 错误记账必须被识别


def test_mutant_naive_breaks_parity_blocks():
    """去掉简并处理/宇称纯化（mode='naive'）→ 宇称分块泄漏或谱错位。
    这是本实现中"朴素 SVD 破坏简并结构"的表现形式。"""
    T = initial_tensor(BETA_C)
    grades = None
    for k in range(1, 6):
        Tp, grades = RG.trg_step(T, grades, 32, mode="naive")
        ln_trM_raw = math.log(float(np.trace(RG.build_M_uniform(Tp))))
        T = Tp / math.exp(ln_trM_raw / 4)
    d = XF.cft_data(T, grades, n_eig=30)
    T2 = initial_tensor(BETA_C)
    grades2 = None
    for k in range(1, 6):
        Tp2, grades2 = RG.trg_step(T2, grades2, 32, mode="degenerate")
        ln_trM_raw2 = math.log(float(np.trace(RG.build_M_uniform(Tp2))))
        T2 = Tp2 / math.exp(ln_trM_raw2 / 4)
    d2 = XF.cft_data(T2, grades2, n_eig=30)
    # degenerate: 奇块最低 Δ ≈ 0.125; naive: 宇称结构被破坏——奇块缺失 /
    # σ 错位 / 泄漏增大，三者必居其一（校检"改错必败"的非平凡性要求）
    sig_good = d2["Delta_odd"][0]
    assert abs(sig_good - 0.125) < 0.002
    broken = ((d["n_odd"] == 0)
              or abs(d["Delta_odd"][0] - 0.125) > 0.002
              or d["leakage"] > max(d2["leakage"] * 100, 1e-10))
    assert broken, (d["n_odd"], d.get("Delta_odd"), d["leakage"])
