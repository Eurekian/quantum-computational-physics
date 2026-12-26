# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""NRG 演示测试（标准第 4–11 页复现）。

覆盖四点：
1. box_exact 与解析公式/小 L 稠密对角化一致；
2. fixed_free_nrg 与 box_exact 同口径（链 2^(niter+1) = 2048）逐位一致——
   "fixed-free 修好了"；
3. standard_nrg 四条能级塌缩、E0 相对 exact 偏高 >= 100 倍——"NRG 失败"；
4. 确定性：连跑两次逐位相等。

容差说明（测试 2）：fixed-free 与解析谱的偏差来自 10 轮换基的 float64 舍入累积。
E0 = 2.35e-6 比谱范数 4 小约 6 个量级，LAPACK 的绝对舍入地板（~eps*||H|| ~ 1e-15）
换算成相对精度约为 1e-9，实际因低能态结构保护达到相对 ~1e-11（绝对 ~2e-17，
即 12 位有效数字；标准表格本身只显示 5 位）。因此主断言取 rtol=1e-12 并配
atol=1e-15（谱范数的 ~1 ulp，仅覆盖 E0/E1 这类绝对值远小于谱范数的低能级）；
另附与标准舍入值（5 位）一致的物理底线断言和能级比 (n+1)^2 的结构断言。
"""

import numpy as np

from src.nrg_demo import (
    LECTURE_EXACT,
    LECTURE_STANDARD,
    box_exact,
    fixed_free_nrg,
    reproduce_table,
    standard_nrg,
)

NITER = 10
CHAIN = 2 ** (NITER + 1)  # 2048：2^1 初块 + 10 次翻倍（标准口径）


def _tridiag_box(L: int) -> np.ndarray:
    """标准构造 的 L 格点盒子矩阵：对角 2、次对角 -1（固定边界）。"""
    return (
        2.0 * np.eye(L) - np.eye(L, k=1) - np.eye(L, k=-1)
    )


def test_box_exact_matches_dense_diagonalization():
    """L=5：公式 vs 稠密对角化，逐本征值相对 <= 1e-12。"""
    L = 5
    dense = np.linalg.eigvalsh(_tridiag_box(L))
    formula = box_exact(L, k=L)
    np.testing.assert_allclose(
        formula, dense, rtol=1e-12, atol=1e-14,
        err_msg=f"公式 {formula} vs 对角化 {dense}",
    )
    # 升序与长度
    assert list(box_exact(L, 3)) == sorted(box_exact(L, 3))


def test_box_exact_matches_lecture_exact_column():
    """L=2048 的公式值与标准 Exact 列（5 位）一致，相对 <= 1e-5。"""
    vals = box_exact(CHAIN, 4)
    rel = vals / LECTURE_EXACT - 1.0
    assert np.all(np.abs(rel) <= 1e-5), f"相对偏差 {rel} 超出标准舍入范围"


def test_fixed_free_restores_exact_spectrum():
    """fixed-free 修好了：与同口径 box_exact(2048) 逐位一致（见模块 docstring 的容差考据）。"""
    ff = fixed_free_nrg(NITER, 16, 4)
    ex = box_exact(CHAIN, 4)
    np.testing.assert_allclose(
        ff, ex, rtol=1e-12, atol=1e-15,
        err_msg=f"fixed-free {ff} vs exact {ex}，相对偏差 {ff / ex - 1.0}",
    )
    # 物理底线：与标准表（Fixed free = Exact，5 位）一致
    rel = ff / LECTURE_EXACT - 1.0
    assert np.all(np.abs(rel) <= 1e-5), f"相对标准偏差 {rel}"


def test_fixed_free_level_ratios_match_box_spectrum():
    """谱结构逐位：E_n/E_0 与解析谱的比值一致（相对 <= 1e-11）。

    考据：标准"比值恰为 (n+1)^2"是其 4 位显示精度下的说法；离散精确谱
    4*sin^2(n*theta) 的比值 = n^2*(1 - (n^2-1)*theta^2/3 + O(theta^4))，
    theta = pi/4098 时 n=4 的修正约 -2.9e-6（标准表显示为 16.000）。
    fixed-free 谱的比值必须落在解析离散谱的比值上，而不是裸 (n+1)^2 上。
    """
    ff = fixed_free_nrg(NITER, 16, 4)
    ex = box_exact(CHAIN, 4)
    n = np.arange(1, 5, dtype=np.float64)
    np.testing.assert_allclose(
        ff / ff[0], ex / ex[0], rtol=1e-11, atol=0.0,
        err_msg=f"能级比 ff/ff0={ff / ff[0]} vs ex/ex0={ex / ex[0]}",
    )
    # 考据量化：与 (n+1)^2 的偏离为负、量级 <= 4e-6，即离散修正 O((n^2-1)*theta^2/3)
    dev = ff / ff[0] / n**2 - 1.0
    assert np.all(dev[1:] < 0.0) and np.all(np.abs(dev) <= 4e-6), f"偏离 {dev}"


def test_standard_nrg_collapses_and_is_far_too_high():
    """NRG 失败（M=8，标准列）：四条能级塌缩 + E0 偏高 >= 100 倍。"""
    std = standard_nrg(NITER, 8, 4)
    ex = box_exact(CHAIN, 4)
    spread = (std[3] - std[0]) / std[0]
    factor = std[0] / ex[0]
    assert spread < 1e-2, f"能级未塌缩：(E3-E0)/E0 = {spread}"
    assert factor >= 100.0, f"E0 抬高不足：E0_std/E0_exact = {factor}（标准为 ~8170）"


def test_standard_matches_lecture_column():
    """M=8 复现标准 Standard 列（1.9207e-2 一列），相对 <= 1e-4（标准只给 5 位）。"""
    std = standard_nrg(NITER, 8, 4)
    rel = std / LECTURE_STANDARD - 1.0
    assert np.all(np.abs(rel) <= 1e-4), f"相对标准偏差 {rel}"


def test_deterministic_bit_for_bit():
    """确定性：同一进程内连跑两次，逐位相等。"""
    assert np.array_equal(standard_nrg(NITER, 8), standard_nrg(NITER, 8))
    assert np.array_equal(fixed_free_nrg(NITER, 16), fixed_free_nrg(NITER, 16))
    assert np.array_equal(box_exact(CHAIN), box_exact(CHAIN))


def test_reproduce_table_structure_and_mscan_monotone():
    """reproduce_table 的结构与 M 扫描趋势：standard 的 M 越大塌缩值越低（仍失败）。"""
    tab = reproduce_table(NITER, 8, 16, 4)
    assert set(tab) == {"params", "values"}
    assert tab["params"]["L"] == CHAIN
    vals = tab["values"]
    for key in ("exact", "standard_nrg", "fixed_free"):
        assert len(vals[key]) == 4
    # M 扫描：standard E0 随 M 单调下降（M=4 -> 32），但始终 >> exact
    e0 = {M: standard_nrg(NITER, M, 4)[0] for M in (4, 8, 16, 32)}
    assert e0[4] > e0[8] > e0[16] > e0[32]
    assert all(v / box_exact(CHAIN)[0] >= 100.0 for v in e0.values())
    # fixed-free：M=8 与 M=16 都已恢复精确谱（相对 <= 1e-9）
    for M in (8, 16):
        np.testing.assert_allclose(
            fixed_free_nrg(NITER, M, 4), vals["exact"], rtol=1e-9, atol=1e-15,
            err_msg=f"M={M}",
        )


def test_invalid_arguments_raise():
    """非法参数必须 raise（L/k/niter/M 的下界）。"""
    import pytest

    for bad in ((0,), (-3,)):
        with pytest.raises(ValueError):
            box_exact(*bad)
    with pytest.raises(ValueError):
        box_exact(5, 0)
    with pytest.raises(ValueError):
        standard_nrg(0)
    with pytest.raises(ValueError):
        standard_nrg(10, 1)
    with pytest.raises(ValueError):
        fixed_free_nrg(10, 3)  # M//4 = 0，四组共 0 个态
    with pytest.raises(TypeError):
        box_exact(5.0)
