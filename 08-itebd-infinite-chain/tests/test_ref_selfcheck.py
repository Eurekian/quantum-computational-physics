# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""ref_impl 自校准（不 import src）——独立实现，再拿它对拍 src。

覆盖：
(a) g=0 ED 外推趋势朝 −4/π（TFIM 临界 OBC）；
(b) 旋转和恒等式 Σ_r R_r·ref_local_h == ref_h_pbc3（重数 3/2/1 的解析验证，校检 3.1(a)(c)）；
(c) ref_ed_dense(0.428, N=8,10) E0/N 与规格校检6 参考值差 <1e-8（解析锚点校准自身）；
(d) mutant 退化点数学事实（mutant 矩阵设计的依据，见 test_mutants.py 头注）。
"""

import numpy as np
import pytest

import ref_impl

FOUR_OVER_PI = ref_impl.FOUR_OVER_PI  # 4/pi = 1.2732395447351627


@pytest.fixture(scope="module")
def st():
    return ref_impl.self_test()


def test_ed_g0_series_monotone_toward_4_over_pi(st):
    vals = [e for _, e in st["g0_ed_series"]]
    ns = [n for n, _ in st["g0_ed_series"]]
    assert ns == [2, 4, 6, 8, 10]
    # OBC 临界 TFIM：E0/N 随 N 严格下降、从上方趋向 −4/π
    assert all(vals[i + 1] < vals[i] for i in range(len(vals) - 1)), vals
    assert all(v + FOUR_OVER_PI > 0 for v in vals), vals  # 变分方向：高于(−4/π)
    assert st["g0_last_dev_from_4_over_pi"] < st["g0_ed_series"][0][1] + FOUR_OVER_PI
    assert st["g0_last_dev_from_4_over_pi"] < 0.06  # N=10 实测 0.035，留裕量


@pytest.mark.parametrize("g", [0.0, 0.428, 1.0])
def test_rotation_sum_identity(st, g):
    """Σ_r R_r ĥ(g,divided) == H_pbc3(g)，逐元素 <1e-13（规格 3.1(c) 的独立复现）。"""
    assert st["identity_max_err"][g] < 1e-13


@pytest.mark.parametrize("N,ref", [(8, -1.032354803), (10, -1.028176812)])
def test_ed_anchor_0428(st, N, ref):
    """解析锚点：ref_ed_dense 自身与规格校检6 参考值差 <1e-8。"""
    assert st["anchor_errs_0428"][N] < 1e-8


def test_pbc3_hermitian_and_diag_consistency():
    for g in (0.0, 0.428, 1.0):
        H = ref_impl.ref_h_pbc3(g)
        assert np.max(np.abs(H - H.T)) < 1e-15
    for variant in ref_impl.VARIANTS:
        H = ref_impl.ref_local_h(0.428, variant)
        assert np.max(np.abs(H - H.T)) < 1e-15


def test_local_h_unknown_variant_raises():
    with pytest.raises(ValueError):
        ref_impl.ref_local_h(0.5, "nonexistent_variant")


def test_mutant_degenerate_point_facts(st):
    """mutant 退化点数学事实（决定 test_mutants.py 的 g 选点）：

    - mut_no3body @ g=0 与 divided 严格相同（三体系数 ∝ g）→ 协调方规格中
      "mut_no3body @ g=0 能量差 >1e-2" 在物理上不可能成立，mutant 演示改用 g=1；
    - mut_g_moved @ g=1 与 divided 严格相同（g=1 时系数挪动无差）→ 同理改用 g=0.428；
    - mut_div2 @ g=0 与 divided 差 O(0.1) → g=0 断言可原样保留。
    """
    assert st["fact_no3body_g0_equals_divided"] < 1e-15
    assert st["fact_g_moved_g1_equals_divided"] < 1e-15
    assert st["fact_div2_g0_differs_from_divided"] > 1e-2


def test_ref_make_theta_matches_direct_contraction():
    """ref_make_theta 与手写收缩一致性（独立于 src 的形状/顺序自检）。"""
    rng = np.random.default_rng(7)
    T = [rng.normal(size=(4, 2, 4)) for _ in range(3)]
    G = [np.abs(rng.normal(size=4)) + 0.3 for _ in range(3)]
    th = ref_impl.ref_make_theta(T, G, r=1)
    assert th.shape == (4, 2, 2, 2, 4)
    # 直接按公式验一个元素：r=1 -> T[1],G[1],T[2],G[2],T[0]，左 G[0] 右 G[0]
    a, s1, s2, s3, b = 2, 0, 1, 1, 3
    expect = G[0][a] * sum(
        T[1][a, s1, m1] * G[1][m1] * T[2][m1, s2, m2] * G[2][m2] * T[0][m2, s3, b]
        for m1 in range(4) for m2 in range(4)) * G[0][b]
    assert abs(th[a, s1, s2, s3, b] - expect) < 1e-14


def test_ref_apply_gate_is_matrix_route():
    """ref_apply_gate 与逐元素 U8[(s'),(s)] 作用一致（独立于 einsum 语义）。"""
    rng = np.random.default_rng(11)
    theta = rng.normal(size=(3, 2, 2, 2, 5))
    U8 = rng.normal(size=(8, 8))
    out = ref_impl.ref_apply_gate(theta, U8)
    idx = lambda s1, s2, s3: 4 * s1 + 2 * s2 + s3
    for a in range(3):
        for p in range(2):
            for q in range(2):
                for t in range(2):
                    for b in range(5):
                        expect = sum(U8[idx(p, q, t), idx(i, j, k)] * theta[a, i, j, k, b]
                                     for i in range(2) for j in range(2) for k in range(2))
                        assert abs(out[a, p, q, t, b] - expect) < 1e-12
