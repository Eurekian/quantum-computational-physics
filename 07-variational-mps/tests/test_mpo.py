# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""MPO 模块测试：C1（MPO==ED）、C1b（非对称探针）、C9（算符 Schmidt 秩）、
C12（路径计数）、C13（约定翻转）、C8（mutant 元校检）。"""
import numpy as np
import pytest

from src import mpo
from src.lattops import spin_ops
from tests import ref_impl as R

op = spin_ops()


# ---------------- C1：MPO 收缩 vs 独立 ED（全网格） ----------------
@pytest.mark.parametrize("g", [0.0, 0.3, 0.5])
@pytest.mark.parametrize("N", [2, 3, 4, 5, 6, 7, 8])
def test_mpo_equals_ed(g, N):
    Ws = mpo.build_mpo(N, g)
    H_mpo = mpo.mpo_to_dense(Ws)
    H_ref = R.ref_build_h_dense(N, g)
    diff = np.abs(H_mpo - H_ref).max()
    assert diff < 1e-13, f"N={N}, g={g}, max|ΔH|={diff:.2e}"


def test_mpo_vs_src_ed():
    Ws = mpo.build_mpo(6, 0.5)
    from src import ed
    assert np.abs(mpo.mpo_to_dense(Ws) - ed.build_h_dense(6, 0.5)).max() < 1e-13


def test_mpo_hermitian():
    H = mpo.mpo_to_dense(mpo.build_mpo(8, 0.3))
    assert np.abs(H - H.conj().T).max() < 1e-14     # 廉价附加项，非独立凭证


# ---------------- C1b：非对称探针（锁 bra/ket 方向，C1 的盲区） ----------------
def _prod_mpo(N: int, ops: dict[int, np.ndarray]) -> list[np.ndarray]:
    """D=1 乘积算符 MPO。"""
    Ws = []
    for j in range(N):
        W = np.zeros((1, 2, 1, 2), dtype=complex)
        W[0, :, 0, :] = ops.get(j, np.eye(2))
        Ws.append(W)
    return Ws


def _sp_sm_mpo(N: int, i: int, j: int, o1, o2) -> list[np.ndarray]:
    """D=2 FSM：在 i 放 o1、j 放 o2 的两体乘积算符 MPO（其余格点两态各自环 I）。"""
    assert i < j
    Ws = []
    for k in range(N):
        W = np.zeros((2, 2, 2, 2), dtype=complex)
        W[0, :, 0, :] = np.eye(2)
        W[1, :, 1, :] = o2 if k == j else np.eye(2)
        if k == i:
            W[0, :, 1, :] = o1
        Ws.append(W)
    return Ws


@pytest.mark.parametrize("probe", [
    {0: op["Sp"]},                       # 单点 S+
    {3: op["Sy"]},                       # 单点 Sy（复、反对称）
    {1: op["Sm"], 4: op["Sp"]},          # 非对称两点
])
def test_probe_product_mpo(probe):
    N = 6
    M_mpo = mpo.mpo_to_dense(_prod_mpo(N, probe))
    M_ref = R.ref_probe_matrix(N, probe)
    assert np.abs(M_mpo - M_ref).max() < 1e-14


def test_probe_two_site_fsm():
    N = 5
    Ws = _sp_sm_mpo(N, 1, 3, op["Sp"], op["Sm"])
    M_mpo = mpo.mpo_to_dense(Ws)
    M_ref = R.ref_probe_matrix(N, {1: op["Sp"], 3: op["Sm"]})
    assert np.abs(M_mpo - M_ref).max() < 1e-14


# ---------------- C9：算符 Schmidt 秩（D=6 的下界证明） ----------------
def test_operator_schmidt_ranks():
    from src.ed import build_h_dense
    assert mpo.operator_schmidt_ranks(build_h_dense(6, 0.3), 6) == [4, 6, 6, 6, 4]
    assert mpo.operator_schmidt_ranks(build_h_dense(8, 0.3), 8) == [4, 6, 6, 6, 6, 6, 4]
    assert mpo.operator_schmidt_ranks(build_h_dense(4, 0.3), 4) == [4, 6, 4]
    assert mpo.operator_schmidt_ranks(build_h_dense(6, 0.0), 6) == [4, 5, 5, 5, 4]
    assert mpo.operator_schmidt_ranks(build_h_dense(8, 0.0), 8) == [4, 5, 5, 5, 5, 5, 4]


def test_mpo_shape_is_six():
    Ws = mpo.build_mpo(4, 0.3)
    assert all(W.shape == (6, 2, 6, 2) for W in Ws)


# ---------------- C12：路径计数 ----------------
@pytest.mark.parametrize("N", [2, 4, 6, 8, 10])
def test_path_counts(N):
    for g, expect in [(0.0, 3 * (N - 1)), (0.3, 4 * N - 5), (0.5, 4 * N - 5)]:
        Ws = mpo.build_mpo(N, g)
        assert mpo.count_paths(Ws) == expect == R.ref_count_paths(Ws), (N, g)


# ---------------- C13：偶/奇次幂——三体暴露约定翻转，两体不暴露 ----------------
def test_convention_flip_blindness():
    """X H(g) X = H(−g)：等价于把比特-自旋约定翻转后三体变号。"""
    N = 2   # 三体求和为空 -> H(g)==H(−g)，约定错误在 N=2 完全不可见
    H = R.ref_build_h_dense(N, 0.3)
    assert np.abs(H - R.ref_build_h_dense(N, -0.3)).max() < 1e-14
    N = 4   # 有三体 -> 变号，可见
    H = R.ref_build_h_dense(N, 0.3)
    diff = np.abs(H - R.ref_build_h_dense(N, -0.3)).max()
    assert diff == pytest.approx(2 * 0.3 * 0.25, abs=1e-12)   # max|2 g ΣZZZ| 对角元 = 2g·(1/8)·… 见下


# ---------------- C8：mutant 元校检（改错必红） ----------------
@pytest.mark.parametrize("mutant", ["drop3", "gshift", "dup"])
def test_mutants_break_c1(mutant):
    N, g = 6, 0.3
    H_bad = mpo.mpo_to_dense(mpo.build_mpo(N, g, mutant=mutant))
    H_ref = R.ref_build_h_dense(N, g)
    assert np.abs(H_bad - H_ref).max() > 1e-6, f"mutant={mutant} 未使 C1 失败——校检不合格"


def test_unknown_mutant_raises():
    with pytest.raises(ValueError):
        mpo.build_mpo(4, 0.3, mutant="nonexistent")


# ---------------- 分块矩阵视图（便于逐项核对） ----------------
def test_w_block_matrix_pattern():
    """6×6 分块矩阵的符号表与数值构造逐块一致；非零块 10 个。"""
    import numpy as np
    from src.mpo import w_block_matrix, w_matrix_symbols
    sym = w_matrix_symbols(0.3)
    assert sym[0][:4] == ["I", "Sx", "Sy", "Sz"]
    assert sym[3][4] == "Sz" and sym[3][5] == "dSz"
    assert sym[4][5] == "gSz"
    assert sym[5][5] == "I"
    B = w_block_matrix(mpo.build_mpo(1, 0.3)[0])
    nz = sum(np.abs(B[a, b]).max() > 1e-14 for a in range(6) for b in range(6))
    assert nz == 10          # 8 条跃迁 + 2 个自环


def test_block_matrix_gives_path_count():
    """用分块矩阵的稀疏模式做路径计数，应与 3(N-1)/4N-5 一致。"""
    import numpy as np
    from src.mpo import w_block_matrix
    B = w_block_matrix(mpo.build_mpo(1, 0.3)[0])
    T = np.array([[1 if np.abs(B[a, b]).max() > 1e-14 else 0 for b in range(6)]
                  for a in range(6)])
    for N in (4, 6, 8, 10):
        assert int((np.linalg.matrix_power(T, N))[0, 5]) == 4 * N - 5
