# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立实现（第2步纪律：测试代码先在解析已知的小体系自证，再上岗）。

校准锚点全部来自解析或双重验证过的 ED 值（conventions 表 A）。
"""
import numpy as np
import pytest

from tests import ref_impl as R


def test_spin12_exact():
    """N=2 Heisenberg 基态 = 单态，E0 = -3/4（解析）。"""
    H = R.ref_build_h_dense(2, 0.0)
    w, _ = R.ref_ground(H)
    assert w[0] == pytest.approx(-0.75, abs=1e-12)


def test_dimer_energy_exact():
    """二聚体覆盖态在任意 g 下能量恰为 -3.0（N=8：4 个键各 -3/4，跨键为 0）。"""
    H = R.ref_build_h_dense(8, 0.3)
    v = np.zeros(256)
    for s in range(256):
        b = R.bits(s, 8)
        amp = 1.0
        for j in range(0, 8, 2):
            if (b[j], b[j + 1]) == (1, 0):
                amp *= 1 / np.sqrt(2)
            elif (b[j], b[j + 1]) == (0, 1):
                amp *= -1 / np.sqrt(2)
            else:
                amp = 0.0
                break
        v[s] = amp
    assert v @ v == pytest.approx(1.0, abs=1e-12)
    assert v @ H @ v == pytest.approx(-3.0, abs=1e-12)


@pytest.mark.parametrize("N,E0", [(4, -1.6160254038), (6, -2.4935771339), (8, -3.3749325988)])
def test_heisenberg_anchors(N, E0):
    w, _ = R.ref_ground(R.ref_build_h_dense(N, 0.0))
    assert w[0] == pytest.approx(E0, abs=5e-10)


def test_probe_matrix_vs_hand():
    """ref_probe_matrix 在手算例子上自证：S+_0 把 |↓…⟩ 映到 |↑…⟩。"""
    Sp = np.array([[0.0, 0.0], [1.0, 0.0]])
    M = R.ref_probe_matrix(3, {0: Sp})
    col = 0b000                      # |↓↓↓⟩ (b_j=0)
    tgt = 0b001                      # b_0=1
    assert M[tgt, col] == pytest.approx(1.0)
    assert np.abs(M).sum() == pytest.approx(4.0)   # b_0=0 的 4 列各映到 1；b_0=1 的列像为零


def test_mpo_dense_on_product_mpo():
    """ref_mpo_dense 在 D=1 乘积算符 MPO 上与 ref_probe_matrix 一致。"""
    Sx = np.array([[0.0, 0.5], [0.5, 0.0]])
    Sy = np.array([[0.0, -0.5j], [0.5j, 0.0]])
    N = 4
    Ws = []
    for j in range(N):
        W = np.zeros((1, 2, 1, 2), dtype=complex)
        W[0, :, 0, :] = Sx if j == 1 else (Sy if j == 3 else np.eye(2))
        Ws.append(W)
    M_ref = R.ref_probe_matrix(N, {1: Sx, 3: Sy})
    assert np.abs(R.ref_mpo_dense(Ws) - M_ref).max() < 1e-14


def test_count_paths_dfs_on_two_state():
    """两态 FSM（I 自环 + 单步转移 A，逐格点相同）：路径数 = N（转移可在任一步）。"""
    N = 5
    Ws = []
    for _ in range(N):
        W = np.zeros((2, 2, 2, 2))
        W[0, :, 0, :] = np.eye(2)
        W[0, :, 1, :] = np.eye(2)          # 0 -> 1 放 I（任意算符均可）
        W[1, :, 1, :] = np.eye(2)
        Ws.append(W)
    assert R.ref_count_paths(Ws) == N
    # 逐格点不同：仅第 2 格允许 0->1
    Ws2 = []
    for j in range(4):
        W = np.zeros((2, 2, 2, 2))
        W[0, :, 0, :] = np.eye(2)
        W[1, :, 1, :] = np.eye(2)
        if j == 2:
            W[0, :, 1, :] = np.eye(2)
        Ws2.append(W)
    assert R.ref_count_paths(Ws2) == 1
