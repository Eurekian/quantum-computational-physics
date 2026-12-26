# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""src↔ref 双源对拍测试（所有者：独立实现；tests/ 允许同时 import src 与 ref）。

对拍哲学
--------
src（独立模块，np.kron / scipy.sparse.kron 张量积链装配）与 ref（独立模块，
基矢整数逐比特生成矩阵元）是两套零共享代码的独立实现。本文件让它们在
四个层级上互相印证：矩阵元级（最强，逐元素比对）、基态能量级、Sz 扇区
稀疏对角化级、N=20 大体系 LinearOperator 级；外加 mutant 注入语义与
PBC 退化角落的字面约定一致性。

基矢口径（两边一致，standard conventions）：整数 s = Σ_j b_j 2^j，
格点 0 = 最低位，行/列索引即该整数——src 的 kron 链（A 慢 B 快）与 ref
的位翻转散射天然落在同一基序上，逐元素比对合法。
"""

import numpy as np
import pytest
from scipy.sparse.linalg import eigsh

from src import xxz_chain
from src.ed import ground_state
from ref.ref_ed import (
    ref_ground_state_full,
    ref_ground_state_sector,
    ref_hamiltonian_dense,
)


def _assert_close(actual, expect, tol, what):
    """带双侧数值的断言（接口约定）。"""
    d = abs(float(actual) - float(expect))
    assert d <= tol, f"{what}: src侧={actual!r} ref侧={expect!r} |差|={d:.3e} > 容差{tol:g}"


# ------------------------------------------------------- 1. 矩阵元级对拍（最强）
def test_matrix_elements_obc():
    """OBC 稠密 H 逐元素一致：(N∈{4,6,8}) × (J2∈{0,0.3,0.5}) × Δ=1，≤1e−12。"""
    for N in (4, 6, 8):
        for J2 in (0.0, 0.3, 0.5):
            H_src = xxz_chain.hamiltonian_dense(N, 1.0, J2, 1.0)
            H_ref = ref_hamiltonian_dense(N, 1.0, J2, 1.0)
            d = float(np.max(np.abs(H_src - H_ref)))
            assert d <= 1e-12, (
                f"矩阵元 OBC N={N} J2={J2}: max|H_src−H_ref|={d:.3e} > 1e-12"
            )


def test_matrix_elements_pbc_j2_zero():
    """PBC（J2=0）稠密 H 逐元素一致：N∈{4,6,8}，≤1e−12。

    J2=0 时 PBC 的回绕 NN 键 (N−1,0) 也参与对拍（NNN 键系数为零）。
    """
    for N in (4, 6, 8):
        H_src = xxz_chain.hamiltonian_dense(N, 1.0, 0.0, 1.0, pbc=True)
        H_ref = ref_hamiltonian_dense(N, 1.0, 0.0, 1.0, pbc=True)
        d = float(np.max(np.abs(H_src - H_ref)))
        assert d <= 1e-12, f"矩阵元 PBC N={N} J2=0: max|H_src−H_ref|={d:.3e} > 1e-12"


# --------------------------------------------------------- 2. 基态能量对拍
def test_ground_state_energies_obc():
    """OBC 基态能量：N=4..12 × J2∈{0,0.3,0.5}，src(dense+eigh) vs ref(full)，≤1e−11。"""
    for N in range(4, 13):
        for J2 in (0.0, 0.3, 0.5):
            E_src, _ = ground_state(xxz_chain.hamiltonian_dense(N, 1.0, J2, 1.0))
            E_ref, _ = ref_ground_state_full(N, 1.0, J2, 1.0)
            _assert_close(E_src, E_ref, 1e-11, f"基态能 OBC N={N} J2={J2}")


# ------------------------------------------------------- 3. 扇区对角化对拍
def test_sector_n16_j2_zero():
    """N=16, J2=0：src.hamiltonian_sector(投影法) vs ref(逐比特扇区 COO)，≤1e−10。"""
    H_sec_src = xxz_chain.hamiltonian_sector(16, 1.0, 0.0, 1.0)
    E_src, _ = ground_state(H_sec_src)
    E_ref, _ = ref_ground_state_sector(16, 1.0, 0.0, 1.0)
    _assert_close(E_src, E_ref, 1e-10, "扇区基态能 N=16 J2=0 (Sz=0, dim=12870)")


# ------------------------------------------------- 4. N=20 大体系（B5 回填）
def test_linear_operator_n20():
    """N=20：src.hamiltonian_linear_operator(reshape/tensordot matvec) vs ref 扇区。

    J2∈{0, 0.3}，容差 1e−9（两侧都是迭代法，收敛深度弱于小体系；实测远优）。
    src 侧显式 v0=全1/√dim 的 eigsh(k=1, which="SA")（C5 确定性约定）。
    实测值回填 conventions B5 行。
    """
    for J2 in (0.0, 0.3):
        Hop = xxz_chain.hamiltonian_linear_operator(20, 1.0, J2, 1.0)
        n = Hop.shape[0]
        v0 = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
        E_src = float(eigsh(Hop, k=1, which="SA", v0=v0, return_eigenvectors=False)[0])
        E_ref, _ = ref_ground_state_sector(20, 1.0, J2, 1.0)
        _assert_close(E_src, E_ref, 1e-9, f"线性算符 vs 扇区 N=20 J2={J2} (dim=2^20 vs C(20,10)=184756)")


# ------------------------------------------------------- 5. mutant 语义对拍
@pytest.mark.parametrize("mutant", ["drop_J2", "flip_sign", "add_wrap"])
@pytest.mark.parametrize("pbc", [False, True])
@pytest.mark.parametrize("N", [4, 6])
def test_mutant_matrices(N, pbc, mutant):
    """三种 mutant 的稠密矩阵 src vs ref 逐元素一致（≤1e−12）。

    语义（同名同义）：drop_J2=去掉全部 NNN 键；flip_sign=仅键 (0,1) 的 J1
    三分量取负；add_wrap=追加回绕键 (0,N−1) 的 J1 项（OBC 语义为主，PBC 下
    与既有回绕键叠加属两边共同的字面行为）。
    """
    H_src = xxz_chain.hamiltonian_dense(N, 1.0, 0.5, 1.0, pbc=pbc, _mutant=mutant)
    H_ref = ref_hamiltonian_dense(N, 1.0, 0.5, 1.0, pbc=pbc, _mutant=mutant)
    d = float(np.max(np.abs(H_src - H_ref)))
    assert d <= 1e-12, (
        f"mutant={mutant!r} N={N} pbc={pbc}: max|H_src−H_ref|={d:.3e} > 1e-12"
    )


def test_mutant_energies_differ_consistently():
    """mutant 能量：src 与 ref 同名 mutant 的能量一致，且均偏离无 mutant 基线。"""
    N, J2 = 8, 0.3
    E_base_src, _ = ground_state(xxz_chain.hamiltonian_dense(N, 1.0, J2, 1.0))
    E_base_ref, _ = ref_ground_state_full(N, 1.0, J2, 1.0)
    _assert_close(E_base_src, E_base_ref, 1e-11, f"基线能量 N={N} J2={J2}")
    for mutant in ("drop_J2", "flip_sign", "add_wrap"):
        E_src, _ = ground_state(xxz_chain.hamiltonian_dense(N, 1.0, J2, 1.0, _mutant=mutant))
        E_ref, _ = ref_ground_state_full(N, 1.0, J2, 1.0, _mutant=mutant)
        _assert_close(E_src, E_ref, 1e-11, f"mutant={mutant!r} 能量对拍 N={N} J2={J2}")
        d = abs(E_ref - E_base_ref)
        assert d > 1e-8, (
            f"mutant={mutant!r}: E={E_ref!r} 与基线 {E_base_ref!r} |差|={d:.3e} ≤ 1e-8"
        )


# ------------------------------------------- 6. PBC N=4 J2≠0 的字面约定角落
def test_pbc_n4_j2_nonzero_literal_convention():
    """PBC N=4、J2≠0：两边都按字面 mod 求和（NNN 对角键重复计数），≤1e−12。

    约定声明（conventions 疑义2）：N=4 的 PBC NNN 键
    (j, (j+2) mod 4) 中，(0,2) 与 (2,0)、(1,3) 与 (3,1) 各计一条，即每条
    次近邻物理键被数两次——这是接口约定"字面定义"退化角落，不是 bug；
    src（kron 链，键归一化 lo<hi 后重复累加）与 ref（位翻转，按原始有序对
    累加）殊途同归。物理对照仅使用 PBC+J2=0（锚 A3），该角落只要求两侧
    一致以便回归。J2=0.5 恰为 MG 点的 PBC 版本，可作进一步回归样本。
    """
    for J2 in (0.3, 0.5):
        H_src = xxz_chain.hamiltonian_dense(4, 1.0, J2, 1.0, pbc=True)
        H_ref = ref_hamiltonian_dense(4, 1.0, J2, 1.0, pbc=True)
        d = float(np.max(np.abs(H_src - H_ref)))
        assert d <= 1e-12, f"PBC N=4 字面 mod 求和 J2={J2}: max|H_src−H_ref|={d:.3e} > 1e-12"
        # 能量也顺带对拍（同为字面口径）
        E_src, _ = ground_state(H_src)
        E_ref, _ = ref_ground_state_full(4, 1.0, J2, 1.0, pbc=True)
        _assert_close(E_src, E_ref, 1e-11, f"PBC N=4 字面口径基态能 J2={J2}")
