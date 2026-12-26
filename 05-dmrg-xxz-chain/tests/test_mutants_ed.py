# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""mutant 注入测试：为校检矩阵 #16（校检有效性元检验）提供弹药。

对每个合法 mutant（drop_J2 / flip_sign / add_wrap）验证：
    (a) 基态能量相对无 mutant 发生 >1e-8 的变化（否则对应校检无效）；
    (b) mutant 不破坏厄米性（drop_J2/add_wrap/flip_sign 均应保持厄米）；
    (c) 同一 mutant 在 dense/full_sparse/sector 三种构造中能量一致（≤1e-10）；
    (d) 精确语义：drop_J2 ≡ J2=0；add_wrap(J2=0,OBC) ≡ PBC；
        flip_sign ≡ H − 2·键(0,1) 项（测试内独立重建该键）。
未知 _mutant 取值（含大小写拼写错误）必须 raise ValueError。
"""

import numpy as np
import pytest

from src.spinops import sz, sp, sm
from src import xxz_chain as xc
from src.ed import ground_state, hermiticity_defect

MUTANTS = ["drop_J2", "flip_sign", "add_wrap"]


# ---------------------------------------------------------------- 未知取值报错

@pytest.mark.parametrize(
    "bad", ["bogus", "Drop_J2", "drop_j2", "FLIP_SIGN", "add-wrAP", 0, ""]
)
@pytest.mark.parametrize(
    "fn",
    [
        lambda bad: xc.hamiltonian_dense(4, 1.0, 0.5, 1.0, _mutant=bad),
        lambda bad: xc.hamiltonian_full_sparse(4, 1.0, 0.5, 1.0, _mutant=bad),
        lambda bad: xc.hamiltonian_sector(4, 1.0, 0.5, 1.0, _mutant=bad),
    ],
    ids=["dense", "full_sparse", "sector"],
)
def test_unknown_mutant_raises(fn, bad):
    """未知/拼错的 _mutant 在三种构造中都必须 raise ValueError（防静默通过）。"""
    with pytest.raises(ValueError, match="_mutant"):
        fn(bad)


# ---------------------------------------------------------------- (a) 能量必须变化

@pytest.mark.parametrize(
    "mutant,N,J2,delta,pbc",
    [
        ("drop_J2", 8, 0.5, 1.0, False),   # MG 链去 J2：-3.0 -> -3.3749
        ("drop_J2", 6, 0.3, 1.0, False),
        ("flip_sign", 4, 0.0, 1.0, False),
        ("flip_sign", 6, 0.3, 1.0, False),
        ("flip_sign", 8, 0.5, 1.0, False),  # MG 点翻键
        ("add_wrap", 8, 0.0, 1.0, False),   # OBC -> PBC：-3.3749 -> -3.6511
        ("add_wrap", 6, 0.3, 1.0, False),
    ],
)
def test_mutant_changes_ground_energy(mutant, N, J2, delta, pbc):
    """mutant 与无 mutant 的基态能量差必须 > 1e-8（校检 #3/#4/#5 的有效性）。"""
    E_base, _ = ground_state(xc.hamiltonian_dense(N, 1.0, J2, delta, pbc=pbc))
    E_mut, _ = ground_state(
        xc.hamiltonian_dense(N, 1.0, J2, delta, pbc=pbc, _mutant=mutant)
    )
    assert abs(E_mut - E_base) > 1e-8, (
        f"mutant={mutant}, N={N}, J2={J2}, pbc={pbc}: "
        f"E_mut={E_mut} 与 E_base={E_base} 无实质差异，校检无法报警"
    )


def test_mutant_changes_sector_energy():
    """扇区口径下 mutant 同样必须改变能量（N=6, J2=0.3）。"""
    N, J2 = 6, 0.3
    for mutant in MUTANTS:
        E_base, _ = ground_state(xc.hamiltonian_sector(N, 1.0, J2, 1.0))
        E_mut, _ = ground_state(xc.hamiltonian_sector(N, 1.0, J2, 1.0, _mutant=mutant))
        assert abs(E_mut - E_base) > 1e-8, (
            f"sector mutant={mutant}: E_mut={E_mut} vs E_base={E_base}"
        )


def test_add_wrap_differs_from_pbc_when_j2_nonzero():
    """J2≠0 时 add_wrap（只补 J1 回绕键）既不同于 OBC 也不同于 PBC。"""
    N, J2 = 6, 0.3
    E_obc, _ = ground_state(xc.hamiltonian_dense(N, 1.0, J2, 1.0))
    E_pbc, _ = ground_state(xc.hamiltonian_dense(N, 1.0, J2, 1.0, pbc=True))
    E_aw, _ = ground_state(
        xc.hamiltonian_dense(N, 1.0, J2, 1.0, _mutant="add_wrap")
    )
    assert abs(E_aw - E_obc) > 1e-8
    assert abs(E_aw - E_pbc) > 1e-8, (
        f"add_wrap 应只补 J1 回绕键：E_aw={E_aw}, E_pbc={E_pbc}, E_obc={E_obc}"
    )


# ---------------------------------------------------------------- (b) 保持厄米

@pytest.mark.parametrize(
    "mutant,N,J2,delta,pbc",
    [
        ("drop_J2", 6, 0.5, 1.0, False),
        ("drop_J2", 6, 0.3, 0.7, True),
        ("flip_sign", 6, 0.5, 1.0, False),
        ("flip_sign", 6, 0.3, 0.7, True),
        ("add_wrap", 6, 0.5, 1.0, False),
        ("add_wrap", 6, 0.3, 0.7, True),
    ],
)
def test_mutants_preserve_hermiticity(mutant, N, J2, delta, pbc):
    """三个 mutant 均不破坏厄米性（稠密与稀疏，缺陷 ≤1e-15）。"""
    Hd = xc.hamiltonian_dense(N, 1.0, J2, delta, pbc=pbc, _mutant=mutant)
    Hs = xc.hamiltonian_full_sparse(N, 1.0, J2, delta, pbc=pbc, _mutant=mutant)
    dd, ds = hermiticity_defect(Hd), hermiticity_defect(Hs)
    assert dd <= 1e-15, f"mutant={mutant}: 稠密厄米缺陷 {dd}"
    assert ds <= 1e-15, f"mutant={mutant}: 稀疏厄米缺陷 {ds}"


# ---------------------------------------------------------------- (c) 三构造一致

@pytest.mark.parametrize("mutant", MUTANTS)
def test_mutant_consistent_across_constructions(mutant):
    """同一 mutant 在 dense/full_sparse/sector 三口径的基态能量一致（≤1e-10）。"""
    N, J2, delta = 6, 0.3, 1.0
    E_dense, _ = ground_state(
        xc.hamiltonian_dense(N, 1.0, J2, delta, _mutant=mutant)
    )
    E_sparse, _ = ground_state(
        xc.hamiltonian_full_sparse(N, 1.0, J2, delta, _mutant=mutant)
    )
    E_sector, _ = ground_state(
        xc.hamiltonian_sector(N, 1.0, J2, delta, _mutant=mutant)
    )
    assert abs(E_sparse - E_dense) <= 1e-10, (
        f"{mutant}: sparse {E_sparse} vs dense {E_dense}"
    )
    assert abs(E_sector - E_dense) <= 1e-10, (
        f"{mutant}: sector {E_sector} vs dense {E_dense}"
    )


# ---------------------------------------------------------------- (d) 精确语义

def test_drop_j2_semantics_exact():
    """drop_J2 后的 H 与 J2=0 的 H 逐比特一致（稠密；稀疏同检）。"""
    for N in (4, 6):
        Hd_mut = xc.hamiltonian_dense(N, 1.0, 0.5, 0.7, _mutant="drop_J2")
        Hd_ref = xc.hamiltonian_dense(N, 1.0, 0.0, 0.7)
        assert np.array_equal(Hd_mut, Hd_ref), f"N={N}: drop_J2 != J2=0"
        Hs_mut = xc.hamiltonian_full_sparse(N, 1.0, 0.5, 0.7, _mutant="drop_J2")
        Hs_ref = xc.hamiltonian_full_sparse(N, 1.0, 0.0, 0.7)
        assert (abs(Hs_mut - Hs_ref)).max() == 0.0


def test_add_wrap_semantics_equals_pbc_j2_zero():
    """J2=0 时 add_wrap（OBC）与 PBC 完全同谱同矩阵（≤1e-12）。"""
    N = 6
    H_aw = xc.hamiltonian_dense(N, 1.0, 0.0, 1.0, _mutant="add_wrap")
    H_pbc = xc.hamiltonian_dense(N, 1.0, 0.0, 1.0, pbc=True)
    d = np.max(np.abs(H_aw - H_pbc))
    assert d <= 1e-12, f"max|H_add_wrap - H_pbc| = {d}"
    E_aw, _ = ground_state(H_aw)
    E_pbc, _ = ground_state(H_pbc)
    assert abs(E_aw - E_pbc) <= 1e-12


def test_flip_sign_semantics_exact():
    """flip_sign ≡ H - 2*键(0,1) 项；键算符在此独立重建（不调用被测代码）。"""
    N, J1, delta = 4, 1.0, 1.0
    Sz, Sp, Sm = sz(), sp(), sm()
    # 键 (0,1)：格点 0=最低位（最快指标），4 维局部空间按 (格点1, 格点0) 排序
    bond01_4 = (
        0.5 * J1 * (np.kron(Sm, Sp) + np.kron(Sp, Sm))
        + J1 * delta * np.kron(Sz, Sz)
    )
    bond01 = np.kron(np.eye(2 ** (N - 2)), bond01_4)
    H_base = xc.hamiltonian_dense(N, J1, 0.3, delta)
    H_flip = xc.hamiltonian_dense(N, J1, 0.3, delta, _mutant="flip_sign")
    d = np.max(np.abs((H_flip - H_base) - (-2.0) * bond01))
    assert d <= 1e-12, f"flip_sign 语义偏差 {d}"
