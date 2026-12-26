# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立实现（独立模块）自校准测试：锚点全部为解析已知值，不引用 src。

目的：在 ref 与 src 对拍之前，先证明 ref 这套"逐比特构造矩阵元"的独立实现
命中一组不容协商的解析锚点——从而排除"测试代码本身也会错"的风险。

锚点勘误声明（详见 numerical benchmark）：
    conventions API specification 自校准条第 2 项把 N=4 XX OBC 基态能写为
    −(cos(π/5)+cos(2π/5))/2 = −0.5590169943749475。解析推导（Jordan–Wigner
    自由费米子）给出 E0 = −Σ_{m=1}^{N/2} cos(πm/(N+1))，即 N=4 时
    −(cos(π/5)+cos(2π/5)) = −1.1180339887498949，**没有 /2**。三路独立验证：
    (i) N=2 Δ=0 谱锚 {−0.5, 0, 0, +0.5} 与同一公式在 N=2 的值 −cos(π/3) = −0.5
        逐位一致（同一哈密顿量归一化自洽，若带 /2 则 N=2 应为 −0.25，矛盾）；
    (ii) 手工对角化 N=4 Sz=0 扇区 6×6 矩阵得 E0 = −√5/2 = −1.11803…；
    (iii) 热力学趋势 e∞(XX) = −1/π ≈ −0.3183，N=4 每格点能量 −0.2796 合理，
         而 /2 版本给 −0.1398，远离单调趋近序列。故本文件按解析正确值锁定。
"""

import numpy as np
import pytest

from ref.ref_ed import (
    _apply_bonds_dense,
    _bond_list,
    ref_dimer_state_full,
    ref_entropy_cut,
    ref_ground_state_full,
    ref_ground_state_sector,
    ref_spectrum_full,
)

LN2 = float(np.log(2.0))


def _assert_close(actual, expect, tol, what):
    """带双侧数值的断言（接口约定）。"""
    d = abs(float(actual) - float(expect))
    assert d <= tol, f"{what}: 实测={actual!r} 期望={expect!r} |差|={d:.3e} > 容差{tol:g}"


# ---------------------------------------------------------------- 1. N=2 解析谱
def test_n2_heisenberg_spectrum():
    """N=2, J1=1, Δ=1, J2=0 全谱 == {−0.75, 0.25, 0.25, 0.25}（二体自旋单态/三重态）。"""
    spec = np.sort(ref_spectrum_full(2, 1.0, 0.0, 1.0))
    expect = np.array([-0.75, 0.25, 0.25, 0.25])
    d = float(np.max(np.abs(spec - expect)))
    assert d <= 1e-12, f"N=2 海森堡谱: 实测={spec} 期望={expect} max|差|={d:.3e}"


def test_n2_xx_spectrum():
    """N=2, Δ=0 全谱 == {−0.5, 0, 0, +0.5}；同时钉死 XX 归一化（见勘误声明）。"""
    spec = np.sort(ref_spectrum_full(2, 1.0, 0.0, 0.0))
    expect = np.array([-0.5, 0.0, 0.0, 0.5])
    d = float(np.max(np.abs(spec - expect)))
    assert d <= 1e-12, f"N=2 XX 谱: 实测={spec} 期望={expect} max|差|={d:.3e}"


# ------------------------------------------------- 2. N=4 XX 自由费米子（勘误锚）
def test_n4_xx_free_fermion():
    """N=4 XX(Δ=0, J2=0) OBC E0 == −(cos(π/5)+cos(2π/5))（解析值，无 /2）。

    推导：H(Δ=0) = (1/2)Σ_j (S+_j S−_{j+1} + S−_j S+_{j+1})
    --JW--> (1/2)Σ_j (c†_j c_{j+1} + h.c.)，单粒子能级 cos(πm/(N+1))，m=1..N；
    半填充占据最低 N/2 个：E0 = Σ_{m=N/2+1}^{N} cos(πm/(N+1))
        = −Σ_{m=1}^{N/2} cos(πm/(N+1))   [用 cos(π−x) = −cos x 的镜面对称]。
    N=4：−(cos(π/5)+cos(2π/5)) = −√5/2。接口约定 /2 系笔误，见模块 docstring。
    """
    E0, _ = ref_ground_state_full(4, 1.0, 0.0, 0.0)
    expect = -(np.cos(np.pi / 5) + np.cos(2 * np.pi / 5))
    _assert_close(E0, expect, 1e-12, "N=4 XX OBC E0(解析)")
    # 文档化接口约定 2 倍（若 ref 实现改变此断言会立刻暴露）
    _assert_close(E0 / 2.0, -0.5590169943749475, 1e-12, "与接口约定")


# ---------------------------------------------------------------- 3. MG 锚点
def test_mg_energies_and_dimer_eigenstate():
    """MG 点 (J1=1, J2=0.5, Δ=1)：E0(N=4)=−1.5、E0(N=8)=−3.0；|D0⟩ 为精确本征态。

    校验四件事：规格锚定能量、二聚体态归一化、与 ED 基态重叠 ≈1、
    本征方程残差 ‖H|D0⟩ − E|D0⟩‖（机器精度）。
    """
    for N, E0_expect in ((4, -1.5), (8, -3.0)):
        E0, psi = ref_ground_state_full(N, 1.0, 0.5, 1.0)
        _assert_close(E0, E0_expect, 1e-10, f"MG E0(N={N}) 规格锚定值")
        d0 = ref_dimer_state_full(N)
        _assert_close(float(np.linalg.norm(d0)), 1.0, 1e-12, f"‖D0(N={N})‖")
        ov = float(abs(np.vdot(d0, psi)))
        assert ov >= 1.0 - 1e-10, f"MG N={N} 重叠 |⟨D0|ψ⟩|={ov!r} < {1.0 - 1e-10!r}"
        H = _apply_bonds_dense(N, _bond_list(N, 1.0, 0.5, 1.0))
        resid = float(np.linalg.norm(H @ d0 - E0_expect * d0))
        assert resid <= 1e-12, (
            f"MG N={N} 本征方程残差 ‖H·D0 − E·D0‖={resid!r} > 1e-12"
        )


def test_mg_entropy_profile():
    """MG 基态纠缠熵只取 {0, ln2}（conventions A6）：奇数切口在二聚体内→ln2，偶数→0。"""
    _, psi = ref_ground_state_full(8, 1.0, 0.5, 1.0)
    for cut, expect in ((1, LN2), (2, 0.0), (3, LN2), (4, 0.0)):
        _assert_close(ref_entropy_cut(psi, 8, cut), expect, 1e-10,
                      f"MG N=8 熵 S(cut={cut})")


# ---------------------------------------------------------------- 4. 守恒量
def test_sz_tot_conservation():
    """N=8, J2=0.3（OBC 与 PBC）：‖[H, Sz_tot]‖ == 0（≤1e−12）。"""
    N = 8
    s = np.arange(1 << N, dtype=np.int64)
    cnt = np.zeros_like(s)
    for j in range(N):
        cnt += (s >> j) & 1
    Sz_tot = np.diag(cnt.astype(np.float64) - N / 2.0)
    for pbc in (False, True):
        H = _apply_bonds_dense(N, _bond_list(N, 1.0, 0.3, 1.0, pbc=pbc))
        comm = float(np.linalg.norm(H @ Sz_tot - Sz_tot @ H))
        assert comm <= 1e-12, f"[H,Sz_tot] 范数 pbc={pbc}: 实测={comm!r} > 1e-12"
        # 顺手校验厄米性（逐比特构造应精确对称）
        herm = float(np.max(np.abs(H - H.T)))
        assert herm <= 1e-15, f"厄米缺陷 pbc={pbc}: 实测={herm!r} > 1e-15"


# ------------------------------------------------------------ 5. 扇区 vs 全空间
def test_sector_matches_full():
    """N=8（J2=0 与 0.3，OBC 与 PBC）：全空间 eigh 与 Sz=0 扇区 eigsh 的 E0 一致。"""
    for J2, pbc in ((0.0, False), (0.3, False), (0.0, True), (0.3, True)):
        E_full, _ = ref_ground_state_full(8, 1.0, J2, 1.0, pbc=pbc)
        E_sec, psi_sec = ref_ground_state_sector(8, 1.0, J2, 1.0, pbc=pbc)
        _assert_close(E_sec, E_full, 1e-10, f"扇区 vs 全空间 E0 (J2={J2}, pbc={pbc})")
        _assert_close(float(np.linalg.norm(psi_sec)), 1.0, 1e-10, "扇区基矢归一化")


# ---------------------------------------------------------------- 6. 熵锚点
def test_entropy_product_state_zero():
    """乘积态 |↑↑…↑⟩ 的熵 == 0（Schmidt 秩 1；≤1e−14）。"""
    N = 8
    psi = np.zeros(1 << N, dtype=np.float64)
    psi[(1 << N) - 1] = 1.0  # 所有比特为 1 ⇔ 全部自旋向上
    for cut in (1, 4):
        _assert_close(ref_entropy_cut(psi, N, cut), 0.0, 1e-14,
                      f"乘积态熵 cut={cut}")


def test_entropy_bell_state_ln2():
    """N=2 Bell 态 (|↑↓⟩−|↓↑⟩)/√2 在 cut=1 的熵 == ln 2（≤1e−14）。

    该 Bell 态即 ref_dimer_state_full(2)，一举两得。
    """
    bell = ref_dimer_state_full(2)
    _assert_close(ref_entropy_cut(bell, 2, 1), LN2, 1e-14, "Bell 态熵")


def test_dimer_state_odd_n_rejected():
    """N 为奇数时二聚体态无定义，必须 raise ValueError。"""
    with pytest.raises(ValueError):
        ref_dimer_state_full(5)


# ---------------------------------------------------------------- 7. mutant
def test_mutants_change_energy():
    """三种 mutant（N=6, J1=1, J2=0.5, Δ=1）能量均与无 mutant 不同（>1e−8）。"""
    E_base, _ = ref_ground_state_full(6, 1.0, 0.5, 1.0)
    for mu in ("drop_J2", "flip_sign", "add_wrap"):
        E_mu, _ = ref_ground_state_full(6, 1.0, 0.5, 1.0, _mutant=mu)
        d = abs(E_mu - E_base)
        assert d > 1e-8, f"mutant={mu!r}: E={E_mu!r} 与基线 E={E_base!r} |差|={d:.3e} ≤ 1e-8"


def test_mutant_unknown_raises():
    """未知 _mutant='bogus'：全空间与扇区口径都必须 raise ValueError。"""
    with pytest.raises(ValueError):
        ref_ground_state_full(6, 1.0, 0.5, 1.0, _mutant="bogus")
    with pytest.raises(ValueError):
        ref_ground_state_sector(6, 1.0, 0.5, 1.0, _mutant="bogus")


# ------------------------------------- 8. 基准实验/文献能量锚（双源对拍前的额外体检）
def test_heisenberg_energy_anchors():
    """J2=0 海森堡链基态能的已知值（参考锚点 A2/A3 与可解析小 N）。

    * N=4 OBC 解析值 −(3+2√3)/4（Sz=0 扇区手工对角化，手工对角化验证）；
    * N=4 PBC 解析值 −2.0（注意：conventions B1 行"[Lit] N=4 恰为 −2.0"实为 PBC 值，
      OBC 为 −(3+2√3)/4 ≈ −1.6160）；
    * N=8 OBC/PBC 为规格 4 位锚 −3.3749 / −3.6511（按 4 位精度，容差 1e−3）；
    * N=6 OBC 文献值 −2.4936（[Lit]，容差 1e−3）。
    """
    E0_4_obc, _ = ref_ground_state_full(4, 1.0, 0.0, 1.0)
    _assert_close(E0_4_obc, -(3.0 + 2.0 * np.sqrt(3.0)) / 4.0, 1e-10, "N=4 OBC E0 解析")
    E0_4_pbc, _ = ref_ground_state_full(4, 1.0, 0.0, 1.0, pbc=True)
    _assert_close(E0_4_pbc, -2.0, 1e-10, "N=4 PBC E0 解析")
    E0_8_obc, _ = ref_ground_state_full(8, 1.0, 0.0, 1.0)
    _assert_close(E0_8_obc, -3.3749, 1e-3, "N=8 OBC E0 参考锚点(4位)")
    E0_8_pbc, _ = ref_ground_state_full(8, 1.0, 0.0, 1.0, pbc=True)
    _assert_close(E0_8_pbc, -3.6511, 1e-3, "N=8 PBC E0 参考锚点(4位)")
    E0_6_obc, _ = ref_ground_state_full(6, 1.0, 0.0, 1.0)
    _assert_close(E0_6_obc, -2.4936, 1e-3, "N=6 OBC E0 文献[Lit](4位)")
