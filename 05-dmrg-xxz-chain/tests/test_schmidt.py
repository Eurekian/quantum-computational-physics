# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Schmidt 分解 / 纠缠熵 / 两种截断对比 的测试。

锚点策略
--------
* 解析锚点（第 1 节）全部在测试内自造态，不依赖 src.xxz_chain：
  乘积态 S=0、Bell 对 S=ln2、GHZ 型任意切口 S=ln2、"均匀叠加=乘积态"（S=0，
  规格书特别标注的易错推导）、跨切口完全关联态（均匀 Schmidt 值 → S=ln r）。
* 物理锚点（第 3 节）用 src.hamiltonian_dense + src.ed.ground_state（N=12 的
  J2=0 与 MG 点各对角化一次，模块级 fixture 复用）。
* 独立对拍：ref.ref_ed（逐比特构造 H、显式整数分组算熵，与 reshape 路线零共享
  代码）。其中"随机非对称态的全切口对拍"可甄别镜像切口错误——若实现误用
  reshape(2^cut, 2^(N−cut))（行=最后 cut 个格点），算出的是镜像切口 N−cut 的熵，
  随机态上必然失配；反射对称态（Bell/GHZ/MG/基态剖面）对此不敏感。

实测记录（N=12, J1=1, J2=0, Δ=1, OBC 精确基态，cut=6）
--------
    E0 = −5.142090632840529   S(6) = 0.5368332535921649
    s1 = 0.9317240613391381（s² 谱：0.868 主导 + 三重简并壳层 0.0439×3 + …）
    剖面呈奇偶锯齿（奇切口 ~0.69–0.75 > 偶切口 ~0.41–0.54）：开边界诱导二聚化，
    随 J2→0.5（MG 点）锐化为精确的 {0, ln2}；PBC 对照剖面光滑、中点 S=1.1842。
规格书先验区间 s1∈(0.5,0.9)、S(6)=0.96±0.15 与实测不符（疑按光滑剖面/周期链
直觉估的）；本文件按"如实记录实测 + 独立对拍锁定"处理，见 numerical benchmark
builder_schmidt.md 的偏离项说明。
"""

import numpy as np
import pytest

from ref.ref_ed import ref_entropy_cut, ref_ground_state_full
from src.ed import ground_state
from src.schmidt import (
    entanglement_entropy,
    entropy_from_weights,
    entropy_profile,
    half_chain_hamiltonian,
    schmidt_values,
    truncation_comparison,
)
from src.xxz_chain import hamiltonian_dense

LN2 = float(np.log(2.0))


# ================================================================ 解析锚点

def test_product_state_entropy_zero():
    """乘积态（每格点独立的单量子比特态）任意切口 S=0（文献例 1）。

    用非均匀的逐格点角度构造，避免与"均匀叠加"等其他锚点简并。
    """
    N = 6
    s = np.arange(1 << N, dtype=np.int64)
    psi = np.ones(1 << N)
    for j in range(N):
        th = 0.3 + 0.19 * j
        psi *= np.where((s >> j) & 1, np.cos(th), np.sin(th))
    assert abs(np.linalg.norm(psi) - 1.0) <= 1e-13
    prof = entropy_profile(psi, N)
    assert prof.shape == (N - 1,)
    assert np.max(np.abs(prof)) <= 1e-14, f"乘积态剖面应全为 0，实测 {prof}"


def test_bell_pair():
    """N=2 Bell 态 (|↑↓⟩+|↓↑⟩)/√2：Schmidt 值 (1/√2, 1/√2)，S=ln2。"""
    psi = np.zeros(4)
    psi[0b01] = psi[0b10] = 1.0 / np.sqrt(2.0)  # s=Σb_j 2^j：格点 0=最低位
    sv = schmidt_values(psi, 2, 1)
    assert sv.size == 2
    assert np.max(np.abs(sv - 1.0 / np.sqrt(2.0))) <= 1e-15, f"Schmidt 值 {sv}"
    assert abs(entanglement_entropy(psi, 2, 1) - LN2) <= 1e-14


def test_ghz_n6_all_cuts():
    """GHZ 型 (|↑…↑⟩+|↓…↓⟩)/√2：任何切口都只有 2 个非零 Schmidt 值，S=ln2。"""
    N = 6
    psi = np.zeros(1 << N)
    psi[0] = psi[(1 << N) - 1] = 1.0 / np.sqrt(2.0)
    for cut in range(1, N):
        S = entanglement_entropy(psi, N, cut)
        assert abs(S - LN2) <= 1e-14, f"cut={cut}: S={S} != ln2={LN2}"
        sv = schmidt_values(psi, N, cut)
        assert abs(sv[0] - 1 / np.sqrt(2)) <= 1e-15 and abs(sv[1] - 1 / np.sqrt(2)) <= 1e-15
        if sv.size > 2:
            assert np.max(sv[2:]) <= 1e-15


def test_uniform_superposition_is_product():
    """均匀叠加 Σ_s|s⟩/√16 是乘积态 ⊗(|↑⟩+|↓⟩)/√2，任意切口 S=0、秩 1。

    规格书特别标注的易错点：均匀叠加 ≠ 大熵 cat 态。切口矩阵
    M = (1/4)·ones(4,4) 秩 1（两行相同），Schmidt 值 (1,0,0,0)，
    S = −1·ln1 = 0——不是"全 1/2 → S=ln4"。
    """
    N = 4
    psi = np.full(1 << N, 1.0 / 4.0)
    sv = schmidt_values(psi, N, 2)
    assert abs(sv[0] - 1.0) <= 1e-13, f"最大 Schmidt 值应为 1，实测 {sv[0]}"
    assert np.max(sv[1:]) <= 1e-8, f"次大 Schmidt 值应为 0，实测 {sv}"
    for cut in (1, 2, 3):
        S = entanglement_entropy(psi, N, cut)
        assert abs(S) <= 1e-14, f"cut={cut}: 均匀叠加是乘积态，S={S} 应为 0"


def test_correlated_state_maximally_entangled():
    """跨切口完全关联态：ψ[s]=1/2 当且仅当低 2 位 == 高 2 位。

    推导（本测试的"正确期望值"自行得出）：切口矩阵 M[A,B] = (1/2)·I₄
    （非零分量 s∈{0,5,10,15} 恰为 iA==iB），Schmidt 值 4×(1/2) → S(2)=ln4；
    切口 1/3 处 M 只有两条正交行 → 值 (1/√2,1/√2) → S=ln2。
    这是"均匀分布在 r 个值 ⇒ S=ln r（最大纠缠）"的直接锚点。
    """
    N = 4
    psi = np.zeros(1 << N)
    for s in range(1 << N):
        if (s & 3) == (s >> 2):
            psi[s] = 0.5
    assert abs(np.linalg.norm(psi) - 1.0) <= 1e-15
    sv = schmidt_values(psi, N, 2)
    assert np.max(np.abs(sv - 0.5)) <= 1e-15, f"Schmidt 值应 4×(1/2)，实测 {sv}"
    prof = entropy_profile(psi, N)
    expected = np.log([2.0, 4.0, 2.0])
    assert np.max(np.abs(prof - expected)) <= 1e-14, f"剖面 {prof} != {expected}"


def test_correlated_state_complex_phases():
    """复系数路径：上题态加任意相位仍为对角（带相位）切口矩阵，Schmidt 值取模不变。"""
    N = 4
    psi = np.zeros(1 << N, dtype=complex)
    for s, ph in zip([0, 5, 10, 15], [0.0, np.pi / 3, np.pi / 4, 0.0]):
        psi[s] = np.exp(1j * ph) / 2.0
    sv = schmidt_values(psi, N, 2)
    assert np.max(np.abs(sv - 0.5)) <= 1e-15, f"复态 Schmidt 值 {sv}"
    assert abs(entanglement_entropy(psi, N, 2) - np.log(4.0)) <= 1e-14


# ================================================================ 规整与稳健性

def test_schmidt_values_normalized_descending_and_svd_evd_equivalence():
    """随机态：Σs²=1（≤1e−13）、降序、且 s² == ρ_A=M M† 的本征值（第 20 页
    SVD 与 EVD 截断等价的谱层面验证，ρ_A 在测试内独立装配）。"""
    rng = np.random.default_rng(20261019)
    N, cut = 6, 3
    psi = rng.standard_normal(1 << N)
    psi /= np.linalg.norm(psi)
    sv = schmidt_values(psi, N, cut)
    assert abs(float(np.sum(sv ** 2)) - 1.0) <= 1e-13, f"Σs²={np.sum(sv**2)}"
    assert np.all(sv[:-1] >= sv[1:] - 1e-15), f"未按降序返回: {sv}"
    M = psi.reshape(1 << (N - cut), 1 << cut).T  # 与实现同约定：A=低位=行
    rho = M @ M.conj().T
    ev = np.sort(np.linalg.eigvalsh(rho))[::-1]
    assert np.max(np.abs(sv ** 2 - ev)) <= 1e-13, "s² 与 ρ_A 本征值应一致（SVD≡EVD）"


def test_entropy_from_weights_zeros_and_order():
    """0·ln0≡0（含精确 0、下溢 1e−320），不产生 nan/inf；与次序无关。"""
    w = np.array([0.5, 0.5, 0.0, 0.0, 1e-320])
    S = entropy_from_weights(w)
    assert np.isfinite(S) and abs(S - LN2) <= 1e-14, f"S={S}"
    assert abs(entropy_from_weights(np.array([1.0, 0.0, 0.0]))) <= 1e-15
    w3 = np.array([0.1, 0.2, 0.7])
    rng = np.random.default_rng(7)
    perm = rng.permutation(3)
    assert abs(entropy_from_weights(w3) - entropy_from_weights(w3[perm])) <= 1e-15


def test_entropy_from_weights_rejects_bad_input():
    """Σw≠1（含全零向量）、越界概率、复数输入一律 ValueError（信息含两侧数值）。"""
    with pytest.raises(ValueError):
        entropy_from_weights(np.array([0.5, 0.2]))  # Σ=0.7
    with pytest.raises(ValueError):
        entropy_from_weights(np.zeros(4))  # Σ=0
    with pytest.raises(ValueError):
        entropy_from_weights(np.array([1.5, -0.5]))  # 越界概率
    with pytest.raises(ValueError):
        entropy_from_weights(np.array([0.5 + 0j, 0.5]))  # 复数


# ================================================================ 与 ref 的独立对拍

def test_random_states_agree_with_ref():
    """随机非对称态全切口与 ref_entropy_cut 对拍（≤1e−12）。

    ref 用显式整数→(行,列) 分组（行=低位=前 cut 个格点），不用 reshape；
    若实现把行/列搞反或算成镜像切口，随机态上必失配（反射对称锚点查不出）。
    ref_entropy_cut 只接受实数输入，复数路径由上面的复解析锚点覆盖。
    """
    rng = np.random.default_rng(20261019)
    worst = 0.0
    for N in (5, 6):
        psi = rng.standard_normal(1 << N)
        psi /= np.linalg.norm(psi)
        for cut in range(1, N):
            a = entanglement_entropy(psi, N, cut)
            b = ref_entropy_cut(psi, N, cut)
            worst = max(worst, abs(a - b))
            assert abs(a - b) <= 1e-12, f"N={N} cut={cut}: src={a} ref={b}"
    assert worst <= 1e-12


# ================================================================ N=12 物理锚点

@pytest.fixture(scope="module")
def heis12():
    """N=12, J1=1, J2=0, Δ=1 的 OBC 精确基态与全链 H（一次对角化，模块内复用）。"""
    H = hamiltonian_dense(12, 1.0, 0.0, 1.0)
    E0, psi = ground_state(H)
    return E0, psi, H


@pytest.fixture(scope="module")
def mg12():
    """MG 点（J2=0.5, Δ=1）N=12 的 OBC 精确基态（严格基态 |D0⟩，E0=−3N/8=−4.5）。"""
    H = hamiltonian_dense(12, 1.0, 0.5, 1.0)
    E0, psi = ground_state(H)
    return E0, psi


def test_heisenberg12_schmidt_anchors(heis12):
    """N=12 海森堡 OBC 基态 cut=6 的自查（实测值见文件头；先验区间偏离见报告）。

    断言内容均为双重验证过的结构事实：
    (i)   Σs²=1（≤1e−13）；
    (ii)  S(1)=ln2 精确（总单重态 ⇒ ρ_格点=I/2；若 Δ≠1 或键符号出错即破坏）；
    (iii) 剖面反射对称 S(l)=S(N−l)（≤1e−12，反射对称 H 的唯一基态；镜像切口式
          实现会把它退化为恒等式，本条即甄别）；
    (iv)  奇偶锯齿：奇切口熵 > 两侧偶切口熵（开边界诱导二聚化；MG 点极限 {0,ln2}）；
    (v)   实测中心值锁定在记录值附近（S(6)=0.5368，s1=0.9317）；
    (vi)  与 ref（逐比特 H + 显式分组熵）全剖面独立对拍 ≤1e−10。
    """
    E0, psi, H = heis12
    N = 12
    # (i)
    sv = schmidt_values(psi, N, 6)
    assert abs(float(np.sum(sv ** 2)) - 1.0) <= 1e-13, f"Σs²={np.sum(sv**2)}"
    # (ii)
    S1 = entanglement_entropy(psi, N, 1)
    assert abs(S1 - LN2) <= 1e-14, f"S(1)={S1} != ln2={LN2}（单重态 ⇒ ρ_site=I/2）"
    # (iii)
    prof = entropy_profile(psi, N)
    assert prof.shape == (N - 1,)
    sym = float(np.max(np.abs(prof - prof[::-1])))
    assert sym <= 1e-12, f"反射对称破缺 {sym} > 1e-12"
    # (iv)
    for l in range(2, N - 1, 2):  # 偶切口是局部极小
        assert prof[l - 1] < prof[l - 2] and prof[l - 1] < prof[l], (
            f"l={l}: S={prof[l-1]} 应小于两侧 {prof[l-2]},{prof[l]}（奇偶锯齿）"
        )
    # (v) 实测锁定（规格书先验 s1∈(0.5,0.9)、S(6)=0.96±0.15 与实测不符，如实记录）
    s1 = float(sv[0])
    assert 0.90 < s1 < 0.96, f"s1={s1}（实测记录 0.9317240613391381）"
    S6 = float(prof[5])
    assert 0.45 < S6 < 0.65, f"S(6)={S6}（实测记录 0.5368332535921649，OBC 锯齿偶支）"
    # (vi) 独立对拍
    E_ref, psi_ref = ref_ground_state_full(N, 1.0, 0.0, 1.0)
    assert abs(E0 - E_ref) <= 1e-10, f"src E0={E0} vs ref E0={E_ref}"
    prof_ref = np.array([ref_entropy_cut(psi_ref, N, l) for l in range(1, N)])
    worst = float(np.max(np.abs(prof - prof_ref)))
    assert worst <= 1e-10, f"剖面 src vs ref 最大偏差 {worst}"


def test_mg12_profile(mg12):
    """MG 点 N=12：S(l) 只取 {0, ln2}，奇数切口=ln2、偶数=0（校检 2c）。

    基态为二聚体覆盖 (0,1),(2,3),…：偶切口不切穿任何单重态（S=0），奇切口
    恰切穿一个（S=ln2）。E0=−3N/8=−4.5 同时锁定。
    """
    E0, psi = mg12
    N = 12
    assert abs(E0 - (-4.5)) <= 1e-10, f"MG E0={E0} != -4.5"
    prof = entropy_profile(psi, N)
    for l in range(1, N):
        expected = LN2 if l % 2 == 1 else 0.0
        assert abs(prof[l - 1] - expected) <= 1e-12, (
            f"l={l}: S={prof[l-1]} != {expected}"
        )


# ================================================================ 两种截断对比（核心实验 2）

def test_truncation_comparison_heisenberg(heis12):
    """N=12 J2=0 基态 cut=6，m∈{2,4,6,8,12,16,64} 的两种截断一致性。

    (a) err_dm 随 m 单调不增；(b) 逐点 err_dm ≤ err_nrg（Eckart–Young）；
    (c) m=64=满秩时 err_dm≈0；(d) E_dm ≥ E0（变分）；
    (e) 恒等式 overlap_dm = sqrt(1 − discarded_dm)；(f) overlap_dm ≥ overlap_nrg。
    """
    E0, psi, H = heis12
    N, cut = 12, 6
    H_A = half_chain_hamiltonian(N, 1.0, 0.0, 1.0, cut)
    m_list = [2, 4, 6, 8, 12, 16, 64]
    rows = truncation_comparison(psi, N, cut, H, H_A, m_list)
    assert [r["m"] for r in rows] == m_list
    for i, r in enumerate(rows):
        # (d) 变分：任何归一化态的能量不低于基态能量（E0 取 ⟨ψ|H|ψ⟩）
        assert r["E_dm"] >= E0 - 1e-13, (
            f"m={r['m']}: E_dm={r['E_dm']} < E0-1e-13={E0 - 1e-13}"
        )
        # (b) Eckart–Young：密度矩阵截断不劣于能量截断
        assert r["err_dm"] <= r["err_nrg"] + 1e-13, (
            f"m={r['m']}: err_dm={r['err_dm']} > err_nrg={r['err_nrg']}"
        )
        # (e) 解析恒等式：overlap_dm = √(Σ_{α≤m}s²)
        assert abs(r["overlap_dm"] - np.sqrt(1.0 - r["discarded_dm"])) <= 1e-12, (
            f"m={r['m']}: overlap_dm={r['overlap_dm']} vs sqrt(1-disc)="
            f"{np.sqrt(1.0 - r['discarded_dm'])}"
        )
        # (f) Eckart–Young 的重叠版本：dm 截断最大化 |⟨ψ_m|ψ⟩|
        assert r["overlap_dm"] >= r["overlap_nrg"] - 1e-12, (
            f"m={r['m']}: overlap_dm={r['overlap_dm']} < overlap_nrg={r['overlap_nrg']}"
        )
    # (a) 单调不增（相邻差远大于浮点噪声，另留 1e-13 余量）
    for i in range(len(rows) - 1):
        assert rows[i + 1]["err_dm"] <= rows[i]["err_dm"] + 1e-13, (
            f"m={rows[i]['m']}→{rows[i+1]['m']}: err_dm 反增 "
            f"{rows[i]['err_dm']} → {rows[i+1]['err_dm']}"
        )
    # (c) 满秩恢复精确态
    full = rows[-1]
    assert full["m"] == 64
    assert full["err_dm"] <= 1e-12, f"m=64: err_dm={full['err_dm']}"
    assert abs(full["discarded_dm"]) <= 1e-12, f"m=64: discarded={full['discarded_dm']}"


def test_truncation_comparison_m_beyond_rank(heis12):
    """m 超过满秩按满秩处理（不外推、不报错），结果同 m=满秩。"""
    E0, psi, H = heis12
    H_A = half_chain_hamiltonian(12, 1.0, 0.0, 1.0, 6)
    rows = truncation_comparison(psi, 12, 6, H, H_A, [200])
    assert rows[0]["err_dm"] <= 1e-12, f"m=200: err_dm={rows[0]['err_dm']}"


# ================================================================ 半链块哈密顿量

def _embed_test(n, ops):
    """测试内独立装配：格点 site 的算符嵌入 n 格点全空间（kron 链，格点 0 最快）。"""
    out = np.array([[1.0]])
    for site in range(n - 1, -1, -1):
        out = np.kron(out, ops.get(site, np.eye(2)))
    return out


def _half_chain_independent(cut, J1, J2, delta):
    """测试内独立构造左半链 H（键规则与 C1 相同，但装配代码独立于 src）。"""
    SZ = np.diag([0.5, -0.5])
    SP = np.array([[0.0, 1.0], [0.0, 0.0]])
    SM = SP.conj().T

    def bond(a, b, Jxy, Jz):
        return (
            0.5 * Jxy * (_embed_test(cut, {a: SP, b: SM}) + _embed_test(cut, {a: SM, b: SP}))
            + Jz * _embed_test(cut, {a: SZ, b: SZ})
        )

    H = np.zeros((1 << cut, 1 << cut))
    for j in range(cut - 1):                      # NN: j=0..cut-2
        H += bond(j, j + 1, J1, J1 * delta)
    for j in range(cut - 2):                      # NNN: j=0..cut-3
        H += bond(j, j + 2, J2, J2 * delta)
    return H


def test_half_chain_matches_independent_build():
    """半链 H 与测试内独立 kron 装配逐元素一致（非对称参数 J2=0.3, Δ=0.7）。"""
    H_mod = half_chain_hamiltonian(12, 1.0, 0.3, 0.7, 6)
    H_ref = _half_chain_independent(6, 1.0, 0.3, 0.7)
    assert H_mod.shape == (64, 64)
    assert np.max(np.abs(H_mod - H_ref)) <= 1e-12, "半链 H 与独立装配不一致"
    assert np.max(np.abs(H_mod - H_mod.T)) <= 1e-15, "半链 H 非对称"


def test_half_chain_mg_ground_energy():
    """MG 半链：6 格点开链 J2=0.5 基态 = 3 个二聚体 → E0 = 3×(−3/4) = −2.25。"""
    H_A = half_chain_hamiltonian(12, 1.0, 0.5, 1.0, 6)
    E0 = float(np.linalg.eigvalsh(H_A)[0])
    assert abs(E0 - (-2.25)) <= 1e-10, f"MG 半链基态能 {E0} != -2.25"


def test_half_chain_cut_equals_full():
    """cut=N 时半链 H 即整链 H；MG 点 8 格点锚 E0=−3.0（接口约定）。"""
    H_half = half_chain_hamiltonian(8, 1.0, 0.5, 1.0, 8)
    assert np.array_equal(H_half, hamiltonian_dense(8, 1.0, 0.5, 1.0))
    E0 = float(np.linalg.eigvalsh(H_half)[0])
    assert abs(E0 - (-3.0)) <= 1e-10, f"MG 8 格点 E0={E0} != -3.0"


def test_half_chain_trivial_cuts():
    """cut=0/1 无键 → 1×1 / 2×2 零矩阵（接口约定 C3 的空块/单格点口径）。"""
    assert np.array_equal(half_chain_hamiltonian(4, 1.0, 0.5, 1.0, 0), np.zeros((1, 1)))
    assert np.array_equal(half_chain_hamiltonian(4, 1.0, 0.5, 1.0, 1), np.zeros((2, 2)))


# ================================================================ 输入校验

def test_input_validation():
    """非法输入一律 ValueError：长度不匹配、cut 越界/非整、N=1、坏 m、坏 H_A。"""
    psi8 = np.zeros(8) + 0.25
    with pytest.raises(ValueError):
        schmidt_values(np.zeros(7), 3, 1)       # 长度 7 != 2^3 = 8
    with pytest.raises(ValueError):
        schmidt_values(psi8, 3, 4)              # cut > N
    with pytest.raises(ValueError):
        schmidt_values(psi8, 3, -1)             # cut < 0
    with pytest.raises(ValueError):
        schmidt_values(psi8, 3, 1.5)            # 非整 cut
    with pytest.raises(ValueError):
        schmidt_values(psi8, 1, 0)              # N < 2
    with pytest.raises(ValueError):
        entropy_profile(psi8, 1)                # N < 2
    H = np.eye(8)
    H_A = np.eye(2)
    with pytest.raises(ValueError):
        truncation_comparison(psi8, 3, 1, H, H_A, [0])          # m < 1
    with pytest.raises(ValueError):
        truncation_comparison(psi8, 3, 1, H, H_A, [2.5])        # 非整 m
    with pytest.raises(ValueError):
        truncation_comparison(psi8, 3, 1, H, np.eye(3), [2])    # H_A 形状错
    with pytest.raises(ValueError):
        truncation_comparison(psi8, 3, 1, H, np.array([[0.0, 1.0], [0.0, 0.0]]), [2])  # 非厄米 H_A


def test_entropy_profile_n2_length():
    """N=2 剖面长度为 1（唯一切口）。"""
    psi = np.zeros(4)
    psi[0b01] = psi[0b10] = 1.0 / np.sqrt(2.0)
    prof = entropy_profile(psi, 2)
    assert prof.shape == (1,) and abs(prof[0] - LN2) <= 1e-14
