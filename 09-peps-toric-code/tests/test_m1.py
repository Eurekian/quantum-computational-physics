# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""M1 测试：lattice / ops / peps / ground + 独立参考对拍 + 突变注入（校检矩阵 M1 子集）。

校检编号对照规格：C1=校检1（A_v/B_p 全 +1）、C2=校检2（PEPS↔枚举）、
C3=校检3（闭圈计数公式）、C7=补充（独立 ED）、C8=补充（GF(2) 交换子）、
C9=补充（突变必被捕获）、另含参考实现自校准。
"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src import ground, lattice, ops, peps
from ref import ref_bruteforce, ref_dense_ed, ref_entropy

LN2 = float(np.log(2.0))


# ---------------- 参考实现自校准（测试代码本身也会错，先在解析小体系上校准） ----------------

def test_ref_entropy_calibration():
    # Bell：S = ln2；4 比特 GHZ 对半分：S = ln2；均匀 8 维乘积最大纠缠（1|7 比特）S = 3ln2
    bell = np.zeros(4); bell[0] = bell[3] = 1 / np.sqrt(2)
    s, ev = ref_entropy.entropy_eig(bell, [0])
    assert abs(s - LN2) < 1e-14
    ghz = np.zeros(8); ghz[0] = ghz[7] = 1 / np.sqrt(2)
    s, _ = ref_entropy.entropy_eig(ghz, [0, 1])
    assert abs(s - LN2) < 1e-14
    # 最大纠缠：M = I_8/sqrt(8) 展平成 2^6 向量，前 3 比特为区域
    M = np.eye(8) / np.sqrt(8.0)
    psi = M.reshape(-1)          # 下标 = r*8 + c：bit0..2 = c，bit3..5 = r
    s, _ = ref_entropy.entropy_eig(psi, [3, 4, 5])
    assert abs(s - 3 * LN2) < 1e-14


def test_ref_dense_ed_small():
    # 2x2 OBC：4 顶点、1 面、4 边；E0 = -(4+1) = -5，唯一基态
    r = ref_dense_ed.ground_by_dense(2, 2, False)
    assert r["N"] == 4 and r["Nv"] == 4 and r["Nf"] == 1
    assert abs(r["E0"] - (-5.0)) < 1e-10 and r["degeneracy"] == 1
    # 2x2 环面：8 边、4 顶点、4 面；E0 = -8，简并 4（环面拓扑简并在小尺寸也成立）
    r = ref_dense_ed.ground_by_dense(2, 2, True)
    assert abs(r["E0"] - (-8.0)) < 1e-10 and r["degeneracy"] == 4


# ---------------- lattice ----------------

def test_lattice_counts():
    assert lattice.counts(3, 3, True) == (18, 9, 9)
    assert lattice.counts(3, 3, False) == (12, 9, 4)
    assert lattice.counts(3, 4, True) == (24, 12, 12)
    assert lattice.counts(3, 4, False) == (17, 12, 6)
    assert lattice.counts(2, 2, False) == (4, 4, 1)


def test_lattice_degrees():
    for pbc in (True, False):
        bits = lattice.edge_bits(3, 3, pbc)
        for x in range(3):
            for y in range(3):
                ve = lattice.vertex_edges(3, 3, pbc, x, y)
                assert len(set(ve)) == len(ve), "顶点边不应重复"
    # PBC：每顶点恰 4 条；OBC：角 2、边 3、心 4
    assert all(len(lattice.vertex_edges(3, 3, True, x, y)) == 4 for x in range(3) for y in range(3))
    assert len(lattice.vertex_edges(3, 3, False, 0, 0)) == 2
    assert len(lattice.vertex_edges(3, 3, False, 1, 0)) == 3
    assert len(lattice.vertex_edges(3, 3, False, 1, 1)) == 4
    # 每条边恰属于两个顶点（PBC）
    from collections import Counter
    c = Counter()
    for x in range(3):
        for y in range(3):
            for b in lattice.vertex_edges(3, 3, True, x, y):
                c[b] += 1
    assert set(c.values()) == {2} and len(c) == 18


def test_lattice_mutate_raises():
    for bad in ("nope", 123, "swap_h_index"):
        try:
            lattice.vertex_edges(3, 3, True, 0, 0, mutate=bad)
            raise AssertionError("unknown mutate 应 raise")
        except ValueError:
            pass


# ---------------- ops（小体系解析核对） ----------------

def test_ops_small_analytic():
    # 2x2 OBC：|空构图> = |0>：全部 <A_v>=1，唯一面 <B_p>=0（翻转后正交），E = -4
    n = len(lattice.edges(2, 2, False))
    psi = np.zeros(1 << n); psi[0] = 1.0
    av = ops.expect_Av(psi, 2, 2, False)
    bp = ops.expect_Bp(psi, 2, 2, False)
    assert len(av) == 4 and all(abs(v - 1.0) < 1e-15 for v in av.values())
    assert len(bp) == 1 and abs(list(bp.values())[0] - 0.0) < 1e-15
    assert abs(ops.energy(psi, 2, 2, False) - (-4.0)) < 1e-14
    # 算符代数：σz σx σz = -σx（单边，X 基底下 σx=diag(1,-1)、σz=翻转）
    m = 1 << 0
    chi = np.zeros(2); chi[0] = 1.0
    lhs = ops.apply_xor(ops.apply_parity(ops.apply_xor(chi, m), m), m)   # σz σx σz|χ>
    rhs = -ops.apply_parity(chi, m)                                       # -σx|χ>
    assert np.allclose(lhs, rhs)


def test_commute_report_exact():
    rep = ops.commute_report(3, 3, True)
    assert rep["[Wx,A_v]"]["commute_all"] is True
    assert rep["[Wy,A_v]"]["commute_all"] is True
    assert rep["[Wx,B_p]"]["commute_all"] is True
    assert rep["[Wy,B_p]"]["commute_all"] is True
    assert rep["[Wx,Wy]"]["commute_all"] is True
    assert rep["[Wx,Wy]"]["disjoint_support"] is True
    # 突变：W_x 换成开弦（少一条边）后应与端点处的 A_v 反对易
    rep_bad = ops.commute_report(3, 3, True, mutate="w_open_string")
    assert rep_bad["[Wx,A_v]"]["commute_all"] is False


# ---------------- PEPS（校检1/2 的核心） ----------------

def _check_peps_vs_enum(Lx, Ly, pbc, tol=1e-14):
    psi, log, norm = peps.build_peps_state(Lx, Ly, pbc)
    psi_enum = ground.enum_ground_state(Lx, Ly, pbc)
    n = len(lattice.edges(Lx, Ly, pbc))
    assert psi.size == 1 << n
    assert abs(np.linalg.norm(psi) - 1.0) < 1e-14
    nz = int(np.count_nonzero(psi))
    ov = float(abs(np.dot(psi, psi_enum)) ** 2)
    av = ops.expect_Av(psi, Lx, Ly, pbc)
    bp = ops.expect_Bp(psi, Lx, Ly, pbc)
    devA = max(abs(v - 1.0) for v in av.values())
    devB = max(abs(v - 1.0) for v in bp.values())
    assert nz == len(ground.all_cycle_masks(Lx, Ly, pbc)), "非零分量数 = 闭圈构型数"
    assert ov > 1 - tol, f"|<G_PEPS|G_enum>|^2 = {ov}"
    assert devA < tol and devB < tol
    return nz, ov, devA, devB


def test_peps_2x2_obc():
    nz, ov, devA, devB = _check_peps_vs_enum(2, 2, False)
    assert nz == 2            # 空构图 + 整圈
    assert devA < 1e-14 and devB < 1e-14


def test_peps_3x3_obc():
    nz, ov, devA, devB = _check_peps_vs_enum(3, 3, False)
    assert nz == 16           # 规格 3.1(d)


def test_peps_3x3_pbc():
    nz, ov, devA, devB = _check_peps_vs_enum(3, 3, True)
    assert nz == 1024         # 规格 3.1(d)
    e = ops.energy(peps.build_peps_state(3, 3, True)[0], 3, 3, True)
    assert abs(e - (-18.0)) < 1e-12


def test_peps_shapes_logged():
    _, log, _ = peps.build_peps_state(3, 3, False)
    joined = "\n".join(log)
    assert "absorb vertex (0,0)" in joined and "absorb vertex (2,2)" in joined
    assert any("E shape=" in line for line in log)
    assert any("norm_before_normalize" in line for line in log)


# ---------------- ground：圈空间 / 扇区 / W（校检3 前置） ----------------

def test_cycle_dims_and_formula():
    for (Lx, Ly) in [(3, 3), (3, 4), (2, 2), (4, 3)]:
        n, nv, _ = lattice.counts(Lx, Ly, True)
        assert ground.cycle_space_dim(Lx, Ly, True) == n - nv + 1
        n2, nv2, _ = lattice.counts(Lx, Ly, False)
        assert ground.cycle_space_dim(Lx, Ly, False) == n2 - nv2 + 1, "疑义B：OBC 同样适用"


def test_sectors_and_W():
    S = ground.sector_states(3, 3)
    assert sorted(S.keys()) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    sizes = [int(np.sum(v != 0)) for v in S.values()]
    assert sizes == [256] * 4
    # 正交归一
    for k1, v1 in S.items():
        for k2, v2 in S.items():
            ip = float(np.dot(v1, v2))
            assert abs(ip - (1.0 if k1 == k2 else 0.0)) < 1e-14
    G, info = ground.ground_states_W(3, 3)
    assert sorted(G.keys()) == sorted([(p, q) for p in (1, -1) for q in (1, -1)])
    for k, (rx, ry) in info["eig_residual"].items():
        assert rx < 1e-14 and ry < 1e-14, f"W 本征方程残差 {k}: {rx, ry}"
    # 能量全部 -18
    for psi in G.values():
        assert abs(ops.energy(psi, 3, 3, True) - (-18.0)) < 1e-12
    # 四态等权和 = |S_00>（推导预期，见规划 #20）
    phi = ground.phi_four(G)
    assert np.max(np.abs(phi - S[(0, 0)])) < 1e-14


def test_homology_examples():
    bits = lattice.edge_bits(3, 3, True)
    col = 0
    for y in range(3):
        col |= 1 << bits[(0, y, "v")]
    row = 0
    for x in range(3):
        row |= 1 << bits[(x, 0, "h")]
    assert ground.homology(col, 3, 3) == (0, 1)   # 竖列绕 y
    assert ground.homology(row, 3, 3) == (1, 0)   # 横行绕 x
    assert ground.homology(col ^ row, 3, 3) == (1, 1)
    assert ground.homology(0, 3, 3) == (0, 0)


# ---------------- 独立参考对拍（C3 / C7） ----------------

def test_ref_bruteforce_counts():
    for (Lx, Ly, pbc, expect_closed) in [
        (3, 3, True, 1024), (3, 3, False, 16),
        (3, 4, True, 8192), (3, 4, False, 64),
        (2, 2, True, 32), (2, 2, False, 2),
    ]:
        r = ref_bruteforce.count_and_sectors(Lx, Ly, pbc)
        assert r["closed"] == expect_closed, (Lx, Ly, pbc, r)
        assert r["closed"] == 2 ** ground.cycle_space_dim(Lx, Ly, pbc)
        if pbc:
            assert r["n_sectors"] == 4
            assert set(r["sectors"].values()) == {expect_closed // 4}


def test_ref_ed_energies_match_src_states():
    # OBC 3x3：密集 ED 基态能 = -13（Nv=9 面 4），且 src 枚举态能量一致
    r = ref_dense_ed.ground_by_dense(3, 3, False)
    assert abs(r["E0"] - (-13.0)) < 1e-9, r
    psi_obc = ground.enum_ground_state(3, 3, False)
    assert abs(ops.energy(psi_obc, 3, 3, False) - r["E0"]) < 1e-12
    # PBC 3x3：Lanczos E0 = -18、简并 4；src |S_ab> 能量一致
    r2 = ref_dense_ed.ground_by_lanczos(3, 3, True, k=10)
    assert abs(r2["E0"] - (-18.0)) < 1e-9, r2
    assert r2["degeneracy_in_k"] == 4, r2
    for psi in ground.sector_states(3, 3).values():
        assert abs(ops.energy(psi, 3, 3, True) - r2["E0"]) < 1e-12


# ---------------- 突变注入矩阵（C9：每个突变至少触发一个校检失败） ----------------

def test_mutant_contract_order_caught_by_C2():
    # 腿配对错的真实失败模式：网络无法闭合（RuntimeError）或态错误（重叠<1）
    try:
        psi_bad, _, norm = peps.build_peps_state(3, 3, False, mutate="contract_order")
    except RuntimeError as e:
        assert "unexpected legs" in str(e)      # 收缩网络不闭合：C2 层面直接失败
        return
    if norm == 0.0:                             # 全零态：C2 以重叠=0 捕获
        assert np.count_nonzero(psi_bad) == 0
        return
    ov = float(abs(np.dot(psi_bad, ground.enum_ground_state(3, 3, False))) ** 2)
    assert ov < 1 - 1e-10, f"C2 应捕获 contract_order，重叠 {ov}"


def test_mutant_drop_norm_caught_by_C2():
    psi_bad, _, _ = peps.build_peps_state(3, 3, False, mutate="drop_norm")
    ov = float(abs(np.dot(psi_bad, ground.enum_ground_state(3, 3, False))) ** 2)
    assert abs(ov - 1.0) > 1e-10, "C2 应捕获漏归一化"


def test_mutant_c_anticopy_caught_by_C1_C2():
    psi_bad, _, norm = peps.build_peps_state(3, 3, False, mutate="c_anticopy")
    if norm == 0.0:
        assert np.count_nonzero(psi_bad) == 0
        return
    ov = float(abs(np.dot(psi_bad, ground.enum_ground_state(3, 3, False))) ** 2)
    assert ov < 1 - 1e-10, "C2 应捕获 C 张量错误"
    av = ops.expect_Av(psi_bad, 3, 3, False)
    assert max(abs(v - 1.0) for v in av.values()) > 1e-10, "C1 应捕获 C 张量错误"


def test_mutant_q_parity_odd_caught_by_C1_C2():
    psi_bad, _, norm = peps.build_peps_state(3, 3, False, mutate="q_parity_odd")
    assert norm == 0.0 and np.count_nonzero(psi_bad) == 0   # 全零态：任何校检都会失败
    ov = float(abs(np.dot(psi_bad, ground.enum_ground_state(3, 3, False))) ** 2)
    assert ov < 1e-10


def test_mutant_vertex_edges_caught_by_C1():
    psi, _, _ = peps.build_peps_state(3, 3, False)
    av = ops.expect_Av(psi, 3, 3, False)      # 正常构造的态
    # 用被突变破坏的格点定义重算 <A_v>：应显著偏离 1（除孤立巧合外全错）
    bad_vals = []
    for x in range(3):
        for y in range(3):
            bits = lattice.vertex_edges(3, 3, False, x, y, mutate="vertex_h_shift")
            m = 0
            for b in bits:
                m |= 1 << b
            sgn = 1.0 - 2.0 * (np.bitwise_count(np.arange(psi.size) & m) & 1)
            bad_vals.append(abs(float(np.dot(psi * psi, sgn)) - 1.0))
    assert max(bad_vals) > 1e-10, "C1 应捕获顶点边索引错误"


def test_mutant_independent_constraints_caught_by_C3():
    dim_bad = len(ground.cycle_masks(3, 3, True, mutate="independent_constraints"))
    assert dim_bad == 10 - 1 and 2 ** dim_bad != 1024


def test_mutant_use_row_for_hx_caught_by_W_residual():
    G, info = ground.ground_states_W(3, 3, mutate="use_row_for_hx")
    worst = max(max(r) for r in info["eig_residual"].values())
    assert worst > 1e-10, "W 本征残差应捕获扇区标记错误"


def test_mutant_ops_flip_sign_caught_by_C7():
    psi = ground.enum_ground_state(3, 3, True)
    e_bad = ops.energy(psi, 3, 3, True, mutate="flip_sign")
    assert abs(e_bad - (-18.0)) > 1.0        # 与独立 ED 的 -18 偏差巨大


def test_mutant_unknown_raises_everywhere():
    cases = [
        lambda: peps.build_peps_state(3, 3, True, mutate="bogus"),
        lambda: ground.cycle_masks(3, 3, True, mutate="bogus"),
        lambda: ground.homology(0, 3, 3, mutate="bogus"),
        lambda: ops.energy(np.zeros(8), 2, 2, False, mutate="bogus"),
        lambda: lattice.plaquette_edges(3, 3, True, 0, 0, mutate="bogus"),
        lambda: peps.tensors(mutate="bogus"),
    ]
    for fn in cases:
        try:
            fn()
            raise AssertionError("应 raise ValueError")
        except ValueError:
            pass


# ---------------- Hadamard 等价（疑义C 的数值证据） ----------------

def test_hadamard_equivalence_notes_convention():
    """标准（A_v=∏σz, B_p=∏σx, σz 基底闭圈）与规格约定相差逐边 Hadamard。

    对规格基态逐边作用 H（X 基底下 H 把 sigma^x 对角 <-> sigma^z 翻转互换），
    所得态在标准算符下应给出同样的期望结构：这里核对
    <prod sigma^z_顶点串> = +1（标准 A_v 在 σz 基底的对应物）。
    """
    psi = ground.enum_ground_state(3, 3, True)
    n = 18
    # 逐边 Hadamard：X 基底下 H|b> = 2^{-N/2} sum_{b'} (-1)^{b·b'} |b'>
    idx = np.arange(1 << n, dtype=np.int64)
    Hpsi = np.zeros_like(psi)
    for b in range(1 << n):
        if psi[b] != 0.0:
            signs = 1.0 - 2.0 * (np.bitwise_count(idx & np.int64(b)) & 1)
            Hpsi += psi[b] * signs / np.sqrt(1 << n)
    # 标准 A_v = ∏σz（顶点四边）：X 基底下 σz 是翻转，∏σz(顶点) = XOR 顶点掩码置换
    masks = ops.operator_masks(3, 3, True)
    base = idx
    for m in masks["Av"]:
        val = float(np.dot(Hpsi, Hpsi[base ^ np.int64(m)]))
        assert abs(val - 1.0) < 1e-12, "Hadamard 变换后标准 <A_v> 应仍为 +1"
