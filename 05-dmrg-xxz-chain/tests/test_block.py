# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""tests/test_block.py —— 块算符与超块层测试。

核心思路：所有对照量都在**本文件内**用独立构造（本地常量矩阵 + 显式
np.kron 因子链）生成，不复用 src.block 的任何代码路径，保证对拍独立性。

覆盖（对应规格 1-8 条）：
1. N=4 全链精确对拍（append + prepend + conn2 平移 + 三条界面键）；
2. 无截断生长到 3 格点块 H 的谱 == 独立 3 格点开链 H 的谱（左右块各测）；
3. conn/conn2 的作用位置（append 与 prepend）；
4. 空块 enlarge == initial_block；
5. rotate_truncate（单位阵恒等、正交旋转保厄米保谱、矩形 U 截断）；
6. 超块 sparse 与 dense 一致；
7. mutant（wrong_edge 在 J2=0 时完全无害、J2!=0 时出错；drop_interface_J2；bogus raise）；
8. is_valid_block（正常块 True，坏块 False）。
"""

import numpy as np
import pytest
import scipy.sparse as sps

from src.block import (
    Block,
    bond2,
    empty_block,
    enlarge_block,
    initial_block,
    is_valid_block,
    rotate_truncate,
    superblock_hamiltonian,
)

# ---------------------------------------------------------------- 独立对照源
# 本地常量矩阵（不 import src.spinops，避免实现-测试同源错误）
SZ = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=np.float64)  # S^z
SP = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)   # S^+
SM = SP.conj().T                                            # S^- = (S^+)^dagger
I2 = np.eye(2, dtype=np.float64)


def _embed(N, ops_by_site):
    """按格点 0..N-1 从左到右做显式 np.kron 因子链（N=4 时即四因子链）。

    ops_by_site: {格点: 2x2 矩阵}，缺省格点放单位阵。
    np.kron(A,B) 中 A 指标慢、B 指标快（C 序）。
    """
    out = ops_by_site.get(0, I2)
    for j in range(1, N):
        out = np.kron(out, ops_by_site.get(j, I2))
    return out


def ref_full_hamiltonian(N, J1, J2, delta):
    """独立构造的 N 格点开边界链 H：逐条键求和，每条键单独 embed。

    NN 键 (j, j+1)，j=0..N-2，强度 (Jxy, Jz) = (J1, J1*delta)；
    NNN 键 (j, j+2)，j=0..N-3，强度 (J2, J2*delta)。无周期回绕。
    """
    H = np.zeros((2 ** N, 2 ** N), dtype=np.float64)
    for j in range(N - 1):
        H += (J1 / 2.0) * _embed(N, {j: SP, j + 1: SM})
        H += (J1 / 2.0) * _embed(N, {j: SM, j + 1: SP})
        H += (J1 * delta) * _embed(N, {j: SZ, j + 1: SZ})
    for j in range(N - 2):
        H += (J2 / 2.0) * _embed(N, {j: SP, j + 2: SM})
        H += (J2 / 2.0) * _embed(N, {j: SM, j + 2: SP})
        H += (J2 * delta) * _embed(N, {j: SZ, j + 2: SZ})
    return H


def _maxdiff(A, B):
    return float(np.max(np.abs(np.asarray(A) - np.asarray(B))))


def _make_n4_superblocks(J1, J2, delta):
    """返回 (sys_enl, env_enl)：sys 覆盖格点 (0,1)，env 覆盖格点 (3,2)→基序 (2,3)。"""
    sys_enl = enlarge_block(initial_block(), J1, J2, delta)                      # append
    env_enl = enlarge_block(initial_block(), J1, J2, delta, prepend=True)        # prepend
    return sys_enl, env_enl


# ---------------------------------------------------------------- 1. N=4 精确对拍
@pytest.mark.parametrize(
    "J1,J2,delta",
    [(1.0, 0.0, 1.0), (1.0, 0.5, 1.0), (1.0, 0.3, 1.0), (1.0, 0.4, 0.7)],
)
def test_n4_superblock_exact(J1, J2, delta):
    """N=4 全链精确对拍：H_super(dense) 与独立四因子 kron 链构造的 H_full 逐元素相等。

    同时验证 append（格点 0,1）、prepend（格点 (2,3)）、conn2 平移与三条界面键。
    """
    sys_enl, env_enl = _make_n4_superblocks(J1, J2, delta)
    assert (sys_enl.length, sys_enl.basis_size) == (2, 4)
    assert (env_enl.length, env_enl.basis_size) == (2, 4)
    assert is_valid_block(sys_enl) and is_valid_block(env_enl)

    H_sb = superblock_hamiltonian(sys_enl, env_enl, J1, J2, delta, sparse=False)
    H_full = ref_full_hamiltonian(4, J1, J2, delta)
    d = _maxdiff(H_sb, H_full)
    assert d <= 1e-12, f"N=4 超块对拍失败: maxdiff={d:.3e} (J1={J1}, J2={J2}, delta={delta})"
    # 超块基序 == 全链自然次序（厄米性顺带自检）
    hd = _maxdiff(H_sb, H_sb.conj().T)
    assert hd <= 1e-13, f"超块非厄米: defect={hd:.3e}"


# ---------------------------------------------------------------- 2. 生长谱对拍
@pytest.mark.parametrize(
    "J1,J2,delta",
    [(1.0, 0.5, 1.0), (1.0, 0.3, 1.0), (1.0, 0.4, 0.7), (1.0, 0.0, 1.0)],
)
@pytest.mark.parametrize("prepend", [False, True], ids=["append(左块)", "prepend(右块)"])
def test_grow_3site_spectrum(J1, J2, delta, prepend):
    """无截断连做两次 enlarge：块 H 谱 == 独立 3 格点开链 H 谱（含 J2 项）。"""
    b = initial_block()
    b = enlarge_block(b, J1, J2, delta, prepend=prepend)
    b = enlarge_block(b, J1, J2, delta, prepend=prepend)
    assert (b.length, b.basis_size) == (3, 8)

    ev_block = np.linalg.eigvalsh(b.ops["H"])
    ev_ref = np.linalg.eigvalsh(ref_full_hamiltonian(3, J1, J2, delta))
    d = _maxdiff(ev_block, ev_ref)
    assert d <= 1e-12, (
        f"3 格点块谱对拍失败: maxdiff={d:.3e} "
        f"(prepend={prepend}, J1={J1}, J2={J2}, delta={delta})\n"
        f"block={ev_block}\nref   ={ev_ref}"
    )


# ---------------------------------------------------------------- 3. conn 作用位置
def test_conn_positions_append():
    """左块 append 到 length=3：conn 在最右格点，conn2 在次右格点。"""
    b = initial_block()
    for _ in range(2):
        b = enlarge_block(b, 1.0, 0.5, 1.0)  # append
    assert b.length == 3 and b.basis_size == 8
    assert np.array_equal(b.ops["conn_Sz"], np.kron(np.eye(4), SZ)), \
        f"conn_Sz 应作用于最右格点: got\n{b.ops['conn_Sz']}"
    assert np.array_equal(b.ops["conn_Sp"], np.kron(np.eye(4), SP))
    assert np.array_equal(b.ops["conn_Sz2"], np.kron(np.kron(I2, SZ), I2)), \
        f"conn_Sz2 应作用于中间(次右)格点: got\n{b.ops['conn_Sz2']}"
    assert np.array_equal(b.ops["conn_Sp2"], np.kron(np.kron(I2, SP), I2))


def test_conn_positions_prepend():
    """右块 prepend 到 length=3：conn 在最左格点，conn2 在次左格点。"""
    b = initial_block()
    for _ in range(2):
        b = enlarge_block(b, 1.0, 0.5, 1.0, prepend=True)
    assert b.length == 3 and b.basis_size == 8
    assert np.array_equal(b.ops["conn_Sz"], np.kron(SZ, np.eye(4))), \
        f"conn_Sz 应作用于最左格点: got\n{b.ops['conn_Sz']}"
    assert np.array_equal(b.ops["conn_Sp"], np.kron(SP, np.eye(4)))
    assert np.array_equal(b.ops["conn_Sz2"], np.kron(I2, np.kron(SZ, I2))), \
        f"conn_Sz2 应作用于次左格点: got\n{b.ops['conn_Sz2']}"
    assert np.array_equal(b.ops["conn_Sp2"], np.kron(I2, np.kron(SP, I2)))


# ---------------------------------------------------------------- 4. 空块
def test_empty_block_shape():
    e = empty_block()
    assert (e.length, e.basis_size) == (0, 1)
    z1 = np.zeros((1, 1))
    for k in ("H", "conn_Sz", "conn_Sp", "conn_Sz2", "conn_Sp2"):
        assert np.array_equal(e.ops[k], z1), f"空块 {k} 应为 1x1 零矩阵"
    assert is_valid_block(e)


def test_empty_block_enlarge_append_equals_initial():
    """空块经 enlarge(append) 后的全部矩阵 == initial_block（H 仍零，conn2 零）。"""
    grown = enlarge_block(empty_block(), 1.0, 0.5, 1.0)  # J2!=0 也不应产生任何耦合
    init = initial_block()
    assert (grown.length, grown.basis_size) == (init.length, init.basis_size) == (1, 2)
    for k in ("H", "conn_Sz", "conn_Sp", "conn_Sz2", "conn_Sp2"):
        assert np.array_equal(grown.ops[k], init.ops[k]), (
            f"空块 append 后 {k} 应与 initial_block 相同: "
            f"got\n{grown.ops[k]}\nwant\n{init.ops[k]}"
        )
    assert is_valid_block(grown)


def test_empty_block_enlarge_prepend_equals_initial():
    """prepend 从空块出发同样得到 initial_block（H 恒等、conn=单格点算符）。"""
    grown = enlarge_block(empty_block(), 1.0, 0.3, 1.0, prepend=True)
    init = initial_block()
    for k in ("H", "conn_Sz", "conn_Sp", "conn_Sz2", "conn_Sp2"):
        assert np.array_equal(grown.ops[k], init.ops[k])


def test_initial_block_shape():
    b = initial_block()
    assert (b.length, b.basis_size) == (1, 2)
    assert np.array_equal(b.ops["H"], np.zeros((2, 2)))
    assert np.array_equal(b.ops["conn_Sz"], SZ)
    assert np.array_equal(b.ops["conn_Sp"], SP)
    assert np.array_equal(b.ops["conn_Sz2"], np.zeros((2, 2)))
    assert np.array_equal(b.ops["conn_Sp2"], np.zeros((2, 2)))
    assert is_valid_block(b)


# ---------------------------------------------------------------- 5. rotate_truncate
def test_rotate_truncate_identity():
    O = bond2(SZ, SP, SZ, SP, 1.0, 1.0)
    assert np.array_equal(rotate_truncate(O, np.eye(4)), O)


def test_rotate_truncate_orthogonal():
    """随机正交 U：U^T O U 保厄米、保谱；U 为单位阵时恒等。"""
    rng = np.random.default_rng(20261019)  # 固定种子，不依赖全局随机态（§C5）
    b = enlarge_block(enlarge_block(initial_block(), 1.0, 0.5, 1.0), 1.0, 0.5, 1.0)
    O = b.ops["H"]
    n = O.shape[0]

    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    R = rotate_truncate(O, U)
    assert _maxdiff(R, R.conj().T) <= 1e-13, f"旋转后非厄米: {_maxdiff(R, R.conj().T):.3e}"
    d = _maxdiff(np.linalg.eigvalsh(R), np.linalg.eigvalsh(O))
    assert d <= 1e-12, f"旋转后谱改变: maxdiff={d:.3e}"
    # 逆变换还原
    d = _maxdiff(U @ R @ U.conj().T, O)
    assert d <= 1e-13, f"U R U^dag != O: maxdiff={d:.3e}"


def test_rotate_truncate_rectangular():
    """矩形 U（列正交归一）对应截断：输出为 k x k 且厄米。"""
    rng = np.random.default_rng(42)
    b = enlarge_block(enlarge_block(initial_block(), 1.0, 0.5, 1.0), 1.0, 0.5, 1.0)
    O = b.ops["H"]
    Q, _ = np.linalg.qr(rng.standard_normal((8, 5)))
    R = rotate_truncate(O, Q)
    assert R.shape == (5, 5)
    assert _maxdiff(R, R.conj().T) <= 1e-13
    # 截断块整体旋转后仍是合法块
    truncated = Block(length=b.length, basis_size=5,
                      ops={k: rotate_truncate(v, Q) for k, v in b.ops.items()})
    assert is_valid_block(truncated)


# ---------------------------------------------------------------- 6. sparse vs dense
@pytest.mark.parametrize("J1,J2,delta", [(1.0, 0.3, 1.0), (1.0, 0.5, 1.0)])
def test_superblock_sparse_vs_dense(J1, J2, delta):
    sys_enl, env_enl = _make_n4_superblocks(J1, J2, delta)
    Hs = superblock_hamiltonian(sys_enl, env_enl, J1, J2, delta, sparse=True)
    Hd = superblock_hamiltonian(sys_enl, env_enl, J1, J2, delta, sparse=False)
    assert sps.issparse(Hs) and isinstance(Hs, sps.csr_matrix), "sparse=True 应返回 csr_matrix"
    d = _maxdiff(Hs.toarray(), Hd)
    assert d <= 1e-13, f"稀疏/稠密不一致: maxdiff={d:.3e}"


# ---------------------------------------------------------------- 7. mutants
def test_mutant_wrong_edge_harmless_at_j2_zero():
    """wrong_edge 在 J2=0 时与正确版本**逐比特**相同——这正是它难以察觉的危险之处。"""
    for prepend in (False, True):
        ok1 = enlarge_block(initial_block(), 1.0, 0.0, 1.0, prepend=prepend)
        mut1 = enlarge_block(initial_block(), 1.0, 0.0, 1.0, prepend=prepend,
                             _mutant="wrong_edge")
        ok2 = enlarge_block(ok1, 1.0, 0.0, 1.0, prepend=prepend)
        mut2 = enlarge_block(mut1, 1.0, 0.0, 1.0, prepend=prepend,
                             _mutant="wrong_edge")
        for k in ("H", "conn_Sz", "conn_Sp", "conn_Sz2", "conn_Sp2"):
            assert np.array_equal(ok2.ops[k], mut2.ops[k]), (
                f"J2=0 时 wrong_edge 不应改变任何矩阵: 键={k}, prepend={prepend}"
            )


def test_mutant_wrong_edge_bites_at_j2_nonzero():
    """J2!=0 时 wrong_edge 的块 H 偏离正确版本。"""
    ok = enlarge_block(initial_block(), 1.0, 0.5, 1.0)
    mut = enlarge_block(initial_block(), 1.0, 0.5, 1.0, _mutant="wrong_edge")
    d = _maxdiff(ok.ops["H"], mut.ops["H"])
    assert d > 1e-6, f"J2=0.5 时 wrong_edge 应改变块 H, maxdiff={d:.3e}"
    # 且错误版本对拍独立 2 格点 H 必然失败（正确版本此处为零耦合近似之外的完整核对）
    H2_ref = ref_full_hamiltonian(2, 1.0, 0.5, 1.0)  # 2 格点链没有 J2 键
    assert _maxdiff(ok.ops["H"], H2_ref) <= 1e-12
    assert _maxdiff(mut.ops["H"], H2_ref) > 1e-6

    # prepend 侧同样暴露
    ok_p = enlarge_block(initial_block(), 1.0, 0.5, 1.0, prepend=True)
    mut_p = enlarge_block(initial_block(), 1.0, 0.5, 1.0, prepend=True,
                          _mutant="wrong_edge")
    assert _maxdiff(ok_p.ops["H"], mut_p.ops["H"]) > 1e-6


def test_mutant_drop_interface_j2():
    """drop_interface_J2 使 N=4 超块 != 独立 H_full（缺两条 J2 界面键）。"""
    J1, J2, delta = 1.0, 0.5, 1.0
    sys_enl, env_enl = _make_n4_superblocks(J1, J2, delta)
    H_mut = superblock_hamiltonian(sys_enl, env_enl, J1, J2, delta,
                                   sparse=False, _mutant="drop_interface_J2")
    H_full = ref_full_hamiltonian(4, J1, J2, delta)
    d = _maxdiff(H_mut, H_full)
    assert d > 1e-6, f"drop_interface_J2 应使超块偏离 H_full, maxdiff={d:.3e}"
    # 对照：正确版本对该参数组对拍通过
    H_ok = superblock_hamiltonian(sys_enl, env_enl, J1, J2, delta, sparse=False)
    assert _maxdiff(H_ok, H_full) <= 1e-12


def test_mutant_unknown_raises():
    for bad in ("bogus", "Wrong_Edge", ""):
        with pytest.raises(ValueError):
            enlarge_block(initial_block(), 1.0, 0.5, 1.0, _mutant=bad)
        sys_enl, env_enl = _make_n4_superblocks(1.0, 0.5, 1.0)
        with pytest.raises(ValueError):
            superblock_hamiltonian(sys_enl, env_enl, 1.0, 0.5, 1.0, _mutant=bad)


# ---------------------------------------------------------------- 8. is_valid_block
def test_is_valid_block_true():
    b2 = enlarge_block(initial_block(), 1.0, 0.3, 1.0)
    b3 = enlarge_block(b2, 1.0, 0.3, 1.0, prepend=True)  # 混合生长也合法
    assert is_valid_block(empty_block())
    assert is_valid_block(initial_block())
    assert is_valid_block(b2)
    assert is_valid_block(b3)
    # 截断后的块也合法
    Q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((8, 3)))
    trunc = Block(length=b3.length, basis_size=3,
                  ops={k: rotate_truncate(v, Q) for k, v in b3.ops.items()})
    assert is_valid_block(trunc)


def test_is_valid_block_false():
    good = initial_block().ops

    # 缺键
    missing = {k: v.copy() for k, v in good.items()}
    del missing["conn_Sz2"]
    assert not is_valid_block(Block(1, 2, missing))

    # 多键
    extra = {k: v.copy() for k, v in good.items()}
    extra["conn_Sz3"] = np.zeros((2, 2))
    assert not is_valid_block(Block(1, 2, extra))

    # 维数与 basis_size 不符
    assert not is_valid_block(Block(1, 4, {k: v.copy() for k, v in good.items()}))
    # 注：规格四判据不含 basis_size==2**length（截断后无此关系），
    # 故 Block(2, 2, good) 结构上是合法的，不做 not-断言。

    # 非方阵
    nonsquare = {k: v.copy() for k, v in good.items()}
    nonsquare["conn_Sz"] = np.zeros((2, 3))
    assert not is_valid_block(Block(1, 2, nonsquare))

    # H 非厄米
    nonherm = {k: v.copy() for k, v in good.items()}
    nonherm["H"] = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert not is_valid_block(Block(1, 2, nonherm))

    # length < 0
    assert not is_valid_block(Block(-1, 2, {k: v.copy() for k, v in good.items()}))


# ---------------------------------------------------------------- bond2 单元核对
def test_bond2_direct():
    """bond2 逐元素等于手写公式，且参数 1 在左（慢指标）。"""
    got = bond2(SZ, SP, SZ, SP, 1.0, 1.0)
    want = 0.5 * (np.kron(SP, SM) + np.kron(SM, SP)) + np.kron(SZ, SZ)
    assert _maxdiff(got, want) <= 1e-15
    # Heisenberg 两格点键谱：本征值 {-0.75, 0.25, 0.25, 0.25}
    ev = np.linalg.eigvalsh(got)
    assert _maxdiff(ev, np.array([-0.75, 0.25, 0.25, 0.25])) <= 1e-12

    # 系数进入 Jxy/Jz：Jxy=4, Jz=0 => 2*(Sp⊗Sm + Sm⊗Sp)，无 SzSz 项
    got_xy2 = bond2(SZ, SP, SZ, SP, 4.0, 0.0)
    assert _maxdiff(got_xy2, 2.0 * (np.kron(SP, SM) + np.kron(SM, SP))) <= 1e-15

    # 参数顺序：a 在左、b 在右（交换 Sz/Sp 参数化仍对称，但用非对称输入可显式验证）
    A_sz, A_sp = SZ, SP
    B_sz = np.diag([0.25, -0.25])  # 自定义"格点 b"的 Sz
    g = bond2(A_sz, A_sp, B_sz, SP, 1.0, 1.0)
    w = 0.5 * (np.kron(A_sp, SM) + np.kron(SM, A_sp)) + np.kron(A_sz, B_sz)
    assert _maxdiff(g, w) <= 1e-15
