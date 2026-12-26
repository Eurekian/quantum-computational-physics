# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""ED 基础层单元测试：算符定义、锚定值、四口径互检、扇区基、确定性 IO。

覆盖对象（conventions API specification 独立实现 部分）：
    - N=2 海森堡谱锚 {−3/4, +1/4×3}（容差 1e-12）
    - 厄米性缺陷（稠密/稀疏/LinearOperator，含 PBC）
    - dense / full_sparse / sector / linear_operator 四口径基态能量互检（1e-10）
    - 扇区基态与全空间基态自洽（能量 + 残差 + 嵌入）
    - 参考锚点定值：N=8 OBC −3.3749 / PBC −3.6511（5e-5）；MG 点 N=4=−1.5、N=8=−3.0（1e-10）
    - sector_basis 维数/ popcount / 升序
    - linear_operator 与 dense 的 matvec 一致（1e-12）
    - stamp/write_json/write_md_table/fmt_e 确定性
    - 参数校验与 N 上限
"""

import math

import numpy as np
import pytest
import scipy.sparse as sparse

from src.params import ModelParams
from src.spinops import sz, sp, sm
from src import xxz_chain as xc
from src.ed import ground_state, energy_variance, hermiticity_defect
from src import io_utils as io


# ---------------------------------------------------------------- spinops

def test_spinops_definitions():
    """自旋算符矩阵定义与升降性质（[Sz,Sp]=+Sp, [Sz,Sm]=-Sm）。"""
    Sz, Sp, Sm = sz(), sp(), sm()
    assert np.array_equal(Sz, np.array([[0.5, 0.0], [0.0, -0.5]]))
    assert np.array_equal(Sp, np.array([[0.0, 1.0], [0.0, 0.0]]))
    assert np.array_equal(Sm, np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert np.array_equal(Sm, Sp.conj().T)
    assert np.allclose(Sz @ Sp - Sp @ Sz, Sp)
    assert np.allclose(Sz @ Sm - Sm @ Sz, -Sm)
    assert Sz.dtype == Sp.dtype == Sm.dtype == np.float64


# ---------------------------------------------------------------- N=2 谱锚

@pytest.mark.parametrize(
    "delta,expected",
    [
        (1.0, np.array([-0.75, 0.25, 0.25, 0.25])),   # 海森堡 [HW] 校检1
        (0.0, np.array([-0.5, 0.0, 0.0, 0.5])),      # XX 点
    ],
)
def test_n2_spectrum(delta, expected):
    """N=2 OBC 全谱必须等于两体解析谱（≤1e-12）。"""
    H = xc.hamiltonian_dense(2, 1.0, 0.0, delta)
    w = np.linalg.eigvalsh(H)
    assert np.max(np.abs(w - expected)) <= 1e-12, f"谱 {w} != 期望 {expected}"


# ---------------------------------------------------------------- 厄米性

@pytest.mark.parametrize(
    "N,J2,delta,pbc",
    [
        (8, 0.0, 1.0, False),
        (8, 0.5, 1.0, False),
        (8, 0.3, 1.0, True),
        (6, 0.5, 0.5, True),
        (10, 0.3, 1.0, False),
    ],
)
def test_hermiticity_dense_and_sparse(N, J2, delta, pbc):
    """厄米性缺陷 == 0（≤1e-15）：稠密与稀疏两口径。"""
    Hd = xc.hamiltonian_dense(N, 1.0, J2, delta, pbc=pbc)
    Hs = xc.hamiltonian_full_sparse(N, 1.0, J2, delta, pbc=pbc)
    dd = hermiticity_defect(Hd)
    ds = hermiticity_defect(Hs)
    assert dd <= 1e-15, f"稠密厄米缺陷 {dd}"
    assert ds <= 1e-15, f"稀疏厄米缺陷 {ds}"


def test_hermiticity_linear_operator():
    """LinearOperator 口径的厄米性（N=8，含 PBC 的回绕键轴操作）。"""
    for pbc in (False, True):
        H = xc.hamiltonian_linear_operator(8, 1.0, 0.3, 1.0, pbc=pbc)
        d = hermiticity_defect(H)
        assert d <= 1e-15, f"pbc={pbc} 的 LinearOperator 厄米缺陷 {d}"


# ---------------------------------------------------------------- 四口径互检

@pytest.mark.parametrize(
    "J2,pbc",
    [(0.0, False), (0.3, False), (0.5, False), (0.0, True)],
)
def test_four_way_ground_energy(J2, pbc):
    """N=8 基态能量四口径互检（dense/sparse/sector/linop，≤1e-10）。"""
    N = 8
    E_dense, _ = ground_state(xc.hamiltonian_dense(N, 1.0, J2, 1.0, pbc=pbc))
    E_sparse, _ = ground_state(xc.hamiltonian_full_sparse(N, 1.0, J2, 1.0, pbc=pbc))
    E_sector, _ = ground_state(xc.hamiltonian_sector(N, 1.0, J2, 1.0, pbc=pbc))
    E_linop, _ = ground_state(xc.hamiltonian_linear_operator(N, 1.0, J2, 1.0, pbc=pbc))
    for name, E in [("sparse", E_sparse), ("sector", E_sector), ("linop", E_linop)]:
        assert abs(E - E_dense) <= 1e-10, (
            f"J2={J2}, pbc={pbc}: {name} 口径 E={E!r} 与 dense E={E_dense!r} "
            f"偏差 {abs(E - E_dense)}"
        )


def test_sector_equals_full_ground_state():
    """N=8, J2=0：扇区基态 == 全空间基态（能量、本征方程残差、嵌入自洽）。"""
    N, J1, J2, delta = 8, 1.0, 0.0, 1.0
    Hs = xc.hamiltonian_sector(N, J1, J2, delta)
    Hf = xc.hamiltonian_full_sparse(N, J1, J2, delta)
    E_sec, psi_sec = ground_state(Hs)
    E_full, psi_full = ground_state(Hf)
    assert abs(E_sec - E_full) <= 1e-10, f"扇区 E={E_sec} vs 全空间 E={E_full}"

    # 扇区内本征方程自洽 + 归一化
    assert abs(np.linalg.norm(psi_sec) - 1.0) <= 1e-12
    assert np.linalg.norm(Hs @ psi_sec - E_sec * psi_sec) <= 1e-10

    # 嵌入回全空间后仍是 H 的本征态（[H,Sz]=0 ⇒ 扇区支撑不变）
    basis = xc.sector_basis(N, N // 2)
    embedded = np.zeros(2 ** N)
    embedded[basis] = psi_sec
    assert abs(np.linalg.norm(embedded) - 1.0) <= 1e-12
    assert np.linalg.norm(Hf @ embedded - E_full * embedded) <= 1e-10


# ---------------------------------------------------------------- 锚定值

def test_anchor_n8_obc_j2_0():
    """参考锚点：N=8 OBC J2=0 基态能 ≈ -3.3749（截尾值，容差 5e-5）。"""
    E, _ = ground_state(xc.hamiltonian_dense(8, 1.0, 0.0, 1.0))
    assert abs(E - (-3.3749)) < 5e-5, f"E0={E}"


def test_anchor_n8_pbc_j2_0():
    """参考锚点：N=8 PBC J2=0 基态能 ≈ -3.6511（截尾值，容差 5e-5）。"""
    E, _ = ground_state(xc.hamiltonian_dense(8, 1.0, 0.0, 1.0, pbc=True))
    assert abs(E - (-3.6511)) < 5e-5, f"E0={E}"


@pytest.mark.parametrize("N,expected", [(4, -1.5), (8, -3.0)])
def test_anchor_majumdar_ghosh(N, expected):
    """MG 点 (J2=0.5, Δ=1)：E0 = -3N/8（N=4: -1.5；N=8: -3.0；≤1e-10）。"""
    E, _ = ground_state(xc.hamiltonian_dense(N, 1.0, 0.5, 1.0))
    assert abs(E - expected) <= 1e-10, f"N={N}: E0={E} != {expected}"


# ---------------------------------------------------------------- sector_basis

@pytest.mark.parametrize(
    "N,nup",
    [(4, 2), (5, 0), (5, 5), (6, 3), (8, 4), (10, 3), (10, 5)],
)
def test_sector_basis_properties(N, nup):
    """sector_basis：维数 == C(N,nup)、popcount 全对、严格升序、整数类型。"""
    basis = xc.sector_basis(N, nup)
    assert basis.ndim == 1
    assert np.issubdtype(basis.dtype, np.integer)
    assert basis.size == math.comb(N, nup), (
        f"N={N}, nup={nup}: 维数 {basis.size} != C={math.comb(N, nup)}"
    )
    assert np.all(np.bitwise_count(basis) == nup)
    assert np.all(np.diff(basis) > 0), "必须严格升序"


def test_sector_basis_exact_values():
    """N=4, nup=2 的显式列表（人工核对）。"""
    assert np.array_equal(xc.sector_basis(4, 2), np.array([3, 5, 6, 9, 10, 12]))
    assert np.array_equal(xc.sector_basis(5, 0), np.array([0]))
    assert np.array_equal(xc.sector_basis(5, 5), np.array([31]))


@pytest.mark.parametrize("N,nup", [(4, -1), (4, 5), (4, 2.0), (4, True)])
def test_sector_basis_invalid_nup(N, nup):
    """非法 nup（越界/非 int/bool）必须 raise ValueError。"""
    with pytest.raises(ValueError):
        xc.sector_basis(N, nup)


# ---------------------------------------------------------------- linear_operator

def test_linear_operator_matvec_matches_dense():
    """N=10, J2=0.3：LinearOperator 与 dense 对随机向量的 matvec 一致（≤1e-12）。"""
    N = 10
    rng = np.random.default_rng(20261019)
    v = rng.standard_normal(2 ** N)
    for pbc in (False, True):
        Hd = xc.hamiltonian_dense(N, 1.0, 0.3, 1.0, pbc=pbc)
        Hl = xc.hamiltonian_linear_operator(N, 1.0, 0.3, 1.0, pbc=pbc)
        diff = np.max(np.abs(Hl @ v - Hd @ v))
        assert diff <= 1e-12, f"pbc={pbc}: matvec 最大偏差 {diff}"


# ---------------------------------------------------------------- 求解器一致性

def test_ground_state_solver_consistency():
    """eigh（稠密）与 eigsh（稀疏/LinearOperator，显式 v0）能量一致（≤1e-10），
    且重复调用（缺省 v0）结果可复现。"""
    N, J2 = 6, 0.3
    Hd = xc.hamiltonian_dense(N, 1.0, J2, 1.0)
    E_d, _ = ground_state(Hd)
    E_s, _ = ground_state(sparse.csr_matrix(Hd))
    E_l, _ = ground_state(xc.hamiltonian_linear_operator(N, 1.0, J2, 1.0))
    assert abs(E_s - E_d) <= 1e-10
    assert abs(E_l - E_d) <= 1e-10
    # 确定性：同样调用两次给出同样的能量与波函数
    _, psi1 = ground_state(sparse.csr_matrix(Hd))
    _, psi2 = ground_state(sparse.csr_matrix(Hd))
    assert abs(ground_state(sparse.csr_matrix(Hd))[0] - E_s) <= 1e-12
    assert np.allclose(psi1, psi2, atol=1e-12)


# ---------------------------------------------------------------- 方差

def test_energy_variance():
    """本征态方差 ~ 0；叠加态方差恰为均方差 ((E1-E0)/2)^2。"""
    H = xc.hamiltonian_dense(6, 1.0, 0.5, 1.0)
    w, v = np.linalg.eigh(H)
    E0, E1 = w[0], w[1]
    gs = v[:, 0]
    var_gs = energy_variance(H, gs)
    assert abs(var_gs) <= 1e-20, f"本征态方差 {var_gs}"
    sup = (gs + v[:, 1]) / np.sqrt(2.0)
    expected = ((E1 - E0) / 2.0) ** 2
    got = energy_variance(H, sup)
    assert abs(got - expected) <= 1e-10, f"叠加态方差 {got} != {expected}"
    # 稀疏矩阵同样支持
    var_sparse = energy_variance(sparse.csr_matrix(H), gs)
    assert abs(var_sparse - var_gs) <= 1e-18


# ---------------------------------------------------------------- 构造恒等式

def test_add_wrap_equals_pbc_when_j2_zero():
    """J2=0 时 OBC+add_wrap 与 PBC 的矩阵逐元素一致（同一键集、同一累加序）。"""
    for N in (6, 8):
        H_aw = xc.hamiltonian_dense(N, 1.0, 0.0, 1.0, pbc=False, _mutant="add_wrap")
        H_pbc = xc.hamiltonian_dense(N, 1.0, 0.0, 1.0, pbc=True)
        d = np.max(np.abs(H_aw - H_pbc))
        assert d <= 1e-12, f"N={N}: 最大偏差 {d}"


def test_drop_j2_equals_j2_zero_dense():
    """drop_J2 的 H 与 J2=0 的 H 逐比特一致（零系数项被跳过）。"""
    H_mut = xc.hamiltonian_dense(6, 1.0, 0.5, 1.0, _mutant="drop_J2")
    H_ref = xc.hamiltonian_dense(6, 1.0, 0.0, 1.0)
    assert np.array_equal(H_mut, H_ref)


# ---------------------------------------------------------------- 参数与 IO

class TestModelParams:
    def test_valid(self):
        ModelParams(N=8, J1=1.0, J2=0.3, delta=1.0, pbc=False).validate()

    def test_frozen(self):
        p = ModelParams(N=8)
        with pytest.raises(Exception):
            p.N = 10  # frozen dataclass 禁止赋值

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(N=1),                       # N < 2
            dict(N="8"),                     # N 非 int
            dict(N=8.0),                     # N 非 int
            dict(N=8, J1=0.0),               # J1 <= 0
            dict(N=8, J1=-1.0),
            dict(N=8, J1="1.0"),             # J1 非数值
            dict(N=8, J2=float("nan")),      # 非有限
            dict(N=8, delta=float("inf")),
            dict(N=8, pbc=1),                # pbc 非 bool
            dict(N=8, pbc="yes"),
        ],
    )
    def test_invalid_raises(self, kwargs):
        with pytest.raises(ValueError):
            ModelParams(**kwargs).validate()

    def test_stamp_keys_and_values(self):
        p = ModelParams(N=8, J1=1.0, J2=0.3, delta=1.0, pbc=False)
        s = p.stamp()
        assert set(s.keys()) == {"N", "J1", "J2", "delta", "pbc"}
        assert s["N"] == 8 and isinstance(s["N"], int)
        assert s["J1"] == 1.0 and s["J2"] == 0.3 and s["delta"] == 1.0
        assert s["pbc"] is False


class TestIoUtils:
    def test_fmt_e(self):
        assert io.fmt_e(-3.37492) == "-3.374920000000e+00"
        assert io.fmt_e(0.0) == "0.000000000000e+00"

    def test_stamp_content(self):
        s = io.stamp(ModelParams(N=8, J1=1.0, J2=0.3, delta=1.0), chi=32, tag="t5")
        assert set(s.keys()) == {"N", "J1", "J2", "delta", "pbc", "chi", "tag"}
        assert s["chi"] == 32 and s["tag"] == "t5"
        with pytest.raises(ValueError):
            io.stamp(ModelParams(N=1))

    def test_write_json_deterministic(self, tmp_path):
        data = {"b": [1, 2], "a": {"x": np.float64(0.5), "y": True},
                "params": io.stamp(ModelParams(N=8, J2=0.3), chi=16)}
        p1, p2 = tmp_path / "d1.json", tmp_path / "d2.json"
        io.write_json(p1, data)
        io.write_json(p2, data)
        b1, b2 = p1.read_bytes(), p2.read_bytes()
        assert b1 == b2, "连写两次必须逐字节一致"
        assert b1.endswith(b"\n")
        text = b1.decode("utf-8")
        assert '"a":' in text and text.index('"a"') < text.index('"b"')  # 键排序
        assert ", " not in text and ": " not in text                      # 紧凑

    def test_write_json_rejects_nan(self, tmp_path):
        with pytest.raises(ValueError):
            io.write_json(tmp_path / "bad.json", {"x": float("nan")})

    def test_write_md_table(self, tmp_path):
        p1, p2 = tmp_path / "t1.md", tmp_path / "t2.md"
        io.write_md_table(p1, ["N", "E0"], [[8, -3.0], [4, "MG"]])
        io.write_md_table(p2, ["N", "E0"], [[8, -3.0], [4, "MG"]])
        assert p1.read_bytes() == p2.read_bytes()
        lines = p1.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "| N | E0 |"
        assert lines[1] == "|---|---|"
        assert lines[2] == "| 8 | -3.000000000000e+00 |"
        assert lines[3] == "| 4 | MG |"


# ---------------------------------------------------------------- N 上限

@pytest.mark.parametrize(
    "fn,n_too_big",
    [
        (xc.hamiltonian_dense, 13),
        (xc.hamiltonian_full_sparse, 17),
        (xc.hamiltonian_sector, 21),
        (xc.hamiltonian_linear_operator, 21),
    ],
)
def test_N_upper_limits(fn, n_too_big):
    """各构造口径的 N 上限必须强制（超限 raise ValueError）。"""
    with pytest.raises(ValueError):
        fn(n_too_big, 1.0, 0.0, 1.0)


def test_sector_nup_passthrough_and_dim():
    """sector 的 nup 缺省为 N//2；显式 nup 给出正确维数。"""
    assert xc.hamiltonian_sector(6, 1.0, 0.0, 1.0).shape[0] == math.comb(6, 3)
    assert xc.hamiltonian_sector(6, 1.0, 0.0, 1.0, nup=1).shape[0] == 6
