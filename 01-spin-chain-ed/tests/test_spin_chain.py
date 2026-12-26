# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""单元测试：自旋链核心模块 src/spin_chain.py。

实现核心单元测试套件（每项一个 test_ 前缀函数）。
原则：
  - 零第三方依赖（仅 numpy + 标准库），`python tests/test_spin_chain.py`
    直接运行；若环境装有 pytest，亦可 `pytest tests/ -v`（非必需依赖）；
  - 期望矩阵一律**手写显式构造**（含手写 np.kron 链），与被测函数解耦，
    以锁定基矢与 kron 顺序约定；
  - 一切浮点断言使用容差（atol），禁止精确相等：
      ATOL_ALGEBRAIC  = 1e-12  （代数恒等式：厄米性/对易关系/嵌入比对）
      ATOL_EIGENVALUE = 1e-10  （本征值与解析值比对、期望值）

测试清单：
 1. test_single_site_operators_squared        (S^a)^2 = I/4，(S^±)^2 = 0
 2. test_commutation_relations                [S^z, S^±] = ±S^±，[S^+, S^-] = 2S^z
 3. test_embed_matches_explicit_kron          embed 与手写 kron 链逐项一致（锁顺序约定）
 4. test_hamiltonian_shape_and_hermiticity    8x8、复 dtype、||H - H^†|| = 0
 5. test_hamiltonian_trace_zero               Tr H = 0
 6. test_eigenvalues_match_analytic           {(-1,2), (0,2), (+1/2,4)} 逐组一致
 7. test_hamiltonian_commutes_with_total_spin_squared  max|[H, S_tot^2]| < 1e-12
 8. test_ground_state_total_spin_squared      子空间平均 = 3/4，随机幺正旋转后不变
 9. test_two_site_chain_analytic_spectrum     {(-3/4,1), (+1/4,3)}
10. test_cached_operators_are_reused          惰性缓存生效（is 判定）
11. test_invalid_num_sites_is_rejected        非整数链长显式抛异常
                                              （输入边界校验）
"""

import sys
import traceback
from pathlib import Path

import numpy as np

# 以 `python tests/test_spin_chain.py` 直跑时，sys.path[0] 是 tests/ 目录，
# 需要把仓库根目录加入搜索路径才能 `import src.spin_chain`。
# （pytest 下同样适用；对已有路径重复插入无副作用。）
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.spin_chain import (  # noqa: E402  (import 在 sys.path 调整之后)
    OpenSpinChain,
    averaged_expectation_in_subspace,
    commutator_norm,
    embed_site_operator,
    expectation_value,
    group_degenerate_eigenvalues,
    max_abs_element,
    single_site_spin_operator,
)

# ---- 容差常量 -------------------------------------------------------------
ATOL_ALGEBRAIC = 1e-12    # 代数恒等式（矩阵乘法舍入量级）
ATOL_EIGENVALUE = 1e-10   # 本征值/期望值与解析值比对

# ---- 手写的单点算符期望矩阵（与被测的构造函数解耦） ------------------------
# S^z = diag(+1/2, -1/2)
HANDWRITTEN_SZ = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=complex)
# S^+ = S^x + i S^y = [[0,1],[0,0]]
HANDWRITTEN_SP = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
# S^- = S^x - i S^y = [[0,0],[1,0]]
HANDWRITTEN_SM = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
# 2x2 单位矩阵（complex，与被测返回的 dtype 对齐）
TWO_BY_TWO_IDENTITY = np.eye(2, dtype=complex)


# ---------------------------------------------------------------------------
# 1. 单点算符平方
# ---------------------------------------------------------------------------


def test_single_site_operators_squared() -> None:
    """(S^a)^2 = (1/4) I 对 a=x,y,z；且 (S^+)^2 = (S^-)^2 = 0。

    自旋-1/2 的标志性质：|s|=1/2 ⟹ s(s+1) 本征值 3/4 = 3*(1/4)，
    即每个分量的平方都是 I/4；升降算符两次作用必为零（不能连升/连降两级）。
    """
    quarter_identity = 0.25 * np.eye(2, dtype=complex)   # 手写期望 (1/4)I
    zero_matrix = np.zeros((2, 2), dtype=complex)        # 手写期望 0

    for axis in ("x", "y", "z"):
        spin_operator = single_site_spin_operator(axis)
        squared = spin_operator @ spin_operator          # 矩阵平方
        assert max_abs_element(squared - quarter_identity) < ATOL_ALGEBRAIC, (
            f"(S^{axis})^2 应为 I/4"
        )

    for axis in ("+", "-"):
        spin_operator = single_site_spin_operator(axis)
        squared = spin_operator @ spin_operator
        assert max_abs_element(squared - zero_matrix) < ATOL_ALGEBRAIC, (
            f"(S^{axis})^2 应为 0"
        )


# ---------------------------------------------------------------------------
# 2. 单点对易关系（角动量代数）
# ---------------------------------------------------------------------------


def test_commutation_relations() -> None:
    """[S^z, S^±] = ±S^±，[S^+, S^-] = 2S^z（单点级别，逐元素比对）。

    这是 SU(2) 角动量代数的核心关系；期望值用手写矩阵构造，
    与被测的构造路径解耦。
    """
    sz = single_site_spin_operator("z")
    sp = single_site_spin_operator("+")
    sm = single_site_spin_operator("-")

    # [S^z, S^+] = +S^+（升算符携带 Sz 本征值 +1）
    commutator_plus = sz @ sp - sp @ sz
    assert max_abs_element(commutator_plus - HANDWRITTEN_SP) < ATOL_ALGEBRAIC

    # [S^z, S^-] = -S^-（降算符携带 Sz 本征值 -1，注意期望是 -S^-）
    commutator_minus = sz @ sm - sm @ sz
    assert max_abs_element(commutator_minus + HANDWRITTEN_SM) < ATOL_ALGEBRAIC

    # [S^+, S^-] = 2 S^z
    commutator_ladder = sp @ sm - sm @ sp
    assert max_abs_element(
        commutator_ladder - 2.0 * HANDWRITTEN_SZ
    ) < ATOL_ALGEBRAIC


# ---------------------------------------------------------------------------
# 3. 嵌入约定：embed 与手写 kron 链逐项一致（锁定顺序约定）
# ---------------------------------------------------------------------------


def test_embed_matches_explicit_kron() -> None:
    """n=3 时 embed_site_operator 在各 site_index 下与手写 np.kron 链一致。

    用一个元素互不相同的**通用复矩阵**做探针（若用 I 或对角矩阵，
    某些顺序错误会侥幸通过）。site_index=0 必须对应 kron 链最左端因子。
    """
    # 通用 2x2 复探针算符：元素互不相同且含复数。
    probe = np.array(
        [[0.3, 1.0 - 0.5j], [2.0j, -0.7]], dtype=complex
    )
    identity = TWO_BY_TWO_IDENTITY

    # 手写期望：格点 1 在最左（第一个 kron 因子），site_index 从 0 计数。
    expected_by_site = {
        0: np.kron(np.kron(probe, identity), identity),   # O (x) I (x) I
        1: np.kron(np.kron(identity, probe), identity),   # I (x) O (x) I
        2: np.kron(np.kron(identity, identity), probe),   # I (x) I (x) O
    }

    for site_index, expected in expected_by_site.items():
        embedded = embed_site_operator(probe, site_index, 3)
        assert embedded.shape == (8, 8), f"嵌入后形状应为 8x8"
        assert max_abs_element(embedded - expected) < ATOL_ALGEBRAIC, (
            f"site_index={site_index} 的嵌入与手写 kron 链不一致"
        )


# ---------------------------------------------------------------------------
# 4. 哈密顿量形状与厄米性
# ---------------------------------------------------------------------------


def test_hamiltonian_shape_and_hermiticity() -> None:
    """三站点 H：形状 8x8、dtype 为复、max|H - H^dagger| = 0。"""
    chain = OpenSpinChain(num_sites=3, exchange_coupling=1.0)
    hamiltonian = chain.hamiltonian()

    # 形状：2^3 = 8。
    assert hamiltonian.shape == (8, 8)
    # dtype 必须是复数（因 sigma^y 复，统一 complex 构造）。
    assert np.issubdtype(hamiltonian.dtype, np.complexfloating), (
        f"H 的 dtype 应为复数，实际 {hamiltonian.dtype}"
    )
    # 厄米性：H^dagger = H，即 conj(H).T 与 H 逐元素一致（容差判定）。
    hermiticity_defect = max_abs_element(hamiltonian - hamiltonian.conj().T)
    assert hermiticity_defect < ATOL_ALGEBRAIC


# ---------------------------------------------------------------------------
# 5. 哈密顿量迹为零
# ---------------------------------------------------------------------------


def test_hamiltonian_trace_zero() -> None:
    """Tr H = 0（解析：每个键的 S_i.S_j 均由无迹算符乘积构成）。"""
    chain = OpenSpinChain(num_sites=3, exchange_coupling=1.0)
    trace = np.trace(chain.hamiltonian())
    # 复矩阵的 trace 取实部（虚部只含舍入噪声）。
    assert abs(np.real(trace)) < ATOL_ALGEBRAIC


# ---------------------------------------------------------------------------
# 6. 三站点谱与解析集合逐组一致
# ---------------------------------------------------------------------------


def test_eigenvalues_match_analytic() -> None:
    """数值分组谱与解析集合 {(-1,2),(0,2),(+1/2,4)} 逐组一致。

    解析来源：角动量耦合——S=3/2 四重态能量 +1/2；
    S=1/2 且 S13=1 双重态能量 -1；S=1/2 且 S13=0 双重态能量 0。
    """
    chain = OpenSpinChain(num_sites=3, exchange_coupling=1.0)
    eigenvalues, _ = chain.diagonalize()
    groups = group_degenerate_eigenvalues(eigenvalues)

    # (本征值, 简并度) 的解析集合，升序。
    analytic_spectrum = [(-1.0, 2), (0.0, 2), (0.5, 4)]

    # 组数一致（先卡数目，避免 zip 静默截断）。
    assert len(groups) == len(analytic_spectrum), (
        f"能级组数应为 {len(analytic_spectrum)}，实际 {len(groups)}"
    )
    for group, (analytic_value, analytic_degeneracy) in zip(
        groups, analytic_spectrum
    ):
        assert abs(group.eigenvalue - analytic_value) < ATOL_EIGENVALUE, (
            f"本征值 {group.eigenvalue} 与解析值 {analytic_value} 偏差超限"
        )
        assert group.degeneracy == analytic_degeneracy, (
            f"简并度应为 {analytic_degeneracy}，实际 {group.degeneracy}"
        )
    # 维数核对：4+2+2 = 8 = 2^3。
    assert sum(g.degeneracy for g in groups) == 8


# ---------------------------------------------------------------------------
# 7. H 与 S_tot^2 对易（总自旋守恒）
# ---------------------------------------------------------------------------


def test_hamiltonian_commutes_with_total_spin_squared() -> None:
    """max|[H, S_tot^2]| < 1e-12：各向同性海森堡模型总自旋守恒。"""
    chain = OpenSpinChain(num_sites=3, exchange_coupling=1.0)
    defect = commutator_norm(
        chain.hamiltonian(), chain.total_spin_squared_operator()
    )
    assert defect < ATOL_ALGEBRAIC, f"[H, S_tot^2] 范数 {defect} 超限"


# ---------------------------------------------------------------------------
# 8. 基态子空间 <S_tot^2> = 3/4 且对随机幺正旋转不变
# ---------------------------------------------------------------------------


def test_ground_state_total_spin_squared() -> None:
    """基态子空间每条基矢与平均值均 = 3/4；随机幺正旋转子空间后不变。

    物理依据：[H, S_tot^2]=0 ⟹ S_tot^2 不离开
    简并基态子空间 ⟹ 子空间内任意正交归一基矢的期望相同、与基矢选择
    无关。用 np.linalg.qr 分解随机复矩阵得到随机幺正矩阵做直接验证。
    """
    chain = OpenSpinChain(num_sites=3, exchange_coupling=1.0)
    _, eigenvectors = chain.diagonalize()
    total_spin_squared = chain.total_spin_squared_operator()

    ground_degeneracy = 2                     # 解析基态简并度
    ground_basis = eigenvectors[:, :ground_degeneracy]   # 列为态（eigh 约定）
    expected_value_analytic = 0.75            # S=1/2: S(S+1) = 3/4

    # (i) eigh 给出的每条原始基矢：期望都应是 3/4。
    for column in range(ground_degeneracy):
        value = expectation_value(
            total_spin_squared, ground_basis[:, column]
        )
        assert abs(value - expected_value_analytic) < ATOL_EIGENVALUE, (
            f"原始基矢 {column} 的 <S_tot^2> = {value}，应为 3/4"
        )

    # (ii) 子空间平均（slice 索引路径）= 3/4。
    average_via_slice = averaged_expectation_in_subspace(
        total_spin_squared, eigenvectors, slice(0, ground_degeneracy)
    )
    assert abs(
        average_via_slice - expected_value_analytic
    ) < ATOL_EIGENVALUE

    # (iii) 整数数组索引路径与 slice 路径结果一致（两种索引等价）。
    average_via_array = averaged_expectation_in_subspace(
        total_spin_squared,
        eigenvectors,
        np.arange(ground_degeneracy),
    )
    assert abs(average_via_array - average_via_slice) < ATOL_ALGEBRAIC

    # (iv) 随机幺正旋转基态子空间后期望仍 = 3/4（基矢无关性直接验证）。
    # 固定随机种子保证测试可复现。
    random_generator = np.random.default_rng(seed=20260916)
    random_complex_matrix = (
        random_generator.standard_normal((ground_degeneracy, ground_degeneracy))
        + 1.0j
        * random_generator.standard_normal(
            (ground_degeneracy, ground_degeneracy)
        )
    )
    # 对随机复矩阵做 QR 分解：Q 是（数值上）幺正的随机矩阵。
    random_unitary, _ = np.linalg.qr(random_complex_matrix)

    # 旋转后的新基矢 = 旧基矢组（列）右乘 U：|phi_k> = sum_m |psi_m> U_mk。
    rotated_basis = ground_basis @ random_unitary
    for column in range(ground_degeneracy):
        rotated_state = rotated_basis[:, column]
        # 幺正旋转保持归一化（旁证旋转确实幺正）。
        assert abs(np.vdot(rotated_state, rotated_state) - 1.0) < 1e-10
        value = expectation_value(total_spin_squared, rotated_state)
        assert abs(value - expected_value_analytic) < ATOL_EIGENVALUE, (
            f"旋转后基矢 {column} 的 <S_tot^2> = {value}，应仍为 3/4"
        )


# ---------------------------------------------------------------------------
# 9. 两格点极限：单重态-三重态谱（模型通用性检查）
# ---------------------------------------------------------------------------


def test_two_site_chain_analytic_spectrum() -> None:
    """OpenSpinChain(2) 谱 = {(-3/4, 1), (+1/4, 3)}。

    两自旋耦合标准结果：H = S1.S2 = (S_tot^2 - 3/2)/2，单重态 S=0 能量
    -3/4，三重态 S=1 能量 +1/4。用于验证代码不是只对 n=3"碰巧正确"。
    """
    chain = OpenSpinChain(num_sites=2, exchange_coupling=1.0)
    eigenvalues, _ = chain.diagonalize()
    groups = group_degenerate_eigenvalues(eigenvalues)

    analytic_spectrum = [(-0.75, 1), (0.25, 3)]
    assert len(groups) == len(analytic_spectrum)
    for group, (analytic_value, analytic_degeneracy) in zip(
        groups, analytic_spectrum
    ):
        assert abs(group.eigenvalue - analytic_value) < ATOL_EIGENVALUE
        assert group.degeneracy == analytic_degeneracy
    # 维数核对：1+3 = 4 = 2^2。
    assert sum(g.degeneracy for g in groups) == 4


# ---------------------------------------------------------------------------
# 10. 惰性缓存生效（同一对象复用）
# ---------------------------------------------------------------------------


def test_cached_operators_are_reused() -> None:
    """hamiltonian() / total_spin_squared_operator() 二次调用返回同一对象。

    用 `is` 判定对象同一性（而非数值相等），锁死"惰性构建 + 缓存"
    语义；顺带检查单点算符模块级缓存与对角化结果缓存。
    """
    chain = OpenSpinChain(num_sites=3, exchange_coupling=1.0)

    # 大矩阵只应构建一次：二次调用返回同一 ndarray 对象。
    assert chain.hamiltonian() is chain.hamiltonian()
    assert chain.total_spin_squared_operator() is (
        chain.total_spin_squared_operator()
    )

    # 对角化结果缓存：返回同一 (eigenvalues, eigenvectors) 元组对象。
    assert chain.diagonalize() is chain.diagonalize()

    # 单点算符模块级缓存：同一 axis 返回同一 2x2 对象。
    assert single_site_spin_operator("x") is single_site_spin_operator("x")
    assert single_site_spin_operator("+") is single_site_spin_operator("+")


# ---------------------------------------------------------------------------
# 11. 非整数/非法链长输入被显式拒绝（输入边界校验）
# ---------------------------------------------------------------------------


def test_invalid_num_sites_is_rejected() -> None:
    """非法链长输入必须显式抛异常，绝不被 int() 静默截断。

    覆盖：非整数浮点（2.9 -> ValueError）、字符串/None/列表/bool
    （-> TypeError，其中 bool 是 int 的子类但作为链长无意义）、
    整数但小于 2（-> ValueError，既有下界校验）；
    合法边界：整数值浮点 3.0 应被接受并等价于整数 3。
    """
    # 非整数浮点：2.9 绝不能被静默截断成 2。
    try:
        OpenSpinChain(num_sites=2.9)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "num_sites=2.9 应抛 ValueError（静默截断是 bug）"
        )

    # 类型非法：字符串 / None / 列表 / bool 一律 TypeError。
    for bad_input in ("3", None, [3], True):
        try:
            OpenSpinChain(num_sites=bad_input)
        except TypeError:
            pass
        else:
            raise AssertionError(
                f"num_sites={bad_input!r} 应抛 TypeError"
            )

    # 整数但小于 2：仍由既有的下界校验拦截（ValueError）。
    try:
        OpenSpinChain(num_sites=1)
    except ValueError:
        pass
    else:
        raise AssertionError("num_sites=1 应抛 ValueError（链长必须 >= 2）")

    # 合法边界：整数值浮点 3.0 等价于整数 3。
    chain_from_float = OpenSpinChain(num_sites=3.0)
    assert chain_from_float.num_sites == 3
    assert chain_from_float.hilbert_space_dimension == 8


# ---------------------------------------------------------------------------
# 直接运行入口：逐个执行 test_ 函数并汇总（不依赖 unittest/pytest）
# ---------------------------------------------------------------------------


def _collect_test_functions() -> list[tuple[str, object]]:
    """按名称排序收集本模块全部 test_ 前缀函数（顺序确定、可复现）。"""
    test_items = [
        (name, function)
        for name, function in globals().items()
        if name.startswith("test_") and callable(function)
    ]
    return sorted(test_items, key=lambda item: item[0])


if __name__ == "__main__":
    tests = _collect_test_functions()
    failed_tests: list[tuple[str, BaseException]] = []

    print(f"收集到 {len(tests)} 个测试：")
    print("-" * 62)
    for test_name, test_function in tests:
        try:
            test_function()
        except BaseException as error:  # noqa: BLE001（测试runner需捕获一切）
            failed_tests.append((test_name, error))
            print(f"[FAIL] {test_name}")
            traceback.print_exc()
        else:
            print(f"[PASS] {test_name}")
    print("-" * 62)

    print(f"Ran {len(tests)} tests")
    if failed_tests:
        print(f"FAILED (failures={len(failed_tests)}):")
        for test_name, error in failed_tests:
            print(f"  - {test_name}: {error}")
        sys.exit(1)
    print("OK (all tests passed)")
