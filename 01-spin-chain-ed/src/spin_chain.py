# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""自旋-1/2 开链（最近邻海森堡模型）核心模块。

物理模型（J=1，hbar=1）：

    H = J * sum_<i,j> S_i . S_j        （开链最近邻键；三站点即 S1.S2 + S2.S3）

基矢与 kron 顺序约定（全局统一）：
    - 多体基矢 |s1 s2 ... sn> 中格点 1 在最左（kron 链最高位/第一个因子）；
    - 复合指标 row_index = s1*2^(n-1) + s2*2^(n-2) + ... + sn，
      s_k in {0,1}，0 表示 |up>=(1,0)^T（Sz=+1/2），1 表示 |down>=(0,1)^T；
    - embed_site_operator(op, site_index, n) 中 site_index=0 对应 kron 链
      最左端因子：O^(1) = O (x) I (x) ... (x) I。

模块内容：
    - single_site_spin_operator       单点自旋算符 S^x/y/z/+/-（模块级缓存）
    - embed_site_operator             把 2x2 单点算符嵌入 n 站点直积空间
    - EigenvalueGroup / SpectrumReport  结果数据类（frozen dataclass）
    - group_degenerate_eigenvalues    本征值容差分组（O(n) 单遍扫描）
    - expectation_value               单态期望 <psi|O|psi>（np.vdot）
    - averaged_expectation_in_subspace 简并子空间内各基矢期望的算术平均
    - commutator_norm / max_abs_element  数值校验用的小工具
    - OpenSpinChain                   开链类：惰性构建 H / S_tot^2、对角化、谱分析
    - format_spectrum_report          把 SpectrumReport 格式化为人类可读报告

依赖约束：仅 numpy + 标准库（dataclasses 等），禁止 scipy 等第三方库。
"""

import numbers

import numpy as np
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# 1. 单点自旋算符（site-local，2x2）与模块级缓存
# ---------------------------------------------------------------------------

# Pauli 矩阵（hbar=1）。统一用 complex dtype 构造，因为 sigma^y 是复矩阵，
# 而嵌入到多体空间后所有算符都生活在同一个复 Hilbert 空间里。
_PAULI_MATRICES: dict[str, np.ndarray] = {
    "x": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
    "y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
    "z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
}

# 模块级缓存：axis -> 2x2 复矩阵。
# 同一 axis 只构造一次，后续调用直接返回同一对象（幂等）。
_SINGLE_SITE_OPERATOR_CACHE: dict[str, np.ndarray] = {}


def single_site_spin_operator(axis: str) -> np.ndarray:
    """返回指定轴的单点自旋-1/2 算符（2x2 complex 矩阵，hbar=1）。

    参数
    ----
    axis : str
        "x" / "y" / "z" 返回 S^alpha = sigma^alpha / 2；
        "+" / "-" 返回升降算符 S^± = S^x ± i S^y，即
        S^+ = [[0,1],[0,0]]（S^+|down> = |up>），S^- = [[0,0],[1,0]]。

    返回
    ----
    np.ndarray
        2x2 complex 数组。结果被模块级缓存：重复调用返回同一对象，
        调用方不应就地修改返回值。
    """
    # 缓存命中：直接返回已构造的同一对象（幂等）。
    if axis in _SINGLE_SITE_OPERATOR_CACHE:
        return _SINGLE_SITE_OPERATOR_CACHE[axis]

    if axis in _PAULI_MATRICES:
        # S^alpha = sigma^alpha / 2，例如 S^z = diag(+1/2, -1/2)。
        operator = 0.5 * _PAULI_MATRICES[axis]
    elif axis == "+":
        # 升算符：S^+ = S^x + i S^y = [[0,1],[0,0]]。
        operator = 0.5 * (_PAULI_MATRICES["x"] + 1.0j * _PAULI_MATRICES["y"])
    elif axis == "-":
        # 降算符：S^- = S^x - i S^y = [[0,0],[1,0]]。
        operator = 0.5 * (_PAULI_MATRICES["x"] - 1.0j * _PAULI_MATRICES["y"])
    else:
        # 未知轴名：尽早失败，避免拼写错误静默传播。
        raise ValueError(f"axis 必须是 'x'/'y'/'z'/'+'/'-' 之一，收到 {axis!r}")

    # 写入缓存后再返回（本函数内首次构造的唯一入口）。
    _SINGLE_SITE_OPERATOR_CACHE[axis] = operator
    return operator


# ---------------------------------------------------------------------------
# 2. 站点算符嵌入（kron 顺序约定见模块 docstring）
# ---------------------------------------------------------------------------


def embed_site_operator(
    single_site_operator: np.ndarray, site_index: int, num_sites: int
) -> np.ndarray:
    """把 2x2 单点算符嵌入到 num_sites 站点的直积空间。

    约定：site_index 从 0 计数，**0 号站点 = kron 链
    最左端因子**。例如 n=3 时

        embed(O, 0, 3) = O (x) I (x) I
        embed(O, 1, 3) = I (x) O (x) I
        embed(O, 2, 3) = I (x) I (x) O

    实现采用从 1x1 单位元出发的单循环累积 kron：
    从左到右逐因子拼接，一次生成，不做重复展开。

    参数
    ----
    single_site_operator : np.ndarray
        2x2 矩阵（实或复均可，内部统一转为 complex）。
    site_index : int
        站点编号，0 <= site_index < num_sites。
    num_sites : int
        链长 n >= 1。

    返回
    ----
    np.ndarray
        2^n x 2^n complex 矩阵。
    """
    # 统一转成 complex：保证与其它嵌入算符可直接相乘/相加（sigma^y 是复的）。
    single = np.asarray(single_site_operator, dtype=complex)
    if single.shape != (2, 2):
        raise ValueError(
            f"单点算符必须是 2x2 矩阵，收到形状 {single.shape}"
        )
    if num_sites < 1:
        raise ValueError(f"num_sites 必须 >= 1，收到 {num_sites}")
    if not 0 <= site_index < num_sites:
        raise ValueError(
            f"site_index 必须满足 0 <= site_index < num_sites="
            f"{num_sites}，收到 {site_index}"
        )

    identity = np.eye(2, dtype=complex)   # 未被占据位点的占位因子 I
    embedded = np.eye(1, dtype=complex)   # kron 的单位元（1x1），循环种子
    for position in range(num_sites):
        # 当前 kron 因子：目标位点放算符，其余位点放单位矩阵。
        factor = single if position == site_index else identity
        embedded = np.kron(embedded, factor)
    return embedded


# ---------------------------------------------------------------------------
# 3. 结果数据类（frozen dataclass，标准库 dataclasses）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EigenvalueGroup:
    """一个本征值及其简并度。"""

    eigenvalue: float      # 组代表值（组内算术平均）
    degeneracy: int        # 组内态数


@dataclass(frozen=True)
class SpectrumReport:
    """一次完整谱分析的产出，包含谱、基态性质与代数自检量。"""

    num_sites: int                          # 链长 n
    exchange_coupling: float                # 交换耦合 J
    eigenvalue_groups: list[EigenvalueGroup]  # (a) 全部本征值+简并度，升序
    ground_state_energy: float              # (b) 基态能量 E0
    ground_state_degeneracy: int            # (b) 基态简并度
    ground_state_total_spin_squared: float  # (c) 简并基态子空间平均 <S_tot^2>
    hermiticity_defect: float               # 自检: max|H - H^dagger|
    trace_of_hamiltonian: float             # 自检: Tr H（解析值 0）
    commutator_with_total_spin: float       # 自检: max|[H, S_tot^2]|


# ---------------------------------------------------------------------------
# 4. 数值工具函数（期望值 / 简并分组 / 校验量）
# ---------------------------------------------------------------------------


def group_degenerate_eigenvalues(
    eigenvalues: np.ndarray, atol: float = 1e-10
) -> list[EigenvalueGroup]:
    """对**已按升序排列**的本征值数组做容差分组，返回简并信息。

    依赖 np.linalg.eigh 的升序保证，因此可以用
    O(n) 单遍扫描：从头部开始，若当前值与当前组代表值（组内算术平均）
    之差 < atol 则并入该组，否则开新组。

    参数
    ----
    eigenvalues : np.ndarray
        升序本征值数组（一维）。
    atol : float
        分组容差，默认 1e-10。eigh 对本规模问题的误差量级 ~1e-15，
        容差余量充足；本征值是浮点数，绝不能判精确相等。

    返回
    ----
    list[EigenvalueGroup]
        升序的 (本征值代表值, 简并度) 列表。
    """
    groups: list[EigenvalueGroup] = []
    # 增量维护当前组的（成员和, 成员数），代表值 = 和/个数，
    # 避免每并入一个成员就对整个 list 重算 np.mean 的 O(g) 开销。
    member_sum = 0.0
    member_count = 0

    for value in eigenvalues:
        value = float(value)
        # 浮点比较一律用容差，禁止 ==。
        # 与"当前组代表值"（组内算术平均 = 和/个数）之差小于容差则并入。
        if member_count and abs(value - member_sum / member_count) < atol:
            member_sum += value              # 并入当前组（O(1) 增量更新）
            member_count += 1
        else:
            if member_count:                 # 封闭上一个组
                groups.append(
                    EigenvalueGroup(member_sum / member_count, member_count)
                )
            member_sum = value               # 开新组
            member_count = 1

    if member_count:                         # 收尾：最后一组
        groups.append(
            EigenvalueGroup(member_sum / member_count, member_count)
        )
    return groups


def expectation_value(operator: np.ndarray, state: np.ndarray) -> float:
    """计算单态期望值 <psi| O |psi>，返回实数 float。

    利用 np.vdot(a, b) = sum_i conj(a_i) * b_i 自动对第一个参数取复共轭：
    expectation = Re[ np.vdot(psi, O psi) ]。

    契约：O 为厄米算符、psi 为正交归一态矢量（本函数不检查归一化）。
    厄米算符的期望必为实数，虚部只应含 ~1e-16 量级舍入误差，故取 .real。
    """
    value = np.vdot(state, operator @ state)   # vdot 自带复共轭，免手动 conj
    return float(np.real(value))


def averaged_expectation_in_subspace(
    operator: np.ndarray, eigenvectors: np.ndarray, column_indices
) -> float:
    """在简并子空间内对每条正交归一基矢求期望后取**算术平均**。

        <O>_sub = (1/g) * sum_k <psi_k| O |psi_k>,   k 遍历 column_indices

    为什么取平均而不是只取一条基矢：
    1. 由 [H, S_tot^2] = 0 知 S_tot^2 在 H 的本征子空间内块对角，
       不连接不同能量的子空间；
    2. 因此在**整个**简并子空间内任意正交归一基矢的期望彼此相同，
       且对子空间的任意幺正旋转 U 不变（单元测试中有专门检验）；
    3. eigh 在简并子空间内返回的具体基矢是任意的（取决于 LAPACK），
       取 g 条平均既稳健又自文档化。
    禁止用"归一化投影算符当纯态"的替代做法（物理含义混淆）。

    参数
    ----
    operator : np.ndarray
        厄米算符（d x d）。
    eigenvectors : np.ndarray
        本征向量矩阵，**列为态矢量**（np.linalg.eigh 的返回约定）。
    column_indices : slice 或整数数组
        张成目标子空间的列索引，如 slice(0, g) 或 np.arange(g)。

    返回
    ----
    float
        子空间平均期望值。
    """
    # 列切片（slice 或 ndarray 索引均可）取出子空间的一组正交归一基。
    basis = eigenvectors[:, column_indices]

    # 数组化计算每列的 <psi_k|O|psi_k>：逐元素乘 conj(basis) 后按行求和。
    # 等价于对每列分别调用 expectation_value，但一次矩阵乘完成全部列。
    operator_on_basis = operator @ basis
    per_column_expectations = np.real(
        np.sum(np.conj(basis) * operator_on_basis, axis=0)
    )
    # 算术平均。
    return float(np.mean(per_column_expectations))


def commutator_norm(matrix_a: np.ndarray, matrix_b: np.ndarray) -> float:
    """返回对易子 [A, B] = AB - BA 的最大元素绝对值 max_ij |[A,B]_ij|。

    用于数值校验 [H, S_tot^2] = 0 一类的守恒量关系（判据 < 1e-12，
    因涉及矩阵乘法舍入）。
    """
    return max_abs_element(matrix_a @ matrix_b - matrix_b @ matrix_a)


def max_abs_element(matrix: np.ndarray) -> float:
    """返回数组逐元素最大绝对值（无穷范数的元素版本）。

    用于厄米性偏差 max|H - H^dagger|、矩阵逐项比较等一切
    "两个矩阵是否一致"的容差校验（禁止精确相等断言）。
    """
    array = np.asarray(matrix)
    if array.size == 0:     # 空数组的边界情形：约定最大值为 0
        return 0.0
    return float(np.max(np.abs(array)))


# ---------------------------------------------------------------------------
# 5. 两点标量积 S_i . S_j（私有助手，被 H 与 S_tot^2 共用）
# ---------------------------------------------------------------------------


def _two_site_dot_product_operator(site_i: int, site_j: int, num_sites: int) -> np.ndarray:
    """构造嵌入后的两点标量积 S_i . S_j（i 与 j 是任意两个不同位点）。

    用升降算符展开，把标量积写成纯矩阵乘法之和：

        S_i . S_j = S^z_i S^z_j + 1/2 ( S^+_i S^-_j + S^-_i S^+_j )

    该展开与直接写 sum_a S^a_i S^a_j 在数学上**完全等价**（i != j 时
    不同位点的算符彼此对易，两种写法给出同一个矩阵）。之所以选用
    升降展开，是因为：
      1. 各项物理图像清晰：S^z S^z 是 Ising 型对角项，S^± S^∓ 是保持
         总 Sz 守恒的自旋翻转项；
      2. S^± 是实矩阵（[[0,1],[0,0]] 等），避免反复处理 sigma^y 的
         复数相位。

    返回：2^n x 2^n complex 矩阵（三项的 np.sum(axis=0) 数组化求和）。
    """
    # 分别嵌入四个所需的单点算符（single_site_spin_operator 自带缓存）。
    sz_i = embed_site_operator(single_site_spin_operator("z"), site_i, num_sites)
    sz_j = embed_site_operator(single_site_spin_operator("z"), site_j, num_sites)
    sp_i = embed_site_operator(single_site_spin_operator("+"), site_i, num_sites)
    sm_j = embed_site_operator(single_site_spin_operator("-"), site_j, num_sites)
    sm_i = embed_site_operator(single_site_spin_operator("-"), site_i, num_sites)
    sp_j = embed_site_operator(single_site_spin_operator("+"), site_j, num_sites)

    terms = [
        sz_i @ sz_j,              # Ising 项：两位点 Sz 同时测量
        0.5 * (sp_i @ sm_j),      # 翻转项：i 升 j 降（保持总 Sz 守恒）
        0.5 * (sm_i @ sp_j),      # 翻转项：i 降 j 升
    ]
    # 数组化求和：三项收集进列表后一次归约。
    return np.sum(terms, axis=0)


# ---------------------------------------------------------------------------
# 6. OpenSpinChain 类（惰性构建 + 缓存）
# ---------------------------------------------------------------------------


class OpenSpinChain:
    """自旋-1/2 开链（最近邻海森堡模型），J>0 为反铁磁。

        H = J * sum_{i=0}^{n-2} S_i . S_{i+1}     （开链键表 [(0,1),(1,2),...]）

    支持任意 num_sites >= 2（键表循环生成）；H、S_tot^2 与对角化结果
    均为惰性构建并缓存，analyze() 与测试反复调用零额外成本。
    """

    def __init__(self, num_sites: int, exchange_coupling: float = 1.0) -> None:
        """初始化链参数与三个惰性缓存槽。

        参数
        ----
        num_sites : int
            链长 n，必须 >= 2（单点链没有键，物理上无意义）。
        exchange_coupling : float
            交换耦合 J，默认 1（J>0 反铁磁，J<0 铁磁）。
        """
        # 链长校验：必须是"整数值"的数值输入。
        #   - 类型非法（字符串/bool/None/列表等）-> TypeError；
        #     其中 bool 是 int 的子类（True == 1），作为链长无意义，一并排除；
        #   - 数值上非整数的浮点（如 2.9）-> ValueError，
        #     绝不允许被 int() 静默截断成 2；
        #   - 整数值浮点（如 3.0）与 numpy 整数类型视为合法输入。
        if isinstance(num_sites, bool) or not isinstance(
            num_sites, numbers.Real
        ):
            raise TypeError(
                f"num_sites 必须是整数（int 或整数值 float），收到类型 "
                f"{type(num_sites).__name__}: {num_sites!r}"
            )
        if not float(num_sites).is_integer():
            raise ValueError(
                f"num_sites 必须是整数，收到 {num_sites!r}"
                f"（非整数浮点不会被静默截断）"
            )
        if num_sites < 2:
            raise ValueError(f"num_sites 必须 >= 2，收到 {num_sites}")
        self._num_sites = int(num_sites)
        self._exchange_coupling = float(exchange_coupling)
        # 惰性缓存槽：首次调用对应方法时才构建/计算，之后原样返回。
        self._hamiltonian_cache: np.ndarray | None = None
        self._total_spin_squared_cache: np.ndarray | None = None
        self._eigen_decomposition_cache: tuple[np.ndarray, np.ndarray] | None = None

    # ---- 只读属性 -------------------------------------------------------

    @property
    def num_sites(self) -> int:
        """链长 n。"""
        return self._num_sites

    @property
    def exchange_coupling(self) -> float:
        """交换耦合 J。"""
        return self._exchange_coupling

    @property
    def hilbert_space_dimension(self) -> int:
        """Hilbert 空间维数 2^n。"""
        return 2 ** self._num_sites

    # ---- 算符构建（惰性 + 缓存） -----------------------------------------

    def hamiltonian(self) -> np.ndarray:
        """返回 2^n x 2^n 哈密顿量矩阵（首次调用时构建并缓存）。

        H = J * sum over 键 (i, i+1) 的 [ S^z_i S^z_{i+1}
              + 1/2 (S^+_i S^-_{i+1} + S^-_i S^+_{i+1}) ]

        各键贡献收集进列表后 np.sum(terms, axis=0) 一次数组化归约，
        再统一乘 J。
        """
        if self._hamiltonian_cache is None:
            # 开链键表：[(0,1), (1,2), ..., (n-2, n-1)]，循环生成，
            # 保证类对任意 n >= 2 通用。
            bond_terms = [
                _two_site_dot_product_operator(site, site + 1, self._num_sites)
                for site in range(self._num_sites - 1)
            ]
            # 数组化求和后乘交换耦合 J。
            self._hamiltonian_cache = self._exchange_coupling * np.sum(
                bond_terms, axis=0
            )
        return self._hamiltonian_cache

    def total_spin_squared_operator(self) -> np.ndarray:
        """返回总自旋平方算符 S_tot^2（首次调用时构建并缓存）。

        公式：

            S_tot^2 = sum_i sum_{a=x,y,z} (S^a_i)^2  +  2 * sum_{i<j} S_i . S_j

        **注意**：第一项是嵌入算符的**矩阵平方**
        embed(S^a, i) @ embed(S^a, i)（注意：漏掉矩阵乘法
        会得到错误的期望值）；第二项遍历**所有**位点对 i<j（不只是
        最近邻），标量积复用 _two_site_dot_product_operator。
        """
        if self._total_spin_squared_cache is None:
            n = self._num_sites
            # 对角部分：每个位点的每个分量的平方（矩阵乘法！）。
            # 嵌入算符只构造一次、存局部变量后自乘（
            # 避免同一 (site, axis) 的 embed 结果被重复构建两遍）。
            diagonal_terms = []
            for site in range(n):
                for axis in ("x", "y", "z"):
                    embedded_operator = embed_site_operator(
                        single_site_spin_operator(axis), site, n
                    )
                    diagonal_terms.append(
                        embedded_operator @ embedded_operator
                    )
            # 交叉部分：所有位点对 i<j 的标量积乘 2。
            cross_terms = [
                2.0 * _two_site_dot_product_operator(site_i, site_j, n)
                for site_i in range(n)
                for site_j in range(site_i + 1, n)
            ]
            # 数组化求和：两部分合并后一次归约。
            self._total_spin_squared_cache = np.sum(
                diagonal_terms + cross_terms, axis=0
            )
        return self._total_spin_squared_cache

    # ---- 对角化与分析 ----------------------------------------------------

    def diagonalize(self) -> tuple[np.ndarray, np.ndarray]:
        """对角化哈密顿量（结果缓存），返回 (eigenvalues, eigenvectors)。

        使用 np.linalg.eigh（专用于厄米矩阵），其返回约定为：
        - eigenvalues：**升序**本征值数组（group_degenerate_eigenvalues
          依赖此保证，无需再排序）；
        - eigenvectors：酉矩阵，**列为**对应的正交归一本征向量，满足
          H @ eigenvectors[:, k] = eigenvalues[k] * eigenvectors[:, k]
          （注意是列不是行）。
        """
        if self._eigen_decomposition_cache is None:
            self._eigen_decomposition_cache = np.linalg.eigh(self.hamiltonian())
        return self._eigen_decomposition_cache

    def analyze(self) -> SpectrumReport:
        """汇总谱分析，返回 SpectrumReport。

        步骤：对角化 -> 容差分组得全部能级与简并度 -> 首组即基态 ->
        在简并基态子空间上对 S_tot^2 取平均期望 -> 附带三项代数自检量
        （厄米性偏差、Tr H、与 S_tot^2 的对易子范数）。
        """
        eigenvalues, eigenvectors = self.diagonalize()

        # (a) 全部本征值 + 简并度（升序；eigh 保证升序，首组即基态）。
        eigenvalue_groups = group_degenerate_eigenvalues(eigenvalues)
        ground_state_group = eigenvalue_groups[0]

        hamiltonian_matrix = self.hamiltonian()
        total_spin_squared = self.total_spin_squared_operator()

        return SpectrumReport(
            num_sites=self._num_sites,
            exchange_coupling=self._exchange_coupling,
            eigenvalue_groups=eigenvalue_groups,
            # (b) 基态能量与简并度。
            ground_state_energy=ground_state_group.eigenvalue,
            ground_state_degeneracy=ground_state_group.degeneracy,
            # (c) 简并基态子空间平均 <S_tot^2>（slice 取前 g 列）。
            ground_state_total_spin_squared=averaged_expectation_in_subspace(
                total_spin_squared,
                eigenvectors,
                slice(0, ground_state_group.degeneracy),
            ),
            # 自检量：厄米性偏差 max|H - H^dagger|（.conj().T 即 H^dagger）。
            hermiticity_defect=max_abs_element(
                hamiltonian_matrix - hamiltonian_matrix.conj().T
            ),
            # 自检量：迹（解析值 0；复矩阵的 trace 取实部）。
            trace_of_hamiltonian=float(np.real(np.trace(hamiltonian_matrix))),
            # 自检量：守恒量校验 max|[H, S_tot^2]|。
            commutator_with_total_spin=commutator_norm(
                hamiltonian_matrix, total_spin_squared
            ),
        )


# ---------------------------------------------------------------------------
# 7. 报告格式化
# ---------------------------------------------------------------------------


def format_spectrum_report(report: SpectrumReport) -> str:
    """把 SpectrumReport 格式化为人类可读的多行中文报告。

    核心输出：
      (a) 全部本征值及各自简并度（附维数核对 Sum g = 2^n）；
      (b) 基态能量及其简并度；
      (c) 基态 <S_tot^2>（简并子空间平均）及由 S(S+1)=<S_tot^2>
          反解出的总自旋量子数 S 推断值。
    另附三项代数自检量（厄米性 / 迹 / 守恒量对易子）。
    """
    separator = "=" * 62
    lines: list[str] = []
    lines.append(separator)
    lines.append(
        f" 自旋-1/2 开链谱分析报告（最近邻海森堡模型，hbar = 1）"
    )
    lines.append(separator)
    lines.append(
        f" 链长 n = {report.num_sites}，交换耦合 J = "
        f"{report.exchange_coupling:+g}，Hilbert 空间维数 = "
        f"{2 ** report.num_sites}"
    )

    # ---- (a) 全部本征值与简并度 ----------------------------------------
    lines.append("")
    lines.append("(a) 全部本征值及简并度（升序）：")
    lines.append("        #        本征值 E            简并度 g")
    for index, group in enumerate(report.eigenvalue_groups, start=1):
        lines.append(
            f"      {index:>2d}   {group.eigenvalue:>+17.12f}      "
            f"{group.degeneracy:>3d}"
        )
    # 维数核对：各组简并度之和必须等于 Hilbert 空间维数 2^n。
    total_states = sum(group.degeneracy for group in report.eigenvalue_groups)
    expected_dimension = 2 ** report.num_sites
    dimension_status = "一致" if total_states == expected_dimension else "不一致"
    lines.append(
        f"    维数核对：sum(g) = {total_states} = 2^{report.num_sites} "
        f"（{dimension_status}）"
    )

    # ---- (b) 基态能量与简并度 -------------------------------------------
    lines.append("")
    lines.append(
        f"(b) 基态能量 E0 = {report.ground_state_energy:+.12f}，"
        f"简并度 g0 = {report.ground_state_degeneracy}"
    )

    # ---- (c) 基态 <S_tot^2> 与总自旋量子数推断 ---------------------------
    mean_squared_spin = report.ground_state_total_spin_squared
    lines.append("")
    lines.append(
        f"(c) 基态 <S_tot^2> = {mean_squared_spin:.12f}"
        f"（简并基态子空间内 {report.ground_state_degeneracy} 条基矢平均）"
    )
    # 由 S(S+1) = <S_tot^2> 反解 S = (-1 + sqrt(1 + 4<S^2>)) / 2。
    # 仅当期望值非负时才有物理意义（S >= 0）。
    if mean_squared_spin >= 0.0:
        inferred_spin = 0.5 * (
            -1.0 + np.sqrt(1.0 + 4.0 * mean_squared_spin)
        )
        lines.append(
            f"    由 S(S+1) = <S_tot^2> 推断总自旋量子数 S = "
            f"{inferred_spin:.6f}"
        )
    else:
        lines.append(
            "    <S_tot^2> < 0，无法反解总自旋量子数（数值异常！）"
        )

    # ---- 自检块 ----------------------------------------------------------
    lines.append("")
    lines.append("[自检]（容差判据：代数恒等式 1e-12）")
    hermiticity_ok = report.hermiticity_defect < 1e-12
    trace_ok = abs(report.trace_of_hamiltonian) < 1e-12
    commutator_ok = report.commutator_with_total_spin < 1e-12
    lines.append(
        f"    max|H - H^dagger|      = {report.hermiticity_defect:.3e}"
        f"   [{'PASS' if hermiticity_ok else 'FAIL'}] （判据 < 1e-12）"
    )
    lines.append(
        f"    Tr H                   = {report.trace_of_hamiltonian:+.3e}"
        f"   [{'PASS' if trace_ok else 'FAIL'}] （解析值 0）"
    )
    lines.append(
        f"    max|[H, S_tot^2]|      = {report.commutator_with_total_spin:.3e}"
        f"   [{'PASS' if commutator_ok else 'FAIL'}] （判据 < 1e-12）"
    )
    lines.append(separator)
    return "\n".join(lines)
