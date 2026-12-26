# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""观测量算符模块。

全部算符在**单个 (N↑,N↓) 块内**构造（稠密 dim×dim 矩阵，dim ≤ 400）：

  * 对角类：n_i、Sz_i、n_{i↑}n_{i↓}、n_i n_j —— 占据数的直接函数；
  * 自旋键算符 spin_dot(i,j) = Sz_iSz_j + ½(S⁺_iS⁻_j + S⁻_iS⁺_j)；
  * 总自旋 S²_tot 双路线（A：单点和 + 键求和；B：Sz² + 升降算符直构造）；
  * projected_ground_average：简并簇上的投影平均。

为什么自旋算符都能块内构造：S_i·S_j 与 S²_tot 中每个升降项对 N↑、N↓ 的
净改变都是 0（升一个降一个），故 [O, N↑] = [O, N↓] = 0，不跨块。

费米子符号纪律（风险 R1 的延续）：一切两体及以上复合算符（S⁺S⁻、S±_tot 的
双重和）一律用初等算符 annihilate/create **从右到左逐步复合**、符号连乘
（apply_elementary_sequence），绝不手推两体总符号。spin_dot 的 ½ 系数是
易错的 1/2 系数在矩阵元累加处显式写出。
"""

from typing import Callable, Sequence

import numpy as np

from basis import SectorBasis, annihilate, create, down_mode, up_mode
from lattice import NSITES
from spectrum import ground_state_cluster

Operator = np.ndarray
"""块内算符的类型别名（dim×dim float64 稠密矩阵）。"""

ElementaryOperation = tuple[int, bool]
"""一个初等算符步骤：(mode, is_creation)。"""


def apply_elementary_sequence(
        state: int, operations: Sequence[ElementaryOperation]) -> tuple[int, int] | None:
    """按列表顺序（= 算符乘积**从右到左**的作用次序）复合初等算符。

    为什么需要它：两体算符 S⁺_iS⁻_j = (c†_{i↑}c_{i↓})(c†_{j↓}c_{j↑}) 的总符号
    若手推极易错；本函数保证每一步的符号都来自已验证的初等规则
    (−1)^{popcount(s & ((1<<mode)−1))}（见 basis.py 与 run_q1.py 的穷举自检），
    只做连乘。

    Returns:
        (末态, ±1 符号连乘)；任一步被泡利原理或零湮灭阻断则返回 None。
    """
    sign_product = 1
    current = state
    for mode, is_creation in operations:
        step = create(current, mode) if is_creation else annihilate(current, mode)
        if step is None:
            return None
        current, sign = step
        sign_product *= sign
    return current, sign_product


def build_diagonal_operator(basis: SectorBasis,
                            diagonal_function: Callable[[int], float]) -> Operator:
    """通用对角算符构造：第 s 个对角元 = diagonal_function(state_at[s])。

    n_i、Sz_i、n↑n↓、n_i n_j 全部走这一个入口，保证「读占据位 → 填对角」
    的实现路径唯一。
    """
    return np.diag([diagonal_function(state) for state in basis.state_at])


def _site_occupancies(state: int, site: int) -> tuple[int, int]:
    """读出态 state 在格点 site 的 (n_{site↑}, n_{site↓})（各 0/1）。"""
    return ((state >> up_mode(site)) & 1, (state >> down_mode(site)) & 1)


def local_number(basis: SectorBasis, site: int) -> Operator:
    """格点粒子数 n_i = n_{i↑} + n_{i↓}（对角）。"""
    return build_diagonal_operator(
        basis, lambda state: sum(_site_occupancies(state, site)))


def local_sz(basis: SectorBasis, site: int) -> Operator:
    """格点自旋 z 分量 Sz_i = (n_{i↑} − n_{i↓})/2（对角）。"""
    return build_diagonal_operator(
        basis, lambda state: (_site_occupancies(state, site)[0]
                              - _site_occupancies(state, site)[1]) / 2.0)


def local_double_occupancy(basis: SectorBasis, site: int) -> Operator:
    """格点双占据 n_{i↑}n_{i↓}（对角；费米子同格点反自旋可同时占据）。"""
    return build_diagonal_operator(
        basis, lambda state: _site_occupancies(state, site)[0]
        * _site_occupancies(state, site)[1])


def number_number(basis: SectorBasis, site_i: int, site_j: int) -> Operator:
    """键上密度关联 n_i n_j = (n_{i↑}+n_{i↓})(n_{j↑}+n_{j↓})（i≠j，对角）。

    Notes: 即四项展开 n_{i↑}n_{j↑}+n_{i↑}n_{j↓}+n_{i↓}n_{j↑}+n_{i↓}n_{j↓}；
    不同格点费米子算符间要差一个 JW 符号，但**数算符乘积是对角的**，
    直接按占据位读数即可，无需显式复合。
    """
    if site_i == site_j:
        raise ValueError("number_number 要求 i ≠ j（键上算符）")
    return build_diagonal_operator(
        basis, lambda state: sum(_site_occupancies(state, site_i))
        * sum(_site_occupancies(state, site_j)))


# 描述性别名（同签名同实现），供按「键算符」语义调用的代码使用。
bond_number_number = number_number


def spin_dot(basis: SectorBasis, site_i: int, site_j: int) -> Operator:
    """键上自旋标量积 S_i·S_j = Sz_iSz_j + ½(S⁺_iS⁻_j + S⁻_iS⁺_j)（i≠j）。

    实现要点（易错细节）：
      * 系数 **½**：S_i·S_j 的升降部分是 ½(S⁺S⁻ + S⁻S⁺)，漏掉 ½ 会使
        ⟨S·S⟩ 越出 [−3/4, 1/4] 界（校检 C8 抓）；
      * S⁺_i = c†_{i↑}c_{i↓}、S⁻_j = c†_{j↓}c_{j↑}，乘积 S⁺_iS⁻_j 的作用
        次序**从右到左**：先 c_{j↑}、再 c†_{j↓}、再 c_{i↓}、最后 c†_{i↑}，
        每步用初等算符、符号连乘（不手推两体符号）；
      * 两项 S⁺_iS⁻_j 与 S⁻_iS⁺_j 互为厄米共轭（不同格点的自旋算符对易），
        故 spin_dot 厄米（构造后仍数值断言）。
    """
    if site_i == site_j:
        raise ValueError("spin_dot 要求 i ≠ j（键上算符）")
    up_i, down_i = up_mode(site_i), down_mode(site_i)
    up_j, down_j = up_mode(site_j), down_mode(site_j)

    operator = np.zeros((basis.dim, basis.dim), dtype=np.float64)

    # 对角部分 Sz_i Sz_j：占据位直接读数。
    for column, state in enumerate(basis.state_at):
        sz_i = (((state >> up_i) & 1) - ((state >> down_i) & 1)) / 2.0
        sz_j = (((state >> up_j) & 1) - ((state >> down_j) & 1)) / 2.0
        operator[column, column] = sz_i * sz_j

    # 升降部分：两项各配 ½ 系数。
    # 项 1  S⁺_i S⁻_j：作用次序 c_{j↑} → c†_{j↓} → c_{i↓} → c†_{i↑}
    term_flip_j = [(up_j, False), (down_j, True), (down_i, False), (up_i, True)]
    # 项 2  S⁻_i S⁺_j：作用次序 c_{j↓} → c†_{j↑} → c_{i↑} → c†_{i↓}
    term_flip_i = [(down_j, False), (up_j, True), (up_i, False), (down_i, True)]
    for term in (term_flip_j, term_flip_i):
        for column, state in enumerate(basis.state_at):
            result = apply_elementary_sequence(state, term)
            if result is not None:
                new_state, sign = result
                operator[basis.index_of[new_state], column] += 0.5 * sign
    return operator


def _ladder_sequence(site: int, is_rising: bool) -> list[ElementaryOperation]:
    """单格点升降算符的初等步骤序列（作用次序：先湮灭后产生）。

    S⁺_i = c†_{i↑}c_{i↓}（先 c_{i↓} 再 c†_{i↑}）；S⁻_i = c†_{i↓}c_{i↑}。
    """
    if is_rising:
        return [(down_mode(site), False), (up_mode(site), True)]
    return [(up_mode(site), False), (down_mode(site), True)]


def total_spin_squared(basis: SectorBasis) -> Operator:
    """总自旋平方 S²_tot（路线 A：单点项 + 键求和）。

    S² = Σ_i S_i·S_i + 2 Σ_{i<j} S_i·S_j，其中**单格点项**

        S_i·S_i = (3/4)·(n_i − 2·n_{i↑}n_{i↓})

    —— singly 占据格点是自旋 1/2（贡献 ¾），空格点与**双占据格点**的局域
    自旋均为 0（双占据时 S±_i 被 Pauli 原理阻断、Sz_i = 0）。
    注意：直接写 (3/4)·n_i 是错的（对双占据格点多算 3/2）——本项目的
    双路线内检实际抓到过这个偏差（(3,3) 块 max|A−B| = 4.5 = ¾·6），
    修正后两路线矩阵差 < 1e-12。键部分复用 spin_dot。
    """
    def _single_site_spin_square(state: int) -> float:
        total = 0.0
        for site in range(NSITES):
            n_up_site, n_down_site = _site_occupancies(state, site)
            total += 0.75 * (n_up_site + n_down_site - 2.0 * n_up_site * n_down_site)
        return total

    operator = build_diagonal_operator(basis, _single_site_spin_square)
    for site_i in range(NSITES):
        for site_j in range(site_i + 1, NSITES):
            operator += 2.0 * spin_dot(basis, site_i, site_j)
    return operator


def total_spin_squared_route_b(basis: SectorBasis) -> Operator:
    """总自旋平方 S²_tot（路线 B：Sz² + 升降直构造，独立交叉校检 C13）。

    S² = Sz_tot² + ½(S⁺_tot S⁻_tot + S⁻_tot S⁺_tot)，S±_tot = Σ_i S±_i。
    升降项的双重和**不经 spin_dot、不用任何化简**，直接按「右侧算符逐格点、
    再左侧算符逐格点」用初等算符复合实现——与路线 A 仅共享物理定义，
    不共享实现路径，两矩阵一致即强证据（误差 < 1e-12）。

    Notes: S⁻_tot 先把 (N↑,N↓) 映到 (N↑−1,N↓+1) 的中间态，S⁺_tot 再拉回，
    净效果留在本块内；中间态不需要显式建基（只做整数态演算与回查 index_of）。
    """
    operator = np.zeros((basis.dim, basis.dim), dtype=np.float64)

    # 对角部分 Sz_tot²（逐态读 N↑、N↓，不用「扇区常数」捷径以保持独立路径）。
    for column, state in enumerate(basis.state_at):
        n_up_total = ((state >> NSITES) & ((1 << NSITES) - 1)).bit_count()
        n_down_total = (state & ((1 << NSITES) - 1)).bit_count()
        sz_total = (n_up_total - n_down_total) / 2.0
        operator[column, column] = sz_total * sz_total

    # 升降交叉项 ½(S⁺S⁻ + S⁻S⁺)：rising_first=True 对应 S⁻_tot S⁺_tot（S⁺ 在右）。
    for rising_first in (True, False):
        for column, state in enumerate(basis.state_at):
            for site_right in range(NSITES):
                first = apply_elementary_sequence(
                    state, _ladder_sequence(site_right, rising_first))
                if first is None:
                    continue
                intermediate, sign_first = first
                for site_left in range(NSITES):
                    second = apply_elementary_sequence(
                        intermediate, _ladder_sequence(site_left, not rising_first))
                    if second is None:
                        continue
                    final_state, sign_second = second
                    operator[basis.index_of[final_state], column] += (
                        0.5 * sign_first * sign_second)
    return operator


def projected_ground_average(operator: Operator, eigenvalues: np.ndarray,
                             eigenvectors: np.ndarray,
                             rel_tol: float = 1e-8) -> tuple[float, int]:
    """简并基态簇上的投影平均 ⟨O⟩ = (1/g) Σ_k ⟨ψ_k|O|ψ_k⟩。

    为什么基无关（规划 §1.6）：谱投影子 P 由 H 唯一确定，eigh 返回的任意
    正交基 {ψ_k} 在簇内相差一个 g×g 幺正变换，而 Tr(P O P) 幺正不变，
    故数值不依赖 eigh 的具体向量选择。适用前提：容差完整捕获简并簇。

    Returns:
        (投影平均值, 简并度 g)。
    """
    degeneracy, ground_vectors = ground_state_cluster(eigenvalues, eigenvectors, rel_tol)
    value = float(np.trace(ground_vectors.T @ operator @ ground_vectors)) / degeneracy
    return value, degeneracy


# ----------------------------------------------------------------------
# 模块内联自检（T09–T12；run_physics 会再次调用，也可独立运行本文件）
# ----------------------------------------------------------------------
def run_self_checks() -> list[tuple[str, bool, str]]:
    """最小内联自检：手算锚点、算符谱界、对角位读数、S² 双路线。

    Returns: [(名称, 是否通过, 实测明细)]；任何一项失败同时 raise。
    """
    from hamiltonian import hermiticity_defect  # 局部导入避免模块级依赖反向

    results: list[tuple[str, bool, str]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        results.append((name, passed, detail))
        assert passed, f"observables 自检失败：{name}（{detail}）"

    # (1) C10 手算锚点：键 (0,3)、(1,1) 扇区。
    #     |s_a⟩ = |↑_0↓_3⟩（模式 0、9），|s_b⟩ = |↓_0↑_3⟩（模式 3、6）。
    #     手推（JW 逐步）：⟨s_a|S⁺_0S⁻_3|s_b⟩：c_{3↑}(+1)→c†_{3↓}(−1)→
    #     c_{0↓}(+1)→c†_{0↑}(+1) ⇒ 总符号 −1；乘 ½ 得非对角元 −½；对角
    #     Sz_0Sz_3 = (½)(−½) = −¼。本征值：单重态组合 −3/4、三重态 +1/4。
    basis11 = SectorBasis(1, 1)
    spin_operator = spin_dot(basis11, 0, 3)
    state_a = (1 << up_mode(0)) | (1 << down_mode(3))
    state_b = (1 << up_mode(3)) | (1 << down_mode(0))
    index_a, index_b = basis11.index_of[state_a], basis11.index_of[state_b]
    anchor_ok = (abs(spin_operator[index_a, index_a] + 0.25) < 1e-12
                 and abs(spin_operator[index_b, index_b] + 0.25) < 1e-12
                 and abs(spin_operator[index_a, index_b] + 0.5) < 1e-12
                 and abs(spin_operator[index_b, index_a] + 0.5) < 1e-12)
    add("spin_dot 手算锚点：⟨↑_0↓_3|S·S|↓_0↑_3⟩ = −½、对角 −¼",
        anchor_ok, f"实测 {spin_operator[index_a, index_b]:+.6f} / "
                   f"{spin_operator[index_a, index_a]:+.6f}")

    # (2) S·S 算符本征值 ⊆ {−3/4, 0, +1/4}（两自旋 1/2 的标量积谱）。
    spin_eigenvalues = np.linalg.eigvalsh(spin_operator)
    max_distance = max(min(abs(v - c) for c in (-0.75, 0.0, 0.25))
                       for v in spin_eigenvalues)
    add("S·S 算符谱 ⊆ {−3/4, 0, +1/4}（抓 ½ 系数缺失/符号错）",
        max_distance < 1e-10, f"最大偏离 {max_distance:.3e}")

    # (3) spin_dot / S² 双路线厄米性。
    basis33 = SectorBasis(3, 3)
    herm_spin = hermiticity_defect(spin_dot(basis33, 1, 4))
    add("spin_dot(1,4) 在 (3,3) 块厄米", herm_spin < 1e-12,
        f"max|O−Oᵀ| = {herm_spin:.3e}")

    # (4) 对角算符与占据位读数逐态一致（(3,3) 前 10 个基矢抽样 + 全部键）。
    diagonal_ok = True
    for column, state in enumerate(basis33.state_at[:10]):
        for site in range(NSITES):
            n_up_site, n_down_site = _site_occupancies(state, site)
            diagonal_ok &= local_number(basis33, site)[column, column] == (
                n_up_site + n_down_site)
            diagonal_ok &= local_sz(basis33, site)[column, column] == (
                n_up_site - n_down_site) / 2.0
            diagonal_ok &= local_double_occupancy(basis33, site)[column, column] == (
                n_up_site * n_down_site)
        for site_i, site_j in ((0, 1), (2, 5)):
            n_i = sum(_site_occupancies(state, site_i))
            n_j = sum(_site_occupancies(state, site_j))
            diagonal_ok &= number_number(basis33, site_i, site_j)[column, column] == n_i * n_j
    add("对角算符 n/Sz/n↑n↓/n_i n_j 与占据位读数抽样一致", diagonal_ok,
        "10 态 × 6 格点 × 3 算符 + 2 键 全等" if diagonal_ok else "存在不一致")

    # (5) S² 双路线矩阵差（C13）+ 谱 ⊆ {S(S+1)}。
    route_a = total_spin_squared(basis33)
    route_b = total_spin_squared_route_b(basis33)
    route_difference = float(np.max(np.abs(route_a - route_b)))
    add("S²_tot 路线 A = 路线 B（(3,3) 块，矩阵逐元素）",
        route_difference < 1e-12, f"max|A−B| = {route_difference:.3e}")
    total_eigenvalues = np.linalg.eigvalsh(route_a)
    allowed = [s * (s + 1.0) for s in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)]
    max_spin_distance = max(min(abs(v - c) for c in allowed)
                            for v in total_eigenvalues)
    add("S²_tot 谱 ⊆ {S(S+1), S=0..3}（(3,3) 块，整数自旋）",
        max_spin_distance < 1e-9, f"最大偏离 {max_spin_distance:.3e}")

    return results


if __name__ == "__main__":
    print("observables.py 内联自检：")
    for name, passed, detail in run_self_checks():
        print(f"  [{'通过' if passed else '失败'}] {name}：{detail}")
    print("全部通过。")
