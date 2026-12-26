# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""基矢比特编码与费米子算符模块。

位序约定（全项目统一）：
    一个多体基矢编码为 12 位整数    s = (s_up << 6) | s_down
      * 模式 0..5  = ↑ 自旋（格点 0..5），对应 s_up 的 bit i
      * 模式 6..11 = ↓ 自旋（格点 0..5），对应 s_down 的 bit i
    |s⟩ = (c†_{0↑})^{n_0↑}…(c†_{5↑})^{n_5↑}·(c†_{0↓})^{n_0↓}…(c†_{5↓})^{n_5↓}|vac⟩
    即产生算符按**模式号升序**放置——这就是 Jordan–Wigner（JW）有序。

为什么选「↑ 半区 + ↓ 半区」而不是交错位序 bit(2i)=↑ / bit(2i+1)=↓：
  1. (N↑,N↓) 扇区判定 = 两个 6 位 popcount，无需交错掩码提取；
  2. 自旋翻转（↑↔↓）= 交换两个 6 位半区，一条位运算；
  3. 同自旋跃迁的 JW 弦只落在同一半区内（不相交模式的费米子双线性互相对易，
     ↓ 半区模式号全部排在 ↑ 之后，不影响 ↑ 模式的 JW 计数），掩码简单、不易错。
代价：跨半区的两体自旋升降项（S⁺S⁻）要跨区复合，但那类算符一律用初等算符
「从右到左」逐步复合实现（见 observables 模块），与位序无关地安全。
"""

from itertools import combinations
from math import comb
from typing import Final

from lattice import NSITES

NMODES_PER_SPIN: Final[int] = NSITES
"""每个自旋的模式数 = 格点数 6。"""

TOTAL_MODES: Final[int] = 2 * NSITES
"""总模式数 = 12（= 编码整数的有效位数）。"""

DOWN_OFFSET: Final[int] = NSITES
"""↓ 模式号 = 格点号 + 6。"""

UP_OCCUPANCY_MASK: Final[int] = (1 << NSITES) - 1
"""低 6 位掩码，用于取出 s_up。"""

ALL_SECTORS: Final[tuple[tuple[int, int], ...]] = tuple(
    (n_up, n_down) for n_up in range(NSITES + 1) for n_down in range(NSITES + 1)
)
"""全部 49 个 (N↑,N↓) 扇区，按 n_up 优先字典序。"""


def popcount(x: int) -> int:
    """整数 x 的二进制 1 的个数。

    Notes: 直接用 int.bit_count()（Python ≥3.10，单条 CPU 指令级实现），
    比 bin(x).count('1') 快一个量级，是全部 JW 符号计算的效率基础。
    """
    return x.bit_count()


def up_mode(site: int) -> int:
    """格点 site 的 ↑ 自旋模式号（0..5）。"""
    return site


def down_mode(site: int) -> int:
    """格点 site 的 ↓ 自旋模式号（6..11）。"""
    return site + DOWN_OFFSET


def annihilate(state: int, mode: int) -> tuple[int, int] | None:
    """湮灭算符 c_mode 作用在基矢 state 上。

    符号为什么是它：JW 有序下，c_mode 必须与排在 mode **之前**的所有占据模式
    的产生算符逐一反交换（穿过一个出一次 −1），故

        sign = (−1)^{popcount(state & ((1<<mode) − 1))}

    即模式号严格小于 mode 的占据模式数（state 自身的 mode 位不在掩码内）。

    Returns:
        (新态, ±1)；若 mode 未占据则返回 None（算符作用结果为 0）。
    """
    if (state >> mode) & 1 == 0:
        return None
    sign = -1 if popcount(state & ((1 << mode) - 1)) & 1 else 1
    return (state ^ (1 << mode), sign)


def create(state: int, mode: int) -> tuple[int, int] | None:
    """产生算符 c†_mode 作用在基矢 state 上。

    符号规则与 annihilate 完全相同：c†_mode 同样要穿过 mode 之前的全部占据
    模式。若 mode 已占据则返回 None（泡利原理，双占据同一模式为 0）。
    """
    if (state >> mode) & 1:
        return None
    sign = -1 if popcount(state & ((1 << mode) - 1)) & 1 else 1
    return (state | (1 << mode), sign)


def hop(state: int, target_mode: int, source_mode: int) -> tuple[int, int] | None:
    """跃迁算符 c†_{target_mode} c_{source_mode}（化简公式版，主实现）。

    占据条件：source 占据且 target 空置，否则返回 None。

    化简符号公式的推导（设 p = target_mode、q = source_mode；物理次序是
    **先作用 c_q 再作用 c†_p**，两者符号按初等规则各自计算后相乘）：

        记 a = #{占据模式 < q}（对初态 s 计数），
           b = #{占据模式 < p}（对中间态 s' = c_q|s⟩ 计数），
        总符号 = (−1)^{a+b}。设 m = min(p,q)、M = max(p,q)：

        * 若 p < q：a = #{<p} + n_p + #{(p,q)}，其中 n_p = 0（p 空置才能产生），
          故 a = #{<p} + #{(p,q)}；挖掉的 q > p 不影响 #{<p}，b = #{<p}。
          总符号 = (−1)^{#{(p,q)}}。
        * 若 q < p：a = #{<q}；挖掉 q 不改变 (q,p) 段的占据，而 p 空置不计，
          b = #{<q} + #{(q,p)}。总符号 = (−1)^{#{(q,p)}}。

        两种情形统一为   sign = (−1)^{popcount(s & between)}，
        between 掩码 = ((1<<M) − 1) ^ ((1<<(m+1)) − 1)
        —— 恰为**严格夹在 p、q 之间**的模式位（两端 p、q 自身不在开区间内）。

    该化简与「先 c_q 再 c†_p 复合初等算符版」（hop_composite）的等价性由
    run_q1.py 在全部 2^12 个态 × 全部 12×12 有序模式对上穷举验证（含 (1,1)
    扇区），不一致数为 0。

    Notes:
        target_mode == source_mode 时退化为数粒子算符 c†_p c_p = n_p：
        占据返回 (state, +1)，未占据返回 None（与复合版一致）。
    """
    if target_mode == source_mode:
        if (state >> source_mode) & 1:
            return (state, 1)
        return None
    if (state >> source_mode) & 1 == 0:
        return None
    if (state >> target_mode) & 1:
        return None
    lo = min(source_mode, target_mode)
    hi = max(source_mode, target_mode)
    # between = 位 lo+1 .. hi-1 的掩码：((1<<hi)-1) 覆盖 0..hi-1，
    # 异或掉 0..lo 即得开区间 (lo, hi)。
    between_mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
    sign = -1 if popcount(state & between_mask) & 1 else 1
    new_state = (state | (1 << target_mode)) ^ (1 << source_mode)
    return (new_state, sign)


def hop_composite(state: int, target_mode: int, source_mode: int) -> tuple[int, int] | None:
    """复合初等算符版跃迁：**从右到左**先 annihilate 再 create（对照实现）。

    Notes:
        与 hop() 的化简公式版互为独立实现，专门用于交叉校检 JW 符号推导
        （自检 S3）：两版在全 2^12 态空间对全部有序模式对逐元素一致。
        主路径只用 hop()（每步省一次函数调用与一次 popcount）。
    """
    first = annihilate(state, source_mode)
    if first is None:
        return None
    second = create(first[0], target_mode)
    if second is None:
        return None
    return (second[0], first[1] * second[1])


def spin_flip_state(state: int) -> int:
    """总自旋翻转（↑↔↓）后的基矢整数：交换两个 6 位半区。

    Notes: 半区位序的优势之一——自旋翻转就是一条位运算；
    H 与该操作酉等价，故块 (a,b) 与 (b,a) 整谱相同（校检 C3 用）。
    """
    return ((state & UP_OCCUPANCY_MASK) << DOWN_OFFSET) | (state >> DOWN_OFFSET)


def sector_dimension(n_up: int, n_down: int) -> int:
    """扇区维数 dim(N↑,N↓) = C(6,N↑)·C(6,N↓)（数学恒等式，非枚举）。"""
    return comb(NSITES, n_up) * comb(NSITES, n_down)


class SectorBasis:
    """一个 (N↑,N↓) 固定扇区的基矢集合与双向查找表。

    Attributes:
        n_up / n_down: 扇区的自旋投影粒子数。
        dim: 基矢个数 = C(6,N↑)·C(6,N↓)。
        state_at: index → 12 位基矢整数，先按 s_up 升序、再按 s_down 升序
                  （严格递增，确定性枚举）。
        index_of: 12 位基矢整数 → index 的 O(1) 哈希查找表（哈密顿量构造时
                  每个跃迁目标态一次查询，是「查找表」要求的核心数据结构）。
    """

    def __init__(self, n_up: int, n_down: int, n_sites: int = NSITES) -> None:
        """枚举扇区全部基矢并建查找表。

        实现：对 6 位半区分别枚举「取 n 个 1 的全部组合」（itertools.
        combinations 给出占据模式集合），上下半区笛卡尔积张成扇区基。
        """
        if not 0 <= n_up <= n_sites or not 0 <= n_down <= n_sites:
            raise ValueError(f"非法扇区 (N↑,N↓)=({n_up},{n_down})")

        def _patterns(n_occupied: int) -> list[int]:
            # combinations 产生占据位置元组，求和得位串整数；sort 保证数值升序。
            return sorted(
                sum(1 << site for site in occupied)
                for occupied in combinations(range(n_sites), n_occupied)
            )

        self.n_up = n_up
        self.n_down = n_down
        self.n_sites = n_sites
        self.state_at: list[int] = [
            (s_up << n_sites) | s_down
            for s_up in _patterns(n_up)
            for s_down in _patterns(n_down)
        ]
        self.index_of: dict[int, int] = {s: idx for idx, s in enumerate(self.state_at)}
        self.dim: int = len(self.state_at)

    def __len__(self) -> int:
        return self.dim
