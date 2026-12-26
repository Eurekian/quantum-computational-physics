# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""费米子产生/湮灭算符（含 Jordan-Wigner 符号）与批量跳跃。

Jordan–Wigner 符号约定：
    c†_{j,sigma}|m> = (-1)^{popcount(m & (2^j - 1))} |m + 2^j>
    符号 = 把格点 0..j-1 上的电子"从小到大数出来"的奇偶性。
    多算符连用时右侧先作用（先湮灭后产生）。

由于 H 分别守恒 N_up 与 N_down，且本项目的局域算符串只作用在
单一自旋种类上，逐种类使用上述符号即可：跨自旋的常相位 (-1)^{N_other}
在固定块内是全局常数，对厄米性/谱函数均无影响（见说明文档）。
"""

import numpy as np

try:  # 兼容包导入与直接导入两种方式
    from .basis import popcount_table
except ImportError:  # pragma: no cover
    from basis import popcount_table

# 模块级 popcount 表缓存（按位数）
_POPCOUNT_CACHE: dict = {}


def _popcount(values):
    """向量化 popcount：优先用查找表（教学路径），接受标量或数组。"""
    arr = np.asarray(values, dtype=np.int64)
    num_bits = int(max(arr.max(), 1)).bit_length() if arr.size else 1
    # 找到覆盖最大值的表（表长 2^b），不足则扩位数
    b = 1
    while (1 << b) <= int(arr.max(initial=0)):
        b += 1
    b = max(b, 1)
    if b not in _POPCOUNT_CACHE:
        _POPCOUNT_CACHE[b] = popcount_table(b)
    return _POPCOUNT_CACHE[b][arr]


def fermion_sign(mask: int, site: int) -> int:
    """Jordan-Wigner 符号 (-1)^{popcount(mask & (2^site - 1))}，返回 +1/-1。"""
    parity = bin(mask & ((1 << site) - 1)).count("1") & 1
    return -1 if parity else 1


def apply_creation(mask: int, site: int):
    """c†_site 作用在单自旋种类 mask 上：返回 (新 mask, 符号)；已占据返回 None。"""
    if mask & (1 << site):
        return None
    return mask | (1 << site), fermion_sign(mask, site)


def apply_annihilation(mask: int, site: int):
    """c_site 作用在单自旋种类 mask 上：返回 (新 mask, 符号)；已空返回 None。"""
    if not (mask & (1 << site)):
        return None
    # 弦只数格点 < site 的电子（(1<<site)-1 不含 site 本身，湮灭/产生通用）
    return mask & ~(1 << site), fermion_sign(mask, site)


def batch_hop(mask_array: np.ndarray, site_from: int, site_to: int):
    """向量化跳跃 c†_{to} c_{from}：对整块某自旋种类的 mask 数组一次性生成三元组。

    参数
    ----
    mask_array : 升序排列的该自旋种类全部 mask（即 FermionBasis.states_up/down）
    site_from / site_to : 湮灭/产生格点（自动含 mod-N 边界键的 Jordan-Wigner 符号）

    返回
    ----
    (src_idx, dst_idx, signs) ：均为数组；src/dst 是 mask_array 中的位置指标，
    signs = 先湮灭后产生的两个符号之积。
    """
    mask_array = np.asarray(mask_array, dtype=np.int64)
    if mask_array.size > 1 and not np.all(np.diff(mask_array) > 0):
        raise ValueError("batch_hop 要求 mask_array 严格升序（即块内基矢表）")
    occupied = ((mask_array >> site_from) & 1).astype(bool)
    empty = ((mask_array >> site_to) & 1).astype(bool)
    sel = np.nonzero(occupied & ~empty)[0]  # 泡利原理：from 占据且 to 为空

    m = mask_array[sel]
    # 右侧先作用：先 c_{site_from}，再 c†_{site_to}
    sign1 = _popcount(m & ((1 << site_from) - 1)) & 1          # 湮灭符号
    m2 = m & ~np.int64(1 << site_to) & ~np.int64(1 << site_from)  # 先清掉 from
    sign2 = _popcount(m2 & ((1 << site_to) - 1)) & 1           # 产生符号
    signs = np.where((sign1 ^ sign2).astype(bool), -1.0, 1.0)

    new_mask = m2 | np.int64(1 << site_to)
    # 新 mask 仍在同一（粒子数固定）集合内，用 searchsorted 定位
    dst_idx = np.searchsorted(mask_array, new_mask)
    return sel, dst_idx, signs
