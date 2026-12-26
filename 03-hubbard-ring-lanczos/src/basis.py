# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""分块基矢：固定 (N_up, N_down) 的费米子基与 O(1) 查找表。

比特编码约定：
    * 每个自旋种类用一个 N 位整数 mask 表示占据，bit j = 格点 j（低位是格点 0）；
    * 全态整数 s = up_mask | (down_mask << N)，↑ 占低 N 位、↓ 占高 N 位；
    * 块内指标 block_index = up_index[up_mask] * dim_down + down_index[down_mask]，
      up_index / down_index 是长 2^N 的 int 数组（非法 mask 记 -1），查询 O(1)。
    * up_mask、down_mask 均按数值升序枚举 ⇒ e0 = 块内第一个基矢（字典序最小）。
"""

from itertools import combinations

import numpy as np

try:  # 允许 "from src.basis import ..." 与 "import basis" 两种导入方式
    from .config import HubbardParameters
except ImportError:  # pragma: no cover
    from config import HubbardParameters


def popcount_table(num_bits: int) -> np.ndarray:
    """预计算 2^num_bits 个整数的 popcount（二进制 1 的个数）。

    递推 table[m] = table[m >> 1] + (m & 1)，一次性建表后被所有符号计算共享。
    """
    size = 1 << num_bits
    table = np.zeros(size, dtype=np.int8)
    for m in range(1, size):
        table[m] = table[m >> 1] + (m & 1)
    return table


def _enumerate_masks(num_sites: int, n_particles: int) -> np.ndarray:
    """升序枚举所有 popcount == n_particles 的 N 位整数。

    itertools.combinations 的字典序与 mask 数值序不一致（例如 {0,1,2,7}=135
    在字典序上先于 {0,1,3,4}=27），因此最后必须按数值排序，保证：
      (a) states_up/down 严格升序（batch_hop 的 searchsorted 依赖此性质）；
      (b) e0 = 块内第一个基矢 = 数值最小的 mask 组合（bit 0..k-1）。
    """
    masks = [
        sum(1 << site for site in combo)
        for combo in combinations(range(num_sites), n_particles)
    ]
    return np.sort(np.asarray(masks, dtype=np.int64))


class FermionBasis:
    """固定 (N_up, N_down) 的分块基矢与 O(1) mask -> 指标查找表。"""

    def __init__(self, num_sites: int, n_up: int, n_down: int):
        if not (0 <= n_up <= num_sites and 0 <= n_down <= num_sites):
            raise ValueError("n_up / n_down 必须在 [0, num_sites] 内")
        self.num_sites = num_sites
        self.n_up = n_up
        self.n_down = n_down
        self.states_up = _enumerate_masks(num_sites, n_up)      # 升序
        self.states_down = _enumerate_masks(num_sites, n_down)  # 升序
        self.dim_up = len(self.states_up)
        self.dim_down = len(self.states_down)
        self.dim = self.dim_up * self.dim_down

        # O(1) 查找表：长 2^N，非法 mask 记 -1（禁止运行期二分查找）
        self.up_index = np.full(1 << num_sites, -1, dtype=np.int64)
        self.up_index[self.states_up] = np.arange(self.dim_up)
        self.down_index = np.full(1 << num_sites, -1, dtype=np.int64)
        self.down_index[self.states_down] = np.arange(self.dim_down)

        # 便捷视图：全态整数（仅供诊断/调试，主路径不用）
        self.full_states = self.states_up[:, None] | (self.states_down[None, :] << num_sites)

    @classmethod
    def from_parameters(cls, params: "HubbardParameters") -> "FermionBasis":
        return cls(params.num_sites, params.n_up, params.n_down)

    def index(self, up_mask: int, down_mask: int) -> int:
        """(up_mask, down_mask) -> 块内指标；非法组合返回 -1。O(1) 查表。"""
        iu = self.up_index[up_mask]
        idn = self.down_index[down_mask]
        if iu < 0 or idn < 0:
            return -1
        return int(iu * self.dim_down + idn)

    def masks(self, idx: int) -> tuple:
        """块内指标 -> (up_mask, down_mask) 反查（除法+取余回到两个子表）。"""
        iu, idn = divmod(int(idx), self.dim_down)
        return int(self.states_up[iu]), int(self.states_down[idn])

    def __repr__(self) -> str:
        return (
            f"FermionBasis(N={self.num_sites}, n_up={self.n_up}, n_down={self.n_down}, "
            f"dim={self.dim})"
        )
