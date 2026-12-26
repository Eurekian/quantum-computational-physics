# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""全局配置：Hubbard 参数数据类、随机种子与目录约定。

所有物理参数（N, t, U, eta）一律通过 HubbardParameters 传入，
所有物理参数均经由参数对象注入，禁止在矩阵元中硬编码。
"""

import os
from dataclasses import dataclass

# 固定随机种子：保证 Lanczos 随机起始向量可复现（工程要求）
SEED = 20260928

# 仓库根目录（src 的上一级），结果与图片输出都相对它定位
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIGURES_DIR = os.path.join(REPO_ROOT, "figures")


@dataclass
class HubbardParameters:
    """Hubbard 环的物理参数（N, t, U, eta）。

    N   : 格点数（周期边界，指标按 mod N）
    t   : 跳跃积分（主计算取 1.0）
    U   : 在位相互作用（主计算取 4.0）
    eta : 谱函数展宽（主计算取 0.11）
    n_up / n_down : 基态所在 (N_up, N_down) 块；缺省半满。
    """

    N: int = 8
    t: float = 1.0
    U: float = 4.0
    eta: float = 0.11
    n_up: int = None              # None -> N // 2（半满）
    n_down: int = None             # None -> N // 2（半满）

    def __post_init__(self):
        if self.n_up is None:
            self.n_up = self.N // 2
        if self.n_down is None:
            self.n_down = self.N // 2
        if not (0 <= self.n_up <= self.N and 0 <= self.n_down <= self.N):
            raise ValueError("粒子数块 (n_up, n_down) 超出范围")

    @property
    def half_filling(self) -> bool:
        return self.n_up + self.n_down == self.N

    def block_seed(self, extra: int = 0) -> int:
        """按块参数派生确定性随机种子，保证缓存/复跑一致。"""
        parts = (SEED, self.N, self.n_up, self.n_down,
                 int(round(self.U * 100)), int(round(self.t * 100)), extra)
        return abs(hash(parts)) % (2 ** 32)
