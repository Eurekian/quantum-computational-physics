# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""五个标准态（核心实验 4）与随机态，整数基输出（L2 约定：b_j=1=↑，格点 j=比特 j）。

qubit 记号 ↔ 自旋方向（conventions 疑义 vi 锁定）：qubit-1 = b=1 = ↑。
"""
from __future__ import annotations

import numpy as np

from .basis import _check_N

__all__ = ["make_state", "random_state"]

_NAMES = ("ghz", "w", "neel", "dimer", "random")


def random_state(N: int, seed: int) -> np.ndarray:
    """复高斯随机归一化态（N3 锁定：standard_normal+1j*standard_normal）。"""
    _check_N(N, 2, 20, "N")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed 必须为 int，得到 {seed!r}")
    rng = np.random.default_rng(int(seed))
    psi = rng.standard_normal(2**N) + 1j * rng.standard_normal(2**N)
    return psi / np.linalg.norm(psi)


def make_state(name: str, N: int, *, seed: int | None = None) -> np.ndarray:
    """按名称构造态矢（整数基，归一化）。

    ghz   (|0..0>+|1..1>)/√2          w     Σ_j |0..1_j..0>/√N
    neel  |↑↓↑↓...>（格点0=↑）        dimer ∏_m (|↑↓>-|↓↑>)/√2 于 (2m,2m+1)
    random 复高斯（需 seed）
    """
    if name not in _NAMES:
        raise ValueError(f"name 必须属于 {_NAMES}，得到 {name!r}")
    _check_N(N, 2, 20, "N")
    if name == "random":
        if seed is None:
            raise ValueError("random 态需要 seed")
        return random_state(N, seed)

    psi = np.zeros(2**N, dtype=np.complex128)
    if name == "ghz":
        psi[0] = 1.0
        psi[2**N - 1] = 1.0
    elif name == "w":
        for j in range(N):
            psi[1 << j] = 1.0
    elif name == "neel":
        s = sum(1 << j for j in range(0, N, 2))       # 偶数格点 ↑
        psi[s] = 1.0
    elif name == "dimer":
        if N % 2 != 0:
            raise ValueError("dimer 需要偶数 N")
        psi[0] = 1.0                                    # 从全 ↑↓↑↓... 开始逐键作用
        for m in range(N // 2):
            nxt = np.zeros_like(psi)
            a, b = 2 * m, 2 * m + 1
            for s in np.nonzero(psi)[0]:
                ba, bb = (int(s) >> a) & 1, (int(s) >> b) & 1
                # (|↑↓> - |↓↑>)/√2 ⊗ 其余
                for (x, y, c) in ((1, 0, 1.0), (0, 1, -1.0)):
                    t = int(s)
                    t = (t | (1 << a)) if x else (t & ~(1 << a))
                    t = (t | (1 << b)) if y else (t & ~(1 << b))
                    nxt[t] += psi[s] * c / np.sqrt(2)
            psi = nxt
    return psi / np.linalg.norm(psi)
