# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""单格点自旋-1/2 算符（2x2 常量矩阵）。

局部基序约定（standard conventions）：矩阵指标 0 = 自旋向上
（S^z=+1/2），指标 1 = 自旋向下（S^z=-1/2）。每个函数都返回新建的 float64
数组（不共享可变全局状态）。
"""

from __future__ import annotations

import numpy as np


def sz() -> np.ndarray:
    """返回 S^z = diag(1/2, -1/2)，float64 的 2x2 新数组。"""
    return np.array([[0.5, 0.0], [0.0, -0.5]], dtype=np.float64)


def sp() -> np.ndarray:
    """返回升算符 S^+ = [[0,1],[0,0]]，float64 的 2x2 新数组。"""
    return np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)


def sm() -> np.ndarray:
    """返回降算符 S^- = (S^+)^† = [[0,0],[1,0]]，float64 的 2x2 新数组。"""
    return sp().conj().T.copy()
