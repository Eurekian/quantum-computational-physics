# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""自旋算符与 Pauli 矩阵（约定 K1/K3）。

锁定约定：
- 每格局部基 index = b；b=1 <-> 自旋向上 (S^z=+1/2)，b=0 <-> 向下 (S^z=-1/2)。
- 矩阵行 = bra（输出），列 = ket（输入）。
- S^alpha = sigma^alpha / 2。
"""
from __future__ import annotations

import numpy as np

# Pauli 矩阵（行=bra, 列=ket；局部基序 index=b：0=↓, 1=↑）
# 注意 σz, σy 在本基序下的形式与教科书 (↑,↓) 序相反：
#   ⟨↓|σz|↓⟩=-1, ⟨↑|σz|↑⟩=+1；⟨↓|σy|↑⟩=+i, ⟨↑|σy|↓⟩=-i
SX = np.array([[0.0, 1.0], [1.0, 0.0]])
SY = np.array([[0.0, 1.0j], [-1.0j, 0.0]])
SZ = np.array([[-1.0, 0.0], [0.0, 1.0]])
I2 = np.eye(2)


def spin_ops() -> dict[str, np.ndarray]:
    """返回 {'I','Sp','Sm','Sz','Sx','Sy'} 六个 2x2 算符（K3）。

    Sz = diag(-1/2, +1/2)；Sp|↓>=|↑>；Sy = [[0, i/2], [-i/2, 0]]。
    """
    sp = np.array([[0.0, 0.0], [1.0, 0.0]])  # ⟨↑|Sp|↓⟩ = 1
    sm = sp.T.conj()
    return {
        "I": I2.copy(),
        "Sp": sp,
        "Sm": sm,
        "Sz": SZ / 2.0,
        "Sx": SX / 2.0,
        "Sy": SY / 2.0,
    }
