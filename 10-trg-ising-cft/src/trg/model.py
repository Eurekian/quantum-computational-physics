# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""初始张量与模型常数（约定 P1-P3, 见 refs/conventions.md）"""
from __future__ import annotations
import math
import numpy as np

BETA_C = 0.5 * math.log(1.0 + math.sqrt(2.0))   # 0.44068679...

_VALID_MUTANTS = (None, "swap_lr_pattern", "wrong_sign_diag")


def initial_tensor(beta: float, *, mutant: str | None = None) -> np.ndarray:
    """式(2) 的格点张量 T[u,l,d,r]，腿序 (上,左,下,右)，指标 0/1。

    T_{0101}=T_{1010}=e^{-4b}, T_{1111}=T_{0000}=e^{+4b}, 其余 12 个 = 1。

    mutant 仅用于校检自证（tests/test_mutants.py）：
      - 'swap_lr_pattern': 把 e^{-4b} 放到错误的位置（0110/1001），模拟式(2)指标写反；
      - 'wrong_sign_diag': 对角两个 e^{+4b} 与 e^{-4b} 互换，模拟符号错误。
    未知取值一律 raise。
    """
    if mutant not in _VALID_MUTANTS:
        raise ValueError(f"unknown mutant={mutant!r}; valid: {_VALID_MUTANTS}")
    T = np.ones((2, 2, 2, 2), dtype=np.float64)
    epp, emm = math.exp(4.0 * beta), math.exp(-4.0 * beta)
    if mutant == "swap_lr_pattern":
        T[0, 1, 1, 0] = T[1, 0, 0, 1] = emm      # 错：应对应 0101/1010
    elif mutant == "wrong_sign_diag":
        T[1, 1, 1, 1] = emm          # 只破坏一条对角分量（对称版在 L=2 不可检测）
    else:
        T[0, 1, 0, 1] = T[1, 0, 1, 0] = emm
        T[1, 1, 1, 1] = T[0, 0, 0, 0] = epp
    return T
