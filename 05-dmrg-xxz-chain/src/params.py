# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""模型参数数据类：N、J1、J2、delta、pbc 的统一载体（不可变、可校验、可盖章）。

约定（standard conventions）：J1>0；N 为格点数；delta 为 XXZ 各向异性；
pbc=False 开边界（OBC）、True 周期边界（PBC）。validate/stamp 均为确定性操作。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _is_real_number(x) -> bool:
    """判断 x 是否为实数标量（int/float/numpy 实数类型；排除 bool）。"""
    return (
        isinstance(x, (int, float, np.integer, np.floating))
        and not isinstance(x, bool)
    )


@dataclass(frozen=True)
class ModelParams:
    """J1-J2 XXZ 链的模型参数（不可变数据类）。

    属性
    ----
    N : int
        链长（格点数），要求 N >= 2。
    J1 : float
        最近邻耦合（能量单位），要求 J1 > 0，默认 1.0。
    J2 : float
        次近邻耦合，默认 0.0。
    delta : float
        XXZ 各向异性参数 Δ，默认 1.0。
    pbc : bool
        边界条件：False=开边界（OBC，默认），True=周期边界（PBC）。

    说明
    ----
    validate() 做类型/取值检查（不合法一律 raise ValueError）；
    stamp() 返回键固定为 {"N","J1","J2","delta","pbc"} 的确定性参数戳字典。
    """

    N: int
    J1: float = 1.0
    J2: float = 0.0
    delta: float = 1.0
    pbc: bool = False

    def validate(self) -> None:
        """校验参数合法性；任何违规 raise ValueError。

        检查项：N 为 int 且 >= 2；J1/J2/delta 为有限实数且 J1 > 0；pbc 为 bool。
        """
        if not isinstance(self.N, (int, np.integer)) or isinstance(self.N, bool):
            raise ValueError(
                f"N 必须为 int，得到 {type(self.N).__name__}: {self.N!r}"
            )
        if self.N < 2:
            raise ValueError(f"N 必须 >= 2，得到 N={self.N}")
        for name in ("J1", "J2", "delta"):
            value = getattr(self, name)
            if not _is_real_number(value):
                raise ValueError(
                    f"{name} 必须为实数，得到 {type(value).__name__}: {value!r}"
                )
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} 必须为有限数，得到 {name}={value!r}")
        if not float(self.J1) > 0.0:
            raise ValueError(f"J1 必须 > 0，得到 J1={self.J1!r}")
        if not isinstance(self.pbc, bool):
            raise ValueError(
                f"pbc 必须为 bool，得到 {type(self.pbc).__name__}: {self.pbc!r}"
            )

    def stamp(self) -> dict:
        """返回确定性参数戳字典，键固定为 {"N","J1","J2","delta","pbc"}。"""
        return {
            "N": int(self.N),
            "J1": float(self.J1),
            "J2": float(self.J2),
            "delta": float(self.delta),
            "pbc": bool(self.pbc),
        }
