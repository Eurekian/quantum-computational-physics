# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""src.itebd -- iTEBD implementation package for infinite 1D spin chains.

三临界 Ising 模型（式(1)）：
    H = Σ_j [ -(σx_j + σz_j σz_{j+1}) + g(σx_j σz_{j+1} σz_{j+2} + σz_j σz_{j+1} σx_{j+2}) ]
主线参数：g = 0.428, Ds = 6；虚时退火 τ: 0.1 → 0.01 → 0.001。

模块地图：
    model       核心步骤：Pauli、ĥ/h̃ 与 mutant 变体、门 U = e^{-τh}
    tensors     核心步骤：Θ 组装、门作用、安全逆权重、两次 SVD 拆分（四种 scheme）
    itebd       核心步骤：状态、单窗口更新、sweep、τ 退火；energy_per_site 单一实现
    observables 核心步骤：窗口法观测量、纠缠熵、Schmidt 谱；拓展实验 3 转移矩阵法
    ed          校检 6：OBC 有限链 ED 与三点外推（独立对照方法）
"""

from .model import SIGMA_X, SIGMA_Z, local_h, gate
from .tensors import SplitResult, make_theta, apply_gate, inv_weights, split_two_svd
from .itebd import (State, AnnealResult, init_state, update_window, sweep, anneal,
                    window_expectation, energy_per_site)
from .observables import (window_energy, one_point, entropies, schmidt_spectra,
                          observables_all, transfer_matrix_obs)
from .ed import ed_ground_state, ed_energy_density, ed_extrapolate

__all__ = [
    "SIGMA_X", "SIGMA_Z", "local_h", "gate",
    "SplitResult", "make_theta", "apply_gate", "inv_weights", "split_two_svd",
    "State", "AnnealResult", "init_state", "update_window", "sweep", "anneal",
    "window_expectation", "energy_per_site",
    "window_energy", "one_point", "entropies", "schmidt_spectra",
    "observables_all", "transfer_matrix_obs",
    "ed_ground_state", "ed_energy_density", "ed_extrapolate",
]
