# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""纠缠熵（Schmidt 分解 / SVD 路线）与 Kitaev–Preskill 拓扑纠缠熵（规格 3.4）。

S_X 由波函数直接计算：把区域 X 的比特排成矩阵行指标后做 SVD，
S = -sum λ^2 ln λ^2（自然对数，约定 C7）。
KP 组合（式 7）：γ = -S_A - S_B - S_C + S_AB + S_BC + S_AC - S_ABC。
区域划分（约定 C8）：A={H(sx,sy),V(sx,sy)}, B={H(sx+1,sy),V(sx+1,sy)},
C={H(sx,sy+1),V(sx,sy+1)}，默认 (sx,sy)=(0,0)，平移版 shift=(1,1)。
"""
from __future__ import annotations

import numpy as np

from . import lattice

_MUTANTS = ("log2", "gamma_sign", "region_mismatch")


def _check_mutate(mutate):
    if mutate is not None and mutate not in _MUTANTS:
        raise ValueError(f"unknown mutate {mutate!r}; allowed: {_MUTANTS}")


def schmidt(psi: np.ndarray, region_bits: list[int], *,
            mutate: str | None = None) -> tuple[float, np.ndarray]:
    """区域 |rest 二分下的纠缠熵与奇异值。返回 (S, s)。"""
    _check_mutate(mutate if mutate in ("log2",) else None)
    n = int(round(np.log2(psi.size)))
    arr = psi.reshape((2,) * n)                 # 轴 k 对应比特 n-1-k
    region = sorted(set(region_bits))
    rest = [b for b in range(n) if b not in region]
    axes = [n - 1 - b for b in region] + [n - 1 - b for b in rest]
    M = np.ascontiguousarray(arr.transpose(axes)).reshape(1 << len(region), -1)
    s = np.linalg.svd(M, compute_uv=False)
    p = s ** 2
    p = p[p > 1e-300]
    log = np.log2 if mutate == "log2" else np.log
    S = float(-np.sum(p * log(p)))
    return S, s


def kp_regions(Lx: int, Ly: int, shift: tuple[int, int] = (0, 0),
               *, mutate: str | None = None) -> dict[str, list[int]]:
    """KP 三区域（每区域 = 该顶点出发的 2 条边）及各并集的比特位。"""
    _check_mutate(mutate)
    bits = lattice.edge_bits(Lx, Ly, True)
    sx, sy = shift[0] % Lx, shift[1] % Ly
    a = [bits[(sx, sy, "h")], bits[(sx, sy, "v")]]
    b = [bits[((sx + 1) % Lx, sy, "h")], bits[((sx + 1) % Lx, sy, "v")]]
    c = [bits[(sx, (sy + 1) % Ly, "h")], bits[(sx, (sy + 1) % Ly, "v")]]
    if mutate == "region_mismatch":              # 区域不一致：S_AB 的边集少一条边
        b2 = b[:-1]                              # （注：仅平移/旋转错位因对称性不可检测）
    else:
        b2 = b
    return {"A": a, "B": b, "C": c,
            "AB": a + b2, "BC": b + c, "AC": a + c, "ABC": a + b + c}


def kitaev_preskill(psi: np.ndarray, Lx: int, Ly: int, *,
                    shift: tuple[int, int] = (0, 0),
                    mutate: str | None = None) -> dict:
    """七熵与 γ。返回 {"S": {...}, "gamma": ..., "gamma_ref_ln2": ..., "dev": ...}。"""
    _check_mutate(mutate)
    regs = kp_regions(Lx, Ly, shift,
                      mutate=mutate if mutate == "region_mismatch" else None)
    S = {}
    for name, bits in regs.items():
        S[name], _ = schmidt(psi, bits, mutate=mutate if mutate == "log2" else None)
    gamma = (-S["A"] - S["B"] - S["C"] + S["AB"] + S["BC"] + S["AC"] - S["ABC"])
    if mutate == "gamma_sign":
        gamma = -gamma
    return {"S": S, "gamma": float(gamma),
            "dev_from_ln2": float(abs(gamma - np.log(2.0))),
            "shift": shift,
            "region_edge_lists": {k: v for k, v in regs.items()}}


def schmidt_spectrum_flatness(s: np.ndarray) -> float:
    """奇异值谱的平坦度偏差：max|λ_i^2 - 1/rank|（谱应均匀 1/√rank）。"""
    p = s ** 2
    rank = int(np.sum(p > 1e-12))
    if rank == 0:
        return float("inf")
    return float(np.max(np.abs(p[:rank] - 1.0 / rank)))


def subadditivity(psi: np.ndarray, bits_a: list[int], bits_b: list[int]) -> dict:
    """校检6：S_AB <= S_A + S_B（A,B 不相交）。"""
    S_A, _ = schmidt(psi, bits_a)
    S_B, _ = schmidt(psi, bits_b)
    S_AB, _ = schmidt(psi, list(bits_a) + list(bits_b))
    return {"S_A": S_A, "S_B": S_B, "S_AB": S_AB,
            "slack": S_A + S_B - S_AB, "holds": bool(S_AB <= S_A + S_B + 1e-12)}
