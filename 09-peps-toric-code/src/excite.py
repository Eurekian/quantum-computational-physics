# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""激发态：z 粒子对与弦的不可观测性（规格 3.3）。

|Ψ_z> = prod_{j in t'} sigma^z_j |G>，t' 为原格边上的开路径。
X 基底下 sigma^z 串 = XOR 置换：把均匀闭圈叠加映射到"端点度数为奇"的陪集。
"""
from __future__ import annotations

import numpy as np

from . import lattice, ops

_MUTANTS = ("face_as_vertex", "path_drop_edge")


def _check_mutate(mutate):
    if mutate is not None and mutate not in _MUTANTS:
        raise ValueError(f"unknown mutate {mutate!r}; allowed: {_MUTANTS}")


def path_mask(path: list[tuple[int, int, str]], Lx: int, Ly: int, pbc: bool) -> int:
    """路径 -> XOR 掩码。"""
    bits = lattice.edge_bits(Lx, Ly, pbc)
    m = 0
    for e in path:
        if e not in bits:
            raise ValueError(f"edge {e} 不存在于该格子")
        m |= 1 << bits[e]
    return m


def apply_sigma_z_string(psi: np.ndarray, path, Lx: int, Ly: int, pbc: bool,
                         *, mutate: str | None = None) -> np.ndarray:
    _check_mutate(mutate)
    if mutate == "path_drop_edge" and len(path) > 2:      # 弦路径写错：漏掉一条中间边
        path = path[:-1]
    return ops.apply_xor(psi, path_mask(path, Lx, Ly, pbc))


def path_endpoints(path, Lx: int, Ly: int, pbc: bool) -> list[tuple[int, int]]:
    """路径端点 = 路径上度数为奇的顶点（应恰 2 个）。"""
    from collections import Counter
    bits = lattice.edge_bits(Lx, Ly, pbc)
    deg = Counter()
    for e in path:
        (x, y, mu) = e
        if mu == "h":
            a = (x, y)
            b = ((x + 1) % Lx if pbc else x + 1, y)
        else:
            a = (x, y)
            b = (x, (y + 1) % Ly if pbc else y + 1)
        deg[a] += 1
        deg[b] += 1
    return sorted(v for v, d in deg.items() if d % 2 == 1)


def excited_analysis(psi0: np.ndarray, path, Lx: int, Ly: int, pbc: bool,
                     *, mutate: str | None = None) -> dict:
    """作用开弦后的完整分析：⟨A_v⟩ 哪些变 −1、⟨B_p⟩ 是否改变、激发能。"""
    _check_mutate(mutate)
    e0 = ops.energy(psi0, Lx, Ly, pbc)
    psi = apply_sigma_z_string(psi0, path, Lx, Ly, pbc, mutate=mutate)
    av0 = ops.expect_Av(psi0, Lx, Ly, pbc)
    bp0 = ops.expect_Bp(psi0, Lx, Ly, pbc)
    av = ops.expect_Av(psi, Lx, Ly, pbc)
    bp = ops.expect_Bp(psi, Lx, Ly, pbc)
    if mutate == "face_as_vertex":      # A_v 作用范围错：把面当顶点（校检4 针对的错误）
        minus_one = sorted(p for p, v in bp.items() if v < 0)
        pattern_src = "B_p(错误地当成顶点)"
    else:
        minus_one = sorted(v for v, val in av.items() if val < 0)
        pattern_src = "A_v"
    return {
        "path": [tuple(e) for e in path],
        "path_length": len(path),
        "endpoints_expected": path_endpoints(path, Lx, Ly, pbc),
        "minus_one_vertices": minus_one,
        "minus_one_source": pattern_src,
        "Av_before": av0, "Av_after": av,
        "Bp_before": bp0, "Bp_after": bp,
        "max_dev_Bp": max(abs(bp[k] - bp0[k]) for k in bp),
        "E0": e0,
        "E": ops.energy(psi, Lx, Ly, pbc),
        "excitation_energy": ops.energy(psi, Lx, Ly, pbc) - e0,
    }
