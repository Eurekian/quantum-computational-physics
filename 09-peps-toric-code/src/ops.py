# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""X 基底下的位掩码算符、期望值与精确（GF(2)）交换子判定（约定 C1/C2）。

实现要点：
- A_v = prod sigma^x 是对角算符：本征值 (-1)^{popcount(b & mask_v)}。
- B_p = prod sigma^z 是比特翻转置换：b -> b XOR mask_p。
- 期望值全部直接作用在 2^N 维稠密矢量的整数下标上，不构造矩阵。
"""
from __future__ import annotations

import numpy as np

from . import lattice

_MUTANTS = ("flip_sign", "sign_flip")


def _check_mutate(mutate):
    if mutate is not None and mutate not in _MUTANTS:
        raise ValueError(f"unknown mutate {mutate!r}; allowed: {_MUTANTS}")


def _parity_signs(dim: int, mask: int) -> np.ndarray:
    """(-1)^{popcount(b & mask)}，b = 0..dim-1。"""
    b = np.arange(dim, dtype=np.int64)
    return 1.0 - 2.0 * (np.bitwise_count(b & np.int64(mask)).astype(np.int64) & 1)


def apply_parity(psi: np.ndarray, mask: int) -> np.ndarray:
    """作用对角宇称算符 prod_{j in mask} sigma^x_j。"""
    return _parity_signs(psi.size, mask) * psi


def apply_xor(psi: np.ndarray, mask: int) -> np.ndarray:
    """作用比特翻转算符 prod_{j in mask} sigma^z_j（置换 b -> b^mask）。"""
    idx = np.arange(psi.size, dtype=np.int64) ^ np.int64(mask)
    return psi[idx]


def expect_Av(psi: np.ndarray, Lx: int, Ly: int, pbc: bool,
              *, mutate: str | None = None) -> dict[tuple[int, int], float]:
    """全部 <A_v>。"""
    _check_mutate(mutate)
    out: dict[tuple[int, int], float] = {}
    sgn_cache: dict[int, np.ndarray] = {}
    for x in range(Lx):
        for y in range(Ly):
            bits = lattice.vertex_edges(Lx, Ly, pbc, x, y)
            if not bits:
                continue
            m = 0
            for b in bits:
                m |= 1 << b
            if m not in sgn_cache:
                sgn_cache[m] = _parity_signs(psi.size, m)
            val = float(np.dot(psi * psi, sgn_cache[m]))
            out[(x, y)] = -val if mutate == "flip_sign" else val
    return out


def expect_Bp(psi: np.ndarray, Lx: int, Ly: int, pbc: bool,
              *, mutate: str | None = None) -> dict[tuple[int, int], float]:
    """全部 <B_p>（仅完整面）。"""
    _check_mutate(mutate)
    out: dict[tuple[int, int], float] = {}
    base = np.arange(psi.size, dtype=np.int64)
    for (x, y) in lattice.plaquettes(Lx, Ly, pbc):
        bits = lattice.plaquette_edges(Lx, Ly, pbc, x, y)
        m = 0
        for b in bits:          # type: ignore[union-attr]
            m |= 1 << b
        val = float(np.dot(psi, psi[base ^ np.int64(m)]))
        out[(x, y)] = -val if mutate == "flip_sign" else val
    return out


def energy(psi: np.ndarray, Lx: int, Ly: int, pbc: bool,
           *, mutate: str | None = None) -> float:
    """<H> = -sum_v <A_v> - sum_p <B_p>。"""
    _check_mutate(mutate)
    av = expect_Av(psi, Lx, Ly, pbc)
    bp = expect_Bp(psi, Lx, Ly, pbc)
    e = -sum(av.values()) - sum(bp.values())
    return -e if mutate == "flip_sign" else e


def operator_masks(Lx: int, Ly: int, pbc: bool) -> dict[str, list[int]]:
    """供校检/文档使用的掩码清单：A_v 为宇称掩码，B_p 为翻转掩码。"""
    av, bp = [], []
    for x in range(Lx):
        for y in range(Ly):
            m = 0
            for b in lattice.vertex_edges(Lx, Ly, pbc, x, y):
                m |= 1 << b
            if m:
                av.append(m)
    for (x, y) in lattice.plaquettes(Lx, Ly, pbc):
        m = 0
        for b in lattice.plaquette_edges(Lx, Ly, pbc, x, y):  # type: ignore[union-attr]
            m |= 1 << b
        bp.append(m)
    return {"Av": av, "Bp": bp}


def commute_report(Lx: int, Ly: int, pbc: bool = True,
                   *, mutate: str | None = None) -> dict:
    """[W_x,H]=[W_y,H]=[W_x,W_y]=0 的精确判定（GF(2)，无浮点）。

    翻转(XOR)型 W 与宇称型 A_v 反对易 <=> popcount(W & A_v) 为奇。
    翻转型与翻转型（W 与 B_p、W 与 W）恒对易；另报告支撑是否不相交。
    """
    w = lattice.w_loop_masks(Lx, Ly, mutate=mutate if mutate == "w_open_string" else None)
    if mutate is not None and mutate != "w_open_string":
        raise ValueError(f"unknown mutate {mutate!r}")
    masks = operator_masks(Lx, Ly, pbc)
    rep: dict = {}
    for name in ("Wx", "Wy"):
        rep[f"[{name},A_v]"]= {
            "commute_all": all(bin(w[name] & m).count("1") % 2 == 0 for m in masks["Av"]),
            "popcounts": [bin(w[name] & m).count("1") for m in masks["Av"]],
        }
        rep[f"[{name},B_p]"] = {"commute_all": True, "reason": "both XOR-type (sigma^z strings)"}
    rep["[Wx,Wy]"] = {
        "commute_all": True,
        "reason": "both XOR-type",
        "disjoint_support": bin(w["Wx"] & w["Wy"]).count("1") == 0,
    }
    return rep
