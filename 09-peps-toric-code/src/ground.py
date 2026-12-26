# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""闭圈构型的 GF(2) 构造、同调扇区、基态子空间与 W 算符对角化（规格 3.1(b)/3.2）。

- 圈空间 = 顶点-边关联矩阵在 GF(2) 下的零空间（每个顶点一个约束，约束总和为 0，
  故维数 = N - N_v + 1，即式(5)；连通图对 OBC/PBC 均成立）。
- 同调 (h_x, h_y)：闭圈与两条非收缩切线的相交宇称（仅 PBC 有意义）。
  h_x 用竖直切线（跨 H(0,y) 全列），h_y 用水平切线（跨 V(x,0) 全行）。
- |S_ab> = 同调扇区 (a,b) 内全体闭圈的等权叠加；
  W_x/W_y（sigma^z 串，X 基底下的 XOR 置换）把扇区 (a,b) 映到 (a, b^1) / (a^1, b)，
  其共同本征态 |G_{pq}> = (1/2) sum_{a,b} (-1)^{beta b + alpha a} |S_ab>，
  本征值 p=(-1)^alpha (W_y), q=(-1)^beta (W_x)。四态等权和 Phi = |S_00>。
"""
from __future__ import annotations

import numpy as np

from . import lattice, ops

_MUTANTS = ("independent_constraints", "use_row_for_hx")


def _check_mutate(mutate):
    if mutate is not None and mutate not in _MUTANTS:
        raise ValueError(f"unknown mutate {mutate!r}; allowed: {_MUTANTS}")


def cycle_masks(Lx: int, Ly: int, pbc: bool, *, mutate: str | None = None) -> list[int]:
    """圈空间（关联矩阵的右核）的一组基，维数 = N - N_v + 1（式(5)）。

    做法：对行位掩码做 GF(2) 高斯消元得行简化梯形（RREF）；
    每个自由列 f 给出一个核向量：bit f 置 1，各主元列 p 置 RREF 行 p 在 f 处的值。
    （注意区分：行消元中"消成零的行"给的是约束间的关系 = 左零空间，不是圈空间。）
    """
    _check_mutate(mutate)
    n = len(lattice.edges(Lx, Ly, pbc))
    rows = []
    for y in range(Ly):
        for x in range(Lx):
            r = 0
            for b in lattice.vertex_edges(Lx, Ly, pbc, x, y):
                r |= 1 << b
            if r:
                rows.append(r)

    pivots: list[tuple[int, int]] = []          # (主元位, 向量)，按主元降序
    for v in rows:
        for piv, bv in pivots:
            if (v >> piv) & 1:
                v ^= bv
        if v:
            pivots.append((v.bit_length() - 1, v))
            pivots.sort(key=lambda t: -t[0])
    changed = True                              # 化为 RREF：主元列在其他行中清零
    while changed:
        changed = False
        for i, (pi, vi) in enumerate(pivots):
            for j, (pj, vj) in enumerate(pivots):
                if i != j and (vj >> pi) & 1:
                    pivots[j] = (pj, vj ^ vi)
                    changed = True

    pivot_bits = {p for p, _ in pivots}
    free = [b for b in range(n) if b not in pivot_bits]
    nullspace = []
    for f in free:
        v = 1 << f
        for piv, rv in pivots:
            if (rv >> f) & 1:
                v |= 1 << piv
        nullspace.append(v)
    if mutate == "independent_constraints" and nullspace:
        nullspace = nullspace[:-1]              # 模拟“N_v 个约束全独立”的误数
    return nullspace


def cycle_space_dim(Lx: int, Ly: int, pbc: bool) -> int:
    return len(cycle_masks(Lx, Ly, pbc))


def all_cycle_masks(Lx: int, Ly: int, pbc: bool, *,
                    mutate: str | None = None) -> list[int]:
    """圈空间全部构型（2^dim 个 bitmask）。"""
    basis = cycle_masks(Lx, Ly, pbc, mutate=mutate)
    out = [0]
    for b in basis:
        out += [m ^ b for m in out]
    return out


def _cut_masks(Lx: int, Ly: int, *, mutate: str | None = None) -> tuple[int, int]:
    """(cutH, cutV)：分别用于读 h_x / h_y 的切线边集掩码。"""
    bits = lattice.edge_bits(Lx, Ly, True)
    cutH = 0
    for y in range(Ly):                  # 竖直切线跨 H(0,y)
        cutH |= 1 << bits[(0, y, "h")]
    cutV = 0
    for x in range(Lx):                  # 水平切线跨 V(x,0)
        cutV |= 1 << bits[(x, 0, "v")]
    if mutate == "use_row_for_hx":
        return cutV, cutH                # 互换：错误的扇区标记
    return cutH, cutV


def homology(mask: int, Lx: int, Ly: int, *, mutate: str | None = None) -> tuple[int, int]:
    """闭圈 mask 的缠绕宇称 (h_x, h_y)。"""
    _check_mutate(mutate)
    cutH, cutV = _cut_masks(Lx, Ly, mutate=mutate)
    hx = bin(mask & cutH).count("1") % 2
    hy = bin(mask & cutV).count("1") % 2
    return hx, hy


def sector_states(Lx: int, Ly: int, *, mutate: str | None = None
                  ) -> dict[tuple[int, int], np.ndarray]:
    """四个同调扇区的等权叠加态 |S_ab>（PBC，稠密 2^N 向量）。"""
    _check_mutate(mutate)
    n = len(lattice.edges(Lx, Ly, True))
    groups: dict[tuple[int, int], list[int]] = {}
    for m in all_cycle_masks(Lx, Ly, True):
        groups.setdefault(homology(m, Lx, Ly, mutate=mutate), []).append(m)
    out: dict[tuple[int, int], np.ndarray] = {}
    for key, members in groups.items():
        psi = np.zeros(1 << n)
        amp = 1.0 / np.sqrt(len(members))
        for m in members:
            psi[m] = amp
        out[key] = psi
    return out


def ground_states_W(Lx: int, Ly: int, *, mutate: str | None = None
                    ) -> tuple[dict[tuple[int, int], np.ndarray], dict]:
    """在基态子空间内同时对角化 W_x, W_y。

    返回 (|G_{(lx,ly)}> 字典（键为 (W_y 本征值, W_x 本征值)，均为 ±1）， 校检信息)。
    键序约定：键 = (p, q) 时 p=<W_y>, q=<W_x>；下文与规格 (⟨W_x⟩,⟨W_y⟩) 报告对齐时
    统一在报告层换算（在后处理层换算）。
    """
    _check_mutate(mutate)
    S = sector_states(Lx, Ly, mutate=mutate)
    keys = sorted(S.keys())
    G: dict[tuple[int, int], np.ndarray] = {}
    info = {"sector_sizes": {k: int(np.sum(S[k] != 0)) for k in keys},
            "eig_residual": {}}
    for p in (+1, -1):          # <W_y> = (-1)^alpha
        for q in (+1, -1):      # <W_x> = (-1)^beta
            alpha = 0 if p == +1 else 1
            beta = 0 if q == +1 else 1
            psi = np.zeros_like(S[(0, 0)])
            for (a, b) in keys:
                psi += ((-1) ** (beta * b + alpha * a)) * S[(a, b)]
            psi *= 0.5
            G[(p, q)] = psi
    w = lattice.w_loop_masks(Lx, Ly)
    base = np.arange(S[(0, 0)].size, dtype=np.int64)
    for (p, q), psi in G.items():
        Wx_psi = psi[base ^ np.int64(w["Wx"])]
        Wy_psi = psi[base ^ np.int64(w["Wy"])]
        info["eig_residual"][(p, q)] = (
            float(np.max(np.abs(Wx_psi - q * psi))),
            float(np.max(np.abs(Wy_psi - p * psi))),
        )
    return G, info


def phi_four(G: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    """式(9)：四态等权叠加 Phi = (1/2) sum |G_{pq}>。"""
    return 0.5 * sum(G.values())


def bad_sigma_x_marked_states(Lx: int, Ly: int) -> tuple[dict, dict]:
    """错误标记构造（规格 3.2(b) 的警告与负向测试）。

    用 ∏σx 沿原格上两条非收缩圈（列 x=0 竖边集、行 y=0 横边集）的比特奇偶性
    把闭圈构型分成 4 类，每类等权叠加得"类态"；再做带符号的叠加得"符号态"
    （模仿 3.2(b) 的 W 对角化流程）。这些态都不是 B_p 的本征态。
    返回 (类态 C[(a,b)], 符号态 S[(alpha,beta)])。
    """
    bits = lattice.edge_bits(Lx, Ly, True)
    colv = 0
    for y in range(Ly):
        colv |= 1 << bits[(0, y, "v")]
    rowh = 0
    for x in range(Lx):
        rowh |= 1 << bits[(x, 0, "h")]
    n = len(lattice.edges(Lx, Ly, True))
    classes: dict[tuple[int, int], list[int]] = {}
    for m in all_cycle_masks(Lx, Ly, True):
        a = bin(m & colv).count("1") % 2
        b = bin(m & rowh).count("1") % 2
        classes.setdefault((a, b), []).append(m)
    C: dict[tuple[int, int], np.ndarray] = {}
    for k, members in classes.items():
        psi = np.zeros(1 << n)
        amp = 1.0 / np.sqrt(len(members))
        for m in members:
            psi[m] = amp
        C[k] = psi
    S: dict[tuple[int, int], np.ndarray] = {}
    for alpha in (0, 1):
        for beta in (0, 1):
            S[(alpha, beta)] = 0.5 * sum(
                ((-1) ** (alpha * a + beta * b)) * C[(a, b)] for (a, b) in sorted(C))
    return C, S


def enum_ground_state(Lx: int, Ly: int, pbc: bool,
                      *, mutate: str | None = None) -> np.ndarray:
    """按式(2)直接枚举闭圈的等权叠加（独立于 PEPS 的对照实现，用于校检2）。"""
    _check_mutate(mutate)
    n = len(lattice.edges(Lx, Ly, pbc))
    masks = all_cycle_masks(Lx, Ly, pbc, mutate=mutate)
    psi = np.zeros(1 << n)
    amp = 1.0 / np.sqrt(len(masks))
    for m in masks:
        psi[m] = amp
    return psi
