# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""几何与索引（约定 C3/C4/C5）。

边记号 (x, y, mu)，mu in {'h','v'}。
顶点 v=(x,y) 的四条边（C4，规格顺序）：(x,y,h),(x-1,y,h),(x,y,v),(x,y-1,v)。
面   p=(x,y) 的四条边（C5，规格顺序）：(x,y,h),(x,y,v),(x+1,y,v),(x,y+1,h)。
PBC 下坐标按模 L 取；OBC 下缺失边直接剔除、只统计完整面。
"""
from __future__ import annotations

_MUTANTS = ("vertex_h_shift", "vertex_v_shift", "plaquette_as_vertex")


def _check_mutate(mutate):
    if mutate is not None and mutate not in _MUTANTS:
        raise ValueError(f"unknown mutate {mutate!r}; allowed: {_MUTANTS}")


def edges(Lx: int, Ly: int, pbc: bool) -> list[tuple[int, int, str]]:
    """规范边序列：列表位置 = 比特位（C3）。"""
    if Lx < 1 or Ly < 1:
        raise ValueError("Lx, Ly must be >= 1")
    out: list[tuple[int, int, str]] = []
    hx = Lx if pbc else Lx - 1          # H(x,y) 存在条件
    vy = Ly if pbc else Ly - 1          # V(x,y) 存在条件
    for y in range(Ly):
        for x in range(hx):
            out.append((x, y, "h"))
    for y in range(vy):
        for x in range(Lx):
            out.append((x, y, "v"))
    return out


def edge_bits(Lx: int, Ly: int, pbc: bool) -> dict[tuple[int, int, str], int]:
    """边 -> 比特位。"""
    return {e: i for i, e in enumerate(edges(Lx, Ly, pbc))}


def _mod(a: int, L: int, pbc: bool) -> int | None:
    """OBC 越界返回 None；PBC 模 L。"""
    if pbc:
        return a % L
    return a if 0 <= a < L else None


def vertex_edges(Lx: int, Ly: int, pbc: bool, x: int, y: int,
                 *, mutate: str | None = None) -> list[int]:
    """顶点 (x,y) 的边比特位（存在者；C4 顺序）。"""
    _check_mutate(mutate)
    bits = edge_bits(Lx, Ly, pbc)
    req = [
        (x, y, "h"),
        ((x + 1) % Lx, y, "h") if mutate == "vertex_h_shift" else ((x - 1) % Lx if pbc else x - 1, y, "h"),
        (x, y, "v"),
        (x, (y + 1) % Ly, "v") if mutate == "vertex_v_shift" else (x, (y - 1) % Ly if pbc else y - 1, "v"),
    ]
    out = []
    for e in req:
        key = (e[0], e[1], e[2])
        if key in bits:                # PBC 模运算后必然存在；OBC 越界的自然不在 bits 里
            out.append(bits[key])
    return out


def plaquette_edges(Lx: int, Ly: int, pbc: bool, x: int, y: int,
                    *, mutate: str | None = None) -> list[int] | None:
    """面 (x,y) 的边比特位（C5 顺序）；OBC 不完整面返回 None。"""
    _check_mutate(mutate)
    if mutate == "plaquette_as_vertex":
        return vertex_edges(Lx, Ly, pbc, x, y)
    bits = edge_bits(Lx, Ly, pbc)
    if pbc:
        req = [(x % Lx, y % Ly, "h"), (x % Lx, y % Ly, "v"),
               ((x + 1) % Lx, y % Ly, "v"), (x % Lx, (y + 1) % Ly, "h")]
        return [bits[e] for e in req]
    if not (0 <= x < Lx - 1 and 0 <= y < Ly - 1):
        return None
    return [bits[(x, y, "h")], bits[(x, y, "v")], bits[(x + 1, y, "v")], bits[(x, y + 1, "h")]]


def plaquettes(Lx: int, Ly: int, pbc: bool) -> list[tuple[int, int]]:
    """完整面列表。"""
    if pbc:
        return [(x, y) for y in range(Ly) for x in range(Lx)]
    return [(x, y) for y in range(Ly - 1) for x in range(Lx - 1)]


def w_loop_masks(Lx: int, Ly: int, *, mutate: str | None = None) -> dict[str, int]:
    """W_x / W_y 的 XOR 掩码（C9，仅 PBC 有意义）。

    W_x = prod sigma^z，作用在列 x=0 的全部竖边 V(0,y)；
    W_y = prod sigma^z，作用在行 y=0 的全部横边 H(x,0)。
    突变 'w_open_string'：W_x 少最后一条边（开弦）——与端点处的 A_v 反对易，
    必被精确交换子校检捕获（整行/整列互换则仍是合法 Wilson 圈，不可检测）。
    """
    if mutate is not None and mutate not in _MUTANTS + ("w_open_string",):
        raise ValueError(f"unknown mutate {mutate!r}")
    bits = edge_bits(Lx, Ly, True)
    wx = 0
    ys = range(Ly - 1) if mutate == "w_open_string" else range(Ly)
    for y in ys:
        wx |= 1 << bits[(0, y, "v")]
    wy = 0
    for x in range(Lx):
        wy |= 1 << bits[(x, 0, "h")]
    return {"Wx": wx, "Wy": wy}


def counts(Lx: int, Ly: int, pbc: bool) -> tuple[int, int, int]:
    """(N_edges, N_vertices, N_faces)。"""
    return len(edges(Lx, Ly, pbc)), Lx * Ly, len(plaquettes(Lx, Ly, pbc))
