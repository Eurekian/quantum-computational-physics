# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""拓展实验 1：编织相位。z 粒子（顶点，σz 开弦端点）绕 x 粒子（面，σx 对偶开弦端点）
转一整圈，波函数获得相位 -1（文献推导的数值验证）。

约定（规格）：A_v = ∏σx（顶点）、B_p = ∏σz（面）。
- z 粒子对：σz 作用于原格边开路径 t'（XOR），端点在顶点，打破 A_v；
- x 粒子对：σx 作用于跨过一串边的对偶路径 t（对角宇称），端点在面，打破 B_p；
- "绕圈" = σz 沿一条包围该面的闭合原格回路 c（可收缩闭圈）作用于态。
代数：S_z(c) 与 S_x(t) 的公共边数为奇（t 恰穿出 c 一次）⇒ 反对易 ⇒ 相位 -1；
不包围（或包围偶数次相交）⇒ +1。相位与回路形状无关（拓扑）。
"""
from __future__ import annotations

import numpy as np

from . import lattice, ops


def sigma_x_dual_string(psi: np.ndarray, crossed_edges, Lx: int, Ly: int) -> np.ndarray:
    """∏σx 作用于被对偶路径穿过的一串边（X 基底下为对角宇称算符）。"""
    bits = lattice.edge_bits(Lx, Ly, True)
    m = 0
    for e in crossed_edges:
        m |= 1 << bits[e]
    return ops.apply_parity(psi, m)


def plaquette_loop_edges(Lx: int, Ly: int, px: int, py: int) -> list[tuple[int, int, str]]:
    """围绕面 (px,py) 的闭合原格回路（该面的四条边）。"""
    bits = lattice.edge_bits(Lx, Ly, True)
    rev = {v: k for k, v in bits.items()}
    return [rev[b] for b in lattice.plaquette_edges(Lx, Ly, True, px, py)]


def rectangle_loop_edges(Lx, Ly, x0, y0, w, h):
    """围绕 (x0,y0) 起、宽 w 高 h 的矩形闭合回路（原格边）。"""
    edges = []
    for dx in range(w):
        edges.append(((x0 + dx) % Lx, y0 % Ly, "h"))
    for dy in range(h):
        edges.append(((x0 + w) % Lx, (y0 + dy) % Ly, "v"))
    for dx in range(w):
        edges.append(((x0 + dx) % Lx, (y0 + h) % Ly, "h"))
    for dy in range(h):
        edges.append((x0 % Lx, (y0 + dy) % Ly, "v"))
    seen, out = set(), []
    for e in edges:                       # 环面上的重合边成对抵消（XOR 语义）
        if e in seen:
            seen.discard(e)
        else:
            seen.add(e)
    return sorted(seen)


def braid_phase(psi0: np.ndarray, loop_edges, x_crossed_edges, z_path, Lx: int, Ly: int,
                ) -> dict:
    """构造 |psi_i> = S_z(q) S_x(t) |G>，|psi_f> = S_z(c) |psi_i>，报告相对相位。"""
    psi_i = sigma_x_dual_string(psi0, x_crossed_edges, Lx, Ly)
    psi_i = ops.apply_xor(psi_i, ops_mask(z_path, Lx, Ly))
    psi_f = ops.apply_xor(psi_i, ops_mask(loop_edges, Lx, Ly))
    ip = complex(np.dot(psi_i.astype(np.complex128), psi_f.astype(np.complex128)))
    phase = ip / abs(ip)
    return {"inner_product": ip, "phase": phase,
            "is_minus_one": abs(phase + 1.0) < 1e-12,
            "is_plus_one": abs(phase - 1.0) < 1e-12}


def ops_mask(edges_list, Lx, Ly):
    bits = lattice.edge_bits(Lx, Ly, True)
    m = 0
    for e in edges_list:
        m |= 1 << bits[e]
    return m


def braid_experiment(Lx: int = 3, Ly: int = 3, *, mutate: str | None = None) -> dict:
    """完整编织实验：x 粒子对面 (1,1)-(0,1)（对偶路径穿 V(1,1) 一条边），
    z 粒子对在远处（弦 H(0,0)）；绕圈回路分别取 (a) 面(1,1)边界（包围，奇数相交）
    (b) 面(2,2)边界（不包围）(c) 2x1 矩形回路（包围，形状不同）。
    期望相位：-1 / +1 / -1。"""
    if mutate is not None and mutate != "wrong_loop":
        raise ValueError(f"unknown mutate {mutate!r}")
    from . import peps
    psi0 = peps.build_peps_state(Lx, Ly, True)[0]
    x_path = [((1, 1), (0, 1), "V(1,1)")]          # 对偶路径：穿 V(1,1)，连接面 (1,1)-(0,1)
    crossed = [(1, 1, "v")]
    z_path = [(0, 0, "h")]
    loop_enclose_small = plaquette_loop_edges(Lx, Ly, 1, 1)
    loop_not_enclose = plaquette_loop_edges(Lx, Ly, 2, 2)
    loop_enclose_rect = rectangle_loop_edges(Lx, Ly, 1, 0, 2, 2)
    if mutate == "wrong_loop":                      # 用不包围的回路冒充包围（应得 +1 而非 -1）
        loop_enclose_small = loop_not_enclose
    r_small = braid_phase(psi0, loop_enclose_small, crossed, z_path, Lx, Ly)
    r_far = braid_phase(psi0, loop_not_enclose, crossed, z_path, Lx, Ly)
    r_rect = braid_phase(psi0, loop_enclose_rect, crossed, z_path, Lx, Ly)
    # 相交数（代数复核：回路与对偶路径的公共边数）
    def ncross(loop):
        return len(set(loop) & set(crossed))
    return {
        "enclosing_small_loop": {**r_small, "loop": loop_enclose_small,
                                 "crossings_with_x_string": ncross(loop_enclose_small)},
        "not_enclosing_loop": {**r_far, "loop": loop_not_enclose,
                               "crossings_with_x_string": ncross(loop_not_enclose)},
        "enclosing_rect_loop": {**r_rect, "loop": loop_enclose_rect,
                                "crossings_with_x_string": ncross(loop_enclose_rect)},
    }
