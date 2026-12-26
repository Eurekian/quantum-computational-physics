# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立参考实现 2：2^N 暴力枚举闭圈构型 + 同调扇区计数。

与 src 零共享代码：几何自建、逐边提取比特（(b >> i) & 1，不用 popcount 掩码），
闭圈判定 = 每个顶点的 (b_i + b_j + ...) % 2 == 0。3x4 PBC 用分块 uint64 向量化。
"""
from __future__ import annotations

import numpy as np


def geometry(Lx: int, Ly: int, pbc: bool):
    """边列表 [(x,y,dir),...]（自建顺序）+ 每顶点边序号 + 切线边序号。"""
    edges = []
    for y in range(Ly):
        for x in range(Lx):
            if pbc or x < Lx - 1:
                edges.append((x, y, "h"))
    for y in range(Ly):
        for x in range(Lx):
            if pbc or y < Ly - 1:
                edges.append((x, y, "v"))
    eid = {e: i for i, e in enumerate(edges)}
    v2e = []
    for y in range(Ly):
        for x in range(Lx):
            lst = []
            for (ex, ey, d) in [(x, y, "h"), ((x - 1) % Lx if pbc else x - 1, y, "h"),
                                (x, y, "v"), (x, (y - 1) % Ly if pbc else y - 1, "v")]:
                if (ex, ey, d) in eid:
                    lst.append(eid[(ex, ey, d)])
            v2e.append(lst)
    cut_hx = [eid[(0, y, "h")] for y in range(Ly)] if pbc else None   # 读 h_x 的竖直切线
    cut_hy = [eid[(x, 0, "v")] for x in range(Lx)] if pbc else None   # 读 h_y 的水平切线
    return edges, v2e, cut_hx, cut_hy


def _closed_mask_block(block: np.ndarray, v2e) -> np.ndarray:
    """块内每个整数是否为闭圈构型。"""
    closed = np.ones(block.shape, dtype=bool)
    for lst in v2e:
        par = np.zeros(block.shape, dtype=np.uint64)
        for e in lst:
            par ^= (block >> np.uint64(e)) & np.uint64(1)
        closed &= par == 0
    return closed


def _homology_block(block: np.ndarray, cut_hx, cut_hy):
    hx = np.zeros(block.shape, dtype=np.uint64)
    for e in cut_hx:
        hx ^= (block >> np.uint64(e)) & np.uint64(1)
    hy = np.zeros(block.shape, dtype=np.uint64)
    for e in cut_hy:
        hy ^= (block >> np.uint64(e)) & np.uint64(1)
    return hx, hy


def count_and_sectors(Lx: int, Ly: int, pbc: bool, *, want_sectors: bool = True) -> dict:
    """全枚举：闭圈总数、（PBC 时）各同调扇区大小与非空扇区数。"""
    edges, v2e, cut_hx, cut_hy = geometry(Lx, Ly, pbc)
    n = len(edges)
    total = 2 ** n
    chunk = 1 << 22
    n_closed = 0
    sectors: dict[tuple[int, int], int] = {}
    for start in range(0, total, chunk):
        block = np.arange(start, min(start + chunk, total), dtype=np.uint64)
        closed = _closed_mask_block(block, v2e)
        n_closed += int(np.sum(closed))
        if pbc and want_sectors:
            hx, hy = _homology_block(block, cut_hx, cut_hy)
            for a in (0, 1):
                for b in (0, 1):
                    m = closed & (hx == a) & (hy == b)
                    c = int(np.sum(m))
                    if c:
                        sectors[(a, b)] = sectors.get((a, b), 0) + c
    out = {"N": n, "closed": n_closed, "sectors": sectors,
           "n_sectors": len(sectors)}
    return out


if __name__ == "__main__":
    for (Lx, Ly, pbc) in [(3, 3, True), (3, 3, False), (3, 4, True), (3, 4, False),
                          (2, 2, False), (2, 2, True)]:
        print((Lx, Ly, pbc), count_and_sectors(Lx, Ly, pbc))
