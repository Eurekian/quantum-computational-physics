# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""FSM 路径枚举与计数（校检 3、拓展实验 1）。

两条互相独立的方法（互补性）：
- enumerate_paths: DFS 展开从 start 到 end、恰经 N 个格点的路径，给出算符串；
- count_paths_transfer: 转移矩阵幂 (A^N)_{start,end}，A 为 0/1 邻接阵。

路径数必须恰等于哈密顿量的项数（基准实验校检3）：
J2=0 -> 3(N-1)；J2!=0 -> 3(N-1) + 3(N-2)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mpo import MPO

__all__ = ["Path", "enumerate_paths", "count_paths_transfer", "term_strings"]


@dataclass(frozen=True)
class Path:
    """一条合法路径：状态序列（长 N+1）、每格点的算符与系数。"""
    states: tuple          # (a_0=start, a_1, ..., a_N=end)
    ops: tuple             # 每格点放的局域算符名，长 N
    coeffs: tuple          # 每条边的系数，长 N

    @property
    def total_coeff(self) -> complex:
        c = 1.0 + 0.0j
        for x in self.coeffs:
            c *= x
        return c

    def term_string(self) -> str:
        """非单位算符的项描述，如 'Sx@0 Sx@1'。"""
        parts = [f"{op}@{j}" for j, op in enumerate(self.ops) if op != "I"]
        return " ".join(parts) if parts else "identity"


def _site_edges(mpo: MPO, j: int):
    """格点 j 的可用边：体内边 + 该格点的专属边（PBC 携带态）。"""
    extra = mpo.extra_edges.get(j, [])
    return list(mpo.edges) + list(extra)


def enumerate_paths(mpo: MPO) -> list:
    """DFS 枚举所有从 start(0) 出发、经 N 个格点、到达 end(D-1) 的路径。

    只走 coeff != 0 的边（零系数边不产生哈密顿量项）。
    """
    N = mpo.N
    edge_map = []                     # edge_map[j]: {(a_from): [(edge, a_to), ...]}
    for j in range(N):
        m = {}
        for e in _site_edges(mpo, j):
            if e.coeff == 0:
                continue
            m.setdefault(e.a_from, []).append(e)
        edge_map.append(m)

    out = []
    stack = [(0, 0, (), ())]          # (site, state, ops, coeffs)
    while stack:
        j, a, ops, coeffs = stack.pop()
        if j == N:
            if a == mpo.D - 1:
                out.append(Path(states=(), ops=ops, coeffs=coeffs))
            continue
        for e in edge_map[j].get(a, ()):
            stack.append((j + 1, e.a_to, ops + (e.op,), coeffs + (e.coeff,)))
    return out


def count_paths_transfer(mpo: MPO) -> int:
    """转移矩阵法路径计数：行向量 × 逐格点 0/1 邻接阵连乘（与 DFS 无共享逻辑）。"""
    N, D = mpo.N, mpo.D
    T = np.zeros(D, dtype=np.int64)
    T[0] = 1
    for j in range(N):
        A = np.zeros((D, D), dtype=np.int64)
        for e in _site_edges(mpo, j):
            if e.coeff != 0:
                A[e.a_from, e.a_to] += 1
        T = T @ A
    return int(T[D - 1])


def term_strings(mpo: MPO) -> list:
    """每条路径对应的哈密顿量项描述（校检3 的逐项对照）。"""
    return [p.term_string() for p in enumerate_paths(mpo)]
