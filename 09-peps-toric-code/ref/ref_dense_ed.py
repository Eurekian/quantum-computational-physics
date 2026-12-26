# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立参考实现 1：Kronecker 直积直接构造 H + Lanczos/稠密对角化。

与 src 零共享代码：几何自建（按顶点对的排序键去重，边序与 src 不同），
算符用逐比特 Kronecker 直积（不用 popcount/bitmask 技巧），X 基底下
sigma^x = diag(1,-1)、sigma^z = 反对易翻转 [[0,1],[1,0]]。
只输出标量不变量（基态能量、简并度），与边序无关，可与 src 对拍。
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def build_geometry(Lx: int, Ly: int, pbc: bool):
    """返回 (vertices, edges, vertex_edge_ids, face_edge_ids)。edges 为顶点对。"""
    verts = [(x, y) for x in range(Lx) for y in range(Ly)]

    def nb(v, dx, dy):
        x, y = v
        x2, y2 = x + dx, y + dy
        if pbc:
            return (x2 % Lx, y2 % Ly)
        return (x2, y2) if (0 <= x2 < Lx and 0 <= y2 < Ly) else None

    # 边 = (源顶点, 方向)：v 的右邻边 (v,'h')、上邻边 (v,'v')。
    # 每个顶点只扫右/上，天然不重复；L=2 环台上同一顶点对的平行边也能正确区分。
    edges: list[tuple] = []
    eseen: dict[tuple, int] = {}
    for v in verts:
        for d, tgt in (("h", nb(v, 1, 0)), ("v", nb(v, 0, 1))):
            if tgt is not None and (v, d) not in eseen:
                eseen[(v, d)] = len(edges)
                edges.append((v, d))
    v2e = {v: [] for v in verts}
    for (src, d), i in eseen.items():
        tgt = nb(src, 1, 0) if d == "h" else nb(src, 0, 1)
        v2e[src].append(i)
        v2e[tgt].append(i)
    # 面绕左下角 v：边 [H(x,y), V(x,y), V(x+1,y), H(x,y+1)] ——与 src 的公式不同路
    faces = []
    for v in verts:
        r, u = nb(v, 1, 0), nb(v, 0, 1)
        if r is None or u is None or nb(v, 1, 1) is None:
            continue
        cand = [eseen[(v, "h")], eseen[(v, "v")], eseen[(r, "v")], eseen[(u, "h")]]
        if len(set(cand)) == 4:
            faces.append(cand)
    return verts, edges, [v2e[v] for v in verts], faces


def _pauli_full(N: int, which: list[int], kind: str) -> sp.csr_matrix:
    """在 N 比特 X 基底下构造 prod_{i in which} sigma^{kind}_i 的稀疏矩阵。

    kind='x'：diag(1,-1) 直积；kind='z'：[[0,1],[1,0]] 翻转直积。
    逐比特 Kronecker，无位技巧。
    """
    sx = sp.diags([1.0, -1.0], format="csr")
    sz = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    eye = sp.identity(2, format="csr")
    op = sp.identity(1, format="csr")
    for i in range(N):
        op = sp.kron(op, sx if (kind == "x" and i in which) else
                     sz if (kind == "z" and i in which) else eye, format="csr")
    return op


def build_H(Lx: int, Ly: int, pbc: bool) -> tuple[sp.csr_matrix, dict]:
    verts, edges, v2e, faces = build_geometry(Lx, Ly, pbc)
    N = len(edges)
    H = sp.csr_matrix((2 ** N, 2 ** N))
    for ids in v2e:                       # -sum_v A_v, A_v = prod sigma^x
        H = H - _pauli_full(N, ids, "x")
    for ids in faces:                     # -sum_p B_p, B_p = prod sigma^z
        H = H - _pauli_full(N, ids, "z")
    return H.tocsr(), {"N": N, "Nv": len(verts), "Nf": len(faces)}


def ground_by_lanczos(Lx: int, Ly: int, pbc: bool, k: int = 8) -> dict:
    """稀疏 Lanczos：基态能量 + 简并度（本征值聚类在 1e-9 内计数）。"""
    H, info = build_H(Lx, Ly, pbc)
    vals = spla.eigsh(H, k=k, which="SA", return_eigenvectors=False, tol=0)
    vals = np.sort(vals)
    e0 = float(vals[0])
    deg = int(np.sum(np.abs(vals - e0) < 1e-9))
    return {"E0": e0, "degeneracy_in_k": deg, "low_spectrum": [float(v) for v in vals],
            **info}


def ground_by_dense(Lx: int, Ly: int, pbc: bool) -> dict:
    """稠密全谱（仅用于 2^N <= 4096 的体系，如 3x3 OBC）。"""
    H, info = build_H(Lx, Ly, pbc)
    vals = np.linalg.eigvalsh(H.toarray())
    e0 = float(vals[0])
    deg = int(np.sum(np.abs(vals - e0) < 1e-9))
    return {"E0": e0, "degeneracy": deg, "gap": float(vals[deg] - e0), **info}


if __name__ == "__main__":
    print("3x3 OBC dense:", ground_by_dense(3, 3, False))
    print("3x3 PBC lanczos:", ground_by_lanczos(3, 3, True))
