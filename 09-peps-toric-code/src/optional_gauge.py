# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""拓展实验 3：toric code ↔ Z2 格点规范理论，基态简并度 4^g 的组合验证。

映射（文档详述）：
- 自旋构型 = Z2 规范场（每条边一个 Z2 值，1=通量）；
- "闭圈" ⟺ 无源条件（Gauss 律）：每个顶点进出通量之和为偶 —— 规范不变 sector；
- B_p（∏σz 翻转面的四条边）= 规范变换的生成元；基态 = 每个规范轨道等权叠加；
- 环面（亏格 g=1）上独立非收缩圈 2g 个 ⇒ 扇区数 |H_1(Σ_g, Z2)| = 2^{2g} = 4^g。

数值验证（组合学，不依赖前面的任何 src 模块）：
- g=1：3×3 环面：圈空间维 N−Nv+1、面边界张成维 Nf−1、同调维 = 两者之差 = 2 ⇒ 4 态；
- g=2：两个 3×3 环面各挖去一个面后沿方形边界粘合（连通和）：
  V = 9+9−4, E = 18+18−4, F = 8+8，Euler 示性数 χ = V−E+F = −2 ⇒ g = 2；
  同调维应为 2g = 4 ⇒ 16 = 4^2 个基态。
"""
from __future__ import annotations


def _rref_rank_and_kernel(rows: list[int], n_bits: int) -> tuple[int, list[int]]:
    """GF(2) RREF：返回 (秩, 零空间基)。行用整数位掩码表示。"""
    pivots: list[tuple[int, int]] = []
    for v in rows:
        for piv, bv in pivots:
            if (v >> piv) & 1:
                v ^= bv
        if v:
            pivots.append((v.bit_length() - 1, v))
            pivots.sort(key=lambda t: -t[0])
    changed = True
    while changed:
        changed = False
        for i, (pi, vi) in enumerate(pivots):
            for j, (pj, vj) in enumerate(pivots):
                if i != j and (vj >> pi) & 1:
                    pivots[j] = (pj, vj ^ vi)
                    changed = True
    rank = len(pivots)
    pivot_bits = {p for p, _ in pivots}
    kernel = []
    for f in range(n_bits):
        if f in pivot_bits:
            continue
        v = 1 << f
        for piv, rv in pivots:
            if (rv >> f) & 1:
                v |= 1 << piv
        kernel.append(v)
    return rank, kernel


def _torus_lattice():
    """3x3 环面：返回 (顶点列表, 边列表[(u,v)], 面列表[edge ids])。"""
    L = 3
    vid = {}
    for x in range(L):
        for y in range(L):
            vid[(x, y)] = len(vid)
    edges = []
    emap = {}

    def edge(a, b):
        # 注意：平行边计数器 emap.get(key,0) 的重标键在 L=2 环台上会失效（同一键对
        # 重复出现两次以上时计数不推进）。本模块仅由 L=3 环面构造 g=1/g=2（无平行边），
        # 终审已独立复现通过；若复用至 L=2 需改为显式多重边列表。
        key = tuple(sorted((a, b)))
        key = (key, emap.get(key, 0))
        if key not in emap:
            emap[key] = len(edges)
            edges.append(key[0])
        return emap[key]

    faces = []
    for x in range(L):
        for y in range(L):
            v00 = vid[(x, y)]
            v10 = vid[((x + 1) % L, y)]
            v01 = vid[(x, (y + 1) % L)]
            v11 = vid[((x + 1) % L, (y + 1) % L)]
            faces.append([edge(v00, v10), edge(v10, v11), edge(v11, v01), edge(v01, v00)])
    vlist = sorted(vid.values())
    return vlist, edges, faces


def genus_data(g: int) -> dict:
    """g=1: 单环面；g=2: 两环面挖面粘合（连通和）。返回组合数据与简并度 4^g 验证。"""
    if g == 1:
        verts, edges, faces = _torus_lattice()
        removed_faces = []
    elif g == 2:
        va, ea, fa = _torus_lattice()
        vb, eb, fb = _torus_lattice()
        # 挖去各自的面 0，沿其 4 条边界边粘合
        boundary_a = fa[0]
        boundary_b = fb[0]
        # 顶点重标号：B 顶点整体 +len(va)
        shift = len(va)
        # 找面 0 的 4 个顶点（A 与 B 各自）——由边界边导出
        def face_vertices(edges_list, eids):
            vs = []
            for e in eids:
                a, b = edges_list[e]
                vs.extend([a, b])
            seen, out = set(), []
            for v in vs:
                if v not in seen:
                    seen.add(v)
                    out.append(v)
            return out

        fv_a = face_vertices(ea, boundary_a)          # 4 个顶点（A 侧）
        fv_b = [v + shift for v in face_vertices(eb, boundary_b)]
        glue_map = dict(zip(fv_b, fv_a))              # B 的洞边顶点 -> A 的洞边顶点
        edges = list(ea)
        face_map_b = {}
        for i, (a0, b0) in enumerate(eb):
            a2 = glue_map.get(a0 + shift, a0 + shift)
            b2 = glue_map.get(b0 + shift, b0 + shift)
            if i in boundary_b:
                face_map_b[i] = boundary_a[boundary_b.index(i)]   # 洞边与 A 洞边粘合
            else:
                edges.append(tuple(sorted((a2, b2))))
                face_map_b[i] = len(edges) - 1
        faces = [f for k, f in enumerate(fa) if k != 0]
        faces += [[face_map_b[i] for i in f] for k, f in enumerate(fb) if k != 0]
        verts = sorted(set(range(len(va)))
                       | {glue_map.get(v, v) for v in range(shift, shift + len(vb))})
        removed_faces = [boundary_a, boundary_b]
    else:
        raise ValueError("仅实现 g=1,2")

    ne = len(edges)
    nv = len(verts)
    nf = len(faces)
    euler = nv - ne + nf
    genus_check = (2 - euler) // 2
    # 顶点关联行 -> 圈空间
    inc_rows = []
    for v in verts:
        r = 0
        for i, (a, b) in enumerate(edges):
            if a == v or b == v:
                r |= 1 << i
        if r:
            inc_rows.append(r)
    rank_inc, cycles = _rref_rank_and_kernel(inc_rows, ne)
    cycle_dim = ne - rank_inc
    # 面边界的张成秩
    face_rows = []
    for f in faces:
        r = 0
        for e in f:
            r |= 1 << e
        face_rows.append(r)
    rank_faces, _ = _rref_rank_and_kernel(face_rows, ne)
    homology_dim = cycle_dim - rank_faces
    degeneracy = 2 ** homology_dim
    return {
        "g": g, "V": nv, "E": ne, "F": nf, "euler": euler,
        "genus_from_euler": genus_check,
        "cycle_dim": cycle_dim, "face_rank": rank_faces,
        "homology_dim": homology_dim,
        "degeneracy": degeneracy,
        "expect_4pwer_g": 4 ** g,
        "pass": degeneracy == 4 ** g and genus_check == g,
    }


def optional3_report() -> dict:
    return {"genus1": genus_data(1), "genus2": genus_data(2)}
