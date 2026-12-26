# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""test_basis.py — 基矢模块独立测试。

针对错误类别：查找表错位、排序不唯一、维度公式错、popcount 表错。
期望值全部独立推导（二项式系数、itertools 枚举、popcount 定义）。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from math import comb

import numpy as np

from harness import src_module, require
from oracle import OracleBasis


def _basis_cls():
    basis_mod = src_module("basis")
    for cand in ("FermionBasis", "Basis"):
        if hasattr(basis_mod, cand):
            return getattr(basis_mod, cand)
    raise AssertionError("src/basis.py 中未找到基矢类（FermionBasis/Basis）")


def test_dim_binomial():
    """dim = C(N,n_up)*C(N,n_down)；N=8 (4,4) -> 4900；N=6 (3,3) -> 400；再抽查几块。"""
    B = _basis_cls()
    cases = [((8, 4, 4), 4900), ((6, 3, 3), 400), ((8, 5, 4), 3920), ((8, 4, 3), 3920),
             ((8, 2, 2), 784), ((6, 2, 4), 225), ((4, 2, 2), 36), ((3, 1, 1), 9)]
    for (N, nu, nd), expect in cases:
        b = B(N, nu, nd)
        require(b.dim == expect,
                f"dim(N={N},{nu},{nd}) = {b.dim}，期望 {expect} = C({N},{nu})C({N},{nd})")
        require(comb(N, nu) * comb(N, nd) == expect, "独立二项式系数推导自洽性")


def test_index_mask_roundtrip():
    """全部合法 mask 做 index<->mask 往返一致；非法 mask 必须返回 -1（或抛错）。"""
    B = _basis_cls()
    for (N, nu, nd) in [(8, 4, 4), (6, 3, 3), (5, 2, 3)]:
        b = B(N, nu, nd)
        seen = set()
        for i in range(b.dim):
            up, dn = b.masks(i)
            require(0 <= up < 2 ** N and 0 <= dn < 2 ** N, f"mask 超界 idx={i}")
            require(bin(up).count("1") == nu and bin(dn).count("1") == nd,
                    f"mask 粒子数错 idx={i} masks=({up},{dn}) 应为({nu},{nd})")
            j = b.index(up, dn)
            require(j == i, f"往返失败: idx={i} masks=({up},{dn}) -> index={j}")
            seen.add((up, dn))
        require(len(seen) == b.dim, "存在重复 mask（排序不唯一）")
        # 非法 mask
        bad = 0
        for m in range(2 ** N):
            if bin(m).count("1") != nu:
                v = b.index(m, 0 if nd == 0 else next(iter(  # 任意合法 down
                    [d for d in range(2 ** N) if bin(d).count("1") == nd])))
                bad += 0 if (v == -1) else 1
        require(bad == 0, f"{bad} 个非法 up mask 未返回 -1")


def test_states_match_oracle():
    """src 的 (up,down) 状态集合必须与独立 oracle 的行列式集合一一对应（经 mask 映射）。"""
    B = _basis_cls()
    for (N, nu, nd) in [(6, 3, 3), (8, 2, 2)]:
        b = B(N, nu, nd)
        ob = OracleBasis(N, nu, nd)
        require(ob.dim == b.dim, "oracle 与 src 维度不一致")
        mapped = set()
        for det in ob.dets:
            um, dm = ob.to_masks(det)
            j = b.index(um, dm)
            require(0 <= j < b.dim, f"oracle 行列式 {det} 在 src 基中查不到")
            mapped.add(j)
        require(len(mapped) == b.dim, "oracle 行列式映射到 src 指标出现重复/缺失")


def test_popcount_table():
    """popcount 表：对 2^n 内每个整数，表值 = bin(i).count('1')（定义直接对照）。"""
    basis_mod = src_module("basis")
    fn = None
    for cand in ("popcount_table", "popcount"):
        if hasattr(basis_mod, cand):
            fn = getattr(basis_mod, cand)
            break
    if fn is None:
        # 或许以属性/其他形式存在；跳过（其余测试仍覆盖粒子数）
        print("    [SKIP] popcount 表函数未以预期名字出现")
        return
    for n in (4, 8):
        tab = fn(n)
        for i in range(2 ** n):
            require(int(tab[i]) == bin(i).count("1"), f"popcount({i}) 错")


def test_operators_anticommutation():
    """A2：{c_i,c†_j}|m> = δ_ij|m> 按矢量恒等式逐项成立；c†_j c_j|m>=n_j|m>；交换出负号。

    针对：费米子符号错（B6）——若符号实现错，本条必失败（比厄米性更直接）。
    注意算符乘积的符号 = 两个单算符符号之积（右先作用）。
    """
    ops = src_module("operators")
    cr, an = ops.apply_creation, ops.apply_annihilation
    rng = np.random.default_rng(3)
    N = 6
    for _ in range(60):
        m = int(rng.integers(0, 2 ** N))
        for i in range(N):
            for j in range(N):
                acc = {}  # 末态 -> 系数（矢量叠加）
                # 项1：c_i c†_j |m>（右边 c†_j 先作用）
                t1 = cr(m, j)
                if t1 is not None:
                    t1b = an(t1[0], i)
                    if t1b is not None:
                        acc[t1b[0]] = acc.get(t1b[0], 0.0) + t1[1] * t1b[1]
                # 项2：c†_j c_i |m>
                t2 = an(m, i)
                if t2 is not None:
                    t2b = cr(t2[0], j)
                    if t2b is not None:
                        acc[t2b[0]] = acc.get(t2b[0], 0.0) + t2[1] * t2b[1]
                delta = 1 if i == j else 0
                acc = {k: v for k, v in acc.items() if abs(v) > 1e-15}  # 去掉零分量
                expect = {m: 1.0} if delta else {}
                require(acc == expect,
                        f"{{c_{i},c†_{j}}}|m={m}> = {acc}，应为 {expect}")
        # c†_j c_j |m> = n_j |m>（系数 = 湮灭符号 × 产生符号，应恰为 +1）
        for j in range(N):
            t = an(m, j)
            if t is None:
                continue  # n_j = 0
            t2 = cr(t[0], j)
            require(t2 is not None and t2[0] == m and t2[1] * t[1] == 1.0,
                    f"c†_j c_j |m={m},j={j}> 未回到 |m> 且总系数=1（实际 {t2}×{t}）")
        # 同两个空轨道：c†_i c†_j 与交换次序差负号（比较两步符号的乘积）
        pairs = [s for s in range(N) if not (m >> s) & 1]
        if len(pairs) >= 2:
            i, j = pairs[0], pairs[1]
            t_in = cr(m, j)
            t_out = cr(t_in[0], i)          # c†_i c†_j |m>
            s1 = t_in[1] * t_out[1]
            t_in2 = cr(m, i)
            t_out2 = cr(t_in2[0], j)        # c†_j c†_i |m>
            s2 = t_in2[1] * t_out2[1]
            require(t_out[0] == t_out2[0] and s1 == -s2,
                    f"c†_{i}c†_{j} 与交换次序未差负号 (m={m}: {s1} vs {s2})")


if __name__ == "__main__":
    from harness import run_module_tests
    rc = run_module_tests(dict(globals()), os.path.basename(__file__))
    sys.exit(1 if rc else 0)
