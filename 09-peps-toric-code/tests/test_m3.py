# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""M3 测试：3.3 激发态——z 粒子对、激发能、弦不可观测（校检4）。"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src import excite, ground, lattice, ops, peps
from src.excite import excited_analysis as ea


def _G(Lx, Ly, pbc):
    return peps.build_peps_state(Lx, Ly, pbc)[0]


def test_excited_Av_pattern_OBC():
    G = _G(3, 3, False)
    path = [(0, 0, "h"), (1, 0, "h")]                  # (0,0) -> (2,0)
    r = ea(G, path, 3, 3, False)
    assert r["endpoints_expected"] == [(0, 0), (2, 0)]
    assert r["minus_one_vertices"] == [(0, 0), (2, 0)], "恰好两个端点 <A_v> = -1"
    assert all(v > 1 - 1e-14 for k, v in r["Av_after"].items()
               if k not in [(0, 0), (2, 0)])
    assert r["max_dev_Bp"] < 1e-14, "<B_p> 不改变"
    assert abs(r["excitation_energy"] - 4.0) < 1e-12
    assert abs(r["E0"] + 13.0) < 1e-12 and abs(r["E"] + 9.0) < 1e-12


def test_excited_Av_pattern_PBC():
    G = _G(3, 3, True)
    path = [(0, 0, "h"), (1, 0, "h")]
    r = ea(G, path, 3, 3, True)
    assert r["minus_one_vertices"] == [(0, 0), (2, 0)]
    assert r["max_dev_Bp"] < 1e-14
    assert abs(r["excitation_energy"] - 4.0) < 1e-12


def test_excitation_energy_path_independent():
    """校检4：同一对端点、3 条不同弦长/形状的路径 + 不同端点对 + 两种边界 + 更大尺寸。"""
    cases = []
    # PBC 3x3：(0,0)->(2,0) 三条路径（长 1 环绕 / 长 2 直走 / 长 6 绕远）
    G = _G(3, 3, True)
    p1 = [(2, 0, "h")]                                    # 环绕边，长 1
    p2 = [(0, 0, "h"), (1, 0, "h")]                       # 直走，长 2
    p3 = [(0, 0, "v"), (0, 1, "v"), (0, 2, "h"), (1, 2, "h"),
          (2, 1, "v"), (2, 0, "v")]                       # 绕远，长 6（注意方向）
    for p in (p1, p2, p3):
        r = ea(G, p, 3, 3, True)
        assert r["endpoints_expected"] == [(0, 0), (2, 0)], r["endpoints_expected"]
        cases.append(r["excitation_energy"])
    assert all(abs(dE - 4.0) < 1e-12 for dE in cases), cases
    # 不同端点对 (OBC 3x3)：(0,0)->(1,1)
    G = _G(3, 3, False)
    r = ea(G, [(0, 0, "h"), (1, 0, "v")], 3, 3, False)
    assert r["minus_one_vertices"] == [(0, 0), (1, 1)]
    assert abs(r["excitation_energy"] - 4.0) < 1e-12
    # 尺寸无关：OBC 3x4（Nv=12, Nf=6, E0=-18）
    G = _G(3, 4, False)
    r = ea(G, [(0, 0, "h"), (1, 0, "h")], 3, 4, False)
    assert abs(r["excitation_energy"] - 4.0) < 1e-12
    assert abs(r["E0"] + (12 + 6)) < 1e-12


def test_string_unobservability():
    """3.3(c)：同一对端点、相差一个可收缩圈的两条路径。"""
    G = _G(3, 3, True)
    t1 = [(0, 0, "h"), (1, 0, "v")]        # (0,0)->(1,1)：先右后上
    t2 = [(0, 0, "v"), (0, 1, "h")]        # 先上后右；t1⊕t2 = 面(0,0)边界
    psi1 = excite.apply_sigma_z_string(G, t1, 3, 3, True)
    psi2 = excite.apply_sigma_z_string(G, t2, 3, 3, True)
    ip = float(np.dot(psi1, psi2))
    assert abs(abs(ip) - 1.0) < 1e-14, f"|<Psi1|Psi2>| = {abs(ip)}"
    e1 = ops.energy(psi1, 3, 3, True)
    e2 = ops.energy(psi2, 3, 3, True)
    assert abs(e1 - e2) < 1e-14 and abs(e1 + 14.0) < 1e-12
    # 再验证 t1 ⊕ t2 恰为面 (0,0) 的四条边（可收缩闭圈）
    m1 = excite.path_mask(t1, 3, 3, True)
    m2 = excite.path_mask(t2, 3, 3, True)
    mp = 0
    for b in lattice.plaquette_edges(3, 3, True, 0, 0):
        mp |= 1 << b
    assert m1 ^ m2 == mp
    # 更长的一对：(0,0) 与 (1,2)，两条路径相差 1x2 矩形边界（可收缩）
    t3 = [(0, 0, "h"), (1, 0, "v"), (1, 1, "v")]        # (0,0)->(1,0)->(1,1)->(1,2)
    t4 = [(0, 0, "v"), (0, 1, "v"), (0, 2, "h")]        # (0,0)->(0,1)->(0,2)->(1,2)
    assert excite.path_endpoints(t3, 3, 3, True) == [(0, 0), (1, 2)]
    assert excite.path_endpoints(t4, 3, 3, True) == [(0, 0), (1, 2)]
    psi3 = excite.apply_sigma_z_string(G, t3, 3, 3, True)
    psi4 = excite.apply_sigma_z_string(G, t4, 3, 3, True)
    assert abs(abs(float(np.dot(psi3, psi4))) - 1.0) < 1e-14


def test_mutant_face_as_vertex_caught():
    G = _G(3, 3, True)
    r = ea(G, [(0, 0, "h"), (1, 0, "h")], 3, 3, True, mutate="face_as_vertex")
    # 用面当顶点：报告的 "-1 位置" 不再是两个顶点端点 -> 校检4 失败
    assert r["minus_one_vertices"] != [(0, 0), (2, 0)]


def test_mutant_path_drop_edge_caught():
    G = _G(3, 3, True)
    r = ea(G, [(0, 0, "h"), (1, 0, "h"), (1, 0, "v"), (1, 1, "v")],
           3, 3, True, mutate="path_drop_edge")
    assert abs(r["excitation_energy"] - 4.0) > 1e-6, "漏边后激发能应变（校检4 捕获）"
    assert len(r["minus_one_vertices"]) != 2


def test_excite_mutant_unknown_raises():
    try:
        excite.excited_analysis(np.zeros(8), [(0, 0, "h")], 2, 2, False, mutate="bogus")
        raise AssertionError("应 raise")
    except ValueError:
        pass
