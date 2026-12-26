# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""校检6：src sparse ED（itebd.ed）与 ref dense ED（numpy.linalg.eigh）零共享互验。"""

import numpy as np
import pytest

itebd = pytest.importorskip("itebd")

import ref_impl
import srchook

ED_REF_0428 = {8: -1.032354803, 10: -1.028176812, 12: -1.025407457}  # 规格校检6
E_INF_0428 = -1.011752                                             # 三点外推


def _e0(ret):
    """ed_ground_state 接口约定 (E0, vec)；宽容兼容 (vals, vecs) / 裸标量。"""
    if isinstance(ret, (tuple, list)):
        first = np.asarray(ret[0])
        if first.ndim == 0:
            return float(first)
        return float(first.ravel()[0])   # vals 数组（如 eigsh 的 (k,)）
    arr = np.asarray(ret)
    return float(arr if arr.ndim == 0 else arr.ravel()[0])


@pytest.mark.parametrize("g", [0.428, 1.0])
@pytest.mark.parametrize("N", [8, 10])
def test_ed_ground_state_matches_ref_dense(g, N):
    """src ED（sparse/eigsh 路线）E0 与 ref_ed_dense（np.kron + eigh 全谱）差 <1e-9。"""
    ed_ground_state = srchook.get_fn("ed_ground_state")
    e0_src = _e0(ed_ground_state(g, N))
    e0_ref, spectrum = ref_impl.ref_ed_dense(g, N)
    assert abs(e0_src - e0_ref) < 1e-9, f"g={g} N={N}: src={e0_src!r} ref={e0_ref!r}"
    # ref 全谱自身排序良好（eigh 升序）
    assert np.all(np.diff(spectrum) >= -1e-12)


@pytest.mark.parametrize("g", [0.428, 1.0])
def test_ed_ground_state_energy_is_lowest(g):
    """E0 确为最小本征值：与 ref 全谱首元一致（<1e-9，与上一测试互补）。"""
    ed_ground_state = srchook.get_fn("ed_ground_state")
    e0_src = _e0(ed_ground_state(g, 8))
    e0_ref, spectrum = ref_impl.ref_ed_dense(g, 8)
    assert abs(e0_src - spectrum[0]) < 1e-9
    assert e0_src <= spectrum[1] + 1e-9


def test_ed_extrapolate_0428():
    """ed_extrapolate(0.428)：E0/N 三值复现规格 <1e-9；三点外推 e_inf ≈ −1.011752 <1e-5。"""
    ed_extrapolate = srchook.get_fn("ed_extrapolate")
    out = ed_extrapolate(0.428)
    assert isinstance(out, dict), f"ed_extrapolate 应返回 dict，得到 {type(out)}"

    e_inf = srchook.obs_get(out, "e_inf", "einf", "E_inf", "e_infty", "e_inf_1_over_N")
    assert abs(float(np.real(e_inf)) - E_INF_0428) < 1e-5, f"e_inf={e_inf!r}"

    e_raw = srchook.obs_get(out, "E_over_N", "E0_over_N", "e_per_n", "E0N", "E_N", "energies")
    if isinstance(e_raw, dict):       # {N: E0/N} 形式
        e_over_n = np.array([e_raw[N] for N in (8, 10, 12)], dtype=float)
    else:
        e_over_n = np.asarray(e_raw, dtype=float)
        if e_over_n.max() < -2.0:     # 有人返回总能量而非 per-site：规范化
            e_over_n = e_over_n / np.array([8, 10, 12], dtype=float)
    assert e_over_n.shape == (3,), f"E_over_N 应为 3 个值: {e_over_n!r}"
    for i, (N, ref) in enumerate(sorted(ED_REF_0428.items())):
        assert abs(e_over_n[i] - ref) < 1e-9, f"N={N}: {e_over_n!r} vs {ref!r}"


def test_ed_extrapolate_e_inf_above_dense_chain():
    """外推方向性软检查：OBC 有限链 E0/N 随 N 单调**上升**趋向无限链值
    （N=8:−1.0324 < N=10:−1.0282 < N=12:−1.0254 < e_inf≈−1.01175，边界效应），
    故 e_inf 应高于一切有限链 E0/N，且与 iTEBD 主结果同邻域。"""
    ed_extrapolate = srchook.get_fn("ed_extrapolate")
    out = ed_extrapolate(0.428)
    e_inf = float(np.real(srchook.obs_get(
        out, "e_inf", "einf", "E_inf", "e_infty", "e_inf_1_over_N")))
    for N in (8, 10):
        e0, _ = ref_impl.ref_ed_dense(0.428, N)
        assert e_inf > e0 / N - 1e-9, f"e_inf={e_inf!r} 应高于 E0/N(N={N})={e0/N!r}"
    assert abs(e_inf - (-1.0117311468)) < 1e-3  # 与 iTEBD 主结果同邻域（软检查）
