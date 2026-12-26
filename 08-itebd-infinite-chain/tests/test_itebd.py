# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""iTEBD 主线对拍（校检1/2/4/5 + 主结果 + 厄米性）——全部 slow（长退火），

能量与观测量一律经 observables_all 在收敛态上重算（不信任 anneal 自报 history，
避免 src 侧能量口径错误与测试共错）。
"""

import numpy as np
import pytest

itebd = pytest.importorskip("itebd")

import srchook

E_G0 = -4.0 / np.pi                      # -1.2732395447351627
E_G1 = -1.2477387570
SX_G1 = [0.76640054, 0.76657751, 0.76620333]
S_G1 = [0.30850706, 0.30892417, 0.30892419]
E_G0428 = -1.0117311468
E_TAU001 = -1.0117300366                 # 校检5 τ=0.001 档（量级参考，不作断言）


def _anneal(g, **kw):
    anneal = srchook.get_fn("anneal")
    return anneal(g, Ds=6, **kw)


@pytest.mark.slow
def test_identity_g0():
    """校检1（M2 闸门）：g=0, Ds=6 → |E + 4/π| ≤ 1e-4。"""
    res = _anneal(0.0)
    E = srchook.final_energy(res, 0.0)
    assert abs(E - E_G0) <= 1e-4, f"E={E!r}, 期望 {E_G0!r}"


@pytest.mark.slow
def test_check2_g1():
    """校检2：g=1 逐位对拍（E/sx 前 6 位、sz=0、S 前 5 位）。

    一次性收集全部偏差再统一断言（失败信息完整展示四个量，便于归因：
    E 对而 sx/sz/S 偏 → Z2 破缺分支/观测问题；全偏 → 实现层错误）。
    """
    res = _anneal(1.0)
    E, sx, sz, S = srchook.final_obs(res, 1.0)
    failures = []
    if abs(E - E_G1) > 1e-5:
        failures.append(f"E={E!r} vs {E_G1!r} (dev={abs(E - E_G1):.2e})")
    if np.max(np.abs(np.asarray(sx) - SX_G1)) > 1e-5:
        failures.append(f"sx={np.round(sx, 8).tolist()} vs {SX_G1}")
    if np.max(np.abs(sz)) > 1e-8:
        failures.append(f"sz={np.round(sz, 8).tolist()} vs [0,0,0]（Z2 对称性）")
    if np.max(np.abs(np.asarray(S) - S_G1)) > 1e-5:
        failures.append(f"S={np.round(S, 8).tolist()} vs {S_G1}")
    assert not failures, "校检2 未通过:\n  " + "\n  ".join(failures)


@pytest.mark.slow
def test_check4_g_spectra_equal():
    """校检4：g=0.428 收敛态三个 G 逐分量 max 差 ≤1e-4（平移不变性）。"""
    res = _anneal(0.428)
    _, G = srchook.state_TG(getattr(res, "state", res))
    Gs = [np.asarray(g, dtype=float) for g in G]
    n_min = min(len(g) for g in Gs)
    for g in Gs:  # 键维收缩后的尾部分量应近零
        if len(g) > n_min:
            assert np.max(np.abs(g[n_min:])) < 1e-6, f"尾部分量非零: {g!r}"
    devs = [float(np.max(np.abs(Gs[i][:n_min] - Gs[j][:n_min])))
            for i, j in ((0, 1), (1, 2), (0, 2))]
    assert max(devs) <= 1e-4, f"三 G 逐分量差 {devs!r}"


@pytest.mark.slow
def test_check5_tau_stability():
    """校检5：τ=0.01 末档 vs τ=0.001 末档能量差 ∈[1e-6,1e-3]，τ 小者更低（参考 2.9e-5）。"""
    E1 = srchook.final_energy(_anneal(0.428, taus=(0.1, 0.01)), 0.428)
    E2 = srchook.final_energy(_anneal(0.428, taus=(0.1, 0.01, 0.001)), 0.428)
    d = E1 - E2
    assert 1e-6 <= d <= 1e-3, (
        f"两档能量差 {d:.3e} 不在 [1e-6,1e-3]（τ=0.01: {E1!r}, τ=0.001: {E2!r}, "
        f"参考差 2.9e-5 / τ=0.001 档参考 {E_TAU001!r}）")


@pytest.mark.slow
def test_main_g0428():
    """主结果：g=0.428, Ds=6 → |E − (−1.0117311468)| ≤ 5e-6。

    容差已按疑义3放宽（τ 退火末档 Trotter 残差 ~1.2e-6）；失败时打印双方值。
    """
    res = _anneal(0.428)
    E = srchook.final_energy(res, 0.428)
    assert abs(E - E_G0428) <= 5e-6, (
        f"E={E!r} 与参考 {E_G0428!r} 差 {abs(E - E_G0428):.3e} > 5e-6")


def test_energy_real():
    """能量虚部为 0（哈密顿量厄米；快速短退火态上验证口径）。"""
    res = _anneal(0.428, taus=(0.1,), max_iter=100)
    d = srchook.observables_of(res, 0.428)
    E = srchook.obs_get(d, "E", "energy", "energy_per_site", "E_per_site")
    assert abs(float(np.imag(E))) < 1e-12, f"E 有非零虚部: {E!r}"
