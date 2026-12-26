# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""mutant 失败矩阵（校检 C7：每个 mutant 至少被一条校检抓住，否则该检无效）。

轻量参数：anneal(g, Ds=6, taus=(0.1,), max_iter=300)（短退火）。

【与协调方规格的三处偏差，均已在独立实现/黑盒实验锁定】
1. 规格要求 "mut_no3body @ g=0 能量差 >1e-2"。mut_no3body 只去掉系数 ∝ g 的三体
   项，g=0 时与 divided **矩阵严格相等**（ref 实测 0.0）——断言物理上不可成立。
   mutant 演示改在 g=1（三体贡献最大）。
2. 规格要求 "mut_g_moved @ g=1 能量偏离 >1e-2"。"g 挪到两体系数"在 g=1 时与
   divided **矩阵严格相等**（ref 实测 0.0）。改在 g=0.428（主线参数）。
3. 规格要求 "index_order='mut_swapped' @ g=1 短退火使 ⟨σx⟩ 偏离 >5e-2"。
   黑盒实验证明 src 的 mut_swapped 是**转置读法**，而虚时门 exp(−τĥ) 是厄米
   （对称）矩阵，转置后数学上与正确门**等价**（差 ~1e-16）——退火层永远检测不到。
   本文件改为两层：(a) 固化"转置型 mutant 在厄米门下不可检测"的事实（C7 finding，
   建议 src 增补交错读法枚举）；(b) 用**交错读法门**（标准补充说明 原型，
   U_bad = U6.transpose(0,3,1,4,2,5).reshape(8,8) 经 rowmajor 注入）演示 C2 对
   该错误类型的灵敏度（实测 |ΔE|~1，|Δsx|~0.7）。
两个退化点的矩阵事实已固化为 ref_impl.self_test() 的 fact_* 字段。
"""

import numpy as np
import pytest

itebd = pytest.importorskip("itebd")

import ref_impl
import srchook

FOUR_OVER_PI = ref_impl.FOUR_OVER_PI
E_G0428 = -1.0117311468
E_G1 = -1.2477387570
SX_G1_REF = 0.76640054


def _light_anneal(g, **kw):
    """轻量退火：单档 τ=0.1、300 步（mutant 矩阵统一口径）。"""
    anneal = srchook.get_fn("anneal")
    return anneal(g, Ds=6, taus=(0.1,), max_iter=300, seed=0, **kw)


def _manual_anneal(g, U8, Ds=6, n_sweeps=100, seed=0):
    """用 src 公共组件手拼的退火循环（100 sweeps = 300 次窗口更新，与轻量
    anneal 口径对齐）。门 U8 由调用方给定——可注入任意"错误门"。"""
    init_state, make_theta = srchook.get_fn("init_state"), srchook.get_fn("make_theta")
    apply_gate, split_two_svd = srchook.get_fn("apply_gate"), srchook.get_fn("split_two_svd")
    st = init_state(Ds, seed=seed)
    for _ in range(n_sweeps):
        for r in range(3):
            T, G = srchook.state_TG(st)
            Gl = np.asarray(G[(r + 2) % 3])            # 键 r−1
            th2 = apply_gate(make_theta(T, G, r), U8)  # rowmajor 作用（注入点在门本身）
            res = split_two_svd(th2, Gl, Gl, Ds, scheme="renorm")
            srchook.set_window(st, r, *srchook.unpack_split(res)[:5])
    return st


def _interleaved_bad_gate(U8):
    """标准补充说明 原型的交错读法门：把正确的 (o1,o2,o3,i1,i2,i3) 重排张量
    按交错顺序 (o1,i1,o2,i2,o3,i3) 的视角重新 flatten 成 8x8。"""
    return U8.reshape(2, 2, 2, 2, 2, 2).transpose(0, 3, 1, 4, 2, 5).reshape(8, 8)


# ---------------------------------------------------------------------------
# 各 mutant 用例：返回 (mutant 信号 checks, 对照前提 controls, 说明 info)
# ---------------------------------------------------------------------------

def _case_no3body_g1():
    E_mut = srchook.final_energy(_light_anneal(1.0, variant="mut_no3body"), 1.0,
                                 variant="mut_no3body")
    E_corr = srchook.final_energy(_light_anneal(1.0, variant="divided"), 1.0)
    return (
        {"C1_energy_deviation>1e-2": abs(E_mut - E_corr) > 1e-2,
         "C1_direction_towards_TFIM": E_mut < E_corr - 1e-2},
        # 对照：τ=0.1 短退火的 Trotter 偏差实测 ~2.1e-2，阈值放宽到 0.05
        {"ctrl_correct_in_reference_neighborhood": abs(E_corr - E_G1) < 0.05,
         "ctrl_model_matrices_differ":
             np.max(np.abs(ref_impl.ref_local_h(1.0, "mut_no3body")
                           - ref_impl.ref_local_h(1.0, "divided"))) > 1e-2},
        f"mut_no3body@g=1: E_mut={E_mut!r} E_corr={E_corr!r}",
    )


def _case_div2_g0():
    E_mut = srchook.final_energy(_light_anneal(0.0, variant="mut_div2"), 0.0,
                                 variant="mut_div2")
    E_corr = srchook.final_energy(_light_anneal(0.0, variant="divided"), 0.0)
    return (
        {"C1_vs_analytic_4overpi>1e-3": abs(E_mut + FOUR_OVER_PI) > 1e-3,
         "C1_vs_correct_model>1e-2": abs(E_mut - E_corr) > 1e-2},
        {"ctrl_correct_near_4overpi": abs(E_corr + FOUR_OVER_PI) < 5e-3,
         "ctrl_model_matrices_differ":
             np.max(np.abs(ref_impl.ref_local_h(0.0, "mut_div2")
                           - ref_impl.ref_local_h(0.0, "divided"))) > 1e-2},
        f"mut_div2@g=0: E_mut={E_mut!r} E_corr={E_corr!r} (-4/pi={-FOUR_OVER_PI!r})",
    )


def _case_g_moved_g0428():
    E_mut = srchook.final_energy(_light_anneal(0.428, variant="mut_g_moved"), 0.428,
                                 variant="mut_g_moved")
    E_corr = srchook.final_energy(_light_anneal(0.428, variant="divided"), 0.428)
    return (
        {"C1_vs_correct_model>1e-2": abs(E_mut - E_corr) > 1e-2,
         "C1_vs_mainline_reference>1e-2": abs(E_mut - E_G0428) > 1e-2},
        {"ctrl_model_matrices_differ":
             np.max(np.abs(ref_impl.ref_local_h(0.428, "mut_g_moved")
                           - ref_impl.ref_local_h(0.428, "divided"))) > 1e-2},
        f"mut_g_moved@g=0.428: E_mut={E_mut!r} E_corr={E_corr!r} ref={E_G0428!r}",
    )


def _case_swapped_g1():
    # (a) 事实层：src 的 mut_swapped（转置型）在厄米虚时门下与 rowmajor 数学等价
    local_h, gate = srchook.get_fn("local_h"), srchook.get_fn("gate")
    apply_gate = srchook.get_fn("apply_gate")
    U = gate(local_h(1.0), 0.1)
    rng = np.random.default_rng(5)
    th = rng.normal(size=(3, 2, 2, 2, 4))
    o_ok = apply_gate(th, U, index_order="rowmajor")
    o_mut = apply_gate(th, U, index_order="mut_swapped")
    transpose_equivalent = float(np.linalg.norm(o_mut - o_ok) / np.linalg.norm(o_ok)) < 1e-12

    # (b) 灵敏度层：交错读法门（症状2 原型）注入退火 → C2 必须能抓住
    U_bad = _interleaved_bad_gate(U)
    d_mut = srchook.observables_of(_manual_anneal(1.0, U_bad), 1.0)
    d_corr = srchook.observables_of(_manual_anneal(1.0, U), 1.0)
    E_mut, E_corr = float(d_mut["energy"]), float(d_corr["energy"])
    sx_dev = float(np.max(np.abs(np.asarray(d_mut["sigmax"]) - np.asarray(d_corr["sigmax"]))))
    return (
        {"C2_sx_deviation>5e-2(interleaved)": sx_dev > 5e-2,
         "C2_energy_deviation>1e-3(interleaved)": abs(E_mut - E_corr) > 1e-3},
        {"ctrl_src_mut_swapped_is_transpose_type": transpose_equivalent,
         "ctrl_interleaved_gate_actually_differs":
             np.max(np.abs(U_bad - U)) > 1e-6,
         "ctrl_correct_in_reference_neighborhood": abs(E_corr - E_G1) < 0.05},
        f"门顺序 mutant@g=1: src mut_swapped=转置型(厄米门下等价={transpose_equivalent}, "
        f"C7 finding:退火层不可检测); 交错注入 E_mut={E_mut!r} E_corr={E_corr!r} sx_dev={sx_dev:.3e}",
    )


def _case_renorm_no_restore_shrink():
    init_state = srchook.get_fn("init_state")
    update_window = srchook.get_fn("update_window")
    I8 = np.eye(8)

    def norm_series(scheme):
        st = init_state(Ds=6, seed=3)
        T, G = srchook.state_TG(st)
        norms = [float(np.linalg.norm(ref_impl.ref_make_theta(T, G, 0)))]
        for _ in range(20):
            update_window(st, 0, I8, Ds=6, scheme=scheme)
            T, G = srchook.state_TG(st)
            norms.append(float(np.linalg.norm(ref_impl.ref_make_theta(T, G, 0))))
        return norms

    norms_bad = norm_series("renorm_no_restore")
    norms_ctrl = norm_series("renorm_restore")
    n0 = norms_bad[0]
    dev_bad = max(abs(n - n0) for n in norms_bad) / n0
    dev_ctrl = max(abs(n - n0) for n in norms_ctrl) / n0
    return (
        # 症状4：范数序列在 v 与 1/v 间振荡（单位门下周期 2），绝不可守恒
        {"C3_norm_series_not_preserved>1e-3": dev_bad > 1e-3},
        {"ctrl_restore_preserves_norm<1e-12": dev_ctrl < 1e-12},
        f"renorm_no_restore x20 单位门: 范数序列相对振幅={dev_bad:.3e} "
        f"(restore 对照={dev_ctrl:.3e}, 序列前3={np.round(norms_bad[:3], 6).tolist()})",
    )


_CASES = {
    "no3body_g1": _case_no3body_g1,
    "div2_g0": _case_div2_g0,
    "g_moved_g0428": _case_g_moved_g0428,
    "swapped_g1": _case_swapped_g1,
    "renorm_no_restore_shrink": _case_renorm_no_restore_shrink,
}


@pytest.mark.parametrize("case", list(_CASES))
def test_mutant_triggers_at_least_one_check(case):
    """C7 失败矩阵：每个 mutant 至少触发一条校检失败信号。"""
    checks, controls, info = _CASES[case]()
    for name, ok in controls.items():
        assert ok, f"[{case}] 测试前提不成立 {name} —— mutant 矩阵自检失败: {info}"
    triggered = [k for k, v in checks.items() if v]
    assert triggered, f"[{case}] mutant 未触发任何校检失败（校检体系可能有永真漏洞）: {info}"


@pytest.mark.parametrize("case", list(_CASES))
def test_mutant_check_matrix_report(case):
    """矩阵表报告：逐 mutant 打印各校检信号的触发情况（断言在上一测试，这里只展示）。"""
    checks, _, info = _CASES[case]()
    print(f"\n[{case}] {info}")
    for k, v in checks.items():
        print(f"    {'FAIL-DETECTED' if v else 'not-triggered':14s} {k}")
