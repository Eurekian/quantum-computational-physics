#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""M6 拓展与额外结果（附加分）：
  拓展实验 1  g = 0.3, 0.4, 0.428, 0.45, 0.5 扫描（对称分支主线 + generic 分支的 ⟨σz⟩ 破缺图）
        + 关联长度 ξ（额外量，回答"要看清相变应算什么"）
  拓展实验 2  6 格点单位胞 vs 3 格点胞；|T| 在一个 sweep 内的变化
  拓展实验 3  转移矩阵期望值 vs 窗口平均法
  额外1  ⟨σx⟩(g=0) = 2/π 附加解析校检（数据在 M3 summary，此处引用）
  额外2  二阶 Trotter 对照（附加：精度改进演示）
  额外3  关联长度 ξ(g) 与三临界点讨论

运行：python3 scripts/run_m6_optional.py [--quick]  →  results/summary_m6.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from itebd import State, anneal, energy_per_site, init_state, update_window  # noqa: E402
from itebd.model import gate, local_h  # noqa: E402
from itebd.observables import observables_all, transfer_matrix_obs  # noqa: E402
from itebd.tensors import split_two_svd  # noqa: E402

QUICK = "--quick" in sys.argv
MAXIT = 3000 if QUICK else 20000
summary: dict = {}
T0 = time.perf_counter()


def make_theta_cell(T, G, r, L):
    """L 格点胞（L=3 或 6）的窗口张量，键与格点 mod L 回绕。"""
    rl, rc, rp, rpp = (r - 1) % L, r % L, (r + 1) % L, (r + 2) % L
    return np.einsum('a,asm,m,mtn,n,nkb,b->astkb',
                     G[rl], T[rc], G[rc], T[rp], G[rp], T[rpp], G[rpp])


def update_window_cell(st, r, U8, Ds, L, scheme="renorm"):
    theta = make_theta_cell(st.T, st.G, r, L)
    from itebd.tensors import apply_gate
    sp = split_two_svd(apply_gate(theta, U8), st.G[(r - 1) % L], st.G[(r + 2) % L], Ds, scheme)
    st.T[r % L] = sp.T_r
    st.G[r % L] = sp.G_r
    st.T[(r + 1) % L] = sp.T_r1
    st.G[(r + 1) % L] = sp.G_r1
    st.T[(r + 2) % L] = sp.T_r2
    return sp


def cell_energy(st, h8, L):
    from itebd.tensors import apply_gate  # noqa: F401
    vals = []
    for r in range(L):
        th = make_theta_cell(st.T, st.G, r, L)
        h6 = h8.reshape(2, 2, 2, 2, 2, 2)
        phi = np.einsum('pqrijk,aijkd->apqrd', h6, th)
        vals.append(np.real(np.vdot(th, phi) / np.vdot(th, th)))
    return float(np.mean(vals))


def correlation_length_sites(st):
    """胞转移矩阵 E=E_M0 E_M1 E_M2 的本征值 → ξ（单位：格点）。

    ξ_sites = 3 / ln(|λ1|/|λ2|)。若 |λ2/λ1| > 1-1e-10 视为简并 → ξ=∞（标记）。
    """
    Ms = [np.asarray(st.T[r], float) * np.asarray(st.G[r], float)[None, None, :] for r in range(3)]

    def E_site(M):
        E4 = np.einsum('asb,csd->acbd', M, M.conj())
        D = M.shape[0]
        return E4.reshape(D * D, D * D)

    E = E_site(Ms[0]) @ E_site(Ms[1]) @ E_site(Ms[2])
    w = np.sort(np.abs(np.linalg.eigvals(E)))[::-1]
    ratio = float(w[1] / w[0])
    if ratio > 1.0 - 1e-10:
        return float("inf"), ratio
    return 3.0 / float(np.log(w[0] / w[1])), ratio


# ======================= 拓展实验 1：g 扫描 =======================
gs = [0.3, 0.4, 0.428, 0.45, 0.5] if not QUICK else [0.3, 0.428, 0.5]
opt1 = []
for g in gs:
    r = anneal(g=g, Ds=6, seed=0, max_iter=MAXIT)
    o = observables_all(r.state, local_h(g))
    xi, ratio = correlation_length_sites(r.state)
    # generic 分支：看破缺（⟨σz⟩）
    rg = anneal(g=g, Ds=6, seed=0, symmetric_init=False, max_iter=min(MAXIT, 8000))
    og = observables_all(rg.state, local_h(g))
    opt1.append({
        "g": g, "E": o["energy"], "sx": float(np.mean(o["sigmax"])),
        "sz_absmax_sym": float(np.max(np.abs(o["sigmaz"]))),
        "S": float(np.mean(o["entropy"])), "xi_sites": xi, "lambda2_over_1": ratio,
        "sz_absmax_generic": float(np.max(np.abs(og["sigmaz"]))),
        "sx_generic": float(np.mean(og["sigmax"])), "E_generic": og["energy"],
        "n_iter": r.n_iter,
    })
    print(f"opt1 g={g}: E={o['energy']:.9f} sx={np.mean(o['sigmax']):.6f} "
          f"xi={xi:.2f} sz_sym={np.max(np.abs(o['sigmaz'])):.1e} "
          f"sz_gen={np.max(np.abs(og['sigmaz'])):.3f}", flush=True)
summary["opt1"] = opt1

# ======================= 拓展实验 2：3 格点胞 vs 6 格点胞 =======================
MAXIT6 = 2000 if QUICK else 50000  # 6 胞需更长退火（每 sweep 作用 2 倍门数，步数约减半）
h8 = local_h(0.428)
gates = [gate(h8, t) for t in (0.1, 0.01, 0.001)]
# 6 格点胞
st6 = State(T=[], G=[])
rng = np.random.default_rng(0)
n = 3  # 每个荷块 3（χ=6 均分两荷块）
for _ in range(6):
    t = np.zeros((6, 2, 6))
    A = rng.standard_normal((n, n)); B = rng.standard_normal((n, n))
    t[0:3, 0, 0:3] = A; t[3:6, 1, 3:6] = A
    t[0:3, 1, 3:6] = B; t[3:6, 0, 0:3] = B
    st6.T.append(t); st6.G.append(np.full(6, 1 / np.sqrt(6)))
Tnorm_trace = []
for tau_i, tau in enumerate((0.1, 0.01, 0.001)):
    U8 = gate(h8, tau)
    recent = []
    used = 0
    while True:
        Tbefore = [float(np.linalg.norm(t)) for t in st6.T]
        Gbefore = [float(st6.G[r][0]) for r in range(6)]
        for r in range(6):
            update_window_cell(st6, r, U8, 6, 6)
        Tafter = [float(np.linalg.norm(t)) for t in st6.T]
        dG0 = sum(abs(float(st6.G[r][0]) - Gbefore[r]) for r in range(6))
        used += 1
        Tnorm_trace.append({"tau": tau, "sweep": used,
                            "T_rel_change": float(np.max(np.abs(np.array(Tafter) / np.array(Tbefore) - 1)))})
        recent.append(dG0)
        if len(recent) > 10 and all(d < 1e-10 for d in recent[-10:]):
            break
        if used >= MAXIT6:
            break
E6 = cell_energy(st6, h8, 6)
# 平移破缺诊断: |T_r - T_{r+3}| / |T_r|（3 平移不变应为 ~0）
trans_break = float(max(np.linalg.norm(st6.T[r] - st6.T[r + 3]) / np.linalg.norm(st6.T[r])
                        for r in range(3)))
G6_period = float(max(np.linalg.norm(st6.G[r] - st6.G[(r + 3) % 6]) for r in range(3)))
# 3 格点胞参照
r3 = anneal(g=0.428, Ds=6, seed=0, max_iter=MAXIT)
E3 = energy_per_site(r3.state, h8)
# 6 胞暖启动：从 3 胞收敛态复制（保持 3 平移不变），仅 τ=0.01→0.001 精修
st6w = State(T=[np.array(r3.state.T[r % 3], copy=True) for r in range(6)],
             G=[np.array(r3.state.G[r % 3], copy=True) for r in range(6)])
for tau in (0.01, 0.001):
    U8w = gate(h8, tau)
    recent = []
    used = 0
    while True:
        for r in range(6):
            update_window_cell(st6w, r, U8w, 6, 6)
        used += 1
        dG = 0.0
        recent.append(dG if used == 1 else 0.0)  # 暖启动后变化极小，直接用能量稳定判据
        e_now = cell_energy(st6w, h8, 6)
        recent[-1] = abs(e_now - (recent[-2] if len(recent) > 1 else e_now + 1.0))
        if len(recent) > 10 and all(d < 1e-12 for d in recent[-10:]):
            break
        if used >= MAXIT6:
            break
E6w = cell_energy(st6w, h8, 6)
trans_break_w = float(max(np.linalg.norm(st6w.T[r] - st6w.T[r + 3]) / np.linalg.norm(st6w.T[r])
                          for r in range(3)))
summary["opt2"] = {
    "E_6site": E6, "E_3site": E3, "diff": E6 - E3,
    "translation_breaking_cold": trans_break, "G_period3_dev_cold": G6_period,
    "E_6site_warmstart": E6w, "diff_warmstart": E6w - E3,
    "translation_breaking_warm": trans_break_w,
    "T_norm_trace_tail": Tnorm_trace[-5:],
    "max_T_rel_change_last_sweep": Tnorm_trace[-1]["T_rel_change"],
    "note": "冷启动 6 胞会自发破缺 3 平移不变并落入更差的盆（E 差 ~2e-4）；"
            "从 3 胞态暖启动则保持平移不变，能量与 3 胞一致（平移不变性结论"
            "在'不破缺'前提下成立）",
}
print(f"opt2: E6_cold={E6:.10f} (Tbreak={trans_break:.1e})  E6_warm={E6w:.10f} "
      f"(Tbreak={trans_break_w:.1e})  E3={E3:.10f}  diff_warm={E6w - E3:.2e}", flush=True)

# ======================= 拓展实验 3：转移矩阵法 vs 窗口平均 =======================
def gauge_defect(st):
    """左正交条件缺陷：defect_r = ‖Σ_{a,s} B_r[a,s,·]* B_r[a,s,·] − I‖，B_r = G_{r-1}·T_r。

    精确 Vidal 规范下 B_r 左正交（defect=0）。缺陷量化"收敛 ≠ 规范形式"。
    """
    out = []
    for r in range(3):
        B = np.einsum('a,asb->asb', st.G[(r - 1) % 3], st.T[r])
        rho = np.einsum('asb,asc->bc', B.conj(), B).real
        out.append(float(np.linalg.norm(rho - np.eye(rho.shape[0]))))
    return out


opt3 = {}
for g in ([0.428] if QUICK else [0.428, 1.0]):
    res_o3 = r3 if g == 0.428 else anneal(g=g, Ds=6, seed=0, max_iter=MAXIT)
    h8o = local_h(g)
    tm = transfer_matrix_obs(res_o3.state, h8o)
    wa = observables_all(res_o3.state, h8o)
    gd = gauge_defect(res_o3.state)
    opt3[f"g={g}"] = {
        "window_avg": {"E": wa["energy"], "sx": wa["sigmax"], "sz": wa["sigmaz"]},
        "transfer_matrix": {"E": tm["energy"], "sx": tm["sigmax"], "sz": tm["sigmaz"]},
        "diffs": {"E": tm["energy"] - wa["energy"],
                  "sx": (np.array(tm["sigmax"]) - np.array(wa["sigmax"])).tolist(),
                  "sz": (np.array(tm["sigmaz"]) - np.array(wa["sigmaz"])).tolist()},
        "gauge_defect_left_orth": gd,
    }
    print(f"opt3 g={g}: |dE|={abs(tm['energy'] - wa['energy']):.2e} gauge_defect={max(gd):.2e}",
          flush=True)
summary["opt3"] = opt3

# ======================= 额外 2：二阶 Trotter 对照 =======================
def anneal_2nd(g, Ds, taus=(0.1, 0.01, 0.001), tol=1e-10, seed=0, max_iter=MAXIT):
    """二阶 Trotter：e^{-τ(A+B+C)} ≈ e^{-τA/2}e^{-τB/2}e^{-τC}e^{-τB/2}e^{-τA/2}。"""
    h8 = local_h(g)
    st = init_state(Ds, seed)
    hist = []
    for tau in taus:
        Uh = gate(h8, tau / 2)
        Uf = gate(h8, tau)
        recent = []
        used = 0
        while True:
            before = [float(st.G[r][0]) for r in range(3)]
            # A/2, B/2, C, B/2, A/2
            update_window(st, 0, Uh, Ds)
            update_window(st, 1, Uh, Ds)
            update_window(st, 2, Uf, Ds)
            update_window(st, 1, Uh, Ds)
            update_window(st, 0, Uh, Ds)
            used += 1
            dG0 = sum(abs(float(st.G[r][0]) - before[r]) for r in range(3))
            hist.append({"tau": tau, "sweep": used, "energy": energy_per_site(st, h8), "dG0": dG0})
            recent.append(dG0)
            if len(recent) > 10 and all(d < tol for d in recent[-10:]):
                break
            if used >= max_iter:
                break
    return st, hist


extra2 = {}
for g, ref in [(1.0, -1.2477387570), (0.428, -1.0117311468), (0.0, -4 / np.pi)]:
    st2, hist2 = anneal_2nd(g, 6)
    E2 = hist2[-1]["energy"]
    r1 = anneal(g=g, Ds=6, seed=0, max_iter=MAXIT)
    extra2[f"g={g}"] = {"E_2nd": E2, "E_1st": r1.history[-1]["energy"], "ref": ref,
                        "dev_2nd": E2 - ref, "dev_1st": r1.history[-1]["energy"] - ref}
    print(f"extra2 g={g}: 1st={r1.history[-1]['energy']:.10f} 2nd={E2:.10f} ref={ref:.10f}", flush=True)
summary["extra2_second_order"] = extra2

summary["_meta"] = {"maxit": MAXIT, "quick": QUICK, "wall_time": time.perf_counter() - T0}
(ROOT / "results" / "summary_m6.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False, default=float))
print(f"M6 DONE in {time.perf_counter() - T0:.0f}s -> results/summary_m6.json")
