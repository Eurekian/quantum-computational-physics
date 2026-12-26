#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""M3+M4 生产运行：校检1–6 数值、3.1(d) 精度实验、3.2(d)(e) 数据、
3.3 主结果与收敛分析、3.4 Ds 扫描与异常多种子实验。

所有结果带参数戳落盘到 results/data/，并汇总 results/summary_m3m4.json。
运行：python3 scripts/run_m3_m4.py [--quick]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from itebd import AnnealResult, anneal, energy_per_site, init_state, sweep, update_window  # noqa: E402
from itebd.model import gate, local_h  # noqa: E402
from itebd.observables import observables_all  # noqa: E402
from itebd.ed import ed_energy_density, ed_extrapolate  # noqa: E402
from itebd.tensors import apply_gate, make_theta, split_two_svd  # noqa: E402

DATA = ROOT / "results" / "data"
DATA.mkdir(parents=True, exist_ok=True)
QUICK = "--quick" in sys.argv
MAXIT = 3000 if QUICK else 20000

REF = {
    "E_g0": -4.0 / np.pi,                # -1.2732395447351627
    "E_g1": -1.2477387570,
    "sx_g1": [0.76640054, 0.76657751, 0.76620333],
    "sz_g1": [0.0, 0.0, 0.0],
    "S_g1": [0.30850706, 0.30892417, 0.30892419],
    "E_g0428": -1.0117311468,
    "sx_g0428": 0.8671,
    "ED0428": {8: -1.032354803, 10: -1.028176812, 12: -1.025407457},
    "anomaly_Ds12": {"E": -1.011847810, "sx": 0.368559, "S": 0.295303},
}

summary: dict = {}
T0 = time.perf_counter()


def stamp(**kw) -> str:
    return "_".join(f"{k}{v}" for k, v in kw.items())


def run_anneal(tag: str, **kw) -> AnnealResult:
    res = anneal(**kw)
    np.savez(DATA / f"{tag}.npz",
             history_tau=[h["tau"] for h in res.history],
             history_sweep=[h["sweep"] for h in res.history],
             history_energy=[h["energy"] for h in res.history],
             history_dG0=[h["dG0"] for h in res.history],
             T=np.array(res.state.T), G=np.array(res.state.G))
    return res


def obs_of(res, g):
    return observables_all(res.state, local_h(g))


# ======================= 校检 1：g=0 解析解 =======================
res0 = run_anneal(f"check1_g0.0_Ds6_seed0_maxit{MAXIT}", g=0.0, Ds=6, seed=0,
                  max_iter=MAXIT)
o0 = obs_of(res0, 0.0)
summary["check1"] = {
    "E": o0["energy"], "ref": REF["E_g0"], "dev": o0["energy"] - REF["E_g0"],
    "sx": o0["sigmax"], "sx_ref_2overpi": 2.0 / np.pi,
    "sx_dev_from_2overpi": float(np.mean(o0["sigmax"]) - 2.0 / np.pi),
    "sz": o0["sigmaz"], "n_iter": res0.n_iter,
    "note": "偏差期望≲1e-4（基准实测2.0e-5）；<sx> 的 2/pi 为附加软校检（临界点有限χ修正~1e-3）",
}
print("check1 done", flush=True)

# ======================= 校检 2：g=1 逐位对照 =======================
res1 = run_anneal(f"check2_g1.0_Ds6_seed0_maxit{MAXIT}", g=1.0, Ds=6, seed=0,
                  max_iter=MAXIT)
o1 = obs_of(res1, 1.0)
summary["check2"] = {
    "E": o1["energy"], "E_dev": o1["energy"] - REF["E_g1"],
    "sx": o1["sigmax"], "sx_dev": (np.array(o1["sigmax"]) - np.array(REF["sx_g1"])).tolist(),
    "sz": o1["sigmaz"], "sz_absmax": float(np.max(np.abs(o1["sigmaz"]))),
    "S": o1["entropy"], "S_dev": (np.array(o1["entropy"]) - np.array(REF["S_g1"])).tolist(),
    "n_iter": res1.n_iter,
}
print("check2 done", flush=True)

# ======================= 校检 3：单位门保真度（逐子函数） =======================
rng = np.random.default_rng(42)
st_rand = init_state(6, seed=7)
res_conv = res1  # 收敛态
fid = {}
for name, st in [("random", st_rand), ("converged_g1", res_conv.state)]:
    th_before = make_theta(st.T, st.G, 0)
    # (a) 门作用子函数：单位门 -> Θ 不变（rowmajor）
    th_after = apply_gate(th_before, np.eye(8))
    fid[f"{name}_applygate"] = float(np.linalg.norm(th_after - th_before) / np.linalg.norm(th_before))
    # (b) 完整窗口更新（单位门, renorm_restore）：重建精确
    st2_T = [t.copy() for t in st.T]
    st2_G = [g.copy() for g in st.G]
    from itebd import State
    st2 = State(T=st2_T, G=st2_G)
    sp = update_window(st2, 0, np.eye(8), 6, scheme="renorm_restore")
    th_re = make_theta(st2.T, st2.G, 0)
    fid[f"{name}_update_restore"] = float(np.linalg.norm(th_re - th_before) / np.linalg.norm(th_before))
    # (c) renorm 主线 + 补回 n1*n2
    st3 = State(T=[t.copy() for t in st.T], G=[g.copy() for g in st.G])
    sp3 = update_window(st3, 0, np.eye(8), 6, scheme="renorm")
    th_re3 = make_theta(st3.T, st3.G, 0)
    scale = sp3.diag["n1"] * sp3.diag["n2"]
    fid[f"{name}_update_renorm_rescaled"] = float(
        np.linalg.norm(th_re3 * scale - th_before) / np.linalg.norm(th_before))
    # (d) 只归一化不补回（错误混用）：应 O(1)
    fid[f"{name}_update_no_restore"] = float(
        np.linalg.norm(th_re3 - th_before) / np.linalg.norm(th_before))
summary["check3"] = fid
print("check3 done", flush=True)

# ======================= 3.2(d)：四种 scheme 重建误差（随机窗口+随机正交门） =======================
# 注意 Dl=Dr 必须取 6：第一刀 M1 形状 (Dl*2, 4*Dr)，一般门会把秩提到满 Dl*2=12=Ds 才不截断
# （Dl=Dr=12 时 (24,48) 在 Ds=12 截断，重建误差是截断误差而非 scheme 误差）
Dl = Dr = 6
thp = rng.standard_normal((Dl, 2, 2, 2, Dr))
thp /= np.linalg.norm(thp)
# 随机正交门（非对称 -> 区分各 scheme）
Q = np.linalg.qr(rng.standard_normal((8, 8)))[0]
# 作用门（rowmajor）
thp_g = apply_gate(thp, Q)
Gl = rng.uniform(0.5, 1.0, Dl)
Gl /= np.linalg.norm(Gl)
Gr = rng.uniform(0.5, 1.0, Dr)
Gr /= np.linalg.norm(Gr)
# split 作用于乘回权重前的 theta：构造真实场景 theta = diag(Gl) thp_g diag(Gr)
th_real = np.einsum('a,aijkd,b->aijkd', Gl, thp_g, Gr)
rec = {}
for scheme in ["raw", "renorm_restore", "renorm", "renorm_no_restore"]:
    sp = split_two_svd(th_real, Gl, Gr, Ds=12, scheme=scheme)
    theta_back = np.einsum('a,apm,m,mqn,n,nrb,b->apqrb',
                           Gl, sp.T_r, sp.G_r, sp.T_r1, sp.G_r1, sp.T_r2, Gr)
    err = float(np.linalg.norm(theta_back - th_real) / np.linalg.norm(th_real))
    if scheme == "renorm":
        err_rescaled = float(np.linalg.norm(theta_back * sp.diag["n1"] * sp.diag["n2"] - th_real)
                             / np.linalg.norm(th_real))
        rec["renorm_rescaled"] = err_rescaled
    rec[scheme] = err
summary["s32d"] = {"reconstruction_rel_err": rec,
                   "note": "raw/renorm_restore ~1e-15; renorm 补回 n1n2 后同; no_restore O(1)——3.2(d) 演示"}
print("3.2d done", flush=True)

# ======================= 3.2(e)：虚时演化中 ‖Θ‖ 的角色 =======================
st = init_state(6, seed=0)
h8 = local_h(0.428)
U8 = gate(h8, 0.1)
norm_trace = []
for i in range(20):
    th = make_theta(st.T, st.G, 0)
    thp2 = apply_gate(th, U8)
    norm_trace.append({
        "sweep": i,
        "norm_Theta": float(np.linalg.norm(th)),
        "norm_UTheta": float(np.linalg.norm(thp2)),
        "Gnorms": [float(np.linalg.norm(g)) for g in st.G],
    })
    for r in range(3):
        update_window(st, r, U8, 6)
summary["s32e"] = {"trace": norm_trace,
                   "note": "‖UΘ‖<‖Θ‖：虚时门非幺正收缩范数；补回因子后重建仍精确（见 check3），"
                           "故范数收缩不是 bug，其指数衰减率即局域能量"}
print("3.2e done", flush=True)

# ======================= 校检 5：τ 稳定性 =======================
resA = run_anneal(f"check5_g0.428_Ds6_tau0.01_seed0_maxit{MAXIT}",
                  g=0.428, Ds=6, seed=0, taus=(0.1, 0.01), max_iter=MAXIT)
resB = run_anneal(f"check5_g0.428_Ds6_tau0.001_seed0_maxit{MAXIT}",
                  g=0.428, Ds=6, seed=0, taus=(0.1, 0.01, 0.001), max_iter=MAXIT)
eA, eB = resA.history[-1]["energy"], resB.history[-1]["energy"]
summary["check5"] = {"E_tau_end_0.01": eA, "E_tau_end_0.001": eB, "diff": eB - eA,
                     "ref_diff": 2.9e-5,
                     "note": "期望 1e-5 量级；τ 小者须更低（门方向/符号检查）"}
print("check5 done", flush=True)

# ======================= 3.1(d)：divided vs firstsite =======================
d31 = {}
for var in ["divided", "firstsite"]:
    r = anneal(g=1.0, Ds=6, seed=0, variant=var, max_iter=MAXIT)
    o = observables_all(r.state, local_h(1.0, var))
    d31[var] = {"E": o["energy"], "dev": o["energy"] - REF["E_g1"], "sx": o["sigmax"]}
# h̃（及 ħ 对照）的 τ 扫描：schedule 逐级细化到目标 τ
for var in ["firstsite", "divided"]:
    series = []
    schedules = [(0.05,), (0.05, 0.01), (0.05, 0.01, 0.002), (0.05, 0.01, 0.002, 0.0005)]
    for sch in schedules:
        r = anneal(g=1.0, Ds=6, seed=0, variant=var, taus=sch, max_iter=MAXIT)
        e = r.history[-1]["energy"]
        series.append({"tau_end": sch[-1], "E": e, "dev": e - REF["E_g1"]})
    d31[f"{var}_tau_scan"] = series
summary["s31d"] = d31
print("3.1d done", flush=True)

# ======================= 校检 4 + 3.3：g=0.428 主结果 =======================
resm = run_anneal(f"main_g0.428_Ds6_seed0_maxit{MAXIT}", g=0.428, Ds=6, seed=0,
                  max_iter=MAXIT)
om = obs_of(resm, 0.428)
Gm = om["schmidt"]
gdiff = float(max(np.max(np.abs(Gm[r] - Gm[(r + 1) % 3])) for r in range(3)))
summary["check4"] = {"max_componentwise_G_diff": gdiff, "ref": 1e-4,
                     "G0": Gm[0].tolist(), "G1": Gm[1].tolist(), "G2": Gm[2].tolist()}
summary["main_g0428"] = {
    "E": om["energy"], "E_ref": REF["E_g0428"], "E_dev": om["energy"] - REF["E_g0428"],
    "sx": om["sigmax"], "sx_ref": REF["sx_g0428"], "sz": om["sigmaz"],
    "S": om["entropy"], "schmidt": [g.tolist() for g in Gm],
    "entanglement_spectrum": [(-np.log(g[g > 1e-300])).tolist() for g in Gm],
    "bond_dims": om["bond_dims"], "n_iter": resm.n_iter,
    "wall_time": resm.wall_time,
    "sx_mean": float(np.mean(om["sigmax"])),
}
print("main done", flush=True)

# 3.3(b)：收敛判据分析——dG0 vs 能量 vs Schmidt 谱稳定性（τ=0.001 档末段）
hist = resm.history
tail = [h for h in hist if h["tau"] == 0.001][-2000:]
E_tail = np.array([h["energy"] for h in tail])
dG_tail = np.array([h["dG0"] for h in tail])
summary["s33b"] = {
    "dG0_tail_min": float(dG_tail.min()), "dG0_tail_last": float(dG_tail[-1]),
    "dE_tail_max_step": float(np.max(np.abs(np.diff(E_tail)))),
    "dE_tail_last2k": float(E_tail[-1] - E_tail[0]),
    "reached_tol": bool(dG_tail[-1] < 1e-10),
    "note": "dG0 慢（三临界点），但能量步进变化 ~1e-12：观测量已稳定，G0 单分量判据过严",
}
print("3.3b done", flush=True)

# ======================= 3.4(a)：Ds 扫描 + 3.4(d)：异常多种子 =======================
scan = {}
for Ds in ([2, 6] if QUICK else [2, 4, 6, 8]):
    r = anneal(g=0.428, Ds=Ds, seed=0, max_iter=MAXIT)
    o = observables_all(r.state, local_h(0.428))
    scan[Ds] = {"E": o["energy"], "sx": float(np.mean(o["sigmax"])),
                "S": float(np.mean(o["entropy"])), "n_iter": r.n_iter}
# Ds=12 对称分支（主线的延续）
r12s = anneal(g=0.428, Ds=12, seed=0, max_iter=8000)
o12s = observables_all(r12s.state, local_h(0.428))
scan[12] = {"E": o12s["energy"], "sx": float(np.mean(o12s["sigmax"])),
            "S": float(np.mean(o12s["entropy"])), "branch": "symmetric", "n_iter": r12s.n_iter}
summary["s34a"] = scan

seeds = [0, 1, 2] if QUICK else [0, 1, 2, 3, 4, 5, 6, 7]
anom = []
for sd in seeds:
    r = anneal(g=0.428, Ds=12, seed=sd, symmetric_init=False, max_iter=8000)
    o = observables_all(r.state, local_h(0.428))
    anom.append({"seed": sd, "E": o["energy"], "sx": float(np.mean(o["sigmax"])),
                 "sx_sites": o["sigmax"], "sz_absmax": float(np.max(np.abs(o["sigmaz"]))),
                 "S": float(np.mean(o["entropy"])), "n_iter": r.n_iter})
    print(f"  anomaly seed {sd}: E={o['energy']:.9f} sx={np.mean(o['sigmax']):.6f} "
          f"|sz|max={np.max(np.abs(o['sigmaz'])):.3f}", flush=True)
summary["s34d"] = {"runs": anom, "ref_anomaly": REF["anomaly_Ds12"]}
np.savez(DATA / f"s34_anomaly_Ds12_g0.428_maxit8000.npz",
         seeds=seeds,
         E=np.array([a["E"] for a in anom]),
         sx=np.array([a["sx"] for a in anom]),
         sz_absmax=np.array([a["sz_absmax"] for a in anom]),
         S=np.array([a["S"] for a in anom]))
print("3.4 done", flush=True)

# ======================= 校检 6：ED =======================
ed_vals = {N: ed_energy_density(0.428, N) for N in (8, 10, 12)}
ed_fit = ed_extrapolate(0.428, (8, 10, 12))
summary["check6"] = {
    "ED_E_over_N": ed_vals,
    "ED_dev_from_ref": {N: ed_vals[N] - REF["ED0428"][N] for N in ed_vals},
    "e_inf": ed_fit["e_inf"], "e_b": ed_fit["e_b"], "a": ed_fit["a"],
    "e_inf_ref": -1.011752,
    "iTEBD_minus_einf": summary["main_g0428"]["E"] - ed_fit["e_inf"],
}
print("check6 done", flush=True)

summary["_meta"] = {
    "maxit_per_level": MAXIT, "quick": QUICK,
    "wall_time_total": time.perf_counter() - T0,
    "numpy": np.__version__,
}
(DATA.parent / "summary_m3m4.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False, default=float))
print(f"ALL DONE in {time.perf_counter() - T0:.0f}s -> results/summary_m3m4.json")
