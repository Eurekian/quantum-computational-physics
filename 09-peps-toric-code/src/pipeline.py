# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""一键全流程：3.1–3.4 核心 + 6 条校检 + 3 个拓展，产出 results/*.json 与图。

数据文件不含墙钟时间（约定 C13，保证重跑逐字节一致）；耗时/内存写入
results/run_meta.json（单独文件，允许随次变化）。
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import entropy, excite, ground, lattice, ops, peps
from . import optional_braid, optional_bmps, optional_gauge
from .conventions import VERSION
from ref import ref_bruteforce, ref_dense_ed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def _dump(name: str, obj: dict) -> str:
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
    return path


def stage_31(Lx: int = 3, Ly: int = 3) -> dict:
    """3.1 PEPS 张量、收缩、<A_v>/<B_p>、OBC vs PBC。"""
    Q, C = peps.tensors()
    out = {"Q_nonzeros": int(np.count_nonzero(Q)), "C_nonzeros": int(np.count_nonzero(C)),
           "Q_shape": list(Q.shape), "C_shape": list(C.shape)}
    for pbc, key in ((False, "obc"), (True, "pbc")):
        psi, log, norm = peps.build_peps_state(Lx, Ly, pbc)
        psi_enum = ground.enum_ground_state(Lx, Ly, pbc)
        av = ops.expect_Av(psi, Lx, Ly, pbc)
        bp = ops.expect_Bp(psi, Lx, Ly, pbc)
        n_loops = len(ground.all_cycle_masks(Lx, Ly, pbc))
        out[key] = {
            "N_edges": len(lattice.edges(Lx, Ly, pbc)),
            "nonzero_components": int(np.count_nonzero(psi)),
            "closed_loop_count_src": n_loops,
            "closed_loop_count_formula": 2 ** (len(lattice.edges(Lx, Ly, pbc)) - Lx * Ly + 1),
            "overlap_peps_enum_sq": float(abs(np.dot(psi, psi_enum)) ** 2),
            "max_dev_Av_from_1": max(abs(v - 1.0) for v in av.values()),
            "max_dev_Bp_from_1": max(abs(v - 1.0) for v in bp.values()),
            "energy": ops.energy(psi, Lx, Ly, pbc),
            "Av": {f"({x},{y})": v for (x, y), v in sorted(av.items())},
            "Bp": {f"({x},{y})": v for (x, y), v in sorted(bp.items())},
            "norm_before": norm,
        }
        if pbc:
            with open(os.path.join(RESULTS, "peps_contraction_log_pbc.txt"), "w") as f:
                f.write("\n".join(log) + "\n")
        else:
            with open(os.path.join(RESULTS, "peps_contraction_log_obc.txt"), "w") as f:
                f.write("\n".join(log) + "\n")
    return out


def stage_32(Lx: int = 3, Ly: int = 3) -> dict:
    """3.2 拓扑简并：计数、扇区、W 表、(3,4)、错误标记负向测试。"""
    out = {}
    for (a, b) in [(3, 3), (3, 4)]:
        n, nv, _ = lattice.counts(a, b, True)
        brute = ref_bruteforce.count_and_sectors(a, b, True)
        out[f"{a}x{b}_pbc"] = {
            "N": n, "Nv": nv,
            "loop_count_src": 2 ** ground.cycle_space_dim(a, b, True),
            "loop_count_formula": 2 ** (n - nv + 1),
            "loop_count_bruteforce": brute["closed"],
            "n_sectors_bruteforce": brute["n_sectors"],
            "sector_sizes": {str(k): v for k, v in sorted(brute["sectors"].items())},
        }
    G, info = ground.ground_states_W(Lx, Ly)
    w = lattice.w_loop_masks(Lx, Ly)
    base = np.arange(2 ** (2 * Lx * Ly), dtype=np.int64)
    table = {}
    for (p, q), psi in G.items():        # 键 (p,q) = (<W_y>, <W_x>)
        wx = float(np.dot(psi, psi[base ^ np.int64(w["Wx"])]))
        wy = float(np.dot(psi, psi[base ^ np.int64(w["Wy"])]))
        table[f"(Wx,Wy)=({q:+d},{p:+d})"] = {
            "energy": ops.energy(psi, Lx, Ly, True),
            "norm": float(np.linalg.norm(psi)),
            "Wx_eigen_residual": info["eig_residual"][(p, q)][0],
            "Wy_eigen_residual": info["eig_residual"][(p, q)][1],
        }
    out["W_table"] = table
    out["commutators_GF2"] = ops.commute_report(Lx, Ly, True)
    # 错误标记负向测试（规格 3.2(b) 警告）
    C, S = ground.bad_sigma_x_marked_states(Lx, Ly)
    bad = {}
    for k in sorted(C):
        av = ops.expect_Av(C[k], Lx, Ly, True)
        bp = ops.expect_Bp(C[k], Lx, Ly, True)
        bad[f"class{k}"] = {"sumA": sum(av.values()), "sumB": sum(bp.values()),
                            "E": ops.energy(C[k], Lx, Ly, True)}
    out["wrong_marked_class_states"] = bad
    out["Phi_equals_S00"] = bool(np.max(np.abs(
        ground.phi_four(G) - ground.sector_states(Lx, Ly)[(0, 0)])) < 1e-14)
    return out


def stage_33(Lx: int = 3, Ly: int = 3) -> dict:
    """3.3 激发态。"""
    G_pbc = peps.build_peps_state(Lx, Ly, True)[0]
    G_obc = peps.build_peps_state(Lx, Ly, False)[0]
    paths_same_endpoints = {
        "wrap_len1": [(2, 0, "h")],
        "straight_len2": [(0, 0, "h"), (1, 0, "h")],
        "detour_len6": [(0, 0, "v"), (0, 1, "v"), (0, 2, "h"), (1, 2, "h"),
                        (2, 1, "v"), (2, 0, "v")],
    }
    out = {"paths_same_endpoints_(0,0)-(2,0)": {}, "other_cases": {}}
    for name, path in paths_same_endpoints.items():
        r = excite.excited_analysis(G_pbc, path, Lx, Ly, True)
        out["paths_same_endpoints_(0,0)-(2,0)"][name] = {
            "length": r["path_length"], "E0": r["E0"], "E": r["E"],
            "excitation_energy": r["excitation_energy"],
            "minus_one_vertices": [list(v) for v in r["minus_one_vertices"]],
            "max_dev_Bp": r["max_dev_Bp"]}
    # (0,0)->(1,1) OBC；尺寸无关 3x4 OBC
    r = excite.excited_analysis(G_obc, [(0, 0, "h"), (1, 0, "v")], Lx, Ly, False)
    out["other_cases"]["obc_(0,0)-(1,1)"] = {
        "excitation_energy": r["excitation_energy"],
        "minus_one_vertices": [list(v) for v in r["minus_one_vertices"]]}
    G34 = peps.build_peps_state(3, 4, False)[0]
    r = excite.excited_analysis(G34, [(0, 0, "h"), (1, 0, "h")], 3, 4, False)
    out["other_cases"]["obc_3x4_size_independence"] = {
        "E0": r["E0"], "excitation_energy": r["excitation_energy"]}
    # 弦不可观测：两对路径
    pairs = [
        ([(0, 0, "h"), (1, 0, "v")], [(0, 0, "v"), (0, 1, "h")]),        # 差 = 面(0,0)
        ([(0, 0, "h"), (1, 0, "v"), (1, 1, "v")], [(0, 0, "v"), (0, 1, "v"), (0, 2, "h")]),
    ]
    unobs = []
    for (t1, t2) in pairs:
        psi1 = excite.apply_sigma_z_string(G_pbc, t1, Lx, Ly, True)
        psi2 = excite.apply_sigma_z_string(G_pbc, t2, Lx, Ly, True)
        unobs.append({"inner_product": float(np.dot(psi1, psi2)),
                      "E1": ops.energy(psi1, Lx, Ly, True),
                      "E2": ops.energy(psi2, Lx, Ly, True)})
    out["string_unobservability"] = unobs
    return out


def stage_34(Lx: int = 3, Ly: int = 3) -> dict:
    """3.4 拓扑纠缠熵。"""
    psi_peps = peps.build_peps_state(Lx, Ly, True)[0]
    G, _ = ground.ground_states_W(Lx, Ly)
    S_sec = ground.sector_states(Lx, Ly)
    states = {
        "single_G++": psi_peps,
        "two_state_(G+++G+-)/sqrt2": (G[(1, 1)] + G[(1, -1)]) / np.sqrt(2.0),
        "four_state_Phi": ground.phi_four(G),
        "G+-": G[(1, -1)], "G-+": G[(-1, 1)], "G--": G[(-1, -1)],
        "S00_single_sector": S_sec[(0, 0)], "S11_single_sector": S_sec[(1, 1)],
    }
    out = {}
    for name, psi in states.items():
        entry = {}
        for shift in [(0, 0), (1, 1)]:
            r = entropy.kitaev_preskill(psi, Lx, Ly, shift=shift)
            entry[f"shift{shift}"] = {
                "S": {k: v for k, v in r["S"].items()},
                "gamma": r["gamma"], "dev_from_ln2": r["dev_from_ln2"]}
        out[name] = entry
    regs = entropy.kp_regions(Lx, Ly)
    out["subadditivity_C6"] = {
        f"{a},{b}": entropy.subadditivity(psi_peps, regs[a], regs[b])
        for (a, b) in [("A", "B"), ("A", "C"), ("B", "C"), ("AB", "C")]}
    sv_flat = {}
    for region in ("A", "AB", "ABC"):
        _, sv = entropy.schmidt(psi_peps, regs[region])
        sv_flat[region] = {"rank": int(np.sum(sv > 1e-12)),
                           "flatness_dev": entropy.schmidt_spectrum_flatness(sv)}
    out["schmidt_flatness"] = sv_flat
    out["region_definition_bits"] = regs
    return out


def stage_optional() -> dict:
    return {"opt1_braid": optional_braid.braid_experiment(),
            "opt2_boundary_mps": optional_bmps.optional2_report(),
            "opt3_gauge_4g": optional_gauge.optional3_report()}


def stage_checks() -> dict:
    """校检 1–6 汇总（期望值/实测值/结论/针对错误类型见 verification summary 与文档）。"""
    s31 = stage_31()
    s33 = stage_33()
    s34 = stage_34()
    psi = peps.build_peps_state(3, 3, True)[0]
    checks = {
        "C1_AvBp_all_plusone": {
            "obc": {"devA": s31["obc"]["max_dev_Av_from_1"], "devB": s31["obc"]["max_dev_Bp_from_1"]},
            "pbc": {"devA": s31["pbc"]["max_dev_Av_from_1"], "devB": s31["pbc"]["max_dev_Bp_from_1"]},
            "pass": max(s31["obc"]["max_dev_Av_from_1"], s31["obc"]["max_dev_Bp_from_1"],
                        s31["pbc"]["max_dev_Av_from_1"], s31["pbc"]["max_dev_Bp_from_1"]) < 1e-14},
        "C2_peps_vs_enum": {
            "obc": s31["obc"]["overlap_peps_enum_sq"], "pbc": s31["pbc"]["overlap_peps_enum_sq"],
            "pass": min(s31["obc"]["overlap_peps_enum_sq"],
                        s31["pbc"]["overlap_peps_enum_sq"]) > 1 - 1e-14},
        "C6_subadditivity": {
            k: v["holds"] for k, v in s34["subadditivity_C6"].items()},
    }
    return checks


def run_all() -> dict:
    """全流程入口。数据文件确定性（无时间戳）；run_meta 单独记录耗时。"""
    t0 = time.perf_counter()
    timings = {}

    def timed(name, fn):
        t = time.perf_counter()
        r = fn()
        timings[name] = round(time.perf_counter() - t, 4)
        return r

    data = {"version": VERSION,
            "s31": timed("s31", stage_31),
            "s32": timed("s32", stage_32),
            "s33": timed("s33", stage_33),
            "s34": timed("s34", stage_34),
            "optional": timed("optional", stage_optional)}
    data["checks_summary"] = stage_checks()
    data["checks_summary"]["C3_loop_counts"] = data["s32"]["3x3_pbc"]
    data["checks_summary"]["C4_excitation"] = {
        k: v["excitation_energy"]
        for k, v in data["s33"]["paths_same_endpoints_(0,0)-(2,0)"].items()}
    data["checks_summary"]["C5_gamma"] = {
        k: {s: v[s]["dev_from_ln2"] for s in v}
        for k, v in data["s34"].items() if isinstance(v, dict) and "shift(0, 0)" in v}
    _dump("pipeline_results.json", data)


    _dump("run_meta.json", {"timings_seconds": timings,
                            "total_seconds": round(time.perf_counter() - t0, 4)})
    print(f"[pipeline] done in {time.perf_counter() - t0:.2f}s -> {RESULTS}")
    return data


if __name__ == "__main__":
    run_all()
