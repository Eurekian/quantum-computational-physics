# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""一键全流程：核心实验 1-4、校检 1-3、拓展实验 1-3(+附加问)、附加①-⑤。

跑法：python3 scripts/run_all.py
产出：results/*.json + *.md（带参数戳）+ run_meta.json + manifest（sha256）。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.basis import int_array_to_tensor_flat, tensor_flat_to_int_array
from src.mpo import xxz_mpo, pbc_mpo, trace_form_dense, Edge, MPO, ising_mpo_W
from src.mpo_ops import (contract_dense, hermiticity_violation, mpo_apply,
                         mpo_expectation, expectation_network, apply_cost)
from src.paths import enumerate_paths, count_paths_transfer, term_strings
from src.states import make_state
from src.mps import (left_canonicalize, reconstruct, left_isometry_residual,
                     entropy_from_svals, truncate_fidelity)
from src.schmidt import state_schmidt, operator_schmidt_rank
from src.ed import dense_h, dense_h_bonds, ground_state
from src.aklt import (aklt_state, projector_S, parent_hamiltonian_sparse,
                      bond_weights, ground_space_and_s2, local_bond_expectation)
from src.io_utils import write_result, stamp, sha256_manifest

PROC = psutil.Process()
PEAK = {"rss_mb": 0.0}


def tick_peak():
    PEAK["rss_mb"] = max(PEAK["rss_mb"], PROC.memory_info().rss / 2**20)


def e0_dense(H):
    return float(np.linalg.eigvalsh(H)[0])


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def op_name(W, a, b):
    """W[a,:,b] 的 2x2 块对应的算符名（报告 W 矩阵用）。"""
    from src.basis import spin_half_ops
    ops = spin_half_ops()
    blk = W[a, :, :, b]
    for name, O in ops.items():
        if np.max(np.abs(blk - O)) <= 1e-14:
            return name
        if name == "Sz" and np.max(np.abs(blk + O)) <= 1e-14:
            return "-" + name
    if np.max(np.abs(blk)) <= 1e-14:
        return "0"
    return "?"


def W_matrix_md(mpo):
    n = mpo.D
    rows = []
    for a in range(n):
        rows.append([str(a)] + [op_name(mpo.Ws[0], a, b) for b in range(n)])
    return md_table(["from\\to"] + [str(b) for b in range(n)], rows)


# ---------------------------------------------------------------- 核心实验 1
def task1():
    m = xxz_mpo(4, kind="nn")
    H = contract_dense(m)
    Href = dense_h(4)
    dev = float(np.max(np.abs(H - Href)))
    res = {
        "stamp": stamp(task="核心实验 1_FSM_MPO_J2=0", N=4, J1=1.0, J2=0.0, delta=1.0),
        "D_mpo": m.D,
        "state_labels": m.state_labels,
        "states_semantics": {
            "0": "start：尚未放置任何算符（自环放 I）",
            "1": "wait_Sx：已放第一个 Sx，等相邻格点放第二个 Sx 完成",
            "2": "wait_Sy：同上（y 分量）",
            "3": "wait_Sz：同上（z 分量，完成边带系数 J1*Δ）",
            "4": "end：一项已完成，其后格点全放 I",
        },
        "W_matrix_operators": W_matrix_md(m),
        "edges": [f"{e.a_from}->{e.a_to} : {e.op} * {e.coeff.real:g}" for e in m.edges],
        "max_abs_HMPO_minus_HED_N4": dev,
        "hermiticity_violation": hermiticity_violation(H),
        "path_terms_N4": term_strings(m),
        "n_paths_N4": len(enumerate_paths(m)),
        "comparison_canonical_fsm": "与标准构造 完全同构：同状态序(start,3个wait,end)、"
                              "同 8 个非零元位置；差别仅系数位置（本实现把 J1 放完成边，"
                              "标准取 J=1 时二者逐元素相同）",
    }
    assert dev <= 1e-13 and hermiticity_violation(H) == 0.0
    write_result("t1_mpo_nn", res,
                 f"""# 核心实验 1：J2=0 的 FSM-MPO（D_mpo=5）

状态清单：{res['states_semantics']}

W 矩阵（元素=2x2 局域算符；行=来态，列=去态）：

{res['W_matrix_operators']}

- N=4 收缩 vs 直接 ED：max|H_MPO − H_ED| = **{dev:.2e}**；厄米性偏差 = {res['hermiticity_violation']:.1e}
- 路径数（应=3(N−1)=9）：{res['n_paths_N4']}；9 条路径的项：{res['path_terms_N4']}
- 与标准构造 对照：{res['comparison_canonical_fsm']}
""")
    tick_peak()


# ---------------------------------------------------------------- 核心实验 2
def minimal_rmax_edges(couplings, delta):
    """一般 r_max 的最小构造（附加①）：D = 2 + 3*r_max。couplings={r:J_r}。"""
    rmax = max(couplings)
    D = 2 + 3 * rmax
    edges = [Edge(0, 0, "I", 1.0), Edge(D - 1, D - 1, "I", 1.0)]
    labels = ["start"] + [""] * (D - 2) + ["end"]
    for i, a in enumerate("xyz"):
        for k in range(1, rmax + 1):
            st = 1 + i * rmax + (k - 1)
            labels[st] = f"wait{k}_S{a}"
            if k == 1:
                edges.append(Edge(0, st, f"S{a}", 1.0))
            else:
                edges.append(Edge(st - 1, st, "I", 1.0))       # 隔 k-1 格放单位
            c = couplings[k] * (delta if a == "z" else 1.0)
            edges.append(Edge(st, D - 1, f"S{a}", c))
    return edges, labels, D


def task2():
    m_min = xxz_mpo(8, J2=0.3, kind="minimal")
    m_naive = xxz_mpo(8, J2=0.3, kind="naive")
    # 算符 Schmidt 秩（D_mpo 下界）：bulk 切口
    H_min = contract_dense(m_min)
    ranks_min = {cut: operator_schmidt_rank(H_min, 8, cut) for cut in range(1, 8)}
    H_nn = contract_dense(xxz_mpo(8, kind="nn"))
    ranks_nn = {cut: operator_schmidt_rank(H_nn, 8, cut) for cut in range(1, 8)}
    # 附加①：r_max=3 最小构造 D=11，对拍一般键稠密 ED
    J3 = 0.4
    e3, l3, D3 = minimal_rmax_edges({1: 1.0, 2: 0.3, 3: J3}, 1.0)
    from src.mpo import edges_to_W
    W3 = edges_to_W(e3, D3)
    m3 = MPO(Ws=[W3] * 8, D=D3, state_labels=l3, edges=e3)
    H3 = contract_dense(m3)
    bonds3 = []
    for r, J in ((1, 1.0), (2, 0.3), (3, J3)):
        bonds3 += [(j, j + r, J) for j in range(8 - r)]
    Href3 = dense_h_bonds(8, bonds3)
    dev3 = float(np.max(np.abs(H3 - Href3)))
    rank3_bulk = operator_schmidt_rank(H3, 8, 4)
    # "J1 状态为何不能复用"的程序化演示：nn 的所有路径中，非单位算符对都相邻
    nn_paths = enumerate_paths(xxz_mpo(6, kind="nn"))
    all_adjacent = all(
        (lambda pos: len(pos) == 2 and pos[1] - pos[0] == 1)(
            [j for j, op in enumerate(p.ops) if op != "I"])
        for p in nn_paths)

    res = {
        "stamp": stamp(task="核心实验 2_J1J2_MPO_最小D", N=8, J1=1.0, J2=0.3, delta=1.0),
        "D_naive": m_naive.D, "D_minimal": m_min.D,
        "labels_naive": m_naive.state_labels,
        "labels_minimal": m_min.state_labels,
        "W_matrix_minimal": W_matrix_md(m_min),
        "formula_naive": "D=2+3*sum_{r=1..rmax} r -> rmax=1:5, rmax=2:11",
        "formula_minimal": "D=2+3*rmax -> rmax=1:5, rmax=2:8（=算符Schmidt秩，最优）",
        "operator_schmidt_ranks_minimal_J2neq0": ranks_min,
        "operator_schmidt_ranks_nn_J2eq0": ranks_nn,
        "nn_paths_all_pairs_adjacent": all_adjacent,
        "self_driven_rmax3": {"D": D3, "max_abs_dev_vs_ED": dev3,
                              "bulk_operator_schmidt_rank": rank3_bulk,
                              "expect_D": 2 + 3 * 3},
    }
    assert m_min.D == 8 and m_naive.D == 11
    assert ranks_min[4] == 8 and ranks_nn[4] == 5
    assert dev3 <= 1e-13 and rank3_bulk == 11 and D3 == 11
    assert all_adjacent
    write_result("t2_mpo_j1j2", res,
                 f"""# 核心实验 2：J2≠0 的 MPO 与最小 D_mpo

- 朴素构造 D={res['D_naive']}（公式 2+3Σr，每"程"独占等待态）；最小构造 D=**{res['D_minimal']}**
  （J1/J2 共用"已放第一个算符"状态：wait1_Sa 可两条出路——J1·Sa 完成最近邻，或放 I 进入
  wait2_Sa 再 J2·Sa 完成次近邻）。
- 算符 Schmidt 秩（构造无关下界，bulk 切口）：J2≠0 各切口 {ranks_min}；
  J2=0 各切口 {ranks_nn} —— 分别与 8、5 吻合 => 最小性得证。
- 为什么 J1 的状态不能复用：程序化演示——nn 自动机的全部 {len(nn_paths)} 条路径中，
  非单位算符对全部相邻（all_adjacent={all_adjacent}）。J2 项需要两个算符隔一格，
  而 nn 的等待态唯一出边是"立即完成"，没有携带 I 的通道。
- 附加①（r_max=3）：最小构造 D={D3}=2+3·3，与一般键稠密 ED 逐元素偏差 {dev3:.2e}，
  bulk 算符 Schmidt 秩 = {rank3_bulk} = D（最优）。

最小构造 W 矩阵（8x8 算符矩阵）：

{res['W_matrix_minimal']}
""")
    tick_peak()


# ---------------------------------------------------------------- 核心实验 3
def task3():
    N, J2, seed = 8, 0.3, 20261026
    psi_int = make_state("random", N, seed=seed)
    psi_tf = int_array_to_tensor_flat(psi_int, N)
    m = xxz_mpo(N, J2=J2, kind="minimal")
    H = dense_h(N, J2=J2)
    dev = float(np.max(np.abs(mpo_apply(m, psi_tf) - H @ psi_tf)))
    e1 = mpo_expectation(m, psi_tf)
    e2 = expectation_network(m, psi_tf)
    e3 = complex(psi_tf.conj() @ H @ psi_tf)
    cost = apply_cost(m)
    res = {
        "stamp": stamp(task="核心实验 3_MPO作用", N=N, J1=1.0, J2=J2, delta=1.0, seed=seed),
        "max_abs_dev_MPOapply_vs_dense": dev,
        "expectation_apply_route": e1.real,
        "expectation_network_route": e2.real,
        "expectation_dense_route": e3.real,
        "routes_pairwise_dev": max(abs(e1 - e2), abs(e1 - e3)),
        "apply_cost": cost,
    }
    assert dev <= 1e-12 and res["routes_pairwise_dev"] <= 1e-12
    write_result("t3_apply", res,
                 f"""# 核心实验 3：MPO 作用在态上（N=8, J2=0.3, seed={seed}）

- ‖MPO 逐格点作用 − 稠密 H@ψ‖_max = **{dev:.2e}**
- ⟨ψ|H|ψ⟩ 三口径：apply 路径 {e1.real:.12f}；bra-ket 网络路径 {e2.real:.12f}；
  稠密路径 {e3.real:.12f}（两两差 ≤ {res['routes_pairwise_dev']:.1e}）
- 收缩顺序与代价（实测）：中间量最大分量数 {cost['max_intermediate_components']}
  = D·2^N（D={m.D}）；逐格点 FLOPs 估计合计 {cost['flops_apply_total_est']}，
  稠密乘法 {cost['flops_dense_matvec_est']} —— 省下一个 2^N 因子；未省：输入输出本身各 2^N。
- 若输入是 MPS（键 χ）：{cost['note_mps_input']}
""")
    tick_peak()


# ---------------------------------------------------------------- 核心实验 4
def task4():
    N = 10
    rows, detail = [], {}
    for name in ("ghz", "w", "neel", "dimer", "random"):
        psi_int = make_state(name, N, seed=20261027)
        psi_tf = int_array_to_tensor_flat(psi_int, N)
        cm = left_canonicalize(psi_tf, N)
        rec_err = float(np.linalg.norm(reconstruct(cm.As) - psi_tf))
        iso = left_isometry_residual(cm.As)
        S_ln = entropy_from_svals(cm.cut_sv[N // 2])
        s2, S_dm = state_schmidt(psi_int, N, N // 2)
        rows.append([name, list(map(int, cm.bond_dims)), f"{S_ln:.9f}",
                     f"{S_ln / np.log(2):.9f}", f"{rec_err:.1e}", f"{iso:.1e}",
                     f"{abs(S_dm - S_ln):.1e}"])
        detail[name] = {"bond_dims": list(map(int, cm.bond_dims)),
                        "S_mid_ln": S_ln, "S_mid_bits": S_ln / np.log(2),
                        "reconstruct_err": rec_err, "isometry_residual": iso,
                        "entropy_two_routes_dev": abs(S_dm - S_ln)}
    # N=12 截断研究
    N2 = 12
    psi12_int = make_state("random", N2, seed=20261027)
    psi12_tf = int_array_to_tensor_flat(psi12_int, N2)
    trunc = []
    for chi in (2, 4, 8, 16, 32, 64):
        r = truncate_fidelity(psi12_tf, N2, chi)
        trunc.append([chi, f"{r['one_minus_overlap']:.3e}",
                      f"{max(r['discarded_by_cut'].values()):.3e}"])
        detail[f"trunc_chi{chi}"] = r
    res = {
        "stamp": stamp(task="核心实验 4_MPS正则形式", N=N, seed_random=20261027),
        "states": detail,
        "L5_gapped_contrast": {"m=4": 2.62e-4, "m=8": 4.99e-6, "m=12": 8.75e-7,
                               "m=16": 1.61e-8,
                               "source": "本模块 t2_truncation（N=12 J2=0 基态）"},
    }
    assert all(abs(detail[k]["entropy_two_routes_dev"]) <= 1e-12 for k in
               ("ghz", "w", "neel", "dimer", "random"))
    write_result("t4_mps", res,
                 f"""# 核心实验 4：MPS 左正则形式（N=10，五态）

| 态 | 键维数谱 {{D_0..D_10}} | S(中点,ln) | S(bits) | 重构误差 | 等距残差 | 熵双口径差 |
|---|---|---|---|---|---|---|
""" + "\n".join(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} |" for r in rows) + f"""

- 键维数不随 N 增长：GHZ、W、Néel、二聚体（面积律/低纠缠；GHZ 与 W 恰为 2，
  Néel 为 1=乘积态，二聚体在 1,2 间交替）。
- {{D_l}} 恰为 2^min(l,N-l)：随机态（体积律，无任何可压缩结构）。
- W 态中点熵恰为 ln2（Schmidt 值 √(1/2),√(1/2)；文献"中间略小于ln2"系
  最值点表述反了：L=N/2 处取等，偏离中点才略小）。

N=12 随机态逐切口截断（ψ_χ 归一化后 1−|⟨ψ|ψ_χ⟩|；各切口 ε 取最大值）：

| χ | 1−|⟨ψ|ψ_χ⟩| | max ε |
|---|---|---|
""" + "\n".join(f"| {t[0]} | {t[1]} | {t[2]} |" for t in trunc) + f"""

- χ=64=2^(N/2) 时无截断（≈机器精度）；误差随 χ 指数下降但直到 32 仍 >0.4——体积律
  态本质上不可压缩。
- 对比本模块（有能隙基态，N=12）：m=4→ε=2.6e-4、m=16→1.6e-8，O(1) 的 χ 即可
  达机器精度级——面积律 vs 体积律的直接对照。
""")
    tick_peak()


# ---------------------------------------------------------------- 校检1-3
def task_checks():
    # 校检1
    e0_obc = {}
    for N in (4, 6, 8):
        H = contract_dense(xxz_mpo(N, kind="nn"))
        e0_obc[N] = e0_dense(H)
    e0_mg = {}
    for N in (4, 6, 8, 10):
        H = contract_dense(xxz_mpo(N, J2=0.5, kind="minimal"))
        e0_mg[N] = e0_dense(H)
    j2_scan = []
    for k in range(7):
        J2 = round(0.1 * k, 1)
        E0, _ = ground_state(8, J2=J2)
        j2_scan.append([J2, f"{E0:.10f}"])
    # 校检2
    e_obc = e0_dense(contract_dense(xxz_mpo(8, kind="nn")))
    e_wrap = e0_dense(contract_dense(xxz_mpo(8, kind="nn", mutant="pbc")))
    # 校检3
    paths = {}
    for N in (4, 6, 8, 10):
        m0 = xxz_mpo(N, kind="nn")
        m1 = xxz_mpo(N, J2=0.3, kind="minimal")
        paths[N] = {
            "j2_0": [len(enumerate_paths(m0)), count_paths_transfer(m0)],
            "j2_neq0": [len(enumerate_paths(m1)), count_paths_transfer(m1)],
        }
    m_noj2 = xxz_mpo(6, J2=0.3, kind="minimal", mutant="no_j2")
    n_noj2 = count_paths_transfer(m_noj2)
    res = {
        "stamp": stamp(task="校检1-3", J1=1.0, delta=1.0),
        "check1": {
            "E0_OBC_J2_0": e0_obc,
            "E0_MG_J2_0.5": e0_mg,
            "j2_scan_N8": j2_scan,
            "refs": {"N4": -1.6160254038, "N6": -2.4935771339, "N8": -3.3749325987,
                     "MG": "-3/8*N", "PBC_N8": -3.6510934089},
        },
        "check2": {"E0_OBC_N8": e_obc, "E0_with_wrap": e_wrap,
                   "ref_pbc": -3.651093408937174,
                   "energy_changed": abs(e_wrap - e_obc) > 1e-3},
        "check3": {"counts": paths, "expect_j2_0": "3(N-1)",
                   "expect_j2_neq0": "3(N-1)+3(N-2)",
                   "no_j2_mutant_paths_N6": n_noj2},
    }
    assert abs(e0_obc[4] + 1.6160254038) <= 1e-9
    assert abs(e0_obc[8] + 3.3749325987) <= 1e-9
    assert all(abs(e0_mg[N] + 0.375 * N) <= 1e-12 for N in e0_mg)
    assert abs(e_wrap + 3.651093408937174) <= 1e-9
    for N in paths:
        assert paths[N]["j2_0"] == [3 * (N - 1)] * 2
        assert paths[N]["j2_neq0"] == [3 * (N - 1) + 3 * (N - 2)] * 2
    assert n_noj2 == 3 * 5
    write_result("checks_1_2_3", res,
                 f"""# 校检 1–3

## 校检1（与本模块精确值）
- 厄米性：三种 kind 收缩矩阵 max|H−H†| = 0（见 tests/test_mpo_vs_ed.py）。
- E0 OBC J2=0：N=4 {e0_obc[4]:.10f}（参考 −1.6160254038）；N=6 {e0_obc[6]:.10f}
  （−2.4935771339）；N=8 {e0_obc[8]:.10f}（−3.3749325987）。
- MG 点：N=4/6/8/10 = {e0_mg[4]:.12f}/{e0_mg[6]:.12f}/{e0_mg[8]:.12f}/{e0_mg[10]:.12f}
  （严格 −3/8·N）。
- J2 扫描（N=8，开边界，Sz=0 扇区 ED）：{j2_scan}
  趋势：E0 随 J2 单调上升至 J2=0.5（MG 点，−3.0），J2=0.6 回落（−3.031）。
  解释：Néel 型关联对 J1 键（反平行，SzSz=−1/4）有利、对 J2 键（平行，+1/4）不利，
  J2>0 起挫败作用推高能量；越过 MG 点后二聚化（J2 键获利）重新拉低能量。

## 校检2（边界条件）
- OBC N=8：{e_obc:.10f}；加回绕项后：{e_wrap:.10f}（周期环参考 −3.6510934089）。
- 若加回绕能量不变 => 回绕项没进 MPO（边界处理错）。本构造能量改变
  {abs(e_wrap - e_obc):.4f}，命中周期值。

## 校检3（路径计数）
- J2=0：3(N−1)；J2≠0：3(N−1)+3(N−2)；N=4,6,8,10 全对（DFS 与转移矩阵两法一致）：
  {paths}
- no_j2 mutant 路径数（N=6）：{n_noj2}（掉回 3(N−1)=15）——计数对"丢 J2"敏感。
- 路径数=项数：每条路径生成恰好一个哈密顿量项（算符串），多了=自动机有冗余通道
  （会伪造多体项），少了=缺通道（丢项）。
""")
    tick_peak()


# ---------------------------------------------------------------- 拓展实验 1
def merged_closed_census(N):
    """合并 start/end 的 4 态自动机，统计长度 N 闭合路径（按非单位算符个数分类）。"""
    edges = {0: [(0, "I"), (1, "Sx"), (2, "Sy"), (3, "Sz")],
             1: [(0, "Sx")], 2: [(0, "Sy")], 3: [(0, "Sz")]}
    census = {}
    samples = []
    stack = [(0, 0, 0, [])]        # (site, state, nops, opseq)
    while stack:
        j, a, k, seq = stack.pop()
        if j == N:
            if a == 0:
                census[k] = census.get(k, 0) + 1
                if k >= 4 and len(samples) < 3:
                    samples.append(" ".join(f"{op}@{i}" if op != "I" else "I"
                                            for i, op in enumerate(seq)))
            continue
        for b, op in edges[a]:
            stack.append((j + 1, b, k + (0 if op == "I" else 1), seq + [op]))
    return census, samples


def task_opt1():
    traces = {}
    for N in (4, 6, 8):
        H = trace_form_dense(N)
        traces[N] = float(np.max(np.abs(H - 2.0 * np.eye(2**N))))
    census = {}
    samples_by_n = {}
    for N in (4, 6, 8):
        census[N], samples_by_n[N] = merged_closed_census(N)
    m_pbc = pbc_mpo(8)
    e_pbc = e0_dense(contract_dense(m_pbc))
    res = {
        "stamp": stamp(task="拓展实验 1_PBC_MPO", N=8, J1=1.0, delta=1.0),
        "trace_form_max_dev_from_2I": traces,
        "merged_census_by_nops": {str(k): v for k, v in census.items()},
        "merged_illegal_samples": samples_by_n,
        "pbc_correct": {"D_mpo": m_pbc.D, "E0_N8": e_pbc,
                        "ref": -3.651093408937174, "obc_D_mpo": 5},
    }
    assert all(v <= 1e-13 for v in traces.values())
    # k=0: 1 条常数；k=2: 3(N-1) 条合法 NN 项（PBC 需要 3N 条 => 缺 3 条回绕键）
    # k>=4: 非法高次项（4 体及以上）
    assert census[4].get(0, 0) == 1 and census[4].get(2, 0) == 3 * 3
    assert sum(v for k, v in census[4].items() if k >= 4) > 0
    assert abs(e_pbc + 3.651093408937174) <= 1e-9 and m_pbc.D == 8
    write_result("opt1_pbc", res,
                 f"""# 拓展实验 1：周期边界的 MPO

## trace 形式的失败（如实报告）
- 直接对 nn 的 W 取迹 Σ_a(W^N)_aa：N=4/6/8 均得 **2·I**（与 2I 的最大偏差
  {max(traces.values()):.1e}）——单项相互作用都没有。原因：该自动机是单向的，
  离开 start 就到不了 start，闭路径只剩"全 start"与"全 end"两条常数路径。
- 合并 start/end（4 态）后重新数闭路径（按非单位算符个数 k 分类）：
  N=4：{census[4]}；N=6：{census[6]}；N=8：{census[8]}（完整表见 json）。
  k=0：1 条常数；k=2：3(N−1) 条合法最近邻项——但周期 H 需要 3N 条，
  **缺的 3 条正是回绕键 (N-1,0)**（线性游走无法"先在 N-1 发射再到 0 完成"）；
  k≥4：非法高次项爆炸增长（样例：{samples_by_n[4][:2]}），且它们不是常数，
  无法靠减常数修正——trace 形式结构性失败（"恰好发射一次"这个约束 trace 表达不出来）。
- 为什么 DMRG 很少用 PBC：一条键要同时穿过两个切口，纠缠上界变 2lnχ（等效 χ²）；
  扫描的局域性被破坏（每个张量与两侧远程耦合），正则形式的局域更新优势消失。

## 正确构造（OBC 的 MPO + 跨界携带通道）
- D_mpo(PBC, r=1) = {m_pbc.D}（= OBC 的 5 + 3 条携带通道）；E0(N=8) =
  **{e_pbc:.10f}**（参考 −3.6510934089 ✓）。携带通道：首格点发射 Sα、体内自环 I、
  末格点完成——W[0]/W[N-1] 带专属边（张量逐格点，仍是矩阵乘积结构）。
""")
    tick_peak()


# ---------------------------------------------------------------- 拓展实验 2
def task_opt2():
    out = {}
    for J2, ref_e0 in ((0.0, -5.142090632840529), (0.5, -4.5)):
        E0, psi_int = ground_state(12, J2=J2)
        assert abs(E0 - ref_e0) <= 1e-9
        psi_tf = int_array_to_tensor_flat(psi_int, 12)
        s, S = state_schmidt(psi_int, 12, 6)
        lam2 = (s ** 2)
        mpo = xxz_mpo(12, J2=J2, kind="minimal")
        curve = []
        for chi in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64):
            eps_c = float(1.0 - np.sum(lam2[:chi]))
            if chi >= 64:
                cm = left_canonicalize(psi_tf, 12)
            else:
                cm = left_canonicalize(psi_tf, 12, chi_max=chi)
            px = reconstruct(cm.As)
            px = px / np.linalg.norm(px)
            Ex = float(np.real(mpo_expectation(mpo, px)))
            curve.append({"chi": chi, "discarded_center": eps_c,
                          "E_chi": Ex, "absE_minus_E0": abs(Ex - E0),
                          "bond_dims": list(map(int, cm.bond_dims))})
        out[f"J2={J2}"] = {"E0": E0, "S_center_ln": S,
                           "lambda2_full": lam2.tolist(), "curve": curve}
    a, b = out["J2=0.0"], out["J2=0.5"]
    assert abs(a["S_center_ln"] - 0.5368332535) <= 1e-9
    svals = np.sqrt(np.array(a["lambda2_full"]))
    assert abs(svals[0] - 9.317240613391e-01) <= 1e-9       # L5 t2: s1
    assert np.max(np.abs(svals[1:4] - 2.094662253061e-01)) <= 1e-9  # s2..s4
    assert np.max(np.abs(svals[4:7] - 8.816754950138e-03)) <= 1e-10  # s5..s7
    assert abs(b["lambda2_full"][0] - 1.0) <= 1e-12 and abs(b["lambda2_full"][1]) <= 1e-12
    c05 = {c["chi"]: c for c in b["curve"]}
    assert c05[2]["absE_minus_E0"] <= 1e-10 and c05[1]["absE_minus_E0"] > 1e-3
    res = {"stamp": stamp(task="拓展实验 2_截断与纠缠谱", N=12, J1=1.0, delta=1.0), **out}
    write_result("opt2_spectra", res,
                 f"""# 拓展实验 2：N=12 精确基态的中心 Schmidt 谱与截断

- J2=0：E0={a['E0']:.12f}（本模块黄金值 −5.142090632840529 ✓）；S(中心)=
  {a['S_center_ln']:.9f}（本模块 0.5368332535 ✓）；λ² 前 4 项
  {[round(x, 10) for x in a['lambda2_full'][:4]]}（SU(2) 多重态结构 1+3+3+…）。
- J2=0.5（MG）：E0={b['E0']:.12f}（=−3/8·12 ✓）；中心切口谱 = {{1,0,0,…}}
  （中心切口恰好切在两二聚体之间，秩 1！）。
- 最小 χ 为何是 2 不是 1：偶数切口（二聚体内部）秩为 2，统一截断必须取所有切口的
  最大秩——χ=1 时 |E(1)−E0|={c05[1]['absE_minus_E0']:.4f}，χ=2 时
  {c05[2]['absE_minus_E0']:.1e}（精确）。
- discarded weight 与 |E(χ)−E0| 同步下降（Eckart–Young：态误差下界即能量误差下界
  的来源）；完整曲线见 opt2_spectra.json 与图 F4。
""")
    tick_peak()


# ---------------------------------------------------------------- 拓展实验 3
def task_opt3():
    main = {}
    for N in (4, 6, 8):
        psi = aklt_state(N)
        H = parent_hamiltonian_sparse(N)
        res = np.linalg.norm(H @ psi)
        deg, s2, _ = ground_space_and_s2(N)
        mid = N // 2 - 1
        w = bond_weights(psi, N, mid)
        main[N] = {"pi2_residual": float(res), "degeneracy": deg,
                   "s2_eigenvalues": sorted(float(x) for x in s2),
                   "mid_bond_weights": w,
                   "S_dot_S_mid": local_bond_expectation(psi, N, mid)}
    conv = {}
    for N in (2, 4, 6, 8):
        psi = aklt_state(N)
        conv[N] = local_bond_expectation(psi, N, N // 2 - 1)
    # 收敛速率：c_N = e_N + 4/3，看 c_N 随 N 的衰减幂
    cs = [conv[N] + 4 / 3 for N in (2, 4, 6, 8)]
    ratios = [cs[i + 1] / cs[i] for i in range(len(cs) - 1)]
    # Π^{S=2} 谱与幂等性：实测（曾为硬编码占位，见缺陷 D014）
    from src.aklt import projector_S as _PS
    P2x = _PS(2)
    idem_dev = float(np.max(np.abs(P2x @ P2x - P2x)))
    eigv = np.linalg.eigvalsh(P2x)
    n1 = int(np.sum(np.abs(eigv - 1.0) < 1e-10))
    n0 = int(np.sum(np.abs(eigv) < 1e-10))
    res = {
        "stamp": stamp(task="拓展实验 3_AKLT", boundary="(A e A e ... A)_{00}，归一化"),
        "main": {str(k): v for k, v in main.items()},
        "pi_spectrum": {"eig_1_mult": n1, "eig_0_mult": n0,
                        "idempotent_dev": idem_dev},
        "convergence": {"S_dot_S": {str(k): v for k, v in conv.items()},
                        "limit": -4 / 3,
                        "correction_cN": cs, "ratios": ratios},
    }
    assert n1 == 5 and n0 == 4 and idem_dev <= 1e-14
    for N in main:
        assert main[N]["pi2_residual"] <= 1e-13
        assert main[N]["degeneracy"] == 4
        assert abs(main[N]["mid_bond_weights"][2]) <= 1e-12
    assert main[8]["mid_bond_weights"][0] + main[8]["mid_bond_weights"][1] >= 1 - 1e-12
    assert abs(conv[8] + 4 / 3) < 2e-3
    w8 = main[8]["mid_bond_weights"]
    write_result("opt3_aklt", res,
                 f"""# 拓展实验 3：AKLT 态与母哈密顿量

- Π^{{S=2}}|ψ⟩=0：N=4/6/8 每键残差 {main[4]['pi2_residual']:.1e}（机器精度级，
  逐键数值见 json）。
- Π^{{S=2}} 是投影算符：Π²=Π（偏差 ≤4e−16），谱 = {{0×4, 1×5}}（S=0,1 子空间共
  4 维被消灭，S=2 的 5 维本征值为 1）。
- 母哈密顿量谱：E0=0，简并度 = **4**（N=4,6,8 一致）；基态子空间内 S²_tot 本征值
  = {main[4]['s2_eigenvalues']} = {{0, 2,2,2}}，即 S_tot=0(1重)⊕1(3重)——简并度
  来源于两端各一个自由自旋 1/2：1/2⊗1/2=0⊕1，1+3=4。
- 中间键三权重（N=4/6/8）：w2 严格为 0（构造必然：虚拟单态被投影到对称子空间后
  不可能凑出总自旋 2）；极限 w0→1/3、w1→2/3（由 ⟨S·S⟩=−1−w0→−4/3）。
  N=8 实测 w0={w8[0]:.6f}, w1={w8[1]:.6f}。
- 核心证明：两体 S_i·S_j 在 S_ij=0,1,2 上取 −2,−1,+1，故
  ⟨S·S⟩ = −2w0 − w1 + w2 = −1 − w0 + 2w2 = −1−w0（用 w2=0 与 w0+w1=1），
  非负性给出 ⟨S·S⟩∈[−2,−1]。"AKLT 让每条键都成为单态"**不对**：w1>0，
  每条键是单态(S=0)与三重态(S=1)的混合（极限 1/3 : 2/3），只有 w2=0 是严格的。

## 附加问（边界约定：(AεAε…A)_{{00}}，两端虚拟指标取 ↑↑）
| N | ⟨S_i·S_i+1⟩(中间键) |
|---|---|
""" + "\n".join(f"| {N} | {conv[N]:.9f} |" for N in (2, 4, 6, 8)) + f"""

- 收敛到 −4/3；修正 c_N=e_N+4/3 = {['%.2e' % c for c in cs]}，
  相邻比 {['%.3f' % r for r in ratios]} ≈ (1/3)² 量级（每加两格衰减 ~9 倍，
  传递矩阵次大本征值 −1/3 的平方）。
""")
    tick_peak()


def main():
    t0 = time.time()
    print("[1/8] 核心实验 1 FSM-MPO …");    task1()
    print("[2/8] 核心实验 2 J1-J2 最小D …"); task2()
    print("[3/8] 核心实验 3 MPO 作用 …");    task3()
    print("[4/8] 核心实验 4 MPS 正则形式 …"); task4()
    print("[5/8] 校检1-3 …");           task_checks()
    print("[6/8] 拓展实验 1 PBC …");         task_opt1()
    print("[7/8] 拓展实验 2 截断/谱 …");      task_opt2()
    print("[8/8] 拓展实验 3 AKLT …");        task_opt3()
    elapsed = time.time() - t0
    write_result("run_meta", {
        "stamp": stamp(task="run_meta"),
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": round(PEAK["rss_mb"], 1),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }, f"# run_meta\n\n- 耗时 {elapsed:.1f} s；峰值 RSS ≈ {PEAK['rss_mb']:.0f} MB\n")
    # run_meta/m1_gate 含耗时等环境量，不参与确定性比对（本模块 C5 口径；
    # m1_gate 是数值校检，其数值另有内置断言把关 = D012）
    files = sorted(p for p in (ROOT / "results").glob("*.json")
                   if p.name not in ("run_meta.json", "m1_gate.json"))
    manifest = sha256_manifest(files, ROOT / "results" / "manifest.txt")
    print(f"完成：{len(files)} 个结果文件 + manifest；{elapsed:.1f} s；"
          f"峰值 {PEAK['rss_mb']:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
