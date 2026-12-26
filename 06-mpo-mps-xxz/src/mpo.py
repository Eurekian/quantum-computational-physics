# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""有限状态机（FSM）构造 XXZ 链的 MPO（核心实验 1/2、校检 2/3、拓展实验 1）。

设计原则（规划表 §1）：**Edge 边表是唯一真源**——W 张量、路径枚举（paths.py）、
mutant 注入全部由边表派生。稠密矩阵收缩只在 mpo_ops.contract_dense（仅验证用），
本模块不做任何 2^N 规模的操作。

约定（conventions 0.3 锁定）：
- W[a_from, s_out, s_in, a_to]：行=来态，列=去态；出=bra，入=ket。
- 端点 H = e_start^T W[0] W[1] ... W[N-1] e_end，start=0，end=D-1。
- 状态排序：0=起始；中间态按 (分量 α∈{x,y,z}) × (已等待步数 k=1..r_max)；最后=终止。
- 耦合系数放在"完成"边上（O4）：J1 型完成边 coeff=J1（z 分量 J1*Δ），
  J2 型完成边 coeff=J2（z 分量 J2*Δ）；发射边 coeff=1。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .basis import spin_half_ops, _check_N

__all__ = ["Edge", "MPO", "edges_to_W", "xxz_mpo", "ising_mpo_W",
           "tfim_mpo_W", "pbc_mpo", "trace_form_dense"]

_VALID_OPS = ("I", "Sx", "Sy", "Sz")
_VALID_KINDS = ("nn", "naive", "minimal")
_VALID_MUTANTS = (None, "no_j2", "flip_sign", "wrong_edge", "pbc")


@dataclass(frozen=True)
class Edge:
    """FSM 的一条转移边：从状态 a_from 到 a_to，局域放算符 op、系数 coeff。"""
    a_from: int
    a_to: int
    op: str
    coeff: complex

    def __post_init__(self):
        if self.op not in _VALID_OPS:
            raise ValueError(f"op 必须属于 {_VALID_OPS}，得到 {self.op!r}")


@dataclass(frozen=True)
class MPO:
    """一个具体的 MPO：逐格点 W 张量（OBC 体内均匀；PBC 首尾格点可不同）。

    属性
    ----
    Ws : list[np.ndarray]   长度 N，Ws[j] 形状 (D_{j-1}, d, d, D_j)，复128
    D  : int                体内键维数 D_mpo
    state_labels : list[str] 每个状态的人读标签（报告用）
    edges : list[Edge]      体内（bulk）边表；首尾格点的额外边在 extra_edges
    extra_edges : dict[int, list[Edge]]  {格点: 该格点独有边}（PBC 携带态用）
    """
    Ws: list
    D: int
    state_labels: list
    edges: list
    extra_edges: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return len(self.Ws)


def _check_params(N, J1, J2, delta):
    # 构造本身只占 O(N·D²·d²) 内存：N 上限 200（稠密收缩的 N<=10/12 闸在
    # mpo_ops.contract_dense / trace_form_dense / ed 各自的函数里）
    _check_N(N, 2, 200, "N")
    for name, val in (("J1", J1), ("J2", J2), ("delta", delta)):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} 必须为实数，得到 {type(val).__name__}: {val!r}")
    return float(J1), float(J2), float(delta)


def _coeff(alpha: str, base: float, delta: float) -> float:
    """完成边系数：z 分量带 Δ（O4）。"""
    return base * (delta if alpha == "z" else 1.0)


def edges_to_W(edges, D: int, d: int = 2) -> np.ndarray:
    """边表 -> 单格点 W 张量 (D, d, d, D)。同 (from,to) 的多条边系数累加。"""
    ops = spin_half_ops()
    W = np.zeros((D, d, d, D), dtype=np.complex128)
    for e in edges:
        if not (0 <= e.a_from < D and 0 <= e.a_to < D):
            raise ValueError(f"边状态越界: {e}，D={D}")
        if e.coeff == 0:
            continue
        W[e.a_from, :, :, e.a_to] += e.coeff * ops[e.op]
    return W


def _nn_edges(J1: float, delta: float):
    """J1 通道边表（最近邻，D=5；幻灯片 p25 的结构 + 完成端系数）。"""
    e = [Edge(0, 0, "I", 1.0)]
    for i, a in enumerate(("x", "y", "z")):
        wait = 1 + i                      # 状态 1,2,3 = (α,k=1)
        e.append(Edge(0, wait, f"S{a}", 1.0))          # 发射第一个算符
        e.append(Edge(wait, 4, f"S{a}", _coeff(a, J1, delta)))  # 完成边上放 J1(·Δ)
    e.append(Edge(4, 4, "I", 1.0))
    return e, ["start"] + [f"wait_S{a}" for a in "xyz"] + ["end"]


def _j1j2_naive_edges(J1, J2, delta):
    """朴素构造 D=11：J1 与 J2 各独占通道（公式 D=2+3Σr 的 r_max=2 值）。

    状态: 0 start; 1-3 J1 的 (x,y,z,k=1); 4-9 J2 的 (x,1),(x,2),(y,1),(y,2),(z,1),(z,2); 10 end。
    """
    e = [Edge(0, 0, "I", 1.0)]
    labels = ["start"]
    for i, a in enumerate("xyz"):
        e += [Edge(0, 1 + i, f"S{a}", 1.0), Edge(1 + i, 10, f"S{a}", _coeff(a, J1, delta))]
        labels.append(f"J1_wait_S{a}")
    for i, a in enumerate("xyz"):
        k1, k2 = 4 + 2 * i, 5 + 2 * i
        e += [Edge(0, k1, f"S{a}", 1.0),
              Edge(k1, k2, "I", 1.0),                      # 隔一格放单位
              Edge(k2, 10, f"S{a}", _coeff(a, J2, delta))]
        labels += [f"J2_wait1_S{a}", f"J2_wait2_S{a}"]
    e.append(Edge(10, 10, "I", 1.0))
    labels.append("end")
    return e, labels


def _j1j2_minimal_edges(J1, J2, delta):
    """最小构造 D=8：J1 与 J2 共用"已放第一个算符"的等待态（规划表核心实验 2）。

    状态: 0 start; 1..6 = (x,1),(x,2),(y,1),(y,2),(z,1),(z,2); 7 end。
    (α,k=1) 有两条出路：完成（J1·Sα，最近邻）或放单位进入 (α,k=2)；
    (α,k=2) 只有完成（J2·Sα，次近邻）。
    """
    e = [Edge(0, 0, "I", 1.0)]
    labels = ["start"]
    for i, a in enumerate("xyz"):
        k1, k2 = 1 + 2 * i, 2 + 2 * i
        e += [Edge(0, k1, f"S{a}", 1.0),
              Edge(k1, 7, f"S{a}", _coeff(a, J1, delta)),
              Edge(k1, k2, "I", 1.0),
              Edge(k2, 7, f"S{a}", _coeff(a, J2, delta))]
        labels += [f"wait1_S{a}", f"wait2_S{a}"]
    e.append(Edge(7, 7, "I", 1.0))
    labels.append("end")
    return e, labels


def _apply_mutant(edges, mutant, J1, J2, delta):
    """对边表注入错误（仅 flip_sign/wrong_edge；no_j2 在构造层处理）。

    目标边按语义定位（不依赖状态编号布局）：J1 的 α 完成边 =
    首条 (op=Sα, coeff=_coeff(α,J1,Δ)) 的边。
    """
    if mutant not in ("flip_sign", "wrong_edge"):
        return edges
    target_op = "Sx" if mutant == "flip_sign" else "Sy"
    want = _coeff("x" if target_op == "Sx" else "y", J1, delta)
    out, hit = [], False
    for e in edges:
        if not hit and e.op == target_op and abs(e.coeff - want) < 1e-15:
            if mutant == "flip_sign":
                out.append(Edge(e.a_from, e.a_to, e.op, -e.coeff))
            else:
                out.append(Edge(e.a_from, e.a_to, "Sz", e.coeff))
            hit = True
        else:
            out.append(e)
    if not hit:
        raise RuntimeError(f"{mutant} 未找到目标边（内部错误）")
    return out


def xxz_mpo(N, J1=1.0, J2=0.0, delta=1.0, *, kind="minimal", mutant=None):
    """J1-J2 XXZ 链的 FSM-MPO（开边界）。

    kind="nn"      D=5 ，要求 J2==0（幻灯片 p25 的 Heisenberg MPO）
    kind="naive"   D=11，J1/J2 各独占通道（公式 2+3Σr 的 r_max=2 值）
    kind="minimal" D=8 ，共用等待态（默认；最优构造，=算符 Schmidt 秩）

    mutant=None        正确构造
          "no_j2"      完全去掉 J2 通道（等价于 J1-only 的 MPO）
          "flip_sign"  J1 的 x 完成边系数变号
          "wrong_edge" J1 的 y 完成边算符 Sy→Sz（错但保持厄米）
          "pbc"        在 kind 的边上追加跨界回绕携带通道（仅支持 J2==0，
                       全 PBC 请用 pbc_mpo）——校检 2 用
    未知取值一律 raise ValueError。
    """
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind 必须属于 {_VALID_KINDS}，得到 {kind!r}")
    if mutant not in _VALID_MUTANTS:
        raise ValueError(f"mutant 必须属于 {_VALID_MUTANTS}，得到 {mutant!r}")
    J1, J2, delta = _check_params(N, J1, J2, delta)
    if kind == "nn" and J2 != 0.0:
        raise ValueError('kind="nn" 仅适用于 J2==0；J2!=0 请用 naive/minimal')
    if mutant == "pbc" and J2 != 0.0:
        raise ValueError('mutant="pbc" 仅支持 J2==0（校检2）；J2!=0 的周期边界请用 pbc_mpo')

    if kind == "nn" or mutant == "no_j2":
        edges, labels = _nn_edges(J1, delta)        # no_j2 退化为 J1-only
    elif kind == "naive":
        edges, labels = _j1j2_naive_edges(J1, J2, delta)
    else:
        edges, labels = _j1j2_minimal_edges(J1, J2, delta)
    edges = _apply_mutant(edges, mutant, J1, J2, delta)  # None/no_j2/pbc 原样返回

    D = len(labels)
    W_bulk = edges_to_W(edges, D)

    if mutant == "pbc":
        # 回绕项 S^α_{N-1} S^α_0：3 条携带通道；携带态复用 end 的旧槽位，
        # end 挪到最后保持 D_mpo = 基座 + 3（J2=0 时 = 5+3 = 8）。
        Dnew = D + 3
        remap = {D - 1: Dnew - 1}

        def _r(e):
            return Edge(remap.get(e.a_from, e.a_from), remap.get(e.a_to, e.a_to),
                        e.op, e.coeff)

        edges_r = [_r(e) for e in edges]
        labels_new = labels[: D - 1] + [f"carry_S{a}" for a in "xyz"] + ["end"]
        extra0, extraN = [], []
        for i, a in enumerate("xyz"):
            c = D - 1 + i
            edges_r.append(Edge(c, c, "I", 1.0))
            extra0.append(Edge(0, c, f"S{a}", 1.0))
            extraN.append(Edge(c, Dnew - 1, f"S{a}", _coeff(a, J1, delta)))
        W_bulk = edges_to_W(edges_r, Dnew)
        W0 = edges_to_W(edges_r + extra0, Dnew)
        Wlast = edges_to_W(edges_r + extraN, Dnew)
        Ws = [W0] + [W_bulk] * (N - 2) + [Wlast]
        return MPO(Ws=Ws, D=Dnew, state_labels=labels_new, edges=edges_r,
                   extra_edges={0: extra0, N - 1: extraN})

    Ws = [W_bulk] * N
    return MPO(Ws=Ws, D=D, state_labels=labels, edges=edges)


def ising_mpo_W() -> np.ndarray:
    """标准构造 的 Ising H=Σ SxSx 自动机（D=3），校准用。"""
    edges = [Edge(0, 0, "I", 1.0), Edge(0, 1, "Sx", 1.0),
             Edge(1, 2, "Sx", 1.0), Edge(2, 2, "I", 1.0)]
    return edges_to_W(edges, 3)


def tfim_mpo_W(g: float) -> np.ndarray:
    """标准构造 的 TFIM H=Σ(-SzSz + g·Sx) 自动机（D=3），校准用。"""
    if isinstance(g, bool) or not isinstance(g, (int, float, np.integer, np.floating)):
        raise ValueError(f"g 必须为实数，得到 {g!r}")
    edges = [Edge(0, 0, "I", 1.0), Edge(0, 1, "Sz", -1.0), Edge(0, 2, "Sx", float(g)),
             Edge(1, 2, "Sz", 1.0), Edge(2, 2, "I", 1.0)]
    return edges_to_W(edges, 3)


def pbc_mpo(N, J1=1.0, J2=0.0, delta=1.0):
    """正确的周期边界 MPO：H_PBC = H_OBC + 跨界项（拓展实验 1）。

    跨界项用携带通道实现（W 张量逐格点，首/次首/次末/末格点带额外边）：
    - J1 回绕键 (N-1, 0)：首格点发射 Sα 进携带态，末格点完成。
    - J2 回绕键 (N-2, 0) 与 (N-1, 1)：分别对应发射@0 完成@N-2、发射@1 完成@N-1。
    要求 N>=4（J2!=0 时）或 N>=3（J2==0 时）。
    """
    J1, J2, delta = _check_params(N, J1, J2, delta)
    if J2 == 0.0 and N < 3:
        raise ValueError("J2==0 的 PBC 需要 N>=3")
    if J2 != 0.0 and N < 4:
        raise ValueError("J2!=0 的 PBC 需要 N>=4（N=3 时 J2 回绕键与体内键重合）")

    base_edges_labels = _nn_edges(J1, delta) if J2 == 0.0 \
        else _j1j2_minimal_edges(J1, J2, delta)
    edges, labels = base_edges_labels
    D0 = len(labels)
    end_old = D0 - 1

    # 携带态占用 end 旧槽位起的连续编号：D0-1, D0, ...；end 挪到最后一位。
    n_carry = 3 if J2 == 0.0 else 9
    end_new = D0 + n_carry - 1
    D_new = D0 + n_carry
    remap = {end_old: end_new}

    def _r(e: Edge) -> Edge:
        """仅重映射基座边（其中 end_old 表示"终止态"）。"""
        return Edge(remap.get(e.a_from, e.a_from), remap.get(e.a_to, e.a_to),
                    e.op, e.coeff)

    edges_r = [_r(e) for e in edges]                  # 基座边（end 自环已随 _r 迁移）
    extra = {0: [], 1: [], N - 2: [], N - 1: []}
    carry_labels = []

    def add_carry(emit_site, complete_site, coeff_alpha, tag):
        """一组三条携带通道（x/y/z）：emit_site 发射 Sα，体内自环 I，
        complete_site 放 Sα·coeff 完成到 end_new。索引直接用最终编号。"""
        group = len(carry_labels) // 3
        for i, a in enumerate("xyz"):
            ci = D0 - 1 + 3 * group + i
            edges_r.append(Edge(ci, ci, "I", 1.0))
            extra[emit_site].append(Edge(0, ci, f"S{a}", 1.0))
            extra[complete_site].append(Edge(ci, end_new, f"S{a}", coeff_alpha(a)))
            carry_labels.append(f"{tag}_S{a}")

    # J1 回绕 (N-1, 0)
    add_carry(0, N - 1, lambda a: _coeff(a, J1, delta), "carryJ1")
    if J2 != 0.0:
        # J2 回绕 (N-2, 0) 与 (N-1, 1)
        add_carry(0, N - 2, lambda a: _coeff(a, J2, delta), "carryJ2a")
        add_carry(1, N - 1, lambda a: _coeff(a, J2, delta), "carryJ2b")

    labels_r = labels[:end_old] + carry_labels + ["end"]

    Ws = []
    for j in range(N):
        Ws.append(edges_to_W(edges_r + extra.get(j, []), D_new))
    return MPO(Ws=Ws, D=D_new, state_labels=labels_r, edges=edges_r,
               extra_edges={j: list(v) for j, v in extra.items() if v})


def trace_form_dense(N, J1=1.0, delta=1.0):
    """拓展实验 1 的靶子：trace 形式 H? = Σ_a (W[0]W[1]...W[N-1])_{aa}。

    沿虚拟键收缩 N 个 W 张量，再对首末虚拟指标取迹。
    返回 2^N×2^N 稠密矩阵（张量平铺序；仅验证/演示用）。
    标准构造 预言：对单向自动机的 W，闭路径只剩常数项。
    """
    J1, J2_, delta = _check_params(N, J1, 0.0, delta)
    if N > 10:
        raise ValueError(f"trace_form_dense 内部产生 (D, d^N, d^N) 张量，仅允许 N<=10，得到 N={N}")
    m = xxz_mpo(N, J1=J1, J2=0.0, delta=delta, kind="nn")
    D, d = m.D, 2
    T = m.Ws[0]                                     # (a0, σ'_0, σ_0, a1)
    for j in range(1, N):
        T = np.tensordot(T, m.Ws[j], axes=([-1], [0]))
        # 收缩后物理腿交错 (…, σ'_{j-1}, σ_{j-1}, σ'_j, σ_j, …, a_{j+1})；
        # 逐格点维护成 (a0, 出腿…, 入腿…, a_{j+1})：把新 σ' 移到出块末尾。
        n_legs = T.ndim
        T = np.moveaxis(T, n_legs - 3, n_legs // 2 - 1)
    diag = T[np.arange(D), ..., np.arange(D)]       # (D, d^N, d^N)
    H = diag.sum(axis=0)
    return H.reshape(d**N, d**N)
