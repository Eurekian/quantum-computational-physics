# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Toric code 基态的 PEPS 构造与精确收缩（规格 3.1，式(3)；约定 C6）。

张量：
    Q[l,r,u,d] = 1  <=>  (l+r+u+d) mod 2 == 0     （顶点张量，Gauss 律）
    C[s,a,b]   = delta_{s,a} delta_{a,b}          （边张量，拷贝 |00>+|11>）

几何与键标签：顶点 (x,y) 放 Q；边 H(x,y) 的 C 其 a 腿接 Q(x,y) 的 r 腿、
b 腿接 Q(x+1,y) 的 l 腿；边 V(x,y) 的 C 其 a 腿接 Q(x,y) 的 u 腿、b 腿接
Q(x,y+1) 的 d 腿。每条边的虚拟键用统一标签 ("bondH",x,y)/("bondV",x,y)，
PBC 的跨边界连接由标签同一性自动完成；OBC 缺失边的 Q 腿固定为 0（切轴）。

收缩方式：行主序逐顶点吸收（各顶点携带其右/上两条半边的 C），环境张量 E
只保留前沿键 + 已积累的物理腿；全部吸收后按 C3 规范边序转置、C 序展平成
2^N 维态矢量。每一步的中间张量形状记入 shapes 日志（规格 3.1(b) 判据材料）。
"""
from __future__ import annotations

import numpy as np

from . import lattice

_MUTANTS = ("contract_order", "drop_norm", "q_parity_odd", "c_anticopy")


def _check_mutate(mutate):
    if mutate is not None and mutate not in _MUTANTS:
        raise ValueError(f"unknown mutate {mutate!r}; allowed: {_MUTANTS}")


def tensors(*, mutate: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """返回 (Q[l,r,u,d], C[s,a,b])。"""
    _check_mutate(mutate)
    Q = np.zeros((2, 2, 2, 2))
    for l in range(2):
        for r in range(2):
            for u in range(2):
                for d in range(2):
                    par = (l + r + u + d) % 2
                    Q[l, r, u, d] = 1.0 if (par == (1 if mutate == "q_parity_odd" else 0)) else 0.0
    if mutate == "swap_q_legs":
        Q = Q.transpose(0, 2, 1, 3)      # 无效突变（Q 对腿置换全对称），仅保留供测试证明其无效
    C = np.zeros((2, 2, 2))
    if mutate == "c_anticopy":           # b 腿反相关拷贝（真实可检测的 C 错误）
        C[0, 0, 1] = 1.0
        C[1, 1, 0] = 1.0
    else:
        C[0, 0, 0] = 1.0
        C[1, 1, 1] = 1.0
    return Q, C


def _labeled_contract(E: np.ndarray, Elabs: list, A: np.ndarray, Alabs: list):
    """收缩 E 与 A 中标签相同的轴（每个公共标签在两张量中各恰出现一次）。

    einsum 的整数下标最终映射到其内部符号表（52 个字母），故先做紧凑重映射。
    """
    common = [l for l in Elabs if l in Alabs]
    outlabs = [l for l in Elabs if l not in common] + [l for l in Alabs if l not in common]
    gid: dict = {}

    def g(l):
        if l not in gid:
            gid[l] = len(gid)
        return gid[l]

    for l in common:
        g(l)
    for l in outlabs:
        g(l)
    Eidx = [gid[l] for l in Elabs]
    Aidx = [gid[l] for l in Alabs]
    outidx = [gid[l] for l in outlabs]
    newE = np.einsum(E, Eidx, A, Aidx, outidx, optimize=True)
    return newE, outlabs


def _vertex_tensor(Lx, Ly, pbc, x, y, Q, C, mutate, log):
    """A[x,y] = Q ⊗ C(H(x,y)) ⊗ C(V(x,y))。

    返回的张量携带腿：左键? 下键? 物理腿 ph? 右键? 物理腿 pv? 上键?（按存在性）。
    """
    keep = {"l": pbc or x > 0, "r": pbc or x < Lx - 1,
            "u": pbc or y < Ly - 1, "d": pbc or y > 0}
    sel = tuple(slice(None) if keep[k] else 0 for k in ("l", "r", "u", "d"))
    T = Q[sel]                                   # 固定为 0 的腿直接移除轴
    labs = [k for k in ("l", "r", "u", "d") if keep[k]]

    # 左/下腿改用所在边的统一键标签，使吸收时与左/上邻居的悬键自动收缩
    lx = (x - 1) % Lx if pbc else x - 1
    dy = (y - 1) % Ly if pbc else y - 1
    labs = [("bondH", lx, y) if k == "l" else ("bondV", x, dy) if k == "d" else k
            for k in labs]
    log.append(f"  Q({x},{y}) legs fixed to 0 where edge absent -> shape={T.shape}, legs={labs}")

    if keep["r"]:                                # 边 H(x,y) 存在：挂 C
        leg = "r"
        bond = ("bondH", x, y)
        if mutate == "contract_order":           # 键配对错误：两条边的键标签互换
            bond = ("bondV", x, y)
        T, labs = _labeled_contract(T, labs, C, [("ph", x, y), leg, bond])
        log.append(f"  attach C[H({x},{y})]: a-leg -> Q leg '{leg}', bond {bond}")
    if keep["u"]:                                # 边 V(x,y) 存在：挂 C
        leg = "u"
        bond = ("bondV", x, y)
        if mutate == "contract_order":
            bond = ("bondH", x, y)
        T, labs = _labeled_contract(T, labs, C, [("pv", x, y), leg, bond])
        log.append(f"  attach C[V({x},{y})]: a-leg -> Q leg '{leg}', bond {bond}")
    return T, labs


def build_peps_state(Lx: int, Ly: int, pbc: bool,
                     *, mutate: str | None = None) -> tuple[np.ndarray, list[str], float]:
    """精确收缩 PEPS 网络。

    返回 (psi[2^N], shapes 日志, 归一化前范数)；psi 已归一（mutant 'drop_norm' 除外）。
    """
    _check_mutate(mutate)
    Q, C = tensors(mutate=mutate if mutate in ("q_parity_odd", "c_anticopy", "swap_q_legs") else None)
    n_edges = len(lattice.edges(Lx, Ly, pbc))
    log: list[str] = [f"PEPS contraction Lx={Lx} Ly={Ly} pbc={pbc}, N_edges={n_edges}, D=2"]

    E: np.ndarray | None = None
    Elabs: list = []
    for y in range(Ly):
        for x in range(Lx):
            T, Tlabs = _vertex_tensor(Lx, Ly, pbc, x, y, Q, C, mutate, log)
            if E is None:
                E, Elabs = T, list(Tlabs)
            else:
                E, Elabs = _labeled_contract(E, Elabs, T, Tlabs)
            log.append(f"absorb vertex ({x},{y}): E shape={E.shape}, labels={Elabs}")

    # 终态：只剩物理腿。按 C3 规范边序转置（反序使 bit0 对应规范边 0），C 序展平
    canon = lattice.edges(Lx, Ly, pbc)
    order = [("ph", e[0], e[1]) if e[2] == "h" else ("pv", e[0], e[1]) for e in canon]
    pos = {l: i for i, l in enumerate(Elabs)}
    if sorted(map(str, Elabs)) != sorted(map(str, order)):
        raise RuntimeError(f"PEPS contraction left unexpected legs: {Elabs} vs {order}")
    axes = [pos[order[len(order) - 1 - i]] for i in range(len(order))]
    psi = np.asarray(E).transpose(axes).reshape(-1).astype(np.float64)

    norm = float(np.linalg.norm(psi))
    if mutate != "drop_norm" and norm > 0.0:
        psi = psi / norm
    log.append(f"final: flatten in canonical edge order -> psi[2^{len(order)}], "
               f"norm_before_normalize={norm:.17g}")
    return psi, log, norm
