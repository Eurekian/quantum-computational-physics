# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""iTEBD 算法主循环：状态、单窗口更新、sweep、τ 退火 —— 对应核心步骤。

Trotter 分解（约定）：一阶，H = H_0+H_1+H_2，H_r = Σ_m ĥ(3m+r, 3m+r+1, 3m+r+2)；
一个 sweep 内按 r = 0,1,2 顺序作用三个窗口门。

退火（核心步骤，约定）：τ 逐档 0.1 → 0.01 → 0.001，下一档不重置状态；
初判据为连续 measure_every 个 sweep 的 dG0 = Σ_r|ΔG_r^(0)| 均 < tol（防偶发通过）。

注意：energy_per_site 的单一实现在本模块（observables.py 从这里导入，避免循环 import）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from .model import local_h, gate
from .tensors import make_theta, apply_gate, split_two_svd

__all__ = ["State", "AnnealResult", "init_state", "update_window", "sweep", "anneal",
           "window_expectation", "energy_per_site"]


# ---------------------------------------------------------------------------
# 窗口期望值（单一实现，供本模块退火记录与 observables.py 共同复用）
# ---------------------------------------------------------------------------

def window_expectation(T: list, G: list, r: int, op8: np.ndarray) -> float:
    """e_r = <Θ_r|O|Θ_r>/<Θ_r|Θ_r>，O 为 8x8 窗口算符，取实部。

    op8 重排成 (2,2,2,2,2,2) 后与 theta 二次收缩（腿序同 apply_gate 的 rowmajor）。
    """
    theta = make_theta(T, G, r)
    o6 = np.asarray(op8, dtype=float).reshape(2, 2, 2, 2, 2, 2)
    # O|Θ>: 输出腿 (p,q,r) 替换输入腿 (i,j,k)
    phi = np.einsum('pqrijk,aijkd->apqrd', o6, theta)
    num = np.vdot(theta, phi)   # <Θ|O|Θ>（vdot 自动对第一个参数取共轭并展平）
    den = np.vdot(theta, theta)  # <Θ|Θ>
    if den == 0:
        raise ValueError(f"窗口 r={r} 的 Θ 范数为 0，无法归一")
    return float(np.real(num / den))


def energy_per_site(st: "State", h8: np.ndarray) -> float:
    """E/site = (1/3) Σ_r e_r，e_r = <Θ_r|h8|Θ_r>/<Θ_r|Θ_r>（约定）。"""
    return float(np.mean([window_expectation(st.T, st.G, r, h8) for r in range(3)]))


# ---------------------------------------------------------------------------
# 状态与基本更新
# ---------------------------------------------------------------------------

@dataclass
class State:
    """三格点胞平移不变的 Vidal 规范 iMPS（约定）。

    T: [T0,T1,T2]，每个 (chi,2,chi)；T_r 左指标 = 键 (r-1)%3，右指标 = 键 r。
    G: [G0,G1,G2]，每个 (chi,)，非负降序；G_r 在键 r 上。
    """

    T: List[np.ndarray] = field(default_factory=list)
    G: List[np.ndarray] = field(default_factory=list)


def init_state(Ds: int, seed: int = 0, symmetric: bool = True) -> State:
    """随机初态（约定）。

    rng = np.random.default_rng(seed)；G_r = ones(Ds)/sqrt(Ds)。三次 T 抽取共用同一
    rng（顺序确定 => 结果确定）。

    symmetric=True（主线）：Z₂ 对称（电荷守恒）随机初态。键指标 α=(p,i)，p∈{0,1}
    为 Z₂ 荷块标签（块大小 n=Ds//2，Ds 为奇数时 raise ValueError）。张量的非零模式为
    q = s（把左块标签 p 翻转后等价于 q = p⊕s 的表述），且满足规范对称条件
    T[p,i,s,q,j] = T[p⊕1,i,s⊕1,q⊕1,j]，即四个非零块由两个独立随机矩阵 A、B 各复用
    两次构成：
        A = T[P0, s=0, →P0] = T[P1, s=1, →P1]
        B = T[P0, s=1, →P1] = T[P1, s=0, →P0]
    由于 P=∏σx_j 与每个 ĥ 对易（[ĥ, P_window]=0），且对称态的 SVD 截断在对称意义下
    自洽（非简并谱的奇异向量自动为对称本征矢量），对称初态在整条退火中严格保持对称：
    ⟨σz⟩ 应到机器精度（核心步骤、校检 2 的 sz=[0,0,0]）。
    缺陷闭环记录（2026-11-10）：generic 随机初态在 g=1/g=0.428 会收敛到 Z₂ 破缺分支
    （sz≈−0.86、能量更低但非参考分支），这是有限 χ 变分的真实物理而非数值 bug。

    symmetric=False：generic 随机 T_r ~ N(0,1)（3.4(d) 异常研究用，可落入破缺分支）。
    """
    rng = np.random.default_rng(seed)
    if symmetric:
        if Ds % 2 != 0:
            raise ValueError(f"symmetric=True 要求偶数 Ds（键分成两个等大的 Z₂ 荷块），收到 {Ds}")
        n = Ds // 2
        T = []
        for _ in range(3):
            t = np.zeros((Ds, 2, Ds))
            A = rng.standard_normal((n, n))
            B = rng.standard_normal((n, n))
            # (p=0,s=0)→q=0 与 (p=1,s=1)→q=1 共用 A；(p=0,s=1)→q=1 与 (p=1,s=0)→q=0 共用 B
            t[0:n, 0, 0:n] = A          # P0, s0 → P0
            t[n:Ds, 1, n:Ds] = A        # P1, s1 → P1
            t[0:n, 1, n:Ds] = B         # P0, s1 → P1
            t[n:Ds, 0, 0:n] = B         # P1, s0 → P0
            T.append(t)
    else:
        T = [rng.standard_normal((Ds, 2, Ds)) for _ in range(3)]
    G = [np.full(Ds, 1.0 / np.sqrt(Ds)) for _ in range(3)]
    return State(T=T, G=G)


def update_window(st: State, r: int, U8: np.ndarray, Ds: int,
                  scheme: str = "renorm"):
    """单窗口更新（核心步骤 的一个 Trotter 步）：Θ → 门 → 两次 SVD → 写回。

    写回：st.T[r]=T_r; st.G[r]=G_r; st.T[(r+1)%3]=T_r1; st.G[(r+1)%3]=G_r1;
          st.T[(r+2)%3]=T_r2。键 (r-1)%3 与 (r+2)%3 的 G 不动（两记号指向同一条键，
          其维数保持 Dr/Dl 不变）。返回 split_two_svd 的 SplitResult。
    """
    theta = make_theta(st.T, st.G, r)
    theta_p = apply_gate(theta, U8)
    sp = split_two_svd(theta_p, st.G[(r - 1) % 3], st.G[(r + 2) % 3], Ds, scheme)
    st.T[r] = sp.T_r
    st.G[r] = sp.G_r
    st.T[(r + 1) % 3] = sp.T_r1
    st.G[(r + 1) % 3] = sp.G_r1
    st.T[(r + 2) % 3] = sp.T_r2
    return sp


def sweep(st: State, gates: list, Ds: int, scheme: str = "renorm") -> float:
    """一个 sweep：按 r = 0,1,2 依次更新三个窗口（约定）。

    gates = [U_r for r in 0,1,2]（第 r 组 Trotter 门）。记录 sweep 前后的 G_r[0]，
    返回 dG0 = Σ_r |G_r[0]_after - G_r[0]_before|（核心步骤 的收敛判据）。
    """
    before = [float(st.G[r][0]) for r in range(3)]
    for r in range(3):
        update_window(st, r, gates[r], Ds, scheme)
    dG0 = float(sum(abs(float(st.G[r][0]) - before[r]) for r in range(3)))
    return dG0


# ---------------------------------------------------------------------------
# τ 退火主循环（核心步骤
# ---------------------------------------------------------------------------

@dataclass
class AnnealResult:
    """anneal 的返回。

    state     : 最终 State
    history   : 每个 sweep 一条 dict {"tau","sweep","energy","dG0"}
                （"sweep" 为跨全部 τ 档的累计 sweep 计数，从 1 开始）
    n_iter    : {tau: 该档收敛所用 sweep 数}
    wall_time : 总耗时（秒）
    """

    state: State
    history: List[Dict[str, Any]]
    n_iter: Dict[float, int]
    wall_time: float


def anneal(g: float, Ds: int, taus=(0.1, 0.01, 0.001), tol=1e-10, seed: int = 0,
           variant="divided", scheme="renorm", max_iter=10000,
           measure_every=10, symmetric_init: bool = True) -> AnnealResult:
    """虚时退火（核心步骤，约定）。

    流程：h8 = local_h(g, variant)。每档 tau：U8 = gate(h8, tau)，循环 sweep 直到
    连续 measure_every 个 sweep 的 dG0 均 < tol（防止偶发通过），或该档 sweep 数
    超 max_iter（max_iter 按档内计，见实现说明）。history 每 sweep 记录
    一条（energy 用本模块的 energy_per_site）。下一档 tau 继续不重置状态；
    全部档完成返回 AnnealResult。

    symmetric_init（默认 True）：Z₂ 对称随机初态（见 init_state），保证收敛到对称
    分支、⟨σz⟩→0，与基准实验参考输出一致；False 用于 3.4(d) 破缺分支/异常研究。
    """
    t0 = time.perf_counter()
    h8 = local_h(g, variant)
    st = init_state(Ds, seed, symmetric=symmetric_init)
    history: List[Dict[str, Any]] = []
    n_iter: Dict[float, int] = {}
    n_check = max(1, int(measure_every))
    sweep_total = 0

    for tau in taus:
        U8 = gate(h8, float(tau))
        gates = [U8, U8, U8]  # 三组 Trotter 门用同一窗口算符 ĥ
        recent: List[float] = []  # 最近 n_check 个 dG0 的滑动窗口
        used = 0
        while True:
            dG0 = sweep(st, gates, Ds, scheme)
            used += 1
            sweep_total += 1
            history.append({"tau": float(tau), "sweep": sweep_total,
                            "energy": energy_per_site(st, h8), "dG0": dG0})
            recent.append(dG0)
            if len(recent) > n_check:
                recent.pop(0)
            # 收敛判据：滑动窗口装满且全部 < tol；或达 max_iter 上限
            if len(recent) == n_check and all(d < tol for d in recent):
                break
            if used >= max_iter:
                break
        n_iter[float(tau)] = used

    wall = time.perf_counter() - t0
    return AnnealResult(state=st, history=history, n_iter=n_iter, wall_time=wall)
