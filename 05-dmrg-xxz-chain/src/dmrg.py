# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""传统 DMRG 主算法：超块单步、infinite 生长、finite sweep。

物理与数值约定：standard conventions。两条核验不变式在本模块落实：
1) 真正的截断：每步被保留侧块维数 = min(扩大后维数, chi)，由该侧约化密度矩阵
   最大本征值对应的本征矢决定；绝不把块维数撑到 2^(N/2)（那是 ED，不是 DMRG）。
2) discarded weight：每步 eps = 1 - sum(lam[:kept])（lam 为被截断侧 rho 的本征值、
   降序）；聚合口径为"每轮 sweep 的最大值"（标准构造：边界步恒为 0，报最后一步
   会误判收敛；能量同理取每轮最小值）。

其他实现要点（对应标准易错清单）：
- rho 用 eigh 对角化后**必须降序重排**（eigh 返回升序，标准构造）；
- 超块基态用 eigsh(k=1, which="SA")（不是 SM，标准构造）；
- warmup 阶段不用镜像复用：左右块各自 enlarge、各自用自己的 rho 截断，
  规避"rho_A/rho_B 用反"这类能量不敏感错误（标准构造，defects D006 相关）；
- 初值 v0 用固定种子随机向量：全 1 向量与 MG 二聚体态内积恰为 0（D006）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import eigsh

from src.block import (Block, empty_block, enlarge_block, initial_block,
                       is_valid_block, rotate_truncate, superblock_hamiltonian)
from src.params import ModelParams

_V0_SEED = 20261019  # eigsh 初值确定性的唯一来源（禁用全局随机态；勿改，改则重跑基线全部失效）


def deterministic_v0(dim: int) -> np.ndarray:
    """固定种子的归一化初始向量：与任意给定态严格正交的概率为零。"""
    rng = np.random.default_rng(_V0_SEED)
    v = rng.standard_normal(dim)
    return v / np.linalg.norm(v)


def _ground_state_of(H, dim: int, psi0: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """超块基态：eigsh(k=1, which="SA")，v0 显式给定（确定性的关键）。"""
    if psi0 is not None and np.shape(psi0) == (dim,):
        v0 = np.asarray(psi0, dtype=float)
        nrm = np.linalg.norm(v0)
        if nrm > 0.0:
            v0 = v0 / nrm
    else:
        v0 = deterministic_v0(dim)
    evals, evecs = eigsh(H, k=1, which="SA", v0=v0)
    return float(evals[0]), np.asarray(evecs[:, 0], dtype=float)


@dataclass
class StepResult:
    """single_dmrg_step 的返回：能量、平铺基态、两侧 rho 谱与 discarded weight、新块。"""
    energy: float
    psi: np.ndarray              # 超块基态（sys_enl ⊗ env_enl 平铺序，未截断基）
    rho_w_sys: np.ndarray        # sys 侧 rho 本征值，降序
    rho_w_env: np.ndarray        # env 侧 rho 本征值，降序
    dw_sys: float                # 1 - sum(rho_w_sys[:kept_sys])
    dw_env: float                # 1 - sum(rho_w_env[:kept_env])
    kept_dim: int                # 被保留侧实际保留维数（keep="both" 时为 sys 侧）
    new_sys: Block | None        # keep 含 "sys" 时为换基截断后的新 sys 块，否则 None
    new_env: Block | None        # keep 含 "env" 时为换基截断后的新 env 块，否则 None
    sys_enl_basis: int           # 记录 enlarge 后维数（诊断/测试用）
    env_enl_basis: int


def single_dmrg_step(sys: Block, env: Block, chi: int, params: ModelParams,
                     keep: str = "sys", psi0: np.ndarray | None = None) -> StepResult:
    """一步 two-site DMRG：sys(左块,append 长一格) + env(右块,prepend 长一格) 组超块，
    求基态，按 keep 指示的一侧（或两侧）做密度矩阵截断并换基。

    keep ∈ {"sys", "env", "both"}：右移扫描保 sys、左移保 env、warmup 两侧。
    """
    if keep not in ("sys", "env", "both"):
        raise ValueError(f"keep 必须是 'sys'/'env'/'both'，收到 {keep!r}")
    if not isinstance(chi, (int, np.integer)) or chi < 1:
        raise ValueError(f"chi 必须是 >=1 的整数，收到 {chi!r}")
    params.validate()
    assert is_valid_block(sys) and is_valid_block(env), "输入块结构非法（is_valid_block）"

    sys_enl = enlarge_block(sys, params.J1, params.J2, params.delta, prepend=False)
    env_enl = enlarge_block(env, params.J1, params.J2, params.delta, prepend=True)
    H = superblock_hamiltonian(sys_enl, env_enl, params.J1, params.J2, params.delta,
                               sparse=True)
    dim = sys_enl.basis_size * env_enl.basis_size
    energy, psi = _ground_state_of(H, dim, psi0)

    # (sys, env) = (行, 列)；kron 序下 env 变化最快 → order="C" 直接 reshape（约定 C2/C3）
    psi_mat = psi.reshape(sys_enl.basis_size, -1)
    rho_sys = psi_mat @ psi_mat.T          # 迹掉 env
    rho_env = psi_mat.T @ psi_mat          # 迹掉 sys
    w_sys, U = np.linalg.eigh(rho_sys)
    w_env, V = np.linalg.eigh(rho_env)
    w_sys, U = w_sys[::-1], U[:, ::-1]     # eigh 升序 → 降序（标准构造，最常见 off-by-reverse）
    w_env, V = w_env[::-1], V[:, ::-1]

    kept_sys = min(sys_enl.basis_size, int(chi))
    kept_env = min(env_enl.basis_size, int(chi))
    dw_sys = 1.0 - float(w_sys[:kept_sys].sum())   # 无截断时为 ±1e-16 量级舍入，如实保留
    dw_env = 1.0 - float(w_env[:kept_env].sum())

    new_sys = new_env = None
    if keep in ("sys", "both"):
        if kept_sys < sys_enl.basis_size:
            U_k = U[:, :kept_sys]
            new_sys = Block(length=sys_enl.length, basis_size=kept_sys,
                            ops={name: rotate_truncate(op, U_k) for name, op in sys_enl.ops.items()})
        else:
            new_sys = sys_enl  # 无截断：不换基（保持乘积基；能量/谱不变，核心实验 1"先不截断"语义）
        assert new_sys.basis_size == min(sys_enl.basis_size, int(chi)), "截断维数不变量被破坏"
    if keep in ("env", "both"):
        if kept_env < env_enl.basis_size:
            V_k = V[:, :kept_env]
            new_env = Block(length=env_enl.length, basis_size=kept_env,
                            ops={name: rotate_truncate(op, V_k) for name, op in env_enl.ops.items()})
        else:
            new_env = env_enl
        assert new_env.basis_size == min(env_enl.basis_size, int(chi)), "截断维数不变量被破坏"

    kept_dim = kept_sys if keep in ("sys", "both") else kept_env
    return StepResult(energy=energy, psi=psi, rho_w_sys=w_sys, rho_w_env=w_env,
                      dw_sys=dw_sys, dw_env=dw_env, kept_dim=kept_dim,
                      new_sys=new_sys, new_env=new_env,
                      sys_enl_basis=sys_enl.basis_size, env_enl_basis=env_enl.basis_size)


@dataclass
class InfiniteResult:
    records: list                # 每步 dict(n, chi_sys, chi_env, E, E_per_n, dw, dw_sys, dw_env)
    left_blocks: dict            # length -> Block（供 finite sweep 消费）
    right_blocks: dict


def infinite_dmrg(N: int, chi: int, params: ModelParams | None = None) -> InfiniteResult:
    """infinite DMRG：左右各 1 格点出发，每步两侧各长一格并截断，长到 N（偶数）。

    每步记录 (总格点数, 两侧实际维数, E, E/N, discarded weight 最大值)。
    """
    params = params if params is not None else ModelParams(N=N)
    params.validate()
    if N < 4 or N % 2 != 0:
        raise ValueError(f"infinite DMRG 需要 N 为 >=4 的偶数（two-site 步进），收到 N={N}")
    sys_b, env_b = initial_block(), initial_block()
    left, right = {1: sys_b}, {1: env_b}
    records = []
    psi_prev: np.ndarray | None = None
    while 2 * sys_b.length + 2 <= N:
        res = single_dmrg_step(sys_b, env_b, chi, params, keep="both", psi0=psi_prev)
        sys_b, env_b = res.new_sys, res.new_env
        left[sys_b.length] = sys_b
        right[env_b.length] = env_b
        dw = max(res.dw_sys, res.dw_env)
        records.append({"n": 2 * sys_b.length, "chi_sys": sys_b.basis_size,
                        "chi_env": env_b.basis_size, "E": res.energy,
                        "E_per_n": res.energy / (2 * sys_b.length), "dw": dw,
                        "dw_sys": res.dw_sys, "dw_env": res.dw_env})
        psi_prev = res.psi  # 下一步维数不同则自动回退到固定种子初值
    return InfiniteResult(records=records, left_blocks=left, right_blocks=right)


@dataclass
class FiniteResult:
    N: int
    chi: int
    warmup_energy: float         # infinite 阶段末步能量（对比用，核心实验 4）
    warmup_dw: float
    inf_records: list
    sweep_records: list          # dict(sweep, E_min, E_max, dw_max, n_steps[, note])
    left_blocks: dict
    right_blocks: dict
    psi_by_pos: dict             # j(=sys 块长) -> 平铺超块基态（收敛态，供测量/重启）
    converged: bool
    energy: float                # 末轮 E_min（全链变分能量）
    discarded_weight: float      # 末轮 dw_max


def finite_dmrg(N: int, chi: int, params: ModelParams | None = None,
                nsweeps: int = 8, e_tol: float = 1e-10,
                warmup: InfiniteResult | None = None) -> FiniteResult:
    """finite DMRG：infinite 热身到 N，随后左右来回 full sweep 直到 |ΔE| < e_tol。

    sweep 定义：一轮 = R→L 全程（保 env）+ L→R 全程（保 sys）；热身后先走一段
    中→右半程把右侧块链补全。每轮聚合 (E_min, dw_max)（B8 口径）。
    """
    params = params if params is not None else ModelParams(N=N)
    params.validate()
    if N < 4 or N % 2 != 0:
        raise ValueError(f"N 须为 >=4 偶数，收到 {N}")
    inf = warmup if warmup is not None else infinite_dmrg(N, chi, params)
    left = dict(inf.left_blocks)
    right = dict(inf.right_blocks)
    left[0] = empty_block()
    right[0] = empty_block()
    psi_pos: dict[int, np.ndarray] = {}

    def run_pass(j_range, keep):
        Es, dws = [], []
        for j in j_range:
            res = single_dmrg_step(left[j], right[N - j - 2], chi, params, keep=keep,
                                   psi0=psi_pos.get(j))
            if keep in ("sys", "both"):
                left[j + 1] = res.new_sys
            if keep in ("env", "both"):
                right[N - j - 1] = res.new_env
            psi_pos[j] = res.psi
            Es.append(res.energy)
            dws.append(max(res.dw_sys, res.dw_env))
        return Es, dws

    # 热身后：中→右半程（保 sys），把 L 链补到 N-1，同时得到第一组全链能量
    Es, dws = run_pass(range(N // 2, N - 1), "sys")
    sweep_records = [{"sweep": 0, "E_min": min(Es), "E_max": max(Es), "dw_max": max(dws),
                      "n_steps": len(Es), "note": "infinite 热身 + 中→右半程"}]

    converged = False
    for s in range(1, int(nsweeps) + 1):
        Es, dws = run_pass(range(N - 2, -1, -1), "env")   # R→L 全程
        Es2, dws2 = run_pass(range(0, N - 1), "sys")      # L→R 全程
        Es += Es2
        dws += dws2
        sweep_records.append({"sweep": s, "E_min": min(Es), "E_max": max(Es),
                              "dw_max": max(dws), "n_steps": len(Es)})
        if s >= 2 and abs(sweep_records[-1]["E_min"] - sweep_records[-2]["E_min"]) < e_tol:
            converged = True
            break

    return FiniteResult(N=N, chi=chi,
                        warmup_energy=inf.records[-1]["E"], warmup_dw=inf.records[-1]["dw"],
                        inf_records=inf.records, sweep_records=sweep_records,
                        left_blocks=left, right_blocks=right, psi_by_pos=psi_pos,
                        converged=converged, energy=sweep_records[-1]["E_min"],
                        discarded_weight=sweep_records[-1]["dw_max"])
