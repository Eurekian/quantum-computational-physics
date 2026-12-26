# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""拓展实验 2：Boundary MPS——PEPS 的逐行收缩与截断。

双层网络 ⟨ψ|ψ⟩ 中，C⊗C† 的 δ 结构把 D^{2Lx}=64 维的双层键塌缩到对角扇区
（ket=bra 的 Z2 值），等价于一个经典 Z2 顶点模型：转移矩阵
    T[u,d] = Σ_h Π_x Q[u_x, h_x, h_{x+1 mod Lx}, d_x]        (u,d,h ∈ {0,1}^Lx)
且 N_exact = Tr[T^Ly] = 闭圈构型数 = ‖ψ_raw‖²（对 D=2 的 toric code PEPS）。

边界 MPS 流程（标准第 19–20 页）：
- 横向（行内）精确收缩为行 MPO：站点张量 W2[L,R,U,D] = Q[U,L,R,D]·δ_{L,R}，
  键维 2（Z2 对角扇区；名义双层上限 D^{2Lx}=64，实测被 δ 结构压到 2）；
- 纵向逐行吸收（非幺正 iTEBD 步骤：作用 MPO 后立即做 SVD 压缩）；
- χ=None 时不截断，逐行记录精确键维（受 D^{Lx}=2^{Lx} 封顶）；
- 最终环收缩给出 N_χ；截断误差 = |N_χ − N_exact| / N_exact。
另附：整个态沿竖直切口的 Schmidt 秩（把态做成 MPS 所需的 χ，与边界 MPS 的 χ
是两个不同的量——前者由态的纠缠决定，后者受虚拟键结构限制）。
"""
from __future__ import annotations

import itertools

import numpy as np

from . import lattice, peps
from . import entropy as _entropy


def row_mpo_z2(Lx: int) -> list[np.ndarray]:
    """行 MPO：站点张量 W2[L,R,U,D] = Q[U,L,R,D]（轴序 L,R,U,D，维均 2）。

    MPO 键变量 = 相邻站点共享的 Z2 横向键（站点 x 的 R 与站点 x+1 的 L 是同一
    变量；环上最后站点 R 缝回首站点 L）。双层 δ 结构已把自由度限制到对角扇区，
    顶点权重 Q^2 = Q，边权重 1。
    """
    Q, _ = peps.tensors()
    W = np.zeros((2, 2, 2, 2))
    for l in range(2):
        for r in range(2):
            for u in range(2):
                for d in range(2):
                    W[l, r, u, d] = Q[u, l, r, d]
    return [W.copy() for _ in range(Lx)]


def transfer_matrix_z2(Lx: int) -> np.ndarray:
    """精确行转移矩阵 T[u,d]（dim 2^Lx × 2^Lx）。"""
    W = row_mpo_z2(Lx)[0]
    dim = 2 ** Lx
    T = np.zeros((dim, dim))
    for iu, ups in enumerate(itertools.product((0, 1), repeat=Lx)):
        for hs in itertools.product((0, 1), repeat=Lx):
            # 环缝：站点 x 的右键 = 站点 x+1 的左键
            ok = True
            w = 1.0
            ds = []
            for x in range(Lx):
                l = hs[(x - 1) % Lx]        # 左键 = 前一站点的右键
                r = hs[x]
                u = ups[x]
                vec = W[l, r, u, :]
                nz = np.nonzero(vec)[0]
                if len(nz) == 1:
                    w *= vec[nz[0]]
                    ds.append(int(nz[0]))
                else:
                    # 0 个或多个非零 d：需要求和——保留成对 (u,l,r) 的所有 d
                    wtot = vec.sum()
                    if wtot == 0.0:
                        ok = False
                        break
                    ds.append(None)        # 多值：退回逐配置展开
                    w = None
                    break
            if not ok:
                continue
            if w is None:
                # 逐 d 展开（罕见分支，仅当某 (l,r,u) 允许多个 d）
                for dcombo in itertools.product((0, 1), repeat=Lx):
                    ww = 1.0
                    good = True
                    for x in range(Lx):
                        ww *= W[hs[(x - 1) % Lx], hs[x], ups[x], dcombo[x]]
                        if ww == 0.0:
                            good = False
                            break
                    if good:
                        j = int(sum(dcombo[k] * (2 ** (Lx - 1 - k)) for k in range(Lx)))
                        T[iu, j] += ww
            else:
                j = int(sum(ds[k] * (2 ** (Lx - 1 - k)) for k in range(Lx)))
                T[iu, j] += w
    return T


def _mps_compress(t: np.ndarray, chi: int | None):
    """Lx 站点物理张量 -> MPS（顺序 SVD，确定性），返回 (MPS 列表, 实际键维元组)。

    站点张量形状 (bond_left, phys, bond_right)，首尾 bond=1。
    """
    shape = t.shape
    Lx = len(shape)
    cur = t.reshape(1, *shape)                    # 前导键维 1
    mps: list[np.ndarray] = []
    ranks: list[int] = []
    for k in range(Lx - 1):
        mat = cur.reshape(cur.shape[0] * shape[k], -1)
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        nrank = int(np.sum(s > 1e-14))
        if chi is None:
            r = len(s)
        else:
            r = min(chi, max(nrank, 1))
        mps.append(u[:, :r].reshape(cur.shape[0], shape[k], r))
        ranks.append(nrank if chi is None else r)   # None 时记录数值秩
        cur = (s[:r, None] * vh[:r, :]).reshape(r, *shape[k + 1:])
    mps.append(cur.reshape(cur.shape[0], shape[-1], 1))
    return mps, tuple(ranks)


def _tensor_of_mps(mps: list[np.ndarray]) -> np.ndarray:
    t = mps[0]
    for M in mps[1:]:
        t = np.tensordot(t, M, axes=([t.ndim - 1], [0]))
    return t.reshape(t.shape[1:-1])           # 去掉首尾的 1 维键


def _K_to_mat(K: np.ndarray, Lx: int) -> np.ndarray:
    """K[(2b_x+b'_x)]_x -> M[(b),(b')]。站点值把 b/b' 比特按站点交错，需显式分离。"""
    t = K.reshape((2, 2) * Lx)                     # 轴 (b0,b0',b1,b1',...)
    t = t.transpose(*([2 * k for k in range(Lx)] + [2 * k + 1 for k in range(Lx)]))
    return t.reshape(2 ** Lx, 2 ** Lx)


def _mat_to_K(M: np.ndarray, Lx: int) -> np.ndarray:
    """M[(b),(b')] -> K[(2b_x+b'_x)]_x。"""
    t = M.reshape((2,) * Lx + (2,) * Lx)
    t = t.transpose(*sum(([k, Lx + k] for k in range(Lx)), []))
    return t.reshape((4,) * Lx)


def boundary_mps_norm(Lx: int, Ly: int, chi: int | None) -> dict:
    """用 boundary MPS（行吸收 + SVD 压缩）计算环面上的 ⟨ψ|ψ⟩ = Tr[T^Ly]。

    环面 y-PBC 的闭合是迹结构：把边界表示为"密度矩阵型"张量
    K[(b_x, b'_x)]_{x=0..Lx-1}（站点物理维 4 = 行/列指标对），K_0 = I；
    每吸收一行做 K ← T·K（T 为横向精确收缩的行转移矩阵），
    再把 K 压缩成键维 χ 的三站点 MPS（顺序 SVD，iTEBD 式非幺正压缩）；
    最后 N_χ = Σ_{b=b'} K（对角构型求和 = 迹）。
    """
    T = transfer_matrix_z2(Lx)
    N_exact = float(np.trace(np.linalg.matrix_power(T, Ly)))
    d2 = 2 ** Lx
    K = np.zeros((4,) * Lx)
    for v in itertools.product((0, 3), repeat=Lx):     # 站点值 0=(0,0), 3=(1,1)
        K[v] = 1.0                                      # K_0 = 单位阵（对角）
    ranks_hist = []
    mps, r0 = _mps_compress(K, chi)
    ranks_hist.append(r0)
    for _ in range(Ly):
        M = T @ _K_to_mat(_tensor_of_mps(mps), Lx)
        mps, r = _mps_compress(_mat_to_K(M, Lx), chi)
        ranks_hist.append(r)
    Kf = _tensor_of_mps(mps)
    N_chi = float(sum(Kf[v] for v in itertools.product((0, 3), repeat=Lx)))
    return {"N_chi": N_chi, "N_exact": N_exact,
            "rel_err": abs(N_chi - N_exact) / abs(N_exact),
            "bond_ranks_per_row": ranks_hist,
            "transfer_dim": d2,
            "nominal_double_layer_bound": 4 ** Lx}


def schmidt_ranks_vertical_cuts(psi: np.ndarray, Lx: int, Ly: int) -> dict:
    """整个态沿竖直切口的 Schmidt 秩（把态精确做成 MPS 沿 x 方向所需的 χ）。"""
    bits = lattice.edge_bits(Lx, Ly, True)
    out = {}
    for cut in range(1, Lx):
        region = []
        for y in range(Ly):
            for x in range(cut):
                region.append(bits[(x, y, "h")])
                region.append(bits[(x, y, "v")])
        _, sv = _entropy.schmidt(psi, region)
        out[f"cut_after_col_{cut - 1}"] = int(np.sum(sv > 1e-12))
    return out


def optional2_report(Lx: int = 3, Ly: int = 3) -> dict:
    """拓展实验 2 汇总：χ=2,4,8 截断误差 + 两个 χ 的实测。"""
    psi, _, norm_before = peps.build_peps_state(Lx, Ly, True)
    out = {"norm_before_squared": float(norm_before ** 2), "chi_table": {}}
    for chi in (1, 2, 4, 8):
        r = boundary_mps_norm(Lx, Ly, chi)
        out["chi_table"][f"chi{chi}"] = {
            "N_chi": r["N_chi"], "rel_err": r["rel_err"],
            "bond_ranks": r["bond_ranks_per_row"]}
    r_exact = boundary_mps_norm(Lx, Ly, None)
    out["exact_boundary"] = {
        "N": r_exact["N_exact"],
        "bond_ranks_untruncated": r_exact["bond_ranks_per_row"],
        "transfer_dim_z2": r_exact["transfer_dim"],
        "nominal_double_layer_D2Lx": r_exact["nominal_double_layer_bound"]}
    out["state_schmidt_ranks_vertical_cuts"] = schmidt_ranks_vertical_cuts(psi, Lx, Ly)
    # 一致性：Tr[T^Ly] 应等于 ‖ψ_raw‖²（都是闭圈计数）
    out["consistency_Nexact_equals_loopsq"] = bool(
        abs(r_exact["N_exact"] - norm_before ** 2) < 1e-9 * max(1.0, norm_before ** 2))
    return out
