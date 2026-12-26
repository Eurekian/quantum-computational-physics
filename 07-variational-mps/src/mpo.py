# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""MPO 模块：有限状态机构造（D_mpo=6）、稠密化、路径计数、算符 Schmidt 秩。

锁定约定（K6）：W[j] 形状 (D_mpo, d, D_mpo, d)，指标 (a=左键, s=bra/输出,
b=右键, s'=ket/输入)，W[a,s,b,s'] = ⟨s|ô|s'⟩（即 W[a,:,b,:] 为 2x2 算符块，
行=bra、列=ket）。边界：L=e_0（起点态），R=e_{D-1}（终点态）。

FSM 设计（核心步骤；详见 conventions §2）：
  0 起点/未开始（自环 I）
  1 已放 S^x 待配对
  2 已放 S^y 待配对
  3 已放 S^z（两体待配 ∨ 三体第 1 个 —— 共用态，最小性的关键）
  4 三体已放 2 个 S^z
  5 终点/已结束（自环 I）
非零块：W[0,:,0,:]=I, W[0,:,1,:]=Sx, W[0,:,2,:]=Sy, W[0,:,3,:]=Sz,
        W[1,:,5,:]=Sx, W[2,:,5,:]=Sy, W[3,:,5,:]=Δ·Sz,
        W[3,:,4,:]=Sz, W[4,:,5,:]=g·Sz, W[5,:,5,:]=I
（g 唯一放在 3→4 边：两体闭合走 3→5，三体推进走 3→4。）
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .lattops import spin_ops

D_MPO = 6
_VALID_MUTANTS = ("drop3", "gshift", "dup", "flip")


def build_mpo(N: int, g: float, delta: float = 1.0, *, mutant: str | None = None) -> list[np.ndarray]:
    """返回 N 个局域张量 W[j]，每个形状 (6, 2, 6, 2)。

    测试钩子（仅测试使用；未知取值 raise，K16）：
    - 'drop3'  ：三体边 W[3,:,4,:]=0（三体项整体丢失）；
    - 'gshift' ：g 挪到 0→3 边（W[0,:,3,:]=g·Sz，3→4 不带 g）——两体 SzSz 被污染；
    - 'dup'    ：W[3,:,5,:]=2Δ·Sz（两体 SzSz 重复计数）；
    - 'flip'   ：所有局域算符做 σˣ 共轭 o→σˣoσˣ（等价于比特—自旋约定翻转：
                 Sz→−Sz, Sy→−Sy），用于演示"三体项暴露约定错误"（C13）。
    """
    if mutant is not None and mutant not in _VALID_MUTANTS:
        raise ValueError(f"未知 mutant={mutant!r}，允许值：{None} + {_VALID_MUTANTS}")
    op = spin_ops()
    W = np.zeros((D_MPO, 2, D_MPO, 2), dtype=complex)
    W[0, :, 0, :] = op["I"]
    W[0, :, 1, :] = op["Sx"]
    W[0, :, 2, :] = op["Sy"]
    W[0, :, 3, :] = op["Sz"]
    W[1, :, 5, :] = op["Sx"]
    W[2, :, 5, :] = op["Sy"]
    W[3, :, 5, :] = delta * op["Sz"]      # 两体闭合 (3,E)：ΔS^z
    W[3, :, 4, :] = op["Sz"]              # 三体第 2 个 (3,4)：系数 1
    W[4, :, 5, :] = g * op["Sz"]          # 三体最后一条边 (4,E)：gS^z
    W[5, :, 5, :] = op["I"]
    if mutant == "drop3":
        W[3, :, 4, :] = 0.0
    elif mutant == "gshift":
        W[0, :, 3, :] = g * op["Sz"]
        W[4, :, 5, :] = op["Sz"]
    elif mutant == "dup":
        W[3, :, 5, :] = 2.0 * delta * op["Sz"]
    elif mutant == "flip":
        from .lattops import SX
        W = np.einsum("xs,asbt,yt->axby", SX, W, SX)
    return [W.copy() for _ in range(N)]


def w_block_matrix(W: np.ndarray) -> np.ndarray:
    """把局域 MPO 张量 W (D,d,D,d) 看成 D×D 分块矩阵，返回 (D,D,2,2)。

    blocks[a,b] = W[a,:,b,:]，即"进入态 a、离开态 b"对应的 2×2 局域算符。
    """
    return np.transpose(np.asarray(W), (0, 2, 1, 3))


_W_SPEC = [
    ["I", "Sx", "Sy", "Sz", "0", "0"],
    ["0", "0", "0", "0", "0", "Sx"],
    ["0", "0", "0", "0", "0", "Sy"],
    ["0", "0", "0", "0", "Sz", "dSz"],
    ["0", "0", "0", "0", "0", "gSz"],
    ["0", "0", "0", "0", "0", "I"],
]


def w_matrix_symbols(g: float, delta: float = 1.0) -> list[list[str]]:
    """返回 6×6 分块矩阵的符号表示，并逐块用数值校验构造是否吻合。

    行 = 进入态 a，列 = 离开态 b；元素是 2×2 局域算符（'0' 为零矩阵）。
    符号表就是文档中写出的那张矩阵；任何一块与 build_mpo 不符都会 raise。
    """
    W = build_mpo(1, g, delta)[0]
    B = w_block_matrix(W)
    op = spin_ops()
    val = {"0": np.zeros((2, 2), dtype=complex), "I": op["I"], "Sx": op["Sx"],
           "Sy": op["Sy"], "Sz": op["Sz"], "gSz": g * op["Sz"],
           "dSz": delta * op["Sz"]}
    for a in range(6):
        for b in range(6):
            diff = np.abs(B[a, b] - val[_W_SPEC[a][b]]).max()
            if diff > 1e-13:
                raise AssertionError(
                    f"W[{a},{b}] 与符号表 {_W_SPEC[a][b]} 不符（max|diff|={diff:.2e}）")
    return [row[:] for row in _W_SPEC]


def print_w_matrix(g: float, delta: float = 1.0) -> None:
    """打印 6×6 分块矩阵的符号视图与 12×12 数值矩阵（便于逐项核对）。"""
    sym = w_matrix_symbols(g, delta)
    print(f"W 分块矩阵（g={g}, delta={delta}）：行=进入态 a，列=离开态 b，元素为 2x2 算符")
    print("      " + "".join(f"{c:>6}" for c in ["S", "1", "2", "3", "4", "E"]))
    names = ["S", "1", "2", "3", "4", "E"]
    for i, row in enumerate(sym):
        print(f"  {names[i]:>2}  " + "".join(f"{v:>6}" for v in row))
    W = build_mpo(1, g, delta)[0]
    M = np.transpose(W, (0, 1, 2, 3)).reshape(12, 12)
    print("\n12x12 数值矩阵（行=(a,s_bra)，列=(b,s_ket)）：")
    for r in M:
        print("  ".join(f"{x.real:+.3f}" for x in r))


def build_mpo_zzz(N: int) -> list[np.ndarray]:
    """纯三体算符 Σ_{j=0}^{N-3} S^z_j S^z_{j+1} S^z_{j+2} 的 MPO（D=6，仅保留三体路径）。"""
    Ws = build_mpo(N, g=1.0, delta=0.0)
    for W in Ws:
        W[0, :, 1, :] = 0.0     # 去 Sx 待配边
        W[0, :, 2, :] = 0.0     # 去 Sy 待配边
    return Ws


def _bit_reverse_perm(N: int) -> np.ndarray:
    """位反转置换 perm[i]：把 site-0-为最高位的复合指标映到 s=Σ b_j 2^j（K2）。"""
    dim = 2**N
    perm = np.empty(dim, dtype=np.int64)
    for i in range(dim):
        r, x = 0, i
        for _ in range(N):
            r = (r << 1) | (x & 1)
            x >>= 1
        perm[i] = r
    return perm


def mpo_to_dense(Ws: list[np.ndarray]) -> np.ndarray:
    """收缩 MPO 为 (2^N, 2^N) 稠密矩阵。

    行=bra、列=ket；展平指标 s = Σ_j b_j 2^j（site 0 = 最低位，与 ed.build_h_dense
    完全同一约定；收缩内部以 site 0 为最高位累积，末尾做位反转置换对齐）。
    """
    N = len(Ws)
    D = Ws[0].shape[0]
    if any(w.shape != (D, 2, D, 2) for w in Ws):
        raise ValueError("MPO 张量形状不一致")
    L = np.zeros(D)
    L[0] = 1.0
    R = np.zeros(D)
    R[D - 1] = 1.0
    acc = np.einsum("a,asbt->sbt", L, Ws[0])                  # (s_bra, a, s_ket)
    for j in range(1, N):
        acc = np.einsum("BkK,kcwt->BcwKt", acc, Ws[j])
        acc = acc.reshape(2 ** (j + 1), D, 2 ** (j + 1))
    H = np.einsum("BkK,k->BK", acc, R)
    perm = _bit_reverse_perm(N)
    H = H[np.ix_(perm, perm)]
    return H


def count_paths(Ws: list[np.ndarray]) -> int:
    """从起点（L=e_0）走 N 步到终点（R=e_{D-1}）的合法路径数。

    逐格点邻接矩阵连乘（支持逐格点不同的张量）：count = (T_0 T_1 ... T_{N-1})[0, D-1]。
    """
    N = len(Ws)
    D = Ws[0].shape[0]
    T = np.zeros((1, D), dtype=np.int64)                    # 行向量 e_0^T 起
    T[0, 0] = 1
    for j in range(N):
        Tj = np.zeros((D, D), dtype=np.int64)
        for p in range(D):
            for q in range(D):
                Tj[p, q] = 1 if np.any(np.abs(Ws[j][p, :, q, :]) > 0) else 0
        T = T @ Tj
    return int(T[0, D - 1])


def operator_schmidt_ranks(H: np.ndarray, N: int, rtol: float = 1e-10) -> list[int]:
    """H 在各切口 k=1..N-1 的算符 Schmidt 秩。

    把 H[(bra),(ket)] 按位点成对 (bra_j, ket_j) 重排后，在切口 k 处拆成
    (d^k x d^k) x (d^{N-k} x d^{N-k}) 矩阵并取数值秩（阈值 sigma_max * rtol）。
    H 的展平指标须符合 K2（site 0 = 最低位）——ed.build_h_dense 的输出即如此。
    """
    Ht = H.reshape([2] * N + [2] * N)
    # 轴序 (bra_{N-1}..bra_0, ket_{N-1}..ket_0) -> 按位点成对 (bra_j, ket_j)，站点 N-1 降到 0
    perm: list[int] = []
    for j in range(N - 1, -1, -1):
        perm += [j, j + N]
    Ht = Ht.transpose(perm)
    ranks: list[int] = []
    for k in range(1, N):
        M = Ht.reshape(2 ** (2 * (N - k)), 2 ** (2 * k))
        sv = sla.svdvals(M)
        ranks.append(int((sv > sv[0] * rtol).sum()))
    return ranks
