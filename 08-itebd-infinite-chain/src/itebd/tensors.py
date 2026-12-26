# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Vidal 规范下的窗口张量操作 —— 对应核心步骤–(e)。

包含：
  - make_theta      组装三格点窗口张量 Θ_r（核心步骤，约定/#11）
  - apply_gate      门作用（核心步骤，约定；含 mut_swapped mutant）
  - inv_weights     安全逆权重（约定，标准补充说明 1 的防护）
  - split_two_svd   两次 SVD 拆分（核心步骤，约定/#13；四种 scheme）

Vidal 排布（约定）：
    |ψ⟩ = ⋯ G_{r-1} T_r G_r T_{r+1} G_{r+1} T_{r+2} G_{r+2} ⋯
    T_r 形状 (χ, 2, χ)：左指标 = 键 (r-1)%3，右指标 = 键 r；
    G_r 为键 r 上的 Schmidt 值 λα，非负、降序。
注意：三格点胞中键 (r-1)%3 与 (r+2)%3 是同一条键（(r+2)%3 ≡ (r-1)%3 mod 3）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

__all__ = ["SplitResult", "make_theta", "apply_gate", "inv_weights", "split_two_svd"]

# split_two_svd 允许的 scheme 枚举（未知值一律 ValueError）
_SCHEMES = frozenset({"raw", "renorm", "renorm_restore", "renorm_no_restore"})


@dataclass
class SplitResult:
    """split_two_svd 的返回：写回三个张量 + 两个键权重 + 诊断信息。

    T_r  : (Dl, 2, Dc1)  左指标=键 (r-1)%3（维数 Dl 不变），右指标=键 r
    G_r  : (Dc1,)        键 r 上的新权重，非负降序
    T_r1 : (Dc1, 2, Dc2) 键 r 与 (r+1)%3 之间
    G_r1 : (Dc2,)        键 (r+1)%3 上的新权重，非负降序
    T_r2 : (Dc2, 2, Dr)  右指标=键 (r+2)%3（维数 Dr 不变）
    diag : {"Dc1","Dc2","n1","n2","discarded1","discarded2"}
           n1=||S1||_2, n2=||S2||_2, discarded*=被截断奇异值平方和占比
    """

    T_r: np.ndarray
    G_r: np.ndarray
    T_r1: np.ndarray
    G_r1: np.ndarray
    T_r2: np.ndarray
    diag: Dict[str, Any]


def make_theta(T: list, G: list, r: int) -> np.ndarray:
    """组装窗口张量 Θ_r（核心步骤 式(4)）。

        Θ_r = G_{(r-1)%3} T_r G_r T_{(r+1)%3} G_{(r+1)%3} T_{(r+2)%3} G_{(r+2)%3}

    返回 theta[a, s1, s2, s3, b]，形状 (Dl, 2, 2, 2, Dr)：
    a 为左虚拟键 (r-1)%3，s1/s2/s3 为窗口三条物理腿，b 为右虚拟键 (r+2)%3。
    r ∈ {0,1,2}，越界 raise ValueError。
    """
    if r not in (0, 1, 2):
        raise ValueError(f"窗口位置 r 必须是 0/1/2，收到 {r!r}")
    rl, rc, rp, rpp = (r - 1) % 3, r, (r + 1) % 3, (r + 2) % 3
    theta = np.einsum('a,asm,m,mtn,n,nkb,b->astkb',
                      G[rl], T[rc], G[rc], T[rp], G[rp], T[rpp], G[rpp])
    return theta


def apply_gate(theta: np.ndarray, U8: np.ndarray, index_order: str = "rowmajor") -> np.ndarray:
    """把 8x8 门作用到窗口张量的三条物理腿上（核心步骤，约定）。

    U6 = U8.reshape(2,2,2,2,2,2)，展开顺序 = (行1,行2,行3,列1,列2,列3)
                                     = (输出1,输出2,输出3,输入1,输入2,输入3)。

    index_order：
      "rowmajor"       np.einsum('aijkd,pqrijk->apqrd', theta, U6)  # 主线：前3腿=输出
      "mut_swapped"    np.einsum('aijkd,ijkpqr->apqrd', theta, U6)  # 补充说明 之一：
                                                                     # 把前3腿当输入（=U^T 作用）。
                                                                     # 注意：虚时门 U=e^{-τĥ} 厄米
                                                                     # ⇒ U^T=U，此 mutant 对虚时
                                                                     # 演化数学上不可检测（文档价值：
                                                                     # 症状2 的原文原型在真时间/
                                                                     # 非对称门下才显形）。
      "mut_interleaved" np.einsum('aijkd,ipjqkr->apqrd', theta, U6) # 补充说明 的可检测
                                                                     # 原型：把 6 腿读成交错顺序
                                                                     # (出1,入1,出2,入2,出3,入3)，
                                                                     # 等价于用 U6.transpose(0,3,1,4,2,5)
                                                                     # 参与正确收缩。实测使 g=1 的
                                                                     # E 偏 ~1.06、⟨σx⟩ 偏 ~0.74。
    其它值 -> raise ValueError。
    """
    U6 = np.asarray(U8, dtype=float).reshape(2, 2, 2, 2, 2, 2)
    if index_order == "rowmajor":
        return np.einsum('aijkd,pqrijk->apqrd', theta, U6)
    if index_order == "mut_swapped":
        return np.einsum('aijkd,ijkpqr->apqrd', theta, U6)
    if index_order == "mut_interleaved":
        return np.einsum('aijkd,ipjqkr->apqrd', theta, U6)
    raise ValueError(
        f"未知 index_order: {index_order!r}；合法值: ['rowmajor', 'mut_swapped', 'mut_interleaved']")


def inv_weights(G: np.ndarray) -> np.ndarray:
    """安全逆权重（约定，标准补充说明 1 的防护）。

    tol = max(G.max()*1e-12, 1e-30)；返回逐元素 1/g（g > tol 的支撑上），否则 0.0。
    只用相对阈值，禁用绝对阈值截断。
    """
    G = np.asarray(G, dtype=float)
    tol = max(float(np.max(G)) * 1e-12, 1e-30)
    out = np.zeros_like(G)
    mask = G > tol
    out[mask] = 1.0 / G[mask]
    return out


def _truncate_spectrum(s: np.ndarray, Ds: int):
    """对降序奇异值数组 s 应用「Ds 截断 + 相对丢弃阈值」。

    先保前 min(Ds, 满秩) 个，再丢弃奇异值 <= max(smax*1e-12, 1e-30) 的分量，
    至少保 1 个。返回 (保留个数 k, 被截断奇异值平方和占比)。
    """
    smax = float(s[0]) if s.size else 0.0
    tol = max(smax * 1e-12, 1e-30)
    kap = min(int(Ds), s.size)
    k = int(np.count_nonzero(s[:kap] > tol))
    k = max(k, 1)  # 至少保 1 个
    total = float(np.sum(s * s))
    disc = float(np.sum(s[k:] * s[k:]) / total) if total > 0.0 else 0.0
    return k, disc


def split_two_svd(theta_p: np.ndarray, G_left: np.ndarray, G_right: np.ndarray,
                  Ds: int, scheme: str = "renorm") -> SplitResult:
    """两次 SVD 拆分（核心步骤，约定/#13）。

    theta_p 形状 (Dl, 2, 2, 2, Dr)。

    第一次切 (a,s1)|(s2,s3,b)：M1 = theta_p.reshape(Dl*2, 4*Dr)（行指标 = a*2+s1），
        svd 后截断得 U1, S1, V1t（保前 min(Ds, 满秩) 个，相对阈值，至少 1 个）。
    第二次切 (Dc1,s2)|(s3,b)：M2 = (S1[:,None]*V1t) 重排为 (Dc1*2, 2*Dr)（行指标 =
        c1*2+s2），同样截断到 <= Ds 得 U2, S2, V2t。

    基础量（各 scheme 共用的 T，核心步骤 公式）：
        T_r      = diag(inv(G_left)) @ U1  -> reshape(Dl, 2, Dc1)
        T_r1_base= diag(1/S1) @ U2         -> reshape(Dc1, 2, Dc2)   # S1 全在支撑上，直接除
        T_r2     = V2t.reshape(Dc2, 2, Dr)，再逐 b 乘 inv(G_right)[b]
        n1 = ||S1||_2, n2 = ||S2||_2

    scheme（约定）：
      "raw"               G_r=S1,   G_r1=S2,   T 用基础量（精确写法(i)）
      "renorm"            G_r=S1/n1, G_r1=S2/n2, T 用基础量（主线；丢弃的标量只整体缩放态，
                                      重建 = U·Θ/(n1*n2)）
      "renorm_restore"    G 同 renorm，且 T_r = n1*T_r基础量, T_r1 = n2*T_r1基础量
                                      （精确写法(ii)，精确重建 U·Θ）
      "renorm_no_restore" G 同 renorm, T 用基础量（3.2(d) 的错误混用对照，重建差 O(1)）
                                      [注：按接口约定，其公式与 "renorm" 完全一致，
                                       见模块报告——重建差 O(1) 恰为整体缩放 1/(n1*n2)]

    其它值 -> raise ValueError。
    """
    if scheme not in _SCHEMES:
        raise ValueError(f"未知 scheme: {scheme!r}；合法值: {sorted(_SCHEMES)}")

    theta_p = np.asarray(theta_p, dtype=float)
    Dl = theta_p.shape[0]
    Dr = theta_p.shape[-1]

    # ---- 第一次 SVD：切 (a,s1) | (s2,s3,b) ----
    M1 = theta_p.reshape(Dl * 2, 2 * 2 * Dr)  # 行指标 = a*2+s1，列指标 = s2*(2*Dr)+s3*Dr+b
    U1, S1, V1t = np.linalg.svd(M1, full_matrices=False)
    k1, disc1 = _truncate_spectrum(S1, Ds)
    U1 = U1[:, :k1]
    S1 = S1[:k1].copy()
    V1t = V1t[:k1, :]
    Dc1 = k1

    # ---- 第二次 SVD：切 (Dc1,s2) | (s3,b) ----
    # S1[:,None]*V1t 形状 (Dc1, 4*Dr)；reshape(Dc1*2, 2*Dr) 把 (s2,s3,b) 的列重排为
    # 行指标 c1*2+s2、列指标 s3*Dr+b（行主序下自然成立）。
    M2 = (S1[:, None] * V1t).reshape(Dc1 * 2, 2 * Dr)
    U2, S2, V2t = np.linalg.svd(M2, full_matrices=False)
    k2, disc2 = _truncate_spectrum(S2, Ds)
    U2 = U2[:, :k2]
    S2 = S2[:k2].copy()
    V2t = V2t[:k2, :]
    Dc2 = k2

    # ---- 基础量 ----
    inv_gl = inv_weights(G_left)   # (Dl,)
    inv_gr = inv_weights(G_right)  # (Dr,)
    # diag(inv(G_left)) @ U1：行 (a*2+s1) 乘 inv_gl[a] -> np.repeat 实现
    T_r = (np.repeat(inv_gl, 2)[:, None] * U1).reshape(Dl, 2, Dc1)
    # diag(1/S1) @ U2：行 (c1*2+s2) 乘 1/S1[c1]（S1 全在支撑上，直接除）
    T_r1_base = (np.repeat(1.0 / S1, 2)[:, None] * U2).reshape(Dc1, 2, Dc2)
    # V2t 行 e=键新分量，列 (s3*Dr+b) -> reshape(Dc2,2,Dr) 后右乘 diag(1/G_right)
    T_r2 = V2t.reshape(Dc2, 2, Dr) * inv_gr[None, None, :]

    n1 = float(np.linalg.norm(S1))
    n2 = float(np.linalg.norm(S2))

    # ---- 各 scheme 的权重与 T 缩放（约定）----
    if scheme == "raw":
        G_r = S1.copy()
        G_r1 = S2.copy()
        T_r1 = T_r1_base
    elif scheme in ("renorm", "renorm_no_restore"):
        # 主线：两 G 归一化、不把 ‖S‖ 补回 T —— 丢弃的标量只整体缩放全局态
        G_r = S1 / n1
        G_r1 = S2 / n2
        T_r1 = T_r1_base
    else:  # "renorm_restore"
        G_r = S1 / n1
        G_r1 = S2 / n2
        T_r = T_r * n1      # 补回 ‖S1‖
        T_r1 = T_r1_base * n2  # 补回 ‖S2‖

    diag = {"Dc1": int(Dc1), "Dc2": int(Dc2), "n1": n1, "n2": n2,
            "discarded1": disc1, "discarded2": disc2}
    return SplitResult(T_r=T_r, G_r=G_r, T_r1=T_r1, G_r1=G_r1, T_r2=T_r2, diag=diag)
