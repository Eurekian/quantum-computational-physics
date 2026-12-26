# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""NRG 经典对照演示：White–Noack"粒子在盒"问题上标准 NRG 的失败与 fixed-free 修复。

复现标准（module 幻灯片第 4–11 页；S. R. White & R. M. Noack, PRL 68, 3487 (1992)）
TABLE I：十次分块变换后 2^(10+1) = 2048 格点链的最低四个能量，三列对照——

- Exact：盒子精确谱 4*sin^2(n*pi/(2(L+1)))，L = 2048；
- Standard (NRG)：按"块内低能"截断（标准构造–6 代码，M = 8）——四条能级塌缩成一条，
  E0 比精确值高约 8170 倍（标准构造 的失败表）；
- Fixed free：四种边界条件组合（free/fixed 端）的块基 + QR(Gram–Schmidt) 正交化
  （标准构造–11 代码，M = 16）——恢复精确谱到机器精度量级。

链长口径（考据结论，详见 results/nrg_demo.md）：标准 caption "after ten blocking
transformations"按"2^1 格点初块 + 10 次翻倍"计，最终链 2^11 = 2048。标准构造 代码把
第一次分块的产物硬编码为初值（Hp = [[2,-1],[-1,2]]），其循环变量 Iter = niter + 1
（= 11），最后一次 eig 恰好作用在 2048 格点超块上；fixed-free（p10）初块本身就是
2 格点，niter = 10 轮拼装后最终超块同为 2048 格点。三个函数在相同 niter 下报告同一条
链（2^(niter+1) 格点）的谱，这就是"同口径"。

数值说明：fixed-free 与解析谱的偏差来自 10 轮换基（eigh 本征矢 + QR + 矩阵乘）的
float64 舍入累积。低能态间距 ~7e-6 远小于谱范数 4，相对精度受 LAPACK 绝对舍入地板
（~eps*||H|| ~ 1e-15）限制，实测逐位一致到相对 ~1e-11（绝对 ~2e-17，即 12 位有效
数字）；标准表格只显示 5 位，"Fixed free 与 Exact 逐位相同"的结论完全成立。
"""

from __future__ import annotations

import numpy as np

__all__ = ["box_exact", "standard_nrg", "fixed_free_nrg", "reproduce_table"]

# 标准 TABLE I（p7/p9）数值，作为复现基准（5 位有效数字）
LECTURE_EXACT = np.array([2.3508e-6, 9.4032e-6, 2.1157e-5, 3.7613e-5])
LECTURE_STANDARD = np.array([1.9207e-2, 1.9209e-2, 1.9214e-2, 1.9217e-2])


def _check_pos_int(name: str, value: int, minimum: int = 1) -> None:
    """参数校验：必须是 >= minimum 的整数，否则 raise（ValueError/TypeError）。"""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} 必须为整数，得到 {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} 必须 >= {minimum}，得到 {value}")


def box_exact(L: int, k: int = 4) -> np.ndarray:
    """L 格点三对角矩阵（对角 2、次对角 -1）的最低 k 个本征值。

    解析公式 4*sin^2(n*pi/(2(L+1)))，n = 1..k（固定边界盒中粒子的离散谱，
    标准构造）。返回升序 float64 数组，长度 k。要求 L >= 1、k >= 1。
    """
    _check_pos_int("L", L)
    _check_pos_int("k", k)
    n = np.arange(1, k + 1, dtype=np.float64)
    return 4.0 * np.sin(n * np.pi / (2.0 * (L + 1))) ** 2


def standard_nrg(niter: int = 10, M: int = 16, k: int = 4) -> np.ndarray:
    """标准 NRG（标准构造–6 算法）：返回最终块 H 的最低 k 个本征值。

    初超块为第一次分块的产物 Hp = [[2,-1],[-1,2]]、Tp = [[0,0],[-1,0]]
    （等价于 p5 数学初值 H=(2), T=(-1) 拼一次超块）。每轮：eig（升序）→
    保留最低 min(dim, M) 个态 → 换基 H = V^dagger Hp V、T = V^dagger Tp V →
    重组超块 [[H, T],[T^dagger, H]]、Tp = [[0,0],[T,0]]。

    循环 niter + 1 次（标准代码的 Iter = niter + 1 = 11），最后一次 eig 作用在
    2^(niter+1) = 2048 格点链的超块上；换基后的 H 恰为对角（本征基），故返回
    该次 eig 的 S[:k] 即"最终 H 的最低 k 个本征值"（标准 print('Standard', S[:4])
    的口径）。标准构造 用 LA.eig + argsort，这里用 np.linalg.eigh（实对称专用，
    返回升序实谱，数学等价、数值更稳，标准构造 提示/易错栏的建议）。
    """
    _check_pos_int("niter", niter)
    _check_pos_int("M", M, minimum=2)
    _check_pos_int("k", k)
    Hp = np.array([[2.0, -1.0], [-1.0, 2.0]], dtype=np.float64)
    Tp = np.array([[0.0, 0.0], [-1.0, 0.0]], dtype=np.float64)
    S = np.zeros(0, dtype=np.float64)
    for _ in range(niter + 1):
        S, V = np.linalg.eigh(Hp)
        Dc = min(len(S), M)
        S, V = S[:Dc], V[:, :Dc]
        H = (V.T @ Hp) @ V
        T = (V.T @ Tp) @ V
        Ns = H.shape[0]
        Hp = np.zeros((2 * Ns, 2 * Ns), dtype=np.float64)
        Hp[:Ns, :Ns] = H
        Hp[Ns:, Ns:] = H
        Hp[:Ns, Ns:] = T
        Hp[Ns:, :Ns] = T.T
        Tp = np.zeros((2 * Ns, 2 * Ns), dtype=np.float64)
        Tp[Ns:, :Ns] = T
    return S[:k]


def fixed_free_nrg(niter: int = 10, M: int = 16, k: int = 4) -> np.ndarray:
    """fixed-free NRG（标准构造–11 算法）：返回最终 H_22 的最低 k 个本征值。

    四个块初值（2x2，标准构造，对角角元 1=free 端、2=fixed 端）：
    H_11=[[1,-1],[-1,1]]（free-free）、H_12=[[1,-1],[-1,2]]（free-fixed）、
    H_21=[[2,-1],[-1,1]]（fixed-free）、H_22=[[2,-1],[-1,2]]（fixed-fixed），
    T=[[0,0],[-1,0]]。每轮：按 p8 的组合表拼四个超块
    Hp_11=[[H_12,T],[T†,H_21]]、Hp_12=[[H_12,T],[T†,H_22]]、
    Hp_21=[[H_22,T],[T†,H_21]]、Hp_22=[[H_22,T],[T†,H_22]] 与
    Tp=[[0,0],[T,0]]；各自 eigh 取最低 min(dim, M//4) 个本征矢；hstack 后
    qr(economic) 正交化（Gram–Schmidt 的 Householder 形式，标准构造）；五个矩阵
    （H_11..H_22 与 T）全部换基 Q^dagger (.) Q。

    niter 轮后块代表 2^(niter+1) 格点链；返回最后一轮超块 Hp_22（fixed-fixed，
    与整盒同边界，标准构造 print('Fixed free', S_22[:4]) 的口径）的最低 k 个
    本征值。要求 M >= 4（每组 M//4 >= 1 个态）。本问题中它与 box_exact(2^(niter+1))
    逐位一致（相对 ~1e-11）——这就是"fixed-free 修好了"。
    """
    _check_pos_int("niter", niter)
    _check_pos_int("M", M, minimum=4)
    _check_pos_int("k", k)
    H = {
        (1, 1): np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64),
        (1, 2): np.array([[1.0, -1.0], [-1.0, 2.0]], dtype=np.float64),
        (2, 1): np.array([[2.0, -1.0], [-1.0, 1.0]], dtype=np.float64),
        (2, 2): np.array([[2.0, -1.0], [-1.0, 2.0]], dtype=np.float64),
    }
    T = np.array([[0.0, 0.0], [-1.0, 0.0]], dtype=np.float64)
    # p8 组合表：超块 (i,j) 的左上/右下块取哪两个边界条件块
    combo = {
        (1, 1): ((1, 2), (2, 1)),
        (1, 2): ((1, 2), (2, 2)),
        (2, 1): ((2, 2), (2, 1)),
        (2, 2): ((2, 2), (2, 2)),
    }
    order = [(1, 1), (1, 2), (2, 1), (2, 2)]
    q = M // 4
    Hp22 = H[(2, 2)]
    for _ in range(niter):
        Ns = H[(1, 1)].shape[0]
        Z = np.zeros((Ns, Ns), dtype=np.float64)
        Hp = {
            a: np.vstack(
                [np.hstack([H[tl], T]), np.hstack([T.T, H[br]])]
            )
            for a, (tl, br) in combo.items()
        }
        Tp = np.vstack([np.hstack([Z, Z]), np.hstack([T, Z])])
        # 每组取最低 M//4 个本征矢，四组横拼后 QR 正交化（标准构造/p11）
        Vs = [
            np.linalg.eigh(Hp[a])[1][:, : min(Hp[a].shape[0], q)]
            for a in order
        ]
        Q, _ = np.linalg.qr(np.hstack(Vs), mode="reduced")
        H = {a: (Q.T @ Hp[a]) @ Q for a in order}
        T = (Q.T @ Tp) @ Q
        Hp22 = Hp[(2, 2)]
    # 最终超块谱（对称化以消除换基舍入引入的 ~eps 非对称）
    A = 0.5 * (Hp22 + Hp22.T)
    return np.linalg.eigvalsh(A)[:k]


def reproduce_table(
    niter: int = 10, M_standard: int = 8, M_fixed_free: int = 16, k: int = 4
) -> dict:
    """组装标准 TABLE I 的三列对照（含与标准值的相对偏差）。

    返回 {"params": {...}, "values": {...}} 结构：
    - params：niter、链长 L = 2^(niter+1)、两个 M 与 k；
    - values：exact / standard / fixed_free 三列（长度 k 的列表）、标准 Exact 与
      Standard 列、三列各自"当前值/标准值 - 1"的相对偏差、fixed-free 与同口径
      exact 的相对偏差（"逐位一致"的量化）、standard 的 E0 抬高倍数与塌缩度。

    M_standard 默认 8：标准 Standard 列（1.9207e-2 一列）由 M = 8 复现（本模块
    对 M in {2,4,8,16,32,64} 的扫描结论，见 results/nrg_demo.md）。M_fixed_free
    默认 16：标准构造 表 Fixed free 列的演示取值。
    """
    _check_pos_int("niter", niter)
    _check_pos_int("M_standard", M_standard, minimum=2)
    _check_pos_int("M_fixed_free", M_fixed_free, minimum=4)
    _check_pos_int("k", k)
    L = 2 ** (niter + 1)
    exact = box_exact(L, k)
    standard = standard_nrg(niter, M_standard, k)
    fixed_free = fixed_free_nrg(niter, M_fixed_free, k)
    k4 = min(k, 4)
    rel = lambda a, b: (np.asarray(a, dtype=np.float64) / np.asarray(b) - 1.0).tolist()
    return {
        "params": {
            "niter": int(niter),
            "L": int(L),
            "M_standard": int(M_standard),
            "M_fixed_free": int(M_fixed_free),
            "k": int(k),
        },
        "values": {
            "exact": exact.tolist(),
            "standard_nrg": standard.tolist(),
            "fixed_free": fixed_free.tolist(),
            "lecture_exact": LECTURE_EXACT[:k4].tolist(),
            "lecture_standard": LECTURE_STANDARD[:k4].tolist(),
            "rel_dev_vs_lecture": {
                "exact": rel(exact[:k4], LECTURE_EXACT[:k4]),
                "standard_nrg": rel(standard[:k4], LECTURE_STANDARD[:k4]),
                # 标准未给 Fixed free 的独立数值：其表即"与 Exact 逐位相同"
                "fixed_free_vs_exact_same_convention": rel(fixed_free, exact),
            },
            "standard_E0_over_exact_E0": float(standard[0] / exact[0]),
            "standard_spread_rel": float((standard[-1] - standard[0]) / standard[0]),
        },
    }
