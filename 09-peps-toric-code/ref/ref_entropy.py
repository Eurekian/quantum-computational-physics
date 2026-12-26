# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立参考实现 3：纠缠熵（eigh(ρ_A) 路线，与 src 的 SVD 路线不同）。

ρ_A = M M†，M = ψ 按区域/补集分块 reshape；S = -Tr ρ ln ρ。
区域以“区域比特位列表”给出，要求 ψ 下标按同一比特约定展开。
"""
from __future__ import annotations

import numpy as np


def entropy_eig(psi: np.ndarray, region_bits: list[int]) -> tuple[float, np.ndarray]:
    """返回 (S, ρ_A 本征值)。"""
    n = int(round(np.log2(psi.size)))
    rest = [i for i in range(n) if i not in region_bits]
    dim_r = 1 << len(region_bits)
    dim_c = 1 << len(rest)
    # 重排：区域比特放高位轴、补集放低位轴（C 序展平），再 reshape
    # 与 src 的 transpose 方案不同：这里用 gather 索引重排，代码路径独立
    idx_all = np.arange(psi.size, dtype=np.int64)
    r_idx = np.zeros(psi.size, dtype=np.int64)
    for k, b in enumerate(region_bits):
        r_idx |= ((idx_all >> b) & 1) << (len(region_bits) - 1 - k)
    c_idx = np.zeros(psi.size, dtype=np.int64)
    for k, b in enumerate(rest):
        c_idx |= ((idx_all >> b) & 1) << (len(rest) - 1 - k)
    M = np.zeros((dim_r, dim_c))
    M[r_idx, c_idx] = psi
    rho = M @ M.T.conj()
    ev = np.linalg.eigvalsh(rho)
    ev = np.clip(ev, 0.0, None)
    s = float(-np.sum(ev * np.log(np.where(ev > 1e-300, ev, 1.0))))
    return s, ev


if __name__ == "__main__":
    # 自校准：Bell 态 S = ln2；GHZ_4 均分 S = ln2
    bell = np.zeros(4); bell[0] = bell[3] = 1 / np.sqrt(2)
    s, _ = entropy_eig(bell, [0])
    print("Bell S =", s, "(expect ln2 =", np.log(2), ")")
    ghz = np.zeros(8); ghz[0] = ghz[7] = 1 / np.sqrt(2)
    s, _ = entropy_eig(ghz, [0, 1])
    print("GHZ S(2 of 4) =", s, "(expect ln2)")
