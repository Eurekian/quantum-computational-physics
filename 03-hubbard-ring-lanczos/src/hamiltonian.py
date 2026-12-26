# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""Hubbard 环哈密顿量：matrix-free apply + 显式稀疏矩阵（仅校检/直接求解用）。

H = -t * sum_{j,sigma} (c†_{j,sigma} c_{j+1,sigma} + h.c.) + U * sum_j n_{j,up} n_{j,down}
指标按 mod N。参数 t/U 通过构造函数注入，绝不写死。

matrix-free 主路径：预缓存每个 (自旋, 键, 方向) 的 (src, dst, sign) 数组，
apply(psi) = U * doublon * psi  +  np.add.at(out, dst, sign * (-t) * psi[src])。
显式稀疏矩阵只用于（1）apply 一致性校检、（2）厄米性校检、（3）直接求解预解式对照
的直接求解对比，绝不作为谱函数的数据来源。
"""

import numpy as np
import scipy.sparse as sp

try:  # 兼容包导入与直接导入
    from .basis import FermionBasis, popcount_table
    from .operators import batch_hop
except ImportError:  # pragma: no cover
    from basis import FermionBasis, popcount_table
    from operators import batch_hop


class HubbardModel:
    """固定块 (N_up, N_down) 上的 Hubbard 环哈密顿量（matrix-free）。

    defect 参数仅供对抗测试演示：
      * 'flip_boundary_sign' : 边界键 (N-1, 0) 两个方向的符号都翻转
        （仍厄米，但物理错误 —— 只能被 E0 参考值 / U=0 基准抓住）
      * 'drop_hc'            : 每个键只保留一个方向（丢 h.c.）→ 非厄米
      * 'drop_u'             : 去掉 U 项 → E0 剧烈改变
    正常计算必须用 defect=None。
    """

    _VALID_DEFECTS = (None, "flip_boundary_sign", "drop_hc", "drop_u")

    def __init__(self, basis: FermionBasis, hopping_t: float, interaction_u: float,
                 defect: str = None):
        if defect not in self._VALID_DEFECTS:
            raise ValueError(f"未知 defect: {defect}")
        self.basis = basis
        self.t = float(hopping_t)
        self.U = float(interaction_u)
        self.defect = defect
        self.dim = basis.dim
        self._build_cache()

    # ------------------------------------------------------------------ #
    # 预缓存跳跃三元组
    # ------------------------------------------------------------------ #
    def _build_cache(self):
        n = self.basis.num_sites
        d_up, d_down = self.basis.dim_up, self.basis.dim_down
        rows_up = np.arange(d_up, dtype=np.int64) * d_down
        cols_down = np.arange(d_down, dtype=np.int64)

        src_list, dst_list, amp_list = [], [], []
        for spin in ("up", "down"):
            states = self.basis.states_up if spin == "up" else self.basis.states_down
            for j in range(n):
                bond = (j, (j + 1) % n)  # 每条键只计一次
                for direction, (a, b) in enumerate((bond, bond[::-1])):
                    if self.defect == "drop_hc" and direction == 1:
                        continue  # 对抗演示：丢掉 h.c.
                    src_pos, dst_pos, signs = batch_hop(states, a, b)
                    amp = signs * (-self.t)
                    if (self.defect == "flip_boundary_sign"
                            and (a, b) in (((n - 1), 0), (0, (n - 1)))):
                        amp = -amp  # 对抗演示：翻转边界键符号
                    if spin == "up":
                        # up 位置变化，down 全体伴随
                        src = (src_pos[:, None] * d_down + cols_down[None, :]).ravel()
                        dst = (dst_pos[:, None] * d_down + cols_down[None, :]).ravel()
                        a_full = np.repeat(amp, d_down)
                    else:
                        src = np.repeat(rows_up, len(src_pos)) + np.tile(src_pos, d_up)
                        dst = np.repeat(rows_up, len(dst_pos)) + np.tile(dst_pos, d_up)
                        a_full = np.tile(amp, d_up)
                    src_list.append(src)
                    dst_list.append(dst)
                    amp_list.append(a_full)

        self._src = np.concatenate(src_list)
        self._dst = np.concatenate(dst_list)
        self._amp = np.concatenate(amp_list)

        # 对角 U 项：每个基态的双占据数 doublon[iu, idn] = popcount(up_iu & down_idn)
        pc = popcount_table(n)
        doublon_grid = pc[self.basis.states_up[:, None] & self.basis.states_down[None, :]]
        self._doublon = doublon_grid.astype(np.float64).ravel()  # C 序 = iu*dim_down+idn
        if self.defect == "drop_u":
            self._doublon_eff = np.zeros_like(self._doublon)  # 对抗演示
        else:
            self._doublon_eff = self.U * self._doublon

    # ------------------------------------------------------------------ #
    # matrix-free 主路径
    # ------------------------------------------------------------------ #
    def apply(self, psi: np.ndarray) -> np.ndarray:
        """返回 H|psi>，不修改输入。全部走 numpy 花式索引，无任何显式矩阵。"""
        psi = np.asarray(psi, dtype=np.float64)
        out = self._doublon_eff * psi
        np.add.at(out, self._dst, self._amp * psi[self._src])
        return out

    def apply_1p(self, psi: np.ndarray) -> np.ndarray:
        """LanczosEngine 使用的矩阵-向量乘接口（别名，便于传入 callable）。"""
        return self.apply(psi)

    # ------------------------------------------------------------------ #
    # 显式稀疏矩阵（仅校检与第 3 问直接求解对比）
    # ------------------------------------------------------------------ #
    def build_sparse(self) -> sp.csr_matrix:
        data = np.concatenate([self._amp, self._doublon_eff])
        rows = np.concatenate([self._dst, np.arange(self.dim, dtype=np.int64)])
        cols = np.concatenate([self._src, np.arange(self.dim, dtype=np.int64)])
        return sp.csr_matrix((data, (rows, cols)), shape=(self.dim, self.dim))

    def hermiticity_defect(self) -> float:
        """||H - H^T||_inf：非零即非厄米（针对 B6 费米子符号 / 丢 h.c. 类错误）。"""
        h = self.build_sparse()
        return float(np.abs(h - h.T).max()) if h.nnz else 0.0
