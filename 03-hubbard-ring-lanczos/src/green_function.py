# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""连分数 resolvent：[(z - H)^{-1}]_{00} 的正确实现、直接求解基准与两个教学用错误版本。

反向递归算法：
    g_M = 1/(z - a_M)                     <- 最深一层必须包含 a_M
    g_m = 1/(z - a_m - b_m^2 * g_{m+1}),  m = M-1, ..., 0
连分数是嵌套结构：第 m 层依赖第 m+1 层，所以必须从最深层往回回代。
z 可为复标量或 ndarray（对整条 omega 网格一次性向量化求值）。

两个典型错误版本（用于对抗测试验证校验有效性）：
    forward_recursion_WRONG : 从浅层迭代到深层。不报错但等价于把系数顺序
        反过来算另一个三对角矩阵，极点系统性漂移（谱全错）。
    off_by_one_WRONG        : g=0 且从 m=M-1 开始回代，丢掉 a_M 那一层，
        等价于只求 M x M 主子块的逆，偏差 O(1)。
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def continued_fraction_g00(z, alphas: np.ndarray, betas: np.ndarray):
    """[(z - H)^{-1}]_{00}，反向递归；最深一层必须包含 a_M。

    参数 z 支持标量或 numpy 数组（向量化）；alphas 长 M+1、betas 长 M。
    """
    alphas = np.asarray(alphas, dtype=np.float64)
    betas = np.asarray(betas, dtype=np.float64)
    if len(betas) != max(len(alphas) - 1, 0):
        raise ValueError("betas 必须比 alphas 少一个（或为空）")
    m_depth = len(alphas) - 1
    g = 1.0 / (z - alphas[m_depth])       # 最深层：1/(z - a_M)，不是 0！
    for m in range(m_depth - 1, -1, -1):  # 从深到浅回代
        g = 1.0 / (z - alphas[m] - betas[m] ** 2 * g)
    return g


def direct_resolvent_g00(h_sparse: sp.csr_matrix, z: complex) -> complex:
    """直接求解 (z - H) x = e0 作为直接求解基准。

    e0 = 块内第一个基矢。注意：连分数给出的是 Lanczos 起始矢量上的矩阵元，
    因此直接求解必须使用同一个起始向量 e0。
    """
    dim = h_sparse.shape[0]
    e0 = np.zeros(dim, dtype=np.complex128)
    e0[0] = 1.0
    a_op = (z * sp.identity(dim, dtype=np.complex128, format="csr") - h_sparse).tocsc()
    x = spla.spsolve(a_op, e0)
    return complex(x[0])


# --------------------------------------------------------------------- #
# 教学用错误实现（命名带 _WRONG，只用于对照实验，主路径绝不调用）
# --------------------------------------------------------------------- #
def forward_recursion_WRONG(z, alphas: np.ndarray, betas: np.ndarray):
    """错误示范：从浅层迭代到深层（常见陷阱之一）。

    循环里约定 b_M = 0 使代码可运行，但它算的是"系数倒序后的另一个三对角
    矩阵"的 00 元 —— 极点系统性漂移，谱形完全错误。
    """
    alphas = np.asarray(alphas, dtype=np.float64)
    betas = np.asarray(betas, dtype=np.float64)
    g = 0.0
    for m in range(len(alphas)):          # 错：从浅到深
        b_m = betas[m] if m < len(betas) else 0.0
        g = 1.0 / (z - alphas[m] - b_m ** 2 * g)
    return g


def off_by_one_WRONG(z, alphas: np.ndarray, betas: np.ndarray):
    """错误示范：丢掉 a_M 那一层（常见陷阱之二）。

    g = 0 且从 m = M-1 开始回代，等于只用 T 的左上 M x M 主子块求逆，
    偏差可达 O(1)（8 层示例 ~3.5e-1）。
    """
    alphas = np.asarray(alphas, dtype=np.float64)
    betas = np.asarray(betas, dtype=np.float64)
    m_depth = len(alphas) - 1
    g = 0.0
    for m in range(m_depth - 1, -1, -1):  # 错：起点少一层，丢了 a_M
        g = 1.0 / (z - alphas[m] - betas[m] ** 2 * g)
    return g


def continued_fraction_convergence(z: complex, alphas: np.ndarray, betas: np.ndarray,
                                   steps_list, direct_value: complex = None) -> list:
    """随 Lanczos 步数 L 增多，连分数与直接求解的偏差序列。

    层数约定（易混，务必注意）：steps_list 中的 L 指"**用前 L 个系数**
    alphas[:L], betas[:L-1]"，即截断后的 T 是 L x L（含 a_0..a_{L-1}）。
    即 "L 步 Lanczos" 对应 L×L 三对角矩阵 T；
    若写成"含 a_L"则比本约定多一层，比较时须统一口径。

    用前 L 步系数算 g00，与 direct_value 对比。
    direct_value 缺省用全长度连分数自身作参考。
    """
    if direct_value is None:
        direct_value = complex(continued_fraction_g00(z, alphas, betas))
    deviations = []
    for n_steps in steps_list:
        if n_steps < 1 or n_steps > len(alphas):
            raise ValueError(f"步数 {n_steps} 超出可用系数范围 [1, {len(alphas)}]")
        g_l = continued_fraction_g00(z, alphas[:n_steps], betas[:n_steps - 1])
        deviations.append(abs(complex(g_l) - direct_value))
    return deviations
