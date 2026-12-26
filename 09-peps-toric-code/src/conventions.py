# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""锁定约定（C1-C15）与版本戳。详见 conventions

C1  模型（按规格，与文献相差逐边 Hadamard，酉等价）：
    H = -sum_v A_v - sum_p B_p,  A_v = prod_{j in v} sigma^x_j,  B_p = prod_{j in p} sigma^z_j
C2  X 基底：基矢 |b>, b = sum_i b_i 2^i; b_i=1 <=> 圈边(sigma^x=-1)。
    该基底中 sigma^x 对角（(-1)^{b_j}），sigma^z 翻转比特 j。
C3  边->比特序：先全部 H(x,y)（y 外层、x 内层），再全部 V(x,y)（y 外层、x 内层）；
    OBC 只取存在边（H: x<=Lx-2; V: y<=Ly-2）。
C7  熵用自然对数 ln；gamma = -S_A-S_B-S_C+S_AB+S_BC+S_AC-S_ABC。
C13 数据文件不含墙钟时间（保证重跑逐字节一致）。
"""

VERSION = "v1.0.0"

def stamp(Lx: int, Ly: int, bc: str) -> str:
    """产物参数戳（C13）。bc in {'pbc','obc'}。"""
    if bc not in ("pbc", "obc"):
        raise ValueError(f"bc must be 'pbc' or 'obc', got {bc!r}")
    return f"Lx{Lx}_Ly{Ly}_{bc}_{VERSION}"
