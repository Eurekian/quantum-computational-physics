# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""独立参考实现。

纪律：
- 只依赖 numpy / scipy 标准库；绝不 import src（itebd 包）。
- 除 ``ref_ed_dense``（校验 src sparse ED 用的 dense 对照）外，**全程不用 np.kron**。
- 全部走"算符作用定义 / 显式指标循环"路线，与 src 的 kron/einsum 路线完全不同。

约定（conventions 约定约定）：
- 局域基：bit b∈{0,1}，σz 本征值 z = 1−2b（index 0 ↔ z=+1）；σx 翻转位。
- 三格点窗口 8 维基矢索引 = 4*b1 + 2*b2 + b3（kron 顺序 A⊗B⊗C，锁定#3）。
- 哈密顿量 H = Σ_j[−(σx_j + σz_jσz_{j+1}) + g(σx_jσz_{j+1}σz_{j+2} + σz_jσz_{j+1}σx_{j+2})]。

mutant 变体系数表（与 src 接口约定；语义歧义已在独立实现）：
- "divided"       主线 ĥ：−(XII+IXI+IIX)/3 − (ZZI+IZZ)/2 + g(XZZ+ZZX)
- "firstsite"     h̃（3.1d）：−XII − ZZI + g(XZZ+ZZX)
- "mut_no3body"   去三体：−(XII+IXI+IIX)/3 − (ZZI+IZZ)/2
- "mut_g_moved"   g 挪到两体系数：−(XII+IXI+IIX)/3 − g(ZZI+IZZ)/2 + (XZZ+ZZX)
- "mut_div2"      一体项除 2 而非除 3：−(XII+IXI+IIX)/2 − (ZZI+IZZ)/2 + g(XZZ+ZZX)
"""

import numpy as np

FOUR_OVER_PI = 4.0 / np.pi  # 1.2732395447351627（g=0 能量取负）

# ---------------------------------------------------------------------------
# Pauli 串的算符作用（不用 kron）
# ---------------------------------------------------------------------------

def _bits(idx):
    """8 维基矢索引 -> (b1, b2, b3)。"""
    return (idx >> 2) & 1, (idx >> 1) & 1, idx & 1


def _index(b1, b2, b3):
    return 4 * b1 + 2 * b2 + b3


def _apply_string(string, b1, b2, b3):
    """把 Pauli 串（如 'XZZ'，最左字符 = 窗口位 1）作用在 |b1,b2,b3> 上。

    返回 (nb1, nb2, nb3, sign)：σx 翻转对应位、σz 给出 z=1−2b 的符号。
    """
    bits = [b1, b2, b3]
    sign = 1.0
    for k, ch in enumerate(string):
        if ch == "I":
            continue
        elif ch == "X":
            bits[k] = 1 - bits[k]
        elif ch == "Z":
            if bits[k] == 1:
                sign = -sign
        else:
            raise ValueError(f"非法 Pauli 字符 {ch!r} in {string!r}")
    return bits[0], bits[1], bits[2], sign


_VARIANT_TERMS = {
    "divided": lambda g: [
        (-1.0 / 3.0, "XII"), (-1.0 / 3.0, "IXI"), (-1.0 / 3.0, "IIX"),
        (-1.0 / 2.0, "ZZI"), (-1.0 / 2.0, "IZZ"),
        (g, "XZZ"), (g, "ZZX"),
    ],
    "firstsite": lambda g: [
        (-1.0, "XII"), (-1.0, "ZZI"),
        (g, "XZZ"), (g, "ZZX"),
    ],
    "mut_no3body": lambda g: [
        (-1.0 / 3.0, "XII"), (-1.0 / 3.0, "IXI"), (-1.0 / 3.0, "IIX"),
        (-1.0 / 2.0, "ZZI"), (-1.0 / 2.0, "IZZ"),
    ],
    "mut_g_moved": lambda g: [
        (-1.0 / 3.0, "XII"), (-1.0 / 3.0, "IXI"), (-1.0 / 3.0, "IIX"),
        (-g / 2.0, "ZZI"), (-g / 2.0, "IZZ"),
        (1.0, "XZZ"), (1.0, "ZZX"),
    ],
    "mut_div2": lambda g: [
        (-1.0 / 2.0, "XII"), (-1.0 / 2.0, "IXI"), (-1.0 / 2.0, "IIX"),
        (-1.0 / 2.0, "ZZI"), (-1.0 / 2.0, "IZZ"),
        (g, "XZZ"), (g, "ZZX"),
    ],
}

VARIANTS = tuple(_VARIANT_TERMS)


def ref_local_h(g, variant="divided"):
    """8x8 窗口算符，算符作用定义（枚举 8 基矢逐项作用，不用 np.kron）。"""
    if variant not in _VARIANT_TERMS:
        raise ValueError(f"未知 variant={variant!r}，合法值: {VARIANTS}")
    H = np.zeros((8, 8))
    for s in range(8):
        b1, b2, b3 = _bits(s)
        for coef, string in _VARIANT_TERMS[variant](float(g)):
            nb1, nb2, nb3, sign = _apply_string(string, b1, b2, b3)
            H[_index(nb1, nb2, nb3), s] += coef * sign
    return H


def ref_h_pbc3(g):
    """3 格点 PBC 的 H（8x8），同样用算符作用定义。

    对角：−Σ_bonds z_j·z_{j+1}，键 (0,1),(1,2),(2,0)。
    非对角（翻转位 j）：−1 + g·(z_{(j+1)%3}·z_{(j+2)%3}) + g·(z_{(j−2)%3}·z_{(j−1)%3})
      第一 g 项来自 σx_jσz_{j+1}σz_{j+2}，第二 g 项来自 σz_{j−2}σz_{j−1}σx_j
      （PBC 下 σz_jσz_{j+1}σx_{j+2} 的翻转位 j+2 改写为 j）。N=3 环上两三体族均落在环内。
    """
    g = float(g)
    H = np.zeros((8, 8))
    for s in range(8):
        b = _bits(s)
        z = [1 - 2 * b[k] for k in range(3)]
        diag = 0.0
        for j in range(3):
            diag -= z[j] * z[(j + 1) % 3]
        H[s, s] += diag
        for j in range(3):
            amp = -1.0
            amp += g * (z[(j + 1) % 3] * z[(j + 2) % 3])   # σx_j σz_{j+1} σz_{j+2}
            amp += g * (z[(j - 2) % 3] * z[(j - 1) % 3])   # σz_{j-2} σz_{j-1} σx_j
            nb = list(b)
            nb[j] = 1 - nb[j]
            H[_index(*nb), s] += amp
    return H


def ref_rotate_window(h8, r):
    """旋转 R_r：把窗口 (0,1,2)（ĥ 的三个位）映到环上格点 (r, r+1, r+2) mod 3。

    用显式指标置换实现：窗口位 k 上的自旋放到环上格点 (r+k)%3。
    """
    r = int(r) % 3
    perm = [0] * 8
    for s in range(8):
        b = _bits(s)
        lat = [0, 0, 0]
        for k in range(3):
            lat[(r + k) % 3] = b[k]
        perm[s] = _index(*lat)
    out = np.zeros((8, 8))
    for col in range(8):
        for row in range(8):
            out[perm[row], perm[col]] = h8[row, col]
    return out


# ---------------------------------------------------------------------------
# Vidal 张量（显式循环，不用 einsum/tensordot）
# ---------------------------------------------------------------------------

def ref_make_theta(T, G, r):
    """Θ_r[a,s1,s2,s3,b] 的纯 Python 多重循环拼装。

    Θ_r = G_{r−1} T_r G_r T_{r+1} G_{r+1} T_{r+2} G_{r+2}（键按 3 取模回绕）：
      Θ[a,s1,s2,s3,b] = G[(r-1)%3][a] · Σ_{m1,m2} T[r][a,s1,m1] G[r][m1]
                        T[(r+1)%3][m1,s2,m2] G[(r+1)%3][m2] T[(r+2)%3][m2,s3,b]
                        · G[(r+2)%3][b]
    """
    r = int(r) % 3
    T0, T1, T2 = T[r], T[(r + 1) % 3], T[(r + 2) % 3]
    g_left = G[(r - 1) % 3]        # 键 r−1（= (r+2)%3）
    g0, g1 = G[r], G[(r + 1) % 3]
    g_right = G[(r + 2) % 3]       # 键 r+2
    Dl, _, Dm1 = T0.shape
    Dm2 = T1.shape[2]
    Dr = T2.shape[2]
    if T1.shape[0] != Dm1 or T2.shape[0] != Dm2:
        raise ValueError("T 链键维数不匹配")
    if len(g_left) != Dl or len(g0) != Dm1 or len(g1) != Dm2 or len(g_right) != Dr:
        raise ValueError("G 与键维数不匹配")
    out = np.zeros((Dl, 2, 2, 2, Dr))
    for a in range(Dl):
        for s1 in range(2):
            for s2 in range(2):
                for s3 in range(2):
                    for b in range(Dr):
                        acc = 0.0
                        for m1 in range(Dm1):
                            t0 = T0[a, s1, m1] * g0[m1]
                            for m2 in range(Dm2):
                                acc += t0 * T1[m1, s2, m2] * g1[m2] * T2[m2, s3, b]
                        out[a, s1, s2, s3, b] = g_left[a] * acc * g_right[b]
    return out


def ref_apply_gate(theta, U8):
    """门作用的矩阵路线（与 6-leg einsum 不同）：

    theta (Dl,2,2,2,Dr) -> (Dl*8, Dr) 矩阵 M（行索引 a*8 + 4*s1 + 2*s2 + s3，
    恰为 kron 顺序，锁定#3/#7 的 rowmajor），U8 逐块作用在每个 a 的 8 维行块上
    （等价于 (I_Dl ⊗ U8) @ M，但用显式切片循环实现），再 reshape 回。
    """
    Dl, s1n, s2n, s3n, Dr = theta.shape
    if (s1n, s2n, s3n) != (2, 2, 2):
        raise ValueError(f"theta 形状异常: {theta.shape}")
    if U8.shape != (8, 8):
        raise ValueError(f"U8 形状异常: {U8.shape}")
    M = theta.reshape(Dl * 8, Dr)
    out = np.empty_like(M)
    for a in range(Dl):
        out[8 * a: 8 * a + 8, :] = U8 @ M[8 * a: 8 * a + 8, :]
    return out.reshape(Dl, 2, 2, 2, Dr)


def ref_rebuild(T_r, G_r, T_r1, G_r1, T_r2, G_left, G_right):
    """把两次 SVD 拆分结果拼回 Θ（乘回左右 G 对角），显式循环。

    Θ[a,s1,s2,s3,b] = G_left[a] Σ_{c1,c2} T_r[a,s1,c1] G_r[c1] T_r1[c1,s2,c2]
                      G_r1[c2] T_r2[c2,s3,b] G_right[b]
    """
    Dl, _, Dc1 = T_r.shape
    Dc2 = T_r1.shape[2]
    Dr = T_r2.shape[2]
    out = np.zeros((Dl, 2, 2, 2, Dr))
    for a in range(Dl):
        for s1 in range(2):
            for s2 in range(2):
                for s3 in range(2):
                    for b in range(Dr):
                        acc = 0.0
                        for c1 in range(Dc1):
                            for c2 in range(Dc2):
                                acc += (T_r[a, s1, c1] * G_r[c1]
                                        * T_r1[c1, s2, c2] * G_r1[c2]
                                        * T_r2[c2, s3, b])
                        out[a, s1, s2, s3, b] = G_left[a] * acc * G_right[b]
    return out


# ---------------------------------------------------------------------------
# dense ED（本文件唯一允许 np.kron 之处：校验 src sparse ED）
# ---------------------------------------------------------------------------

_I2 = np.eye(2)
_X = np.array([[0.0, 1.0], [1.0, 0.0]])
_Z = np.array([[1.0, 0.0], [0.0, -1.0]])


def _op_at(op, site, N):
    """op 作用在第 site 个格点（0 基）的 2^N 维算符，np.kron 显式链。"""
    mats = [op if k == site else _I2 for k in range(N)]
    m = mats[0]
    for mm in mats[1:]:
        m = np.kron(m, mm)
    return m


def ref_ed_dense(g, N):
    """OBC 有限链 H（np.kron 显式构造，2<=N<=10），numpy.linalg.eigh 全谱。

    返回 (E0: float, spectrum: ndarray 升序)。
    """
    N = int(N)
    if not 2 <= N <= 12:
        raise ValueError("ref_ed_dense 仅支持 2<=N<=12（dense 内存/时间限制）")
    g = float(g)
    D = 2 ** N
    H = np.zeros((D, D))
    for j in range(N):
        H -= _op_at(_X, j, N)
    for j in range(N - 1):
        H -= _op_at(_Z, j, N) @ _op_at(_Z, j + 1, N)
    for j in range(N - 2):
        H += g * _op_at(_X, j, N) @ _op_at(_Z, j + 1, N) @ _op_at(_Z, j + 2, N)
        H += g * _op_at(_Z, j, N) @ _op_at(_Z, j + 1, N) @ _op_at(_X, j + 2, N)
    evals, _ = np.linalg.eigh(H)
    return float(evals[0]), evals


# ---------------------------------------------------------------------------
# 自校准
# ---------------------------------------------------------------------------

ED_ANCHOR_0428 = {8: -1.032354803, 10: -1.028176812}   # 规格校检6 参考值 (E0/N)


def self_test():
    """返回自校准结果 dict（不断言；断言在 test_ref_selfcheck.py）。

    (a) ref_ed_dense(0, N) 的 E0/N 随 N 趋向 −4/π；
    (b) Σ_r R_r·ref_local_h(g,'divided') == ref_h_pbc3(g) 逐元素（解析恒等式）；
    (c) ref_ed_dense(0.428, N=8,10) E0/N 与规格锚点差（校准 ref_impl 自身）。
    """
    res = {}

    # (a) g=0 外推趋势
    series = []
    for N in (2, 4, 6, 8, 10):
        E0, _ = ref_ed_dense(0.0, N)
        series.append((N, E0 / N))
    res["g0_ed_series"] = series
    res["g0_last_dev_from_4_over_pi"] = abs(series[-1][1] + FOUR_OVER_PI)

    # (b) 旋转和恒等式
    identity_errs = {}
    for g in (0.0, 0.428, 1.0):
        hsum = np.zeros((8, 8))
        for r in range(3):
            hsum += ref_rotate_window(ref_local_h(g, "divided"), r)
        identity_errs[g] = float(np.max(np.abs(hsum - ref_h_pbc3(g))))
    res["identity_max_err"] = identity_errs

    # (c) ED 解析锚点（g=0.428）
    anchor_errs = {}
    for N, ref in ED_ANCHOR_0428.items():
        E0, _ = ref_ed_dense(0.428, N)
        anchor_errs[N] = abs(E0 / N - ref)
    res["anchor_errs_0428"] = anchor_errs

    # 附加互验：mutant 在退化参数点的数学事实（供 mutant 矩阵设计依据）
    res["fact_no3body_g0_equals_divided"] = float(
        np.max(np.abs(ref_local_h(0.0, "mut_no3body") - ref_local_h(0.0, "divided"))))
    res["fact_g_moved_g1_equals_divided"] = float(
        np.max(np.abs(ref_local_h(1.0, "mut_g_moved") - ref_local_h(1.0, "divided"))))
    res["fact_div2_g0_differs_from_divided"] = float(
        np.max(np.abs(ref_local_h(0.0, "mut_div2") - ref_local_h(0.0, "divided"))))
    return res


if __name__ == "__main__":
    out = self_test()
    print("== ref_impl.self_test() ==")
    print("(a) g=0 ED 序列 (N, E0/N):")
    for N, e in out["g0_ed_series"]:
        dev = e + FOUR_OVER_PI
        print(f"    N={N:2d}  E0/N={e:.10f}  偏离-4/pi={dev:+.3e}")
    print(f"(a) 末点 |E0/N + 4/pi| = {out['g0_last_dev_from_4_over_pi']:.3e}")
    print("(b) 旋转和恒等式 max err:", {k: f"{v:.2e}" for k, v in out["identity_max_err"].items()})
    print("(c) ED 锚点 err:", {k: f"{v:.2e}" for k, v in out["anchor_errs_0428"].items()})
    print("mutant 退化点事实: no3body@0 =%.2e  g_moved@1 =%.2e  div2@0 =%.2e" % (
        out["fact_no3body_g0_equals_divided"],
        out["fact_g_moved_g1_equals_divided"],
        out["fact_div2_g0_differs_from_divided"]))
