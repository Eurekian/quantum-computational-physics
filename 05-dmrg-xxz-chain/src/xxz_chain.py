# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""J1-J2 XXZ 链哈密顿量的多种构造口径（约定见 standard conventions-C2）。

四种口径
--------
    hamiltonian_dense           全空间稠密（np.kron 逐键链），N <= 12
    hamiltonian_full_sparse     全空间稀疏（scipy.sparse.kron 逐键），N <= 16
    hamiltonian_sector          S^z 扇区稀疏（全空间稀疏经选择矩阵 S 投影 S^T H S），N <= 20
    hamiltonian_linear_operator 全空间 LinearOperator（reshape/tensordot 逐键 matvec），N <= 20

键集合（字面定义，conventions API specification）
--------
    OBC：NN 键 (j, j+1)，j=0..N-2；NNN 键 (j, j+2)，j=0..N-3
    PBC：NN 与 NNN 均取 j=0..N-1 并对 N 取模（N=4 的 J2 重复计数为已声明约定）
    每条键 (a,b) 的算符： (Jxy/2)(Sp_a Sm_b + Sm_a Sp_b) + Jz·Sz_a Sz_b，
    NN 键 (Jxy, Jz) = (J1, J1·delta)，NNN 键 (Jxy, Jz) = (J2, J2·delta)。

_mutant 注入（校检有效性验证用；合法值集合固定）
--------
    "drop_J2"   去掉全部 NNN 键
    "flip_sign" 仅键 (0,1) 的 J1 系数取负（三分量同取负）
    "add_wrap"  在原键集上额外加回绕键 (0, N-1) 的 J1 项（对 OBC 有意义；
                PBC 下会与既有回绕键叠加，属字面定义）
    未知取值一律 raise ValueError。

指标约定
--------
    np.kron(A,B) 中 A 慢 B 快（C 序）；格点 j 对应整数基矢 s=Σ b_j 2^j 的第
    j 个比特（格点 0 = 最低位）；张量口径 v.reshape([2]*N) 的轴 a 对应格点
    N-1-a。该键算符对两格点同时交换对称，故键内 (a,b) 与 (b,a) 等价。
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .spinops import sz, sp as _sp_op, sm as _sm_op

_DENSE_MAX_N = 12
_SPARSE_MAX_N = 16
_SECTOR_MAX_N = 20
_LINOP_MAX_N = 20

_VALID_MUTANTS = (None, "drop_J2", "flip_sign", "add_wrap")

# 模块内只读常量（自旋矩阵，永不改动；公开 API 一律经 spinops 返回新数组）
_SZ = sz()
_SP = _sp_op()
_SM = _sm_op()


def _check_mutant(_mutant) -> None:
    """校验 _mutant 合法性；未知取值 raise ValueError。"""
    if _mutant not in _VALID_MUTANTS:
        raise ValueError(
            f"未知 _mutant={_mutant!r}；合法值：{_VALID_MUTANTS}"
        )


def _check_N(N, upper: int, what: str) -> None:
    """校验 N 为 int 且 2 <= N <= upper，否则 raise ValueError。"""
    if not isinstance(N, (int, np.integer)) or isinstance(N, bool):
        raise ValueError(f"{what} 的 N 必须为 int，得到 {type(N).__name__}: {N!r}")
    if not 2 <= N <= upper:
        raise ValueError(f"{what} 需要 2 <= N <= {upper}，得到 N={N}")


def _bonds(N, J1, J2, delta, pbc, _mutant):
    """生成键列表 [(lo, hi, Jxy, Jz), ...]（已归一化 lo<hi；含 mutant 变换）。

    返回顺序：先全部 NN 键（j 升序），再全部 NNN 键（j 升序），最后 add_wrap
    追加的回绕键——该顺序对 OBC+add_wrap 与 PBC(J2=0) 给出完全相同的浮点
    累加序列（两者矩阵逐比特一致）。
    """
    _check_mutant(_mutant)
    J1f, J2f, df = float(J1), float(J2), float(delta)
    raw = []  # (a, b, Jxy, Jz)，保持生成时的方向（未做 lo<hi 归一化）
    n_nn = N if pbc else N - 1
    for j in range(n_nn):
        raw.append((j, (j + 1) % N, J1f, J1f * df))
    if _mutant != "drop_J2":
        n_nnn = N if pbc else N - 2
        for j in range(n_nnn):
            raw.append((j, (j + 2) % N, J2f, J2f * df))
    if _mutant == "flip_sign":
        # 仅键 (0,1)（即 NN 键 j=0）的 J1 系数取负：三分量同取负
        raw = [
            (a, b, -Jxy, -Jz) if (a, b) == (0, 1) else (a, b, Jxy, Jz)
            for (a, b, Jxy, Jz) in raw
        ]
    if _mutant == "add_wrap":
        raw.append((0, N - 1, J1f, J1f * df))
    out = []
    for (a, b, Jxy, Jz) in raw:
        if a == b:
            # 仅 N=2 PBC 的 NNN 键会出现自键：(j, (j+2) mod 2) = (j, j)
            if Jxy == 0.0 and Jz == 0.0:
                continue  # 零系数自键无贡献，直接跳过
            raise ValueError(
                "PBC 的 NNN 键在 N=2 上退化为自键（j 与 (j+2) mod N 为同一格点），"
                "非零 J2 下该字面定义无物理意义，拒绝构造"
            )
        lo, hi = (a, b) if a < b else (b, a)
        out.append((lo, hi, Jxy, Jz))
    return out


def _bond_terms(lo, hi, Jxy, Jz):
    """把一条键拆为三个乘积项 [(系数, O_hi, O_lo), ...]。

    (Jxy/2)(Sp_hi Sm_lo + Sm_hi Sp_lo) + Jz·Sz_hi Sz_lo
    （对 (hi,lo) 同时交换对称，与原式 (a,b) 写法逐元素相同）。
    """
    return (
        (0.5 * Jxy, _SP, _SM),
        (0.5 * Jxy, _SM, _SP),
        (Jz, _SZ, _SZ),
    )


def _embed_pair_dense(N, hi, O_hi, lo, O_lo) -> np.ndarray:
    """构造双格点算符 O_hi ⊗ O_lo 的 2^N×2^N 稠密矩阵（其余格点为恒等）。

    kron 链自慢到快：I[格点 hi+1..N-1] ⊗ O_hi ⊗ I[格点 lo+1..hi-1] ⊗ O_lo
    ⊗ I[格点 0..lo-1]（np.kron(A,B) 中 A 慢 B 快，格点 0=最低位=最快）。
    """
    left = np.eye(2 ** (N - 1 - hi), dtype=np.float64)
    mid = np.eye(2 ** (hi - lo - 1), dtype=np.float64)
    right = np.eye(2 ** lo, dtype=np.float64)
    return np.kron(left, np.kron(O_hi, np.kron(mid, np.kron(O_lo, right))))


def _embed_pair_sparse(N, hi, O_hi, lo, O_lo):
    """构造双格点算符 O_hi ⊗ O_lo 的 2^N×2^N 稀疏 csr 矩阵（同稠密版本的键序）。"""
    left = sp.identity(2 ** (N - 1 - hi), dtype=np.float64, format="csr")
    mid = sp.identity(2 ** (hi - lo - 1), dtype=np.float64, format="csr")
    right = sp.identity(2 ** lo, dtype=np.float64, format="csr")
    core = sp.kron(mid, sp.kron(sp.csr_matrix(O_lo), right, format="csr"),
                   format="csr")
    return sp.kron(left, sp.kron(sp.csr_matrix(O_hi), core, format="csr"),
                   format="csr")


def hamiltonian_dense(N, J1, J2, delta, pbc=False, _mutant=None) -> np.ndarray:
    """全空间稠密哈密顿量（2^N × 2^N，float64），要求 N <= 12。

    参数
    ----
    N, J1, J2, delta : 链长与耦合参数（见模块 docstring 的键公式）。
    pbc : bool，True 为周期边界（两组键均 j=0..N-1 mod N 的字面定义）。
    _mutant : None | "drop_J2" | "flip_sign" | "add_wrap"（未知 raise ValueError）。

    返回
    ----
    np.ndarray，形状 (2^N, 2^N)，对称实矩阵。
    """
    _check_N(N, _DENSE_MAX_N, "hamiltonian_dense")
    dim = 2 ** N
    H = np.zeros((dim, dim), dtype=np.float64)
    for (lo, hi, Jxy, Jz) in _bonds(N, J1, J2, delta, pbc, _mutant):
        for (coef, O_hi, O_lo) in _bond_terms(lo, hi, Jxy, Jz):
            if coef == 0.0:
                continue  # 零系数项跳过（与加上 0*x 逐比特等价）
            H += coef * _embed_pair_dense(N, hi, O_hi, lo, O_lo)
    return H


def _hamiltonian_sparse(N, J1, J2, delta, pbc, _mutant):
    """全空间稀疏哈密顿量（内部口径，无 N<=16 上限；供 sector 投影复用）。"""
    dim = 2 ** N
    H = sp.csr_matrix((dim, dim), dtype=np.float64)
    for (lo, hi, Jxy, Jz) in _bonds(N, J1, J2, delta, pbc, _mutant):
        for (coef, O_hi, O_lo) in _bond_terms(lo, hi, Jxy, Jz):
            if coef == 0.0:
                continue
            H = H + coef * _embed_pair_sparse(N, hi, O_hi, lo, O_lo)
    return H.tocsr()


def hamiltonian_full_sparse(N, J1, J2, delta, pbc=False, _mutant=None):
    """全空间稀疏哈密顿量（csr_matrix，float64），要求 N <= 16。

    参数与 _mutant 语义与 hamiltonian_dense 完全一致；矩阵元与稠密口径逐
    元素相同（稀疏只是省内存的另一种装配方式）。
    """
    _check_N(N, _SPARSE_MAX_N, "hamiltonian_full_sparse")
    return _hamiltonian_sparse(N, J1, J2, delta, pbc, _mutant)


def hamiltonian_sector(N, J1, J2, delta, nup=None, pbc=False, _mutant=None):
    """S^z_tot = (nup - N/2) 扇区的稀疏哈密顿量（csr_matrix），N <= 20。

    由全空间稀疏 H 经选择矩阵 S 投影：H_sector = S^T H S，其中
    S[s_i, i] = 1，s_i 为 sector_basis(N, nup) 的第 i 个整数。nup 缺省
    N//2（Sz=0 扇区，基态所在扇区）。
    """
    _check_N(N, _SECTOR_MAX_N, "hamiltonian_sector")
    if nup is None:
        nup = N // 2
    if not isinstance(nup, (int, np.integer)) or isinstance(nup, bool):
        raise ValueError(
            f"nup 必须为 int，得到 {type(nup).__name__}: {nup!r}"
        )
    if not 0 <= nup <= N:
        raise ValueError(f"nup 必须满足 0 <= nup <= N，得到 nup={nup}, N={N}")
    H_full = _hamiltonian_sparse(N, J1, J2, delta, pbc, _mutant)
    basis = sector_basis(N, nup)
    d = basis.size
    S = sp.csr_matrix(
        (np.ones(d, dtype=np.float64), (basis, np.arange(d, dtype=np.int64))),
        shape=(2 ** N, d),
    )
    return sp.csr_matrix(S.T @ (H_full @ S))


def hamiltonian_linear_operator(N, J1, J2, delta, pbc=False):
    """全空间 2^N 维的 LinearOperator（float64），N <= 20。

    matvec 用张量收缩实现：v.reshape([2]*N) 的轴 a 对应格点 N-1-a（C 序，
    格点 0=最低位）；逐键用 tensordot 收缩两根轴、np.moveaxis 搬回原位。
    不接受 _mutant（mutant 注入仅限三种显式矩阵构造）。
    """
    _check_N(N, _LINOP_MAX_N, "hamiltonian_linear_operator")
    dim = 2 ** N
    tensor_shape = [2] * N
    Sz, Sp, Sm = _SZ, _SP, _SM
    prepared = []  # (ax_hi, ax_lo, 2x2x2x2 键算符)
    for (lo, hi, Jxy, Jz) in _bonds(N, J1, J2, delta, pbc, None):
        B4 = (
            0.5 * Jxy * (np.kron(Sp, Sm) + np.kron(Sm, Sp))
            + Jz * np.kron(Sz, Sz)
        )
        prepared.append((N - 1 - hi, N - 1 - lo, B4.reshape(2, 2, 2, 2)))

    def _matvec(v):
        x = np.asarray(v, dtype=np.float64).ravel()
        T = x.reshape(tensor_shape)
        out = np.zeros(tensor_shape, dtype=np.float64)
        for (ax_hi, ax_lo, B) in prepared:
            # B 的轴 (出 hi, 出 lo, 入 hi, 入 lo)；收缩后 moveaxis 搬回原轴位
            tmp = np.tensordot(B, T, axes=([2, 3], [ax_hi, ax_lo]))
            out += np.moveaxis(tmp, [0, 1], [ax_hi, ax_lo])
        return out.reshape(dim)

    return spla.LinearOperator((dim, dim), matvec=_matvec, dtype=np.float64)


def sector_basis(N, nup) -> np.ndarray:
    """S^z 扇区基：所有 popcount(s) == nup 的整数 s，升序 int64 数组。

    约定 b_j=1 ⇔ 格点 j 自旋向上（standard conventions），故
    popcount(s) 即自旋向上的格点数；nup=N//2 对应 S^z_tot=0 扇区。
    要求 1 <= N <= 20、0 <= nup <= N，否则 raise ValueError。
    """
    if not isinstance(N, (int, np.integer)) or isinstance(N, bool):
        raise ValueError(f"N 必须为 int，得到 {type(N).__name__}: {N!r}")
    if not 1 <= N <= _SECTOR_MAX_N:
        raise ValueError(f"sector_basis 需要 1 <= N <= {_SECTOR_MAX_N}，得到 N={N}")
    if not isinstance(nup, (int, np.integer)) or isinstance(nup, bool):
        raise ValueError(f"nup 必须为 int，得到 {type(nup).__name__}: {nup!r}")
    if not 0 <= nup <= N:
        raise ValueError(f"nup 必须满足 0 <= nup <= N，得到 nup={nup}, N={N}")
    all_s = np.arange(2 ** N, dtype=np.int64)
    return all_s[np.bitwise_count(all_s) == nup]
