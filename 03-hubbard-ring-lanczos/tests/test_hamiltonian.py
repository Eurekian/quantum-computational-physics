# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""test_hamiltonian.py — 哈密顿量独立对拍测试（核心交叉验证）。

针对错误类别：键漏项、h.c. 漏项、U 项错、费米子符号错、自旋放错位、t/U 参数写死。
期望值来源：tests/oracle.py 的独立稠密构造（有序元组 + 显式二次量化，与 src 无共享代码）
           + 自由费米子解析能级。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy.sparse.linalg import eigsh

from harness import src_module, require
from oracle import OracleBasis, block_eigs_free, dense_hamiltonian


def _make_model(N, n_up, n_down, t, U):
    basis_mod = src_module("basis")
    ham_mod = src_module("hamiltonian")
    B = getattr(basis_mod, "FermionBasis", None) or getattr(basis_mod, "Basis")
    M = getattr(ham_mod, "HubbardModel", None) or ham_mod.Hubbard  # 兼容命名
    b = B(N, n_up, n_down)
    return M(b, t, U), b


def _mapped_dense(N, n_up, n_down, t, U, b):
    """oracle 稠密 H 重排到 src 的基顺序。"""
    Hd = dense_hamiltonian(N, t, U, n_up, n_down)
    ob = OracleBasis(N, n_up, n_down)
    P = np.zeros((b.dim, ob.dim), dtype=int)
    for k, det in enumerate(ob.dets):
        um, dm = ob.to_masks(det)
        P[b.index(um, dm), k] = 1
    return P @ Hd @ P.T  # P 是置换矩阵


def test_dense_vs_sparse_N4_all_blocks():
    """N=4 全部 (n_up,n_down) 块（25 块）：src.build_sparse 与独立稠密构造逐元素一致。"""
    N = 4
    for n_up in range(N + 1):
        for n_down in range(N + 1):
            for (t, U) in [(1.0, 4.0), (-0.7, 2.3)]:  # t 也取非 1 值，抓参数写死
                m, b = _make_model(N, n_up, n_down, t, U)
                Hs = m.build_sparse().toarray()
                Hd = _mapped_dense(N, n_up, n_down, t, U, b)
                err = np.abs(Hs - Hd).max()
                require(err < 1e-12,
                        f"N=4 ({n_up},{n_down}) t={t} U={U}: max|H_sparse-H_dense|={err:.3e}")


def test_dense_vs_sparse_N3_nontrivial():
    """N=3（奇数环，键 (2,0) 跨边界）：同样对拍，抓周期边界键错。"""
    N = 3
    for n_up in range(N + 1):
        for n_down in range(N + 1):
            m, b = _make_model(N, n_up, n_down, 1.0, 4.0)
            Hs = m.build_sparse().toarray()
            Hd = _mapped_dense(N, n_up, n_down, 1.0, 4.0, b)
            err = np.abs(Hs - Hd).max()
            require(err < 1e-12, f"N=3 ({n_up},{n_down}): max|H_sparse-H_dense|={err:.3e}")


def test_apply_vs_sparse_and_dense():
    """matrix-free apply 与 build_sparse@v、独立稠密 H@v 在随机向量上一致（N=4 与 N=8 主块）。"""
    rng = np.random.default_rng(20260928)
    for (N, nu, nd, U) in [(4, 2, 2, 4.0), (4, 3, 1, 2.0), (8, 4, 4, 4.0)]:
        m, b = _make_model(N, nu, nd, 1.0, U)
        Hs = m.build_sparse()
        Hd = _mapped_dense(N, nu, nd, 1.0, U, b) if N == 4 else None
        for trial in range(3):
            v = rng.standard_normal(b.dim)
            w1 = m.apply(v)
            w2 = Hs @ v
            e1 = np.abs(w1 - w2).max()
            require(e1 < 1e-12, f"apply vs sparse N={N} ({nu},{nd}) trial{trial}: {e1:.3e}")
            if Hd is not None:
                e2 = np.abs(w1 - Hd @ v).max()
                require(e2 < 1e-12, f"apply vs dense N={N} ({nu},{nd}) trial{trial}: {e2:.3e}")


def test_hermiticity():
    """所有小块 + N=8 主块：‖H-H†‖∞ = 0（抓费米子符号错/丢 h.c.）。"""
    for (N, nu, nd, U) in [(4, 2, 2, 4.0), (4, 2, 1, 1.0), (8, 4, 4, 4.0), (8, 5, 3, 6.0)]:
        m, b = _make_model(N, nu, nd, 1.0, U)
        Hs = m.build_sparse()
        err = abs(Hs - Hs.getH()).max()
        require(err < 1e-13, f"厄米性 N={N} ({nu},{nd}) U={U}: ‖H-H†‖={err:.3e}")


def test_U0_eigenvalues_analytic():
    """U=0：N=4 全部块的 src 特征值 vs 自由费米子解析能级（ε_k 组合的卷积）。"""
    N, t = 4, 1.0
    for n_up in range(N + 1):
        for n_down in range(N + 1):
            m, b = _make_model(N, n_up, n_down, t, 0.0)
            ev = np.linalg.eigvalsh(m.build_sparse().toarray())
            ea = block_eigs_free(N, t, n_up, n_down)
            require(len(ea) == b.dim, "解析能谱个数与维度不一致（推导自洽性）")
            err = np.abs(np.sort(ev) - np.sort(ea)).max()
            require(err < 1e-10,
                    f"U=0 N=4 ({n_up},{n_down}): max|eig-解析|={err:.3e}")
            # 同一块 oracle 稠密矩阵特征值也应等于解析值（oracle 自身的双重验证）
            evd = np.linalg.eigvalsh(_mapped_dense(N, n_up, n_down, t, 0.0, b))
            require(np.abs(np.sort(evd) - np.sort(ea)).max() < 1e-10,
                    f"oracle 自身 U=0 ({n_up},{n_down}) 与解析不一致（oracle 有 bug）")


def test_ground_state_N8_U4_vs_eigsh_and_reference():
    """N=8 (4,4) U=4：src 稀疏阵 eigsh 基态能量与基准 -4.60352629998919 对拍（|Δ|<1e-10）。"""
    m, b = _make_model(8, 4, 4, 1.0, 4.0)
    Hs = m.build_sparse()
    e0 = float(eigsh(Hs, k=1, which="SA", tol=0)[0][0])
    ref = -4.60352629998919
    print(f"    E0(eigsh on src sparse) = {e0:.14f}, ref = {ref}, |Δ|={abs(e0 - ref):.2e}")
    require(abs(e0 - ref) < 1e-10, f"E0={e0!r} 偏离参考值 {ref} 超过 1e-10")


if __name__ == "__main__":
    from harness import run_module_tests
    rc = run_module_tests(dict(globals()), os.path.basename(__file__))
    sys.exit(1 if rc else 0)
