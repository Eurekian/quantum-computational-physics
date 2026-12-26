# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""test_oracle_selfcheck.py — oracle 参考实现自身的独立自检（不依赖 src）。

验证独立构造能复现高精度基准值（E0=-4.60352629998919、w_add=w_rem=8、μ=2），
从而保证后续「oracle vs src」对拍中不一致时责任在 src。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy.sparse.linalg import eigsh

from harness import require
from oracle import (OracleBasis, analytic_mu_free, block_eigs_free, dense_hamiltonian,
                    occ_annihilate, occ_create, sparse_hamiltonian_oracle)


def test_oracle_dense_hermitian_and_U0_spectrum():
    for N in (3, 4):
        for n_up in range(N + 1):
            for n_down in range(N + 1):
                H = dense_hamiltonian(N, 1.0, 4.0, n_up, n_down)
                require(np.abs(H - H.T).max() < 1e-13, f"oracle N={N} ({n_up},{n_down}) 非厄米")
                H0 = dense_hamiltonian(N, 1.0, 0.0, n_up, n_down)
                ev = np.linalg.eigvalsh(H0)
                ea = block_eigs_free(N, 1.0, n_up, n_down)
                require(np.abs(np.sort(ev) - np.sort(ea)).max() < 1e-10,
                        f"oracle U=0 N={N} ({n_up},{n_down}) 能级与解析不一致")


def test_oracle_sparse_reproduces_lecture_E0():
    """oracle 稀疏构造 + eigsh 独立复现基态能量 E0=-4.60352629998919。"""
    H = sparse_hamiltonian_oracle(8, 1.0, 4.0, 4, 4)
    require(abs(H - H.getH()).max() < 1e-13, "oracle N=8 主块非厄米")
    e0 = float(eigsh(H, k=1, which="SA", tol=0)[0][0])
    ref = -4.60352629998919
    print(f"    oracle E0(N=8,U=4) = {e0:.14f} vs ref {ref}: |Δ|={abs(e0-ref):.2e}")
    require(abs(e0 - ref) < 1e-10, "oracle 未复现参考 E0（oracle 可疑）")


def test_oracle_sum_rules_U4():
    """oracle 算符作用于 oracle 基态：w_add=w_rem=8。"""
    H = sparse_hamiltonian_oracle(8, 1.0, 4.0, 4, 4)
    _, vecs = eigsh(H, k=1, which="SA", tol=0)
    gs_oracle = {}  # det -> amp（oracle 行列式顺序）
    ob = OracleBasis(8, 4, 4)
    psi = vecs[:, 0]
    for i in np.nonzero(psi)[0]:
        gs_oracle[ob.dets[i]] = psi[i]
    w_add = w_rem = 0.0
    for j in range(8):
        for spin in (0, 1):
            acc = []
            for det, amp in gs_oracle.items():
                occ = det[0] if spin == 0 else det[1]
                r = occ_create(occ, j)
                if r:
                    acc.append(r[1] * amp)
                r2 = occ_annihilate(occ, j)
                if r2:
                    w_rem += abs(r2[1] * amp) ** 2
            w_add += sum(abs(a) ** 2 for a in acc)
    print(f"    oracle U=4: w_add={w_add:.12f} w_rem={w_rem:.12f}")
    require(abs(w_add - 8.0) < 1e-9 and abs(w_rem - 8.0) < 1e-9, "oracle 求和规则 != 8")


def test_oracle_mu_free():
    require(abs(analytic_mu_free(8)) < 1e-12, "U=0 解析 μ 应为 0")
    require(abs(analytic_mu_free(6)) < 1e-12, "U=0 N=6 解析 μ 应为 0（闭壳层）")


if __name__ == "__main__":
    from harness import run_module_tests
    rc = run_module_tests(dict(globals()), os.path.basename(__file__))
    sys.exit(1 if rc else 0)
