# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""mutant 元校检（C-E）：每种 mutant 必须让至少一条校检变红，且红的方式符合声明。

基准实验要求 2.3：一个「即使 H 写错了也照样通过」的检查不算校检——本文件逐条验证
各 mutant 与各校检的组合，固化互补性声明。
"""
import numpy as np
import pytest

from src.mpo import xxz_mpo
from src.mpo_ops import contract_dense, hermiticity_violation
from src.ed import dense_h

# 参考值
E0_OBC_N8 = -3.374932598687893
E0_PBC_N8 = -3.651093408937174


def _e0(H):
    return float(np.linalg.eigvalsh(H)[0])


def _correct_H(**kw):
    return dense_h(**kw)


class TestMutantNoJ2:
    def test_changes_hermitian_but_wrong_energy(self):
        # no_j2: H 与 J1-only 一致 -> E0 回到 J2=0 值（对 J2=0.5 的锚点是错的）
        m = xxz_mpo(8, J2=0.5, kind="minimal", mutant="no_j2")
        H = contract_dense(m)
        Href = dense_h(8, J2=0.0)
        assert np.max(np.abs(H - Href)) <= 1e-13          # 恰好等于 J1-only
        with pytest.raises(AssertionError):               # 对 MG 锚必红（C-D）
            assert abs(_e0(H) - (-3.0)) <= 1e-12
        # 路径计数也红（C-C）：3(N-1) 而非 3(N-1)+3(N-2)
        from src.paths import count_paths_transfer
        assert count_paths_transfer(m) == 3 * 7           # 掉到 J1-only 的 21

    def test_hermiticity_still_ok(self):
        # 互补性：no_j2 保持厄米 -> C-B 不报警（声明正确）
        H = contract_dense(xxz_mpo(8, J2=0.5, kind="minimal", mutant="no_j2"))
        assert hermiticity_violation(H) == 0.0


class TestMutantFlipSign:
    def test_fails_elementwise_and_energy_but_hermitian(self):
        m = xxz_mpo(6, J2=0.3, kind="minimal", mutant="flip_sign")
        H = contract_dense(m)
        # C-A 红
        with pytest.raises(AssertionError):
            assert np.max(np.abs(H - _correct_H(N=6, J2=0.3))) <= 1e-13
        # C-D 红
        with pytest.raises(AssertionError):
            assert abs(_e0(H) - _e0(_correct_H(N=6, J2=0.3))) <= 1e-10
        # C-B 不红（互补性：符号错不破坏厄米性）
        assert hermiticity_violation(H) == 0.0


class TestMutantWrongEdge:
    def test_fails_elementwise_but_hermitian_and_paths_ok(self):
        m = xxz_mpo(6, J2=0.3, kind="minimal", mutant="wrong_edge")
        H = contract_dense(m)
        with pytest.raises(AssertionError):
            assert np.max(np.abs(H - _correct_H(N=6, J2=0.3))) <= 1e-13
        assert hermiticity_violation(H) == 0.0            # C-B 盲区
        from src.paths import count_paths_transfer
        assert count_paths_transfer(m) == 3 * 5 + 3 * 4   # C-C 盲区：图没变


class TestMutantPbc:
    def test_energy_moves_to_pbc_anchor(self):
        # 校检2：OBC 值 -> 加回绕 -> PBC 值；若不变说明 MPO 边界处理有错
        H_obc = contract_dense(xxz_mpo(8, kind="nn"))
        assert abs(_e0(H_obc) - E0_OBC_N8) <= 1e-10
        m = xxz_mpo(8, kind="nn", mutant="pbc")
        H = contract_dense(m)
        assert abs(_e0(H) - E0_PBC_N8) <= 1e-10
        assert abs(_e0(H) - _e0(H_obc)) > 1e-3            # 必须改变


class TestMutantMeta:
    """C-E 总表：mutant × 校检 的红/绿矩阵与声明一致。"""

    def test_every_mutant_breaks_something(self):
        cases = [
            ("no_j2", dict(N=8, J2=0.5, kind="minimal")),
            ("flip_sign", dict(N=6, J2=0.3, kind="minimal")),
            ("wrong_edge", dict(N=6, J2=0.3, kind="minimal")),
            ("pbc", dict(N=8, kind="nn")),
        ]
        for mutant, kw in cases:
            H = contract_dense(xxz_mpo(mutant=mutant, **kw))
            Href = _correct_H(**{k: v for k, v in kw.items() if k != "kind"})
            broken = np.max(np.abs(H - Href)) > 1e-13 or (
                abs(_e0(H) - _e0(Href)) > 1e-10)
            assert broken, f"mutant={mutant} 未破坏任何校检（C-E 失败）"
