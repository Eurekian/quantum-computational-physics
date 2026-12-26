# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""测量遍：从收敛的块链上提取键强 <S_j·S_{j+1}> 与纠缠熵剖面 S(l)。

设计：纯对角化测量（不改动任何块）——对每个双格点位置 j(=sys 块长, 0..N-2)，
用**存储的收敛块**拼超块、求基态，然后：
- 键 (j, j+1) 的 <S·S>：界面两侧 conn 算符的键算符期望值（S·S = (1/2)(S+S-+S-S+)+SzSz，
  与 bond2(Jxy=1, Jz=1) 同构，但这里显式分项以便稀疏作用、避免稠密 kron 大矩阵）；
- S(l=j+1)：sys 侧 rho 谱的熵（切口 l = sys_enl 覆盖的格点数）。

一致性内建校检（测试与生产均断言）：
- 各位置超块能量彼此一致（同一全链 H 的不同变分基，收敛后应一致到截断精度）；
- J2=0 时 sum_j <S_j·S_{j+1}> == E（H 恰为键和，强恒等式）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from src.block import enlarge_block, superblock_hamiltonian
from src.dmrg import _ground_state_of
from src.params import ModelParams
from src.schmidt import entropy_from_weights


def _block_expectation(psi: np.ndarray, op_sys: np.ndarray, op_env: np.ndarray) -> float:
    """<psi| op_sys ⊗ op_env |psi>：小稠密块算符做稀疏 kron 后作用（避免大稠密矩阵）。"""
    O = sp.kron(sp.csr_matrix(op_sys), sp.csr_matrix(op_env), format="csr")
    return float(psi @ (O @ psi))


@dataclass
class MeasurementResult:
    bond_ss: np.ndarray      # <S_j·S_{j+1}>, j=0..N-2（长度 N-1）
    S_profile: np.ndarray    # S[l], l=1..N-1（索引即 l；S[0] 无定义，数组从 l=1 起，长度 N-1）
    energies: np.ndarray     # 各位置超块能量（一致性检查）
    cuts: np.ndarray         # 与 S_profile 对应的切口位置 l


def measurement_sweep(left: dict, right: dict, N: int, chi: int,
                      params: ModelParams | None = None,
                      psi_by_pos: dict | None = None) -> MeasurementResult:
    """对收敛块链做一次 L→R 测量遍，返回键强与熵剖面。"""
    params = params if params is not None else ModelParams(N=N)
    params.validate()
    psi_by_pos = psi_by_pos or {}
    bond, ent, energies, cuts = [], [], [], []
    for j in range(0, N - 1):
        sys_enl = enlarge_block(left[j], params.J1, params.J2, params.delta, prepend=False)
        env_enl = enlarge_block(right[N - j - 2], params.J1, params.J2, params.delta,
                                prepend=True)
        H = superblock_hamiltonian(sys_enl, env_enl, params.J1, params.J2, params.delta,
                                   sparse=True)
        dim = sys_enl.basis_size * env_enl.basis_size
        energy, psi = _ground_state_of(H, dim, psi_by_pos.get(j))

        # 键 (j, j+1) 的 S·S：分项稀疏作用（conn = sys_enl 最后一个格点 / env_enl 首格点）
        sz_s, sp_s = sys_enl.ops["conn_Sz"], sys_enl.ops["conn_Sp"]
        sz_e, sp_e = env_enl.ops["conn_Sz"], env_enl.ops["conn_Sp"]
        sm_s, sm_e = sp_s.conj().T, sp_e.conj().T
        val = (0.5 * (_block_expectation(psi, sp_s, sm_e) + _block_expectation(psi, sm_s, sp_e))
               + _block_expectation(psi, sz_s, sz_e))
        bond.append(val)

        # 熵：切口 l = j+1（sys_enl 覆盖格点 0..j）
        psi_mat = psi.reshape(sys_enl.basis_size, -1)
        w = np.linalg.eigvalsh(psi_mat @ psi_mat.T)[::-1]
        ent.append(entropy_from_weights(w))
        cuts.append(j + 1)
        energies.append(energy)
    return MeasurementResult(bond_ss=np.array(bond), S_profile=np.array(ent),
                             energies=np.array(energies), cuts=np.array(cuts))
