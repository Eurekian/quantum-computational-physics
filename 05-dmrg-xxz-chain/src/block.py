# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""块算符与超块层（开边界 J1-J2 XXZ 链传统 DMRG）。

严格实现 standard conventions 的约定：

- 块算符字典键恰为 {"H", "conn_Sz", "conn_Sp", "conn_Sz2", "conn_Sp2"}，
  全部为 float64 方阵；conn_* 作用于块**靠界面**的边缘格点，
  conn_*2 作用于**次边缘**格点（J2 次近邻键专用——"两套边缘算符"）。
- 左块 append 生长：kron(block, site)（块慢、新格点快）；
  右块 prepend 生长：kron(site, block)（新格点慢、块快）。
  两种块的基都保持"链从左到右"的自然次序。
- 超块界面耦合 = J1·bond2(sys.conn, env.conn)
                + J2·bond2(sys.conn2, env.conn)
                + J2·bond2(sys.conn, env.conn2)   （三条界面键）
- np.kron(A, B) 中 A 指标慢、B 指标快（C 序），全模块统一（§C2）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sps

from src.spinops import sz, sp

_BLOCK_KEYS = ("H", "conn_Sz", "conn_Sp", "conn_Sz2", "conn_Sp2")


@dataclass
class Block:
    """DMRG 块：length=格点数，basis_size=当前基维数，ops=块算符字典。

    ops 的键恰为 {"H", "conn_Sz", "conn_Sp", "conn_Sz2", "conn_Sp2"}，
    全部为 basis_size x basis_size 的 float64 方阵。
    """

    length: int
    basis_size: int
    ops: dict


def _as_f64(m) -> np.ndarray:
    """把输入规整为 float64 的二维 ndarray。"""
    return np.asarray(m, dtype=np.float64)


def empty_block() -> Block:
    """长度 0 的空块：dim=1，H=[[0.]]，四个 conn 均为 1x1 零矩阵。"""
    z1 = np.zeros((1, 1), dtype=np.float64)
    return Block(
        length=0,
        basis_size=1,
        ops={k: z1.copy() for k in _BLOCK_KEYS},
    )


def initial_block() -> Block:
    """长度 1 的初始块：dim=2，H=2x2 零，conn_Sz/conn_Sp=单格点算符，conn2=2x2 零。"""
    z2 = np.zeros((2, 2), dtype=np.float64)
    return Block(
        length=1,
        basis_size=2,
        ops={
            "H": z2.copy(),
            "conn_Sz": _as_f64(sz()).copy(),
            "conn_Sp": _as_f64(sp()).copy(),
            "conn_Sz2": z2.copy(),
            "conn_Sp2": z2.copy(),
        },
    )


def _bond2_generic(kron, Sza, Spa, Szb, Spb, Jxy, Jz):
    """两体键算符的通用实现（kron 为 np.kron 或 scipy.sparse.kron）。

    返回 (Jxy/2)*(Sp_a (x) Sm_b + Sm_a (x) Sp_b) + Jz*(Sz_a (x) Sz_b)，
    其中 Sm = (Sp)^dagger 现算（不另存第二份，标准构造 的安全性注记）。
    参数 1（a）在左（慢指标）、参数 2（b）在右（快指标）。
    """
    Sma = Spa.conjugate().transpose()
    Smb = Spb.conjugate().transpose()
    return (Jxy / 2.0) * (kron(Spa, Smb) + kron(Sma, Spb)) + Jz * kron(Sza, Szb)


def bond2(Sza, Spa, Szb, Spb, Jxy, Jz) -> np.ndarray:
    """两格点（或两块边缘格点）之间的键算符，返回稠密 float64 方阵。

    (Jxy/2)*(Sp_a (x) Sm_b + Sm_a (x) Sp_b) + Jz*(Sz_a (x) Sz_b)；
    近邻键 (Jxy, Jz) = (J1, J1*delta)，次近邻键 = (J2, J2*delta)。
    """
    return _bond2_generic(
        np.kron,
        _as_f64(Sza),
        _as_f64(Spa),
        _as_f64(Szb),
        _as_f64(Spb),
        float(Jxy),
        float(Jz),
    )


def enlarge_block(b: Block, J1, J2, delta, prepend=False, _mutant=None) -> Block:
    """把块 b 增加一个格点，返回新的 Block（维数翻倍，不做截断）。

    append（默认，左块生长，基序保持链从左到右）：
        H' = kron(H, I2) + kron(I_block, H1)
             + J1*bond2(conn, site;  Jxy=J1, Jz=J1*delta)
             + J2*bond2(conn2, site; Jxy=J2, Jz=J2*delta)
        新 conn  = kron(I_block, Sz1/Sp1)   （新格点成为新的边缘）
        新 conn2 = kron(旧 conn, I2)        （旧边缘平移为次边缘）
    prepend（右块生长，新格点在块左侧，基序仍保持链从左到右）：
        H' = kron(H1, H) + kron(I2, H_block)
             + J1*bond2(site, conn;  Jxy=J1, Jz=J1*delta)
             + J2*bond2(site, conn2; Jxy=J2, Jz=J2*delta)
        新 conn  = kron(Sz1/Sp1, I_block)；新 conn2 = kron(I2, 旧 conn)。
    J1/J2 作为键强度直接传入 bond2 的 Jxy/Jz，调用方不要再乘一次。
    _mutant="wrong_edge"：J2 键错误地接到边缘算符（把第二项 bond2 的
    conn_Sz2/conn_Sp2 换成 conn_Sz/conn_Sp）；J2=0 时与正确版本完全一致
    （这正是该 bug 的危险之处）。未知 _mutant 取值 raise ValueError。
    """
    if _mutant is not None and _mutant != "wrong_edge":
        raise ValueError(
            f"enlarge_block: 未知的 _mutant={_mutant!r}（合法值：None / 'wrong_edge'）"
        )

    o = b.ops
    m = b.basis_size
    Sz1 = _as_f64(sz())
    Sp1 = _as_f64(sp())
    H1 = np.zeros((2, 2), dtype=np.float64)  # 单格点 H 为零（无外场）
    I2 = np.eye(2, dtype=np.float64)
    Im = np.eye(m, dtype=np.float64)

    # J2 键应接次边缘算符 conn2；"wrong_edge" 变体错误地接到边缘 conn 上。
    if _mutant == "wrong_edge":
        j2_Sz, j2_Sp = o["conn_Sz"], o["conn_Sp"]
    else:
        j2_Sz, j2_Sp = o["conn_Sz2"], o["conn_Sp2"]

    J1, J2, delta = float(J1), float(J2), float(delta)

    if not prepend:
        new_ops = {
            "H": (
                np.kron(o["H"], I2)  # 旧块内部 H
                + np.kron(Im, H1)  # 新格点单体项（为零）
                + bond2(o["conn_Sz"], o["conn_Sp"], Sz1, Sp1, J1, J1 * delta)
                + bond2(j2_Sz, j2_Sp, Sz1, Sp1, J2, J2 * delta)
            ),
            "conn_Sz": np.kron(Im, Sz1),
            "conn_Sp": np.kron(Im, Sp1),
            "conn_Sz2": np.kron(o["conn_Sz"], I2),
            "conn_Sp2": np.kron(o["conn_Sp"], I2),
        }
    else:
        new_ops = {
            "H": (
                np.kron(H1, o["H"])  # 新格点单体项（为零），新格点在左
                + np.kron(I2, o["H"])  # 旧块内部 H
                + bond2(Sz1, Sp1, o["conn_Sz"], o["conn_Sp"], J1, J1 * delta)
                + bond2(Sz1, Sp1, j2_Sz, j2_Sp, J2, J2 * delta)
            ),
            "conn_Sz": np.kron(Sz1, Im),
            "conn_Sp": np.kron(Sp1, Im),
            "conn_Sz2": np.kron(I2, o["conn_Sz"]),
            "conn_Sp2": np.kron(I2, o["conn_Sp"]),
        }

    return Block(length=b.length + 1, basis_size=b.basis_size * 2, ops=new_ops)


def rotate_truncate(op, U) -> np.ndarray:
    """把算符变换到截断后的新基：O -> U^dag O U（U 列正交归一）。"""
    op = _as_f64(op)
    U = np.asarray(U, dtype=op.dtype)
    return U.conjugate().transpose() @ op @ U


def superblock_hamiltonian(sys_enl: Block, env_enl: Block, J1, J2, delta,
                           sparse=True, _mutant=None):
    """由扩大后的系统块/环境块拼装超块哈密顿量。

    H_super = kron(H_sys, I_env) + kron(I_sys, H_env)
              + J1*bond2(sys.conn,  env.conn;  Jxy=J1, Jz=J1*delta)
              + J2*bond2(sys.conn2, env.conn;  Jxy=J2, Jz=J2*delta)
              + J2*bond2(sys.conn,  env.conn2; Jxy=J2, Jz=J2*delta)
    基序为 kron(sys_enl, env_enl)，即全链"从左到右"的自然次序（§C2）。
    sparse=True：用 scipy.sparse（块算符转 csr 后 kron 求和，返回 csr_matrix）；
    sparse=False：返回稠密 ndarray。
    _mutant="drop_interface_J2"：缺两条 J2 界面键；未知取值 raise ValueError。
    """
    if _mutant is not None and _mutant != "drop_interface_J2":
        raise ValueError(
            f"superblock_hamiltonian: 未知的 _mutant={_mutant!r}"
            "（合法值：None / 'drop_interface_J2'）"
        )

    J1, J2, delta = float(J1), float(J2), float(delta)
    ds, de = sys_enl.basis_size, env_enl.basis_size
    drop_j2 = _mutant == "drop_interface_J2"

    if sparse:
        s = {k: sps.csr_matrix(_as_f64(v)) for k, v in sys_enl.ops.items()}
        e = {k: sps.csr_matrix(_as_f64(v)) for k, v in env_enl.ops.items()}
        Is = sps.identity(ds, dtype=np.float64, format="csr")
        Ie = sps.identity(de, dtype=np.float64, format="csr")
        H = sps.kron(s["H"], Ie, format="csr") + sps.kron(Is, e["H"], format="csr")
        H = H + _bond2_generic(sps.kron, s["conn_Sz"], s["conn_Sp"],
                               e["conn_Sz"], e["conn_Sp"], J1, J1 * delta)
        if not drop_j2:
            H = H + _bond2_generic(sps.kron, s["conn_Sz2"], s["conn_Sp2"],
                                   e["conn_Sz"], e["conn_Sp"], J2, J2 * delta)
            H = H + _bond2_generic(sps.kron, s["conn_Sz"], s["conn_Sp"],
                                   e["conn_Sz2"], e["conn_Sp2"], J2, J2 * delta)
        return sps.csr_matrix(H)

    s = {k: _as_f64(v) for k, v in sys_enl.ops.items()}
    e = {k: _as_f64(v) for k, v in env_enl.ops.items()}
    Is = np.eye(ds, dtype=np.float64)
    Ie = np.eye(de, dtype=np.float64)
    H = np.kron(s["H"], Ie) + np.kron(Is, e["H"])
    H = H + bond2(s["conn_Sz"], s["conn_Sp"], e["conn_Sz"], e["conn_Sp"], J1, J1 * delta)
    if not drop_j2:
        H = H + bond2(s["conn_Sz2"], s["conn_Sp2"], e["conn_Sz"], e["conn_Sp"],
                      J2, J2 * delta)
        H = H + bond2(s["conn_Sz"], s["conn_Sp"], e["conn_Sz2"], e["conn_Sp2"],
                      J2, J2 * delta)
    return H


def is_valid_block(b) -> bool:
    """结构自检：五键齐全且形状一致、维数==basis_size、H 厄米(<=1e-13)、length>=0。

    只返回 True/False，不抛异常。
    """
    try:
        if int(b.length) < 0:
            return False
        if set(b.ops.keys()) != set(_BLOCK_KEYS):
            return False
        for v in b.ops.values():
            v = np.asarray(v)
            if v.ndim != 2 or v.shape[0] != v.shape[1] or v.shape[0] != b.basis_size:
                return False
        H = np.asarray(b.ops["H"])
        if float(np.max(np.abs(H - H.conjugate().transpose()))) > 1e-13:
            return False
        return True
    except Exception:
        return False
