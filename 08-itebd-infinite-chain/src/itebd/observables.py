# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""观测量计算 —— 对应核心步骤 与拓展实验 3。

  - 窗口法（主线）：E/site、⟨σx_i⟩、⟨σz_i⟩ 逐格点用窗口张量期望值（约定）；
  - 纠缠熵 S = -Σ λ² ln λ²（自然对数，约定）与 Schmidt 谱；
  - 转移矩阵法（拓展实验 3）：单点张量 M_r = T_r·G_r 的三格点胞转移矩阵期望值，
    与窗口平均对照（规范形式下两法一致）。

energy_per_site 的单一实现位于 itebd.py，本模块直接导入复用（避免循环 import）。
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .model import SIGMA_X, SIGMA_Z
from .itebd import energy_per_site, window_expectation

__all__ = ["energy_per_site", "window_energy", "one_point", "entropies",
           "schmidt_spectra", "observables_all", "transfer_matrix_obs",
           "correlation_function", "correlation_length"]

_I2 = np.eye(2, dtype=float)


def window_energy(st, r: int, h8) -> float:
    """e_r = <Θ_r|h8|Θ_r>/<Θ_r|Θ_r>（h8 重排成 (2,2,2,2,2,2) 收缩，取实部）。"""
    return window_expectation(st.T, st.G, r, h8)


def one_point(st, r: int, op: np.ndarray) -> float:
    """格点 r 的 <op>：用窗口 w=r、作用在第 1 条物理腿（s1）上。

    <Θ_r|(op⊗I⊗I)|Θ_r>/<Θ_r|Θ_r>，取实部（Kronecker 顺序 左⊗中⊗右，s1=左，
    即窗口 w=r 的首个格点 = 格点 r；其余两腿放单位算符）。

    注：接口约定 "(I⊗op⊗I)"，但其文字语义是"作用在第 1 条物理腿（s1）上"——
    按 Kronecker 顺序字面展开 I⊗op⊗I 会作用在 s2（格点 r+1），与"格点 r"矛盾。
    本实现按"格点 r / s1"语义取 op⊗I⊗I（平移不变收敛态上两者等价，D=1 产品态
    仲裁支持本取法，见实现说明）。
    """
    op8 = np.kron(np.kron(np.asarray(op, dtype=float), _I2), _I2)
    return window_expectation(st.T, st.G, r, op8)


def entropies(st) -> List[float]:
    """三键纠缠熵 [S_0, S_1, S_2]，S = -Σ λ² ln λ²（自然对数）。

    λ 取归一化后的 G_r（主线 renorm scheme 下 ‖G_r‖₂ = 1，归一化是无操作；
    对 raw 等其它 scheme 也给出物理正确的熵）。求和只在 λ > 0 的支撑上。
    """
    out = []
    for G in st.G:
        lam = np.asarray(G, dtype=float)
        nrm = float(np.linalg.norm(lam))
        if nrm > 0.0:
            lam = lam / nrm
        p = lam * lam              # λ²
        p = p[p > 0.0]             # 支撑上求和（避开 0·ln0）
        out.append(float(-np.sum(p * np.log(p))) if p.size else 0.0)
    return out


def schmidt_spectra(st) -> List[np.ndarray]:
    """三键 Schmidt 谱 [G_0, G_1, G_2]（返回拷贝，防调用方改动状态）。"""
    return [np.array(st.G[r], dtype=float, copy=True) for r in range(3)]


def observables_all(st, h8) -> Dict:
    """一键计算全部观测量（核心步骤。

    返回 {"energy", "sigmax"(list3), "sigmaz"(list3), "entropy"(list3),
          "schmidt"(list3), "bond_dims"(list3)}。
    """
    return {
        "energy": energy_per_site(st, h8),
        "sigmax": [one_point(st, r, SIGMA_X) for r in range(3)],
        "sigmaz": [one_point(st, r, SIGMA_Z) for r in range(3)],
        "entropy": entropies(st),
        "schmidt": schmidt_spectra(st),
        "bond_dims": [int(np.asarray(st.G[r]).size) for r in range(3)],
    }


# ---------------------------------------------------------------------------
# 拓展实验 3：转移矩阵法
# ---------------------------------------------------------------------------

def transfer_matrix_obs(st, h8) -> Dict:
    """转移矩阵法计算观测量（拓展实验 3）。

    单点张量 M_r = T_r·G_r（右乘对角）。三格点胞转移矩阵
        E = E_{M0} E_{M1} E_{M2},   E_M[(a,a'),(b,b')] = Σ_s M[a,s,b] M*[a',s,b']
    取 E 的主左右本征矢 l, r（归一 <l|r> = 1）。

    窗口三个格点上的乘积算符期望：
        <O_0 O_1 O_2> = (l| E_{O_0M_0} E_{O_1M_1} E_{O_2M_2} |r) / (l|E|r)
    其中 (l|E|r) = λ<l|r> = λ 为主本征值；精确规范形式下 λ = 1，
    分母退化为 1（与接口约定；除以 λ 使两法在非精确规范时也可对照，
    见实现说明）。

    返回 {"energy": 三体 h8 的整胞期望, "sigmax": list3, "sigmaz": list3}。
    """
    # M_r = T_r · diag(G_r)：M[a,s,b] = T[a,s,b] * G_r[b]
    Ms = [np.asarray(st.T[r], dtype=float) * np.asarray(st.G[r], dtype=float)[None, None, :]
          for r in range(3)]

    def _E_site(M: np.ndarray, O: np.ndarray = None) -> np.ndarray:
        """E_{OM}[(a,a'),(b,b')] = Σ_{s,s'} O[s,s'] M[a,s,b] M*[a',s',b']。

        O=None 时即 E_M（O=I）。返回展平成 (Da*Da, Db*Db) 的矩阵，
        行指标 = a*Da+a'，列指标 = b*Db+b'。
        """
        Mc = M.conj()
        if O is None:
            E4 = np.einsum('asb,csd->acbd', M, Mc)
        else:
            E4 = np.einsum('asb,st,ctd->acbd', M, np.asarray(O, dtype=float), Mc)
        Da, Db = M.shape[0], M.shape[2]
        return E4.reshape(Da * Da, Db * Db)

    # 三格点胞转移矩阵与主左右本征矢
    E = _E_site(Ms[0]) @ _E_site(Ms[1]) @ _E_site(Ms[2])
    wR, VR = np.linalg.eig(E)   # 右本征矢
    wL, VL = np.linalg.eig(E.T)  # 左本征矢（E.T l = λ l  <=>  l^T E = λ l^T）
    ir = int(np.argmax(np.abs(wR)))
    il = int(np.argmax(np.abs(wL)))
    r_vec = np.real(VR[:, ir])
    l_vec = np.real(VL[:, il])
    ov = float(l_vec @ r_vec)
    if abs(ov) < 1e-300:
        raise np.linalg.LinAlgError("转移矩阵主左右本征矢近乎正交，无法归一化 <l|r>=1")
    l_vec = l_vec / ov           # 归一 <l|r> = 1
    den = float(np.real(l_vec @ E @ r_vec))  # (l|E|r) = λ
    if den == 0.0:
        raise np.linalg.LinAlgError("转移矩阵主本征值为 0，无法归一化期望值")

    def _cell_value(E_product: np.ndarray) -> float:
        """(l| E_product |r)/den，即整胞上乘积算符的期望值。"""
        return float(np.real(l_vec @ E_product @ r_vec) / den)

    # 能量：h8 是三格点窗口算符（一般非乘积形式），需一次性收缩整胞。
    # 先把三个单点张量收缩成三格点张量 theta_M[a,i,j,k,b]（内部键 x,y 求和）：
    #   M_r 形状为 (键, 物理, 键)，物理腿在中间位；
    # 再与 h6（腿序 o0,o1,o2 = 输出 / i0,i1,i2 = 输入）做二次收缩：
    #   E_h8[(a,c),(b,d)] = Σ theta_M[a,ijk,b] h6[opq,ijk] theta_M*[c,opq,d]
    h6 = np.asarray(h8, dtype=float).reshape(2, 2, 2, 2, 2, 2)
    theta_M = np.einsum('aix,xjy,ykb->aijkb', Ms[0], Ms[1], Ms[2])
    E4h = np.einsum('aijkb,copqd,opqijk->acbd', theta_M, theta_M.conj(), h6)
    Da, Db = Ms[0].shape[0], Ms[2].shape[2]
    E_h8 = E4h.reshape(Da * Da, Db * Db)
    energy = _cell_value(E_h8)

    # 单点观测量：在对应格点插入算符、其余格点放 I（E_{IM} = E_M）
    sigmax = [_cell_value(_E_site(Ms[0], None if j != 0 else SIGMA_X)
                          @ _E_site(Ms[1], None if j != 1 else SIGMA_X)
                          @ _E_site(Ms[2], None if j != 2 else SIGMA_X))
              for j in range(3)]
    sigmaz = [_cell_value(_E_site(Ms[0], None if j != 0 else SIGMA_Z)
                          @ _E_site(Ms[1], None if j != 1 else SIGMA_Z)
                          @ _E_site(Ms[2], None if j != 2 else SIGMA_Z))
              for j in range(3)]

    return {"energy": energy, "sigmax": sigmax, "sigmaz": sigmaz}


# ---------------------------------------------------------------------------
# 关联函数与关联长度（拓展实验 1 / 额外结果，规范不变）
# ---------------------------------------------------------------------------

def _site_transfer(M: np.ndarray, O: np.ndarray | None = None) -> np.ndarray:
    """单格点转移矩阵 E[(a,a'),(b,b')] = Σ_{s,s'} O[s,s'] M[a,s,b] M*[a',s',b']。

    O=None 即 O=I。返回 (Da*Da, Db*Db)，行指标 a*Da+a'、列 b*Db+b'。
    """
    Mc = M.conj()
    if O is None:
        E4 = np.einsum('asb,csd->acbd', M, Mc)
    else:
        E4 = np.einsum('asb,st,ctd->acbd', M, np.asarray(O, dtype=float), Mc)
    Da, Db = M.shape[0], M.shape[2]
    return E4.reshape(Da * Da, Db * Db)


def correlation_function(st, op: np.ndarray, rmax: int = 40) -> np.ndarray:
    """C(r) = <op_0 op_r> - <op>^2，r = 1..rmax（三格点胞平移不变 MPS）。

    用转移矩阵严格收缩无限链，分母取主本征值 λ1（(l|r)=1 归一），因此
    **规范不变**：结果不依赖 MPS 的整体标度/规范选择。这是判断关联长度
    的正确工具——直接用 |λ2|/|λ1| 求 ξ 要求规范形式且谱非简并，本项目的
    renorm 方案并不满足（见 3.2(e) 的讨论），故此处逐点算关联再拟合。
    """
    Ms = [np.asarray(st.T[r], dtype=float) * np.asarray(st.G[r], dtype=float)[None, None, :]
          for r in range(3)]
    EM = [_site_transfer(M) for M in Ms]
    EO = [_site_transfer(M, op) for M in Ms]
    Ecell = EM[0] @ EM[1] @ EM[2]

    wR, VR = np.linalg.eig(Ecell)
    wL, VL = np.linalg.eig(Ecell.T)
    ir, il = int(np.argmax(np.abs(wR))), int(np.argmax(np.abs(wL)))
    r_vec = np.real(VR[:, ir])
    l_vec = np.real(VL[:, il])
    ov = float(l_vec @ r_vec)
    l_vec = l_vec / ov
    lam = complex(l_vec @ Ecell @ r_vec).real

    one = float(np.real(l_vec @ (EO[0] @ EM[1] @ EM[2]) @ r_vec) / lam)  # <op>（格点 0）
    sq = one * one

    C = np.zeros(rmax)
    for n in range(1, rmax + 1):
        q, k = divmod(n, 3)
        if q == 0:
            # 同一胞内：op 在位置 0 与位置 k
            prod = EO[0]
            for i in range(1, k):
                prod = prod @ EM[i]
            prod = prod @ EO[k]
            for i in range(k + 1, 3):
                prod = prod @ EM[i]
            num = float(np.real(l_vec @ prod @ r_vec)) / lam
        else:
            # op 在胞 0 位置 0；op 在胞 q 位置 k
            left = EO[0] @ EM[1] @ EM[2]
            mid = np.linalg.matrix_power(Ecell, q - 1)
            right = np.eye(Ecell.shape[0])
            for i in range(k):
                right = right @ EM[i]
            right = right @ EO[k]
            for i in range(k + 1, 3):
                right = right @ EM[i]
            num = float(np.real(l_vec @ (left @ mid @ right) @ r_vec)) / lam ** (q + 1)
        C[n - 1] = num - sq
    return C


def correlation_length(st, op: np.ndarray, rmax: int = 40,
                       floor: float = 1e-8) -> dict:
    """由关联函数拟合 ξ：|C(r)| ~ exp(-r/ξ)。

    返回 {"xi", "C", "fit_r", "slope", "residual_max"}；若关联在噪声底
    （max|C| < floor，例如产品态/无关联态）返回 xi=None 并标注 "trivial"。
    """
    C = correlation_function(st, op, rmax)
    amax = float(np.max(np.abs(C)))
    if amax < floor:
        return {"xi": None, "C": C.tolist(), "fit_r": 0, "slope": 0.0,
                "max_abs_C": amax, "note": "trivial: |C| below noise floor"}
    r = np.arange(1, rmax + 1, dtype=float)
    mask = np.abs(C) > max(amax * 1e-8, floor)
    # 取模长最大的连续前段做线性拟合
    idx = np.nonzero(mask)[0]
    rf, cf = r[idx], np.abs(C[idx])
    slope, inter = np.polyfit(rf, np.log(cf), 1)
    fit = inter + slope * rf
    return {"xi": float(-1.0 / slope) if slope < 0 else float("inf"),
            "C": C.tolist(), "fit_r": int(rf.size), "slope": float(slope),
            "max_abs_C": amax,
            "residual_max": float(np.max(np.abs(np.log(cf) - fit)))}
