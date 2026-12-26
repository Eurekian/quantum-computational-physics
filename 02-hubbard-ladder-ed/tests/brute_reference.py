# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""tests/brute_reference.py — 独立 4096 维蛮力参照实现（仅用于测试校验）。

独立性设计：
- 本文件【不 import src/ 下任何模块】，不读取 results/ 下任何文件；
- 与 coder 的实现强制差异化：
    * 位序：交错位序  bit(2i) = 格点 i 的 ↑，bit(2i+1) = 格点 i 的 ↓；
      （coder 用分半位序 s = (s_up << 6) | s_down，模式 0–5 全 ↑、6–11 全 ↓）
    * 跃迁符号：复合初等算符逐步作用——先作用右算符 c_q，再作用左算符 c†_p，
      两者各自独立计算 JW 符号 (−1)^{popcount(低位占据)}，【不做任何公式化简】；
      （coder 用 between(p,q) 化简公式一次到位）
    * 索引：12 位态整数本身直接作矩阵行/列号（0..4095），无查找表；
      （coder 用 SectorBasis 的 dict index_of）
- 代价：4096×4096 稠密矩阵（134 MB）+ np.linalg.eigh（实测 ≈5.3 s）。
  仅存在于 tests/，主程序 src/ 严格按 (N↑,N↓) 分块对角化。

物理模型（2×3 梯子，6 格点开边界，7 条键——本表独立录入，与 src/lattice.py 无关）：

    H = −t Σ_{⟨ij⟩,σ}(c†_{iσ}c_{jσ} + h.c.) + U Σ_i n_{i↑}n_{i↓}
        + V Σ_{⟨ij⟩} n_i n_j − μ Σ_{iσ} n_{iσ}

Fock 基约定（交错位序）：|s⟩ = (c†_0)^{n_0} (c†_1)^{n_1} … (c†_11)^{n_11} |vac⟩，
产生算符按模式号升序放置；模式 p 的占据位 = s 的第 p 个比特。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

# ---------------------------------------------------------------------------
# 几何与编码常量（独立录入）
# ---------------------------------------------------------------------------
NSITES: int = 6
NMODES: int = 12                 # 6 格点 × 2 自旋
DIM: int = 1 << NMODES           # 4096
UP_MASK: int = 0b010101010101    # 偶数位（6 个 ↑ 模式）
DN_MASK: int = 0b101010101010    # 奇数位（6 个 ↓ 模式）

# 7 条无序键：腿 4 条 + 横档 3 条（独立定义，与 src 解耦）
BONDS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (3, 4), (4, 5),      # 腿
    (0, 3), (1, 4), (2, 5),              # 横档
)


def up_mode(site: int) -> int:
    """格点 site 的 ↑ 自旋模式号 = 2*site（交错位序，偶数）。"""
    return 2 * site


def dn_mode(site: int) -> int:
    """格点 site 的 ↓ 自旋模式号 = 2*site+1（交错位序，奇数）。"""
    return 2 * site + 1


# ---------------------------------------------------------------------------
# 初等费米子算符（JW 符号逐步作用——本参照的核心独立性所在）
# ---------------------------------------------------------------------------

def apply_annihilation(state: int, mode: int) -> tuple[int, int] | None:
    """c_mode |state⟩ → (新态, ±1)；mode 未占据则返回 None。

    JW 符号 = (−1)^{popcount(state & ((1<<mode)−1))}，
    即模式号严格小于 mode 的占据模式数——把费米子串中排在 mode 前面的
    每个占据算符与 c_mode 交换一次，共交换 popcount(低位) 次，每次换号。
    【不与任何后续算符合并化简，符号独立计算】。
    """
    if not (state >> mode) & 1:
        return None
    low = state & ((1 << mode) - 1)          # 严格位于 mode 之前的占据位
    sign = -1 if low.bit_count() % 2 else 1  # (−1)^{低位占据数}
    return state & ~(1 << mode), sign


def apply_creation(state: int, mode: int) -> tuple[int, int] | None:
    """c†_mode |state⟩ → (新态, ±1)；mode 已占据则返回 None（泡利）。"""
    if (state >> mode) & 1:
        return None
    low = state & ((1 << mode) - 1)
    sign = -1 if low.bit_count() % 2 else 1
    return state | (1 << mode), sign


def hop_composite(state: int, target: int, source: int) -> tuple[int, int] | None:
    """c†_target c_source |state⟩（复合实现：先 c_source，再 c†_target）。

    两步各自独立算 JW 符号后连乘——与 coder 的 between(p,q) 化简公式
    是两条完全不同的推导路径，构成本参照对符号错误的独立覆盖。
    """
    r1 = apply_annihilation(state, source)
    if r1 is None:
        return None
    s1, sg1 = r1
    r2 = apply_creation(s1, target)
    if r2 is None:
        return None
    s2, sg2 = r2
    return s2, sg1 * sg2


# ---------------------------------------------------------------------------
# 哈密顿量构造（4096×4096 稠密，复合初等算符逐步作用，无任何符号化简）
# ---------------------------------------------------------------------------

def build_full_hamiltonian(t: float, U: float, V: float, mu: float) -> np.ndarray:
    """构造完整 4096×4096 哈密顿量（float64 对称矩阵）。

    列作用约定：H[s', s] += 系数·符号，其中 |s'⟩ = 算符作用在 |s⟩ 上的结果。
    对角项直接由占据位读出；跃迁项对每条键、每个自旋、两个方向
    （(i→j) 与 (j→i)）枚举——两方向各自由初等算符复合产生符号，
    厄米性由构造保证并在 self_checks 中显式断言。
    """
    H = np.zeros((DIM, DIM), dtype=np.float64)

    # ---- 对角项：U·n↑n↓ + V·n_i n_j（每条无序键一次） − μ·Σ n ----
    for s in range(DIM):
        e = 0.0
        for i in range(NSITES):
            if (s >> up_mode(i)) & 1 and (s >> dn_mode(i)) & 1:
                e += U                      # U n_{i↑} n_{i↓}
        for (i, j) in BONDS:
            ni = ((s >> up_mode(i)) & 1) + ((s >> dn_mode(i)) & 1)
            nj = ((s >> up_mode(j)) & 1) + ((s >> dn_mode(j)) & 1)
            e += V * ni * nj                # V n_i n_j
        e -= mu * s.bit_count()             # −μ Σ_{iσ} n_{iσ}（交错位序下=总 popcount）
        H[s, s] = e

    # ---- 跃迁项：−t (c†_p c_q + c†_q c_p)，逐键逐自旋双方向 ----
    # 模式对列表预生成：[(q=i 的模式, p=j 的模式), 反向] × 2 自旋
    hop_list: list[tuple[int, int]] = []    # (source, target) 有序对
    for (i, j) in BONDS:
        for m_i, m_j in ((up_mode(i), up_mode(j)), (dn_mode(i), dn_mode(j))):
            hop_list.append((m_i, m_j))     # i → j
            hop_list.append((m_j, m_i))     # j → i（h.c. 方向）

    for s in range(DIM):
        col = H[:, s]                       # 视图：当前源态所在列
        for (q, p) in hop_list:
            r = hop_composite(s, p, q)      # c†_p c_q：先 c_q 后 c†_p，逐步符号
            if r is not None:
                s2, sg = r
                col[s2] += -t * sg          # H[s2, s] += −t·(sg1·sg2)
    return H


# ---------------------------------------------------------------------------
# 扇区判定与本征谱归类
# ---------------------------------------------------------------------------

def sector_code(state: int) -> int:
    """把 12 位态编码为扇区代号 code = 7·N↑ + N↓（N↑,N↓ ∈ 0..6，共 49 个扇区）。

    交错位序下 N↑ = popcount(偶数位)，N↓ = popcount(奇数位)。
    """
    return 7 * (state & UP_MASK).bit_count() + (state & DN_MASK).bit_count()


def _sector_codes_array() -> np.ndarray:
    """全部 4096 个基矢的扇区代号（长度 4096 的 int64 数组）。"""
    return np.fromiter(
        (sector_code(s) for s in range(DIM)), dtype=np.int64, count=DIM
    )


def _cluster_indices(evals: np.ndarray, rel_tol: float = 1e-8,
                     abs_floor: float = 1e-10) -> list[list[int]]:
    """把升序本征值按容差聚类：相邻差 ≤ max(abs_floor, rel_tol·max(1,|λ|)) 同簇。"""
    clusters: list[list[int]] = [[0]]
    for k in range(1, len(evals)):
        gap = evals[k] - evals[k - 1]
        if gap <= max(abs_floor, rel_tol * max(1.0, abs(evals[k]))):
            clusters[-1].append(k)
        else:
            clusters.append([k])
    return clusters


def split_spectrum_by_sector(
    evals: np.ndarray, evecs: np.ndarray, rel_tol: float = 1e-8
) -> dict[tuple[int, int], np.ndarray]:
    """把全空间本征谱按 (N↑,N↓) 扇区拆分。

    方法（不依赖块构造，纯谱后处理）：
    1) 本征值聚类（容差 rel_tol 相对）；
    2) 对簇内每个本征矢 ψ_k，计算 49 个扇区上的投影权重
       w_k(ab) = Σ_{s ∈ 扇区(a,b)} |ψ_k(s)|²（bincount 向量化）；
    3) 簇分给扇区 (a,b) 的本征值个数 = round(Σ_{k∈簇} w_k(ab))。
    这一步对「精确简并但分属不同扇区、eigh 数值混合本征矢」的情形稳健：
    权重总和按扇区是精确整数（H 逐矩阵元保 N↑、N↓），round 误差 ~1e-12。
    """
    codes = _sector_codes_array()
    spectra: dict[tuple[int, int], list[float]] = {}
    for cl in _cluster_indices(evals, rel_tol):
        lam = float(np.mean(evals[cl]))
        w = np.zeros(49, dtype=np.float64)
        for k in cl:
            col = evecs[:, k]
            w += np.bincount(codes, weights=col * col, minlength=49)
        counts = np.rint(w)
        dev = float(np.max(np.abs(w - counts)))
        assert dev < 1e-6, f"扇区权重非整数（max 偏差 {dev:.2e}），聚类/归类出错"
        counts = counts.astype(int)
        assert counts.sum() == len(cl), "簇内扇区计数之和 ≠ 簇大小"
        for c in range(49):
            if counts[c]:
                spectra.setdefault((c // 7, c % 7), []).extend([lam] * int(counts[c]))
    return {k: np.sort(np.array(v)) for k, v in spectra.items()}


# ---------------------------------------------------------------------------
# 结果容器与对外 API
# ---------------------------------------------------------------------------

@dataclass
class BruteResult:
    """一次蛮力全空间对角化的全部产物。"""

    t: float
    U: float
    V: float
    mu: float
    evals: np.ndarray                                   # 4096 个升序本征值
    sector_spectra: dict[tuple[int, int], np.ndarray]   # 49 扇区谱（含重数）
    rel_tol: float                                      # 聚类容差（相对）
    build_seconds: float = 0.0
    eigh_seconds: float = 0.0
    split_seconds: float = 0.0
    extras: dict = field(default_factory=dict)          # 自检附加数据


def run_reference(t: float = 1.0, U: float = 4.0, V: float = 1.0,
                  mu: float = 4.0, rel_tol: float = 1e-8) -> BruteResult:
    """蛮力主流程：构造 4096² H → eigh → 扇区拆分。"""
    t0 = time.perf_counter()
    H = build_full_hamiltonian(t, U, V, mu)
    t1 = time.perf_counter()
    evals, evecs = np.linalg.eigh(H)
    t2 = time.perf_counter()
    spectra = split_spectrum_by_sector(evals, evecs, rel_tol)
    t3 = time.perf_counter()
    return BruteResult(t=t, U=U, V=V, mu=mu, evals=evals, sector_spectra=spectra,
                       rel_tol=rel_tol, build_seconds=t1 - t0,
                       eigh_seconds=t2 - t1, split_seconds=t3 - t2)


def lowest_eight_sector33(res: BruteResult) -> list[float]:
    """(3,3) 扇区最低 8 个本征值（升序）。"""
    return [float(x) for x in res.sector_spectra[(3, 3)][:8]]


def ground_degeneracy_sector33(res: BruteResult) -> int:
    """(3,3) 扇区基态简并度（按聚类容差 res.rel_tol 归簇）。"""
    spec = res.sector_spectra[(3, 3)]
    e0 = spec[0]
    tol = max(1e-10, res.rel_tol * max(1.0, abs(e0)))
    return int(np.sum(np.abs(spec - e0) <= tol))


def e0(res: BruteResult, n_up: int, n_dn: int) -> float:
    """任意扇区 (N↑,N↓) 的最低本征值（供 Δs/Δc 能隙校验使用）。"""
    return float(res.sector_spectra[(n_up, n_dn)][0])


# ---------------------------------------------------------------------------
# 内部自检（蛮力参照独立验证）
# ---------------------------------------------------------------------------

def _manual_sign_checks(H: np.ndarray, t: float = 1.0) -> list[tuple[str, str, bool, str]]:
    """4 个非平凡 JW 符号手算例（期望值写死，独立于构造流程逐步推导）。

    推导均按本文件约定：交错位序 + 产生算符按模式号升序的正则串。
    每例两步符号分别计算后连乘（与 hop_composite 同路径，但期望值手算写死，
    故能抓实现/约定层面的符号错误）。逐步推导全文见 unit test derivations。

    返回 [(例名, 手算结论, 是否通过, 实测描述)]。
    """
    out = []

    # 例 1：横档键 (0,3)，跃迁 c†_{3↑}c_{0↑}（c: mode0 → c†: mode6），
    #   初态 s=29 = bits{0,2,3,4}（0↑,1↑,1↓,2↑），3↑ 空置。
    #   手算：c_{0↑}: 低位无占据 → +1，s1=bits{2,3,4}；
    #         c†_{3↑}: 低位(bits 0..5) 占据 = bits{2,3,4} 共 3 个 → (−1)^3 = −1。
    #   总符号 −1，末态 bits{2,3,4,6} = 92；矩阵元 H[92,29] = −t·(−1) = +1。
    r = hop_composite(29, up_mode(3), up_mode(0))
    ok = (r == (92, -1)) and abs(H[92, 29] - (-(t) * (-1))) < 1e-12
    out.append(("M1 c†_{3↑}c_{0↑}|bits{0,2,3,4}⟩",
                "总符号 −1，末态 92，H[92,29]=+1", ok, f"实测 {r}, H[92,29]={H[92,29]:+.1}"))

    # 例 2：同键同方向，中间占据全换成 ↓：s=41 = bits{0,3,5}（0↑,1↓,2↓）。
    #   手算：c_{0↑}: +1，s1=bits{3,5}；
    #         c†_{3↑}: 低位占据 bits{3,5} 共 2 个 → (+1)^… = +1。
    #   总符号 +1，末态 104；H[104,41] = −t·(+1) = −1。
    #   展示点：↑ 跃迁的 JW 弦数到了中间的 ↓ 占据——交错位序独有、
    #   分半位序（↑ 模式全排前）的弦碰不到这些位。
    r = hop_composite(41, up_mode(3), up_mode(0))
    ok = (r == (104, 1)) and abs(H[104, 41] - (-(t) * 1)) < 1e-12
    out.append(("M2 c†_{3↑}c_{0↑}|bits{0,3,5}⟩（弦数到 ↓）",
                "总符号 +1，末态 104，H[104,41]=−1", ok, f"实测 {r}, H[104,41]={H[104,41]:+.1}"))

    # 例 3：例 1 的反向跃迁（厄米配对）：c†_{0↑}c_{3↑} 作用在 s=92。
    #   手算：c_{3↑}(mode6): 低位 bits{2,3,4} 共 3 个 → −1，s1=28；
    #         c†_{0↑}(mode0): 低位无占据 → +1。总 −1，回到 29。
    #   厄米性：H[29,92] = −t·(−1) = +1 = H[92,29]。
    r = hop_composite(92, up_mode(0), up_mode(3))
    ok = (r == (29, -1)) and abs(H[29, 92] - H[92, 29]) < 1e-12 \
        and abs(H[29, 92] - 1.0) < 1e-12
    out.append(("M3 反向 c†_{0↑}c_{3↑}|bits{2,3,4,6}⟩（厄米配对）",
                "总符号 −1，末态 29，H[29,92]=H[92,29]=+1", ok,
                f"实测 {r}, H[29,92]={H[29,92]:+.1}"))

    # 例 4：横档键 (2,5)，↓ 跃迁 c†_{5↓}c_{2↓}（c: mode5 → c†: mode11，弦跨
    #   modes 6..10 = 3↑,3↓,4↑,4↓,5↑），s=1376 = bits{5,6,8,10}（2↓,3↑,4↑,5↑）。
    #   手算：c_{2↓}(mode5): 低位 bits 0..4 无占据 → +1，s1=bits{6,8,10}；
    #         c†_{5↓}(mode11): 低位占据 bits{6,8,10} 共 3 个 → −1。
    #   总符号 −1，末态 3392；H[3392,1376] = +1。弦同时数到 3 个 ↑ 占据。
    r = hop_composite(1376, dn_mode(5), dn_mode(2))
    ok = (r == (3392, -1)) and abs(H[3392, 1376] - 1.0) < 1e-12
    out.append(("M4 c†_{5↓}c_{2↓}|bits{5,6,8,10}⟩（↓ 长弦）",
                "总符号 −1，末态 3392，H[3392,1376]=+1", ok,
                f"实测 {r}, H[3392,1376]={H[3392,1376]:+.1}"))
    return out


def self_checks() -> tuple[list, BruteResult, dict]:
    """T06 内部自检主流程。

    Returns:
        (CheckResult 列表, 主参数 BruteResult, 附加数据 dict)。
        附加数据含：(3,3) 低能谱（8 值/简并度/间隙/耗时）、49 扇区 E0 表。
    """
    from harness import CheckResult, assert_allclose, assert_close, guard

    from math import comb, sqrt
    results: list[CheckResult] = []
    extras: dict = {}

    # ================= 主参数：t=1, U=4, V=1, μ=4 =================
    t0 = time.perf_counter()
    H = build_full_hamiltonian(t=1.0, U=4.0, V=1.0, mu=4.0)
    build_s = time.perf_counter() - t0

    # ---- B1 维度与厄米性 ----
    def _b1() -> str:
        assert H.shape == (DIM, DIM), f"维度 {H.shape} ≠ {(DIM, DIM)}"
        defect = float(np.max(np.abs(H - H.T)))
        assert defect < 1e-12, f"厄米缺陷 {defect:.2e}"
        return f"{H.shape[0]}×{H.shape[1]}, max|H−Hᵀ|={defect:.2e}"
    results.append(guard(
        "B1 全空间维度 + 厄米性", "4096×4096；max|H−Hᵀ| < 1e-12", _b1,
        "位序/符号错（单向跃迁漏配、两方向符号不一致会破厄米）；"
        "错法：H−Hᵀ 非零"))

    # ---- B2 手算符号例 ×4（期望写死）----
    for name, expect, ok, measured in _manual_sign_checks(H, t=1.0):
        results.append(CheckResult(
            f"B2 {name}", expect, measured, ok,
            "JW 符号逐步作用错（低位掩码错一位/漏乘一步符号）；"
            "错法：末态或符号与手算不符、H 矩阵元错号"))

    del H  # 释放 134 MB，为 eigh 让内存

    # ---- 全空间对角化 + 扇区拆分 ----
    t0 = time.perf_counter()
    H = build_full_hamiltonian(t=1.0, U=4.0, V=1.0, mu=4.0)
    t1 = time.perf_counter()
    evals, evecs = np.linalg.eigh(H)
    t2 = time.perf_counter()
    spectra = split_spectrum_by_sector(evals, evecs)
    t3 = time.perf_counter()

    # ---- B8 两条谱提取路径互检：H 直接切 (3,3) 子块 eigh vs 扇区归类谱 ----
    def _b8() -> str:
        codes = _sector_codes_array()
        # 块外元素必须严格为零（跃迁保 N↑、N↑——H 精确块对角的直接证据）
        codes_row = codes[:, None]
        block_defect = float(np.max(np.abs(H * (codes_row != codes_row.T))))
        assert block_defect == 0.0, f"H 块外元素非零（max={block_defect:.2e}）"
        idx33 = np.nonzero(codes == 7 * 3 + 3)[0]  # code = 7·N↑+N↓，(3,3)→24
        assert len(idx33) == 400
        w33 = np.linalg.eigvalsh(H[np.ix_(idx33, idx33)])
        dev = assert_allclose(w33, spectra[(3, 3)], 1e-10, "H33 子块谱 vs 归类谱")
        return (f"块外元素 max=0（精确）；400 维子块谱与归类谱逐值一致 "
                f"max|Δ|={dev:.1e}")
    results.append(guard(
        "B8 子块直切 eigh vs 扇区归类谱互检", "H 块外元素=0；两路径 400 值逐值一致", _b8,
        "谱归类（本征矢投影权重分摊）逻辑错；错法：归类谱与子块直切谱偏差 >1e-10"))

    del H, evecs
    res = BruteResult(t=1.0, U=4.0, V=1.0, mu=4.0, evals=evals,
                      sector_spectra=spectra, rel_tol=1e-8,
                      build_seconds=t1 - t0, eigh_seconds=t2 - t1,
                      split_seconds=t3 - t2)

    # ---- B3 扇区计数完备性：Σ=4096、(3,3)=400、逐扇区=C(6,a)C(6,b) ----
    def _b3() -> str:
        total = sum(len(v) for v in spectra.values())
        assert total == DIM, f"Σ 扇区谱长 {total} ≠ {DIM}"
        assert len(spectra[(3, 3)]) == 400, f"(3,3) 维数 {len(spectra[(3,3)])} ≠ 400"
        for a in range(7):
            for b in range(7):
                want = comb(6, a) * comb(6, b)
                got = len(spectra.get((a, b), []))
                assert got == want, f"扇区({a},{b}) 计数 {got} ≠ C(6,{a})C(6,{b})={want}"
        return f"Σ={total}, (3,3)=400, 49 扇区逐一=C(6,a)·C(6,b)"
    results.append(guard(
        "B3 扇区谱计数完备性", "Σ=4096；(3,3)=400；每扇区=C(6,a)C(6,b)", _b3,
        "扇区归类/权重投影错（错误会以计数非整数断言或总数偏差失败）"))

    # ---- B4 聚类容差敏感性（最低 8 值与简并度不依赖容差选择）----
    def _b4() -> str:
        spec = spectra[(3, 3)]
        lowest8 = spec[:8]
        gaps8 = np.diff(lowest8)
        min_gap = float(np.min(gaps8))
        gap89 = float(spec[8] - spec[7])
        g = ground_degeneracy_sector33(res)
        gap_g = float(spec[g] - spec[g - 1]) if g < len(spec) else float("inf")
        assert min_gap > 1e-6, f"最低 8 值内最小相邻间隙 {min_gap:.2e} 太小"
        assert gap89 > 1e-6, f"E8−E9 = {gap89:.2e} 太小"
        assert gap_g > 1e-6, f"基态簇与下一态间隙 {gap_g:.2e} 太小"
        extras["gaps"] = {"min_gap_in_lowest8": min_gap, "gap_E8_E9": gap89,
                          "gap_after_ground_cluster": gap_g}
        return (f"最低 8 值最小相邻间隙 {min_gap:.2e}；E8−E9={gap89:.2e}；"
                f"基态簇后间隙 {gap_g:.2e}（均 ≫ 容差 1e-8）")
    results.append(guard(
        "B4 聚类容差敏感性", "最低 8 值/简并度对容差(1e-8~1e-6)不敏感", _b4,
        "简并聚类误并/漏并（错法：间隙小于容差时简并度虚高、本征值被簇平均）"))

    # ---- B5 API 冒烟：(3,3) 谱取数 ----
    def _b5() -> str:
        vals = lowest_eight_sector33(res)
        assert len(vals) == 8 and all(vals[i] <= vals[i + 1] for i in range(7))
        g = ground_degeneracy_sector33(res)
        assert g >= 1 and g <= 8
        assert abs(e0(res, 3, 3) - vals[0]) < 1e-12
        extras["lowest8_33"] = vals
        extras["ground_deg_33"] = g
        return f"8 值升序取回正常；简并度 g={g}；e0(3,3)=最低 8 值首项"
    results.append(guard(
        "B5 (3,3) 谱 API 取数", "8 值升序、g≥1、e0 一致", _b5, "API 契约错（排序/索引错位）"))

    # ---- B6 自由极限 U=V=μ=0：解析单粒子谱 + 多体组合和 + 锚点 ----
    def _b6() -> str:
        free = run_reference(t=1.0, U=0.0, V=0.0, mu=0.0)
        # 单粒子能量解析（独立推导：开边界链 L 的邻接本征值 2cos(kπ/(L+1))；
        # x 方向 L=3 与 y 方向 L=2 分离变量，ε = −t·(λx+λy)）
        lam_x = [2.0 * np.cos(k * np.pi / 4.0) for k in (1, 2, 3)]
        lam_y = [2.0 * np.cos(k * np.pi / 3.0) for k in (1, 2)]
        eps = sorted(-(lx + ly) for lx in lam_x for ly in lam_y)  # 6 个解析值
        for sec in [(1, 0), (0, 1)]:
            dev = assert_allclose(free.sector_spectra[sec], eps, 1e-10,
                                  f"单粒子谱 扇区{sec}")
        # 多体组合和：(3,3) 自由谱 = {3 个 ε 之和}(上) × {3 个 ε 之和}(下)
        triple = sorted(sum(c) for c in combinations(eps, 3))
        combo = sorted(a + b for a in triple for b in triple)  # 400 个
        dev33 = assert_allclose(free.sector_spectra[(3, 3)], combo, 1e-9,
                                "自由极限 (3,3) 组合和")
        # 手算锚点：E0 = 2(ε1+ε2+ε3) = −(2+4√2)
        anchor = 2.0 * (eps[0] + eps[1] + eps[2])
        assert_close(anchor, -(2.0 + 4.0 * sqrt(2.0)), 1e-12, "解析锚点 −(2+4√2)")
        dev0 = assert_close(free.sector_spectra[(3, 3)][0], anchor, 1e-9, "E0 锚点")
        return (f"单粒子谱 2 扇区 max|Δ|<1e-10；(3,3) 400 组合和 max|Δ|={dev33:.1e}；"
                f"E0 锚点偏差 {dev0:.1e}")
    results.append(guard(
        "B6 自由极限解析谱(U=V=μ=0)", "单粒子=−t·邻接谱；(3,3)=组合和；E0=−(2+4√2)", _b6,
        "键错漏/键方向错/JW 整体符号/t 参数错；错法：单粒子谱偏离解析 6 值"))

    # ---- B7 μ 线性移动定理（μ=4 vs μ=0，49 扇区逐值平移）----

    def _b7() -> str:
        mu0 = run_reference(t=1.0, U=4.0, V=1.0, mu=0.0)
        worst = 0.0
        for (a, b), spec4 in spectra.items():
            dev = assert_allclose(mu0.sector_spectra[(a, b)],
                                  spec4 + 4.0 * (a + b), 1e-9,
                                  f"μ 定理 扇区({a},{b})")
            worst = max(worst, dev)
        return f"49 扇区逐值平移 E(μ=0)=E(μ=4)+4N 全部 <1e-9（最差 {worst:.1e}）"
    results.append(guard(
        "B7 μ 线性移动定理", "spec(H(μ=0)) = spec(H(μ=4)) + 4·N_tot 逐值", _b7,
        "μ 符号/系数错（单自旋 vs 双自旋）；错法：平移量错 4·N 的倍数"))

    # ---- 附加数据：49 扇区 E0 表 ----
    extras["e0_table"] = {(a, b): e0(res, a, b) for a in range(7) for b in range(7)}
    extras["timings"] = {"build": res.build_seconds, "eigh": res.eigh_seconds,
                         "split": res.split_seconds}
    return results, res, extras


# ===========================================================================
# 全量独立参照值（Q2–Q8，零依赖 src/）
# 观测量全部在本文件交错位序基下、用复合初等算符逐步作用实现——
# 与 coder（分半位序、src/observables.py）保持实现路径差异化。
# ===========================================================================

def n_i(state: int, i: int) -> int:
    """n_i(s) = n_{i↑} + n_{i↓}，直接读交错位。"""
    return ((state >> up_mode(i)) & 1) + ((state >> dn_mode(i)) & 1)


def sz_i(state: int, i: int) -> float:
    """S^z_i(s) = (n_{i↑} − n_{i↓})/2。"""
    return (((state >> up_mode(i)) & 1) - ((state >> dn_mode(i)) & 1)) / 2.0


def nd_i(state: int, i: int) -> int:
    """双占据 n_{i↑}n_{i↓}(s)。"""
    return ((state >> up_mode(i)) & 1) * ((state >> dn_mode(i)) & 1)


def spin_flip_term(state: int, i: int, j: int) -> tuple[int, int] | None:
    """S⁺_i S⁻_j |s⟩ = c†_{i↑} c_{i↓} c†_{j↓} c_{j↑} |s⟩（i≠j）。

    作用次序从右到左（最右算符最先作用）：
        c_{j↑} → c†_{j↓} → c_{i↓} → c†_{i↑}，
    四步各自独立计算 JW 符号后连乘——绝不手推两体总符号。
    允许条件隐含于初等算符返回 None：j↑ 占据、j↓ 空置、i↓ 占据、i↑ 空置。
    """
    r1 = apply_annihilation(state, up_mode(j))    # 最右：c_{j↑}
    if r1 is None:
        return None
    s1, g1 = r1
    r2 = apply_creation(s1, dn_mode(j))           # c†_{j↓}
    if r2 is None:
        return None
    s2, g2 = r2
    r3 = apply_annihilation(s2, dn_mode(i))       # c_{i↓}
    if r3 is None:
        return None
    s3, g3 = r3
    r4 = apply_creation(s3, up_mode(i))           # 最左：c†_{i↑}
    if r4 is None:
        return None
    s4, g4 = r4
    return s4, g1 * g2 * g3 * g4


def spin_dot_expectation(psi: np.ndarray, i: int, j: int) -> float:
    """⟨ψ|S_i·S_j|ψ⟩ = ⟨Sz_i Sz_j⟩ + ½⟨S⁺_iS⁻_j + S⁻_iS⁺_j⟩（i≠j）。

    S⁻_iS⁺_j 厄米且（不同格点自旋算符对易）= (S⁺_jS⁻_i)，故
    ½⟨S⁺_iS⁻_j + S⁻_iS⁺_j⟩ = ½[⟨S⁺_iS⁻_j⟩ + ⟨S⁺_jS⁻_i⟩]，
    两项都走 spin_flip_term 复合算符（互为 (i,j) 交换）。
    """
    prob = psi * psi
    diag = sum(sz_i(s, i) * sz_i(s, j) * prob[s] for s in range(DIM))
    flip = 0.0
    for s in range(DIM):
        r = spin_flip_term(s, i, j)
        if r is not None:
            flip += psi[r[0]] * r[1] * psi[s]
        r = spin_flip_term(s, j, i)
        if r is not None:
            flip += psi[r[0]] * r[1] * psi[s]
    return diag + 0.5 * flip


# ---------------------------------------------------------------------------
# Q2：全谱聚类与全局最低 20
# ---------------------------------------------------------------------------

@dataclass
class GlobalCluster:
    """一个本征值簇：代表值、总重数、扇区分解 {(N↑,N↓): 计数}。"""

    value: float
    multiplicity: int
    sectors: dict[tuple[int, int], int]


def global_clusters(evals: np.ndarray, evecs: np.ndarray,
                    rel_tol: float = 1e-8) -> list[GlobalCluster]:
    """4096 全谱聚类 + 每簇扇区归属（权重分摊法，逻辑同 split_spectrum_by_sector）。"""
    codes = _sector_codes_array()
    out: list[GlobalCluster] = []
    for cl in _cluster_indices(evals, rel_tol):
        w = np.zeros(49, dtype=np.float64)
        for k in cl:
            col = evecs[:, k]
            w += np.bincount(codes, weights=col * col, minlength=49)
        counts = np.rint(w).astype(int)
        assert abs(float(np.max(np.abs(w - counts)))) < 1e-6
        assert counts.sum() == len(cl)
        sectors = {(c // 7, c % 7): int(counts[c]) for c in range(49) if counts[c]}
        out.append(GlobalCluster(float(np.mean(evals[cl])), len(cl), sectors))
    return out


def lowest20_global(clusters: list[GlobalCluster]) -> tuple[list[GlobalCluster], str]:
    """按重数累计取最低 20 个态；边界簇整簇保留并返回说明。"""
    picked: list[GlobalCluster] = []
    acc = 0
    note = ""
    for cl in clusters:
        if acc >= 20:
            break
        if acc + cl.multiplicity > 20 and acc > 0:
            note = (f"边界簇 E={cl.value:.12g}（重数 {cl.multiplicity}）跨越第 20 态："
                    f"E ≤ E_20 的态共 {acc + cl.multiplicity} 个（>20），整簇列出")
        picked.append(cl)
        acc += cl.multiplicity
    if not note and acc > 20:
        note = f"末簇部分计入：共 {acc} 态（>20）"
    return picked, note


# ---------------------------------------------------------------------------
# 参照值主计算 + Markdown 生成
# ---------------------------------------------------------------------------

LEG_BONDS = ((0, 1), (1, 2), (3, 4), (4, 5))
RUNG_BONDS = ((0, 3), (1, 4), (2, 5))


def compute_reference_values(t: float = 1.0, U: float = 4.0, V: float = 1.0,
                             mu: float = 4.0) -> dict:
    """独立计算 Q2–Q8 全部参照值（蛮力 4096 全空间，交错位序 + 复合算符）。

    Returns:
        dict：键 Q2..Q8；Q3–Q7 均在 (3,3) 基态（g=1 已验证，取最低本征矢）。
    """
    t0 = time.perf_counter()
    H = build_full_hamiltonian(t, U, V, mu)
    evals, evecs = np.linalg.eigh(H)
    spectra = split_spectrum_by_sector(evals, evecs)
    clusters = global_clusters(evals, evecs)

    psi = evecs[:, 0]                      # 全局最低 = (3,3) 基态（唯一，间隙 0.498）
    codes = _sector_codes_array()
    w33 = float(np.sum(psi[codes == 7 * 3 + 3] ** 2))
    assert w33 > 1 - 1e-12, f"基态矢 (3,3) 投影权重 {w33} ≠ 1"
    del H, evecs

    ref: dict = {"params": {"t": t, "U": U, "V": V, "mu": mu}}
    prob = psi * psi

    # ---- Q2：全局最低 20（按重数）----
    picked, note = lowest20_global(clusters)
    ref["Q2"] = {
        "entries": [(c.value, c.multiplicity, dict(c.sectors)) for c in picked],
        "boundary_note": note,
        "n_states": sum(c.multiplicity for c in picked),
    }

    # ---- Q3：⟨n_i⟩ 与 ⟨S^z_i⟩ ----
    ref["Q3"] = {
        "n": [float(sum(n_i(s, i) * prob[s] for s in range(DIM))) for i in range(6)],
        "sz": [float(sum(sz_i(s, i) * prob[s] for s in range(DIM))) for i in range(6)],
    }

    # ---- Q4：⟨n_{i↑}n_{i↓}⟩ 与 D ----
    docc = [float(sum(nd_i(s, i) * prob[s] for s in range(DIM))) for i in range(6)]
    ref["Q4"] = {"docc": docc, "D": sum(docc) / 6.0}

    # ---- Q5：7 键 ⟨S_i·S_j⟩（复合算符 S⁺S⁻ 项）----
    ref["Q5"] = {"legs": {b: spin_dot_expectation(psi, *b) for b in LEG_BONDS},
                 "rungs": {b: spin_dot_expectation(psi, *b) for b in RUNG_BONDS}}

    # ---- Q6：7 键 ⟨n_i n_j⟩ 与连通关联 ----
    nn = {}
    for (i, j) in LEG_BONDS + RUNG_BONDS:
        nn[(i, j)] = float(sum(n_i(s, i) * n_i(s, j) * prob[s] for s in range(DIM)))
    ref["Q6"] = {
        "nn": nn,
        "connected": {b: nn[b] - ref["Q3"]["n"][b[0]] * ref["Q3"]["n"][b[1]]
                      for b in nn},
    }

    # ---- Q7：⟨S²_tot⟩ = Σ_{ij} S_i·S_j 路线（A，含 i=j）----
    # 【关键修正】单格点 S_i² = ¾(n_i − 2·n_{i↑}n_{i↓})，NOT ¾·n_i：
    # 双占据格点是自旋单态，S_i²=0；"¾n_i"（t-J 书写习惯，规划 §2.7 即如此写）
    # 在双占格点错误地给 ¾×2 = 3/2。本参数下若用错公式，⟨S²⟩ 偏高 9·D。
    spin_pairs = [tuple(p) for p in combinations(range(6), 2)]
    total_pairs = sum(spin_dot_expectation(psi, i, j) for (i, j) in spin_pairs)
    n_sum = sum(ref["Q3"]["n"])
    docc_sum = sum(docc)
    s2 = 0.75 * (n_sum - 2.0 * docc_sum) + 2.0 * total_pairs

    # 路线 B（互检）：S² = Sz_tot² + ½(S⁺_totS⁻_tot + S⁻_totS⁺_tot)，
    # 期望 = ½(‖S⁻_totψ‖² + ‖S⁺_totψ‖²)（ψ 实矢量，Sz_totψ = 0）
    def _ladder_apply(vec: np.ndarray, raise_up: bool) -> np.ndarray:
        out = np.zeros(DIM)
        for i in range(6):
            m_ann, m_cre = (2 * i + 1, 2 * i) if raise_up else (2 * i, 2 * i + 1)
            for s in range(DIM):
                r1 = apply_annihilation(s, m_ann)
                if r1 is None:
                    continue
                s1, g1 = r1
                r2 = apply_creation(s1, m_cre)
                if r2 is None:
                    continue
                out[r2[0]] += g1 * r2[1] * vec[s]
        return out

    s2_b = 0.5 * (float(np.dot(_ladder_apply(psi, False), _ladder_apply(psi, False)))
                  + float(np.dot(_ladder_apply(psi, True), _ladder_apply(psi, True))))
    assert abs(s2 - s2_b) < 1e-10, f"S² 双路线不一致: A={s2} B={s2_b}"
    # 最近 S(S+1) 判定
    s_best, s2_best = 0.0, 0.0
    for s_try in [k * 0.5 for k in range(9)]:
        if abs(s2 - s_try * (s_try + 1)) < abs(s2 - s2_best):
            s_best, s2_best = s_try, s_try * (s_try + 1)
    ref["Q7"] = {"S2": float(s2), "S": float(s_best),
                 "S2_exact": float(s2_best), "S2_route_B": float(s2_b),
                 "note": "i=j 项用 ¾(n_i−2·n↑n↓)；错用 ¾n_i 会偏高 9·D"}

    # ---- Q8：Δs、Δc（由本参照 49 扇区 E0 全表）----
    e0t = {(a, b): float(spectra[(a, b)][0]) for a in range(7) for b in range(7)}
    ref["Q8"] = {
        "E0_33": e0t[(3, 3)], "E0_24": e0t[(2, 4)],
        "E0_34": e0t[(3, 4)], "E0_32": e0t[(3, 2)],
        "delta_s": e0t[(2, 4)] - e0t[(3, 3)],
        "delta_c": e0t[(3, 4)] + e0t[(3, 2)] - 2.0 * e0t[(3, 3)],
        "e0_table": e0t,
    }
    ref["lowest8_33"] = [float(x) for x in spectra[(3, 3)][:8]]
    ref["ground_deg_33"] = int(np.sum(np.abs(spectra[(3, 3)] - spectra[(3, 3)][0])
                                      <= max(1e-10, 1e-8 * abs(spectra[(3, 3)][0]))))
    ref["seconds"] = time.perf_counter() - t0
    return ref


def _fmt(x: float) -> str:
    return f"{x:.12g}"


def format_reference_md(ref: dict) -> str:
    """把参照值 dict 渲染为人可读 Markdown（12 位有效数字统一模板）。"""
    p = ref["params"]
    lines = [
        "# 独立参照值（蛮力 4096 全空间）",
        "",
        f"> 参数 t={p['t']}, U={p['U']}, V={p['V']}, μ={p['mu']}；",
        "> 位序：交错 bit(2i)=↑/bit(2i+1)=↓；观测量：复合初等算符逐步作用",
        ">（S⁺S⁻ 四步复合、各步独立 JW 符号）；Q3–Q7 均为 (3,3) 基态（g=1）。",
        "> 零依赖 src/；由 tests/brute_reference.py::compute_reference_values 生成。",
        "",
        "## Q1 附：(3,3) 最低 8 本征值（基态简并度 "
        f"g={ref['ground_deg_33']}）",
        "",
    ]
    lines += [f"- E{k} = {_fmt(v)}" for k, v in enumerate(ref["lowest8_33"], 1)]

    lines += ["", "## Q2：全系统最低 20 个本征值（按重数）", "",
              "| E | 总重数 | 扇区分解 (N↑,N↓):重数 |", "|---|---|---|"]
    acc = 0
    for (v, m, secs) in ref["Q2"]["entries"]:
        acc += m
        sec_str = ", ".join(f"({a},{b}):{c}" for (a, b), c in
                            sorted(secs.items(), key=lambda kv: (-kv[1], kv[0])))
        lines.append(f"| {_fmt(v)} | {m} | {sec_str} |")
    lines += ["", f"累计态数 {acc}；{ref['Q2']['boundary_note'] or '无边界簇跨越'}", ""]

    lines += ["## Q3：⟨n_i⟩ 与 ⟨S^z_i⟩", "", "| i | ⟨n_i⟩ | ⟨S^z_i⟩ |", "|---|---|---|"]
    for i in range(6):
        lines.append(f"| {i} | {_fmt(ref['Q3']['n'][i])} | {_fmt(ref['Q3']['sz'][i])} |")

    lines += ["", "## Q4：⟨n_{i↑}n_{i↓}⟩ 与平均双占据 D", "",
              "| i | ⟨n↑n↓⟩ |", "|---|---|"]
    for i in range(6):
        lines.append(f"| {i} | {_fmt(ref['Q4']['docc'][i])} |")
    lines += ["", f"D = {_fmt(ref['Q4']['D'])}", ""]

    lines += ["## Q5：7 键 ⟨S_i·S_j⟩", "", "| 键 | 类型 | ⟨S_i·S_j⟩ |", "|---|---|---|"]
    for b in LEG_BONDS:
        lines.append(f"| ({b[0]},{b[1]}) | 腿 | {_fmt(ref['Q5']['legs'][b])} |")
    for b in RUNG_BONDS:
        lines.append(f"| ({b[0]},{b[1]}) | 横档 | {_fmt(ref['Q5']['rungs'][b])} |")

    lines += ["", "## Q6：7 键 ⟨n_i n_j⟩ 与连通关联", "",
              "| 键 | ⟨n_i n_j⟩ | ⟨n_i n_j⟩−⟨n_i⟩⟨n_j⟩ |", "|---|---|---|"]
    for b in LEG_BONDS + RUNG_BONDS:
        lines.append(f"| ({b[0]},{b[1]}) | {_fmt(ref['Q6']['nn'][b])} | "
                     f"{_fmt(ref['Q6']['connected'][b])} |")

    q7 = ref["Q7"]
    lines += ["", "## Q7：⟨S²_tot⟩（Σ_ij S_i·S_j 路线 A + 路线 B 互检）", "",
              f"⟨S²⟩(路线 A) = {_fmt(q7['S2'])}；⟨S²⟩(路线 B) = {_fmt(q7['S2_route_B'])}；"
              f"两路线偏差 {_fmt(abs(q7['S2'] - q7['S2_route_B']))}",
              f"最接近 S(S+1)：S = {q7['S']:g}，S(S+1) = {_fmt(q7['S2_exact'])}，"
              f"偏差 {_fmt(abs(q7['S2'] - q7['S2_exact']))}",
              "", f"注：{q7['note']}", ""]

    q8 = ref["Q8"]
    lines += ["## Q8：自旋能隙 Δs 与电荷能隙 Δc", "",
              f"E0(3,3) = {_fmt(q8['E0_33'])}",
              f"E0(2,4) = {_fmt(q8['E0_24'])}",
              f"E0(3,4) = {_fmt(q8['E0_34'])}；E0(3,2) = {_fmt(q8['E0_32'])}",
              f"Δs = E0(2,4) − E0(3,3) = {_fmt(q8['delta_s'])}",
              f"Δc = E0(3,4)+E0(3,2)−2E0(3,3) = {_fmt(q8['delta_c'])}",
              "",
              "### 49 扇区 E0 全表（蛮力参照）", "",
              "| | " + " | ".join(f"N↓={b}" for b in range(7)) + " |",
              "|" + "---|" * 8]
    for a in range(7):
        row = [f"**N↑={a}**"] + [_fmt(q8["e0_table"][(a, b)]) for b in range(7)]
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", f"计算耗时 {ref['seconds']:.2f} s（含 eigh(4096)）。", ""]
    return "\n".join(lines)
