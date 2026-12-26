# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""tests/test_mutation.py — 变异测试协议（T15：规划 §3 C11，M1–M9）。

协议：
- 对 src 施加【单点破坏】，全部通过【内存 monkey-patch / 参数强制】实现——
  【严禁修改 src/ 磁盘文件】（本文件零文件写入）；
- 每条变异下重跑计分校检子集（C1–C10），断言【至少一条计分校检失败】，
  并记录报警集合 → 变异 × 校检覆盖矩阵；
- 用完即恢复（contextmanager try/finally），协议末尾重跑 C1 验证恢复干净。

变异注入点（全部命中 src 的模块级名字，test_correctness.block_spectra
经由这些名字构造谱 → patch 自动生效）：
  M1 键 (1,2) t 翻号      → patch hamiltonian.build_hamiltonian_block（翻转该键全部跃迁元符号）
  M2 删 rung 键 (2,5)     → 同上（强制 bonds 去掉该键）
  M3 U → −U              → 同上（强制 params.onsite_U 翻号）
  M4 V = 0（声称 V=1）    → 同上（强制 params.nearest_V = 0）
  M5 μ → −μ              → 同上（强制 params.chemical_potential 翻号）
  M6 spin_dot 丢 ½ 系数    → patch observables.spin_dot（O' = 2O − SzSz，精确还原无 ½ 版）
  M7 between 掩码错一位    → patch hamiltonian.hop（符号额外乘 (−1)^{lo 位占据}）
  M8 V 键重复计数          → patch hamiltonian.diagonal_energy（V 项再加一遍）
  M9 t 项双计             → patch hamiltonian.build_hamiltonian_block（H += 非对角部分）
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from harness import CheckResult, guard  # noqa: E402
import test_correctness as tc  # noqa: E402

import basis  # noqa: E402
import hamiltonian  # noqa: E402
import lattice  # noqa: E402
import observables  # noqa: E402
import spectrum  # noqa: E402

ORIG_BUILD = hamiltonian.build_hamiltonian_block
ORIG_HOP = hamiltonian.hop
ORIG_DIAGONAL = hamiltonian.diagonal_energy
ORIG_SPIN_DOT = observables.spin_dot
DEFAULT = tc.DEFAULT_PARAMS


@contextmanager
def patched(module, name: str, new_fn):
    """内存 monkey-patch：用完精确恢复（try/finally）。"""
    original = getattr(module, name)
    setattr(module, name, new_fn)
    try:
        yield
    finally:
        setattr(module, name, original)


def _as_basis(bas):
    return basis.SectorBasis(*bas) if isinstance(bas, tuple) else bas


@contextmanager
def mutant_m1():
    """M1：仅键 (1,2) 的 t 翻号 = 翻转该键全部跃迁矩阵元符号。"""
    def wrapper(bas, params, bonds=hamiltonian.BONDS):
        matrix = ORIG_BUILD(bas, params, bonds)
        b = _as_basis(bas)
        for mode_of in (basis.up_mode, basis.down_mode):
            m1_, m2_ = mode_of(1), mode_of(2)
            for source, target in ((m1_, m2_), (m2_, m1_)):
                for col, s in enumerate(b.state_at):
                    r = ORIG_HOP(s, target, source)
                    if r is not None:
                        matrix[b.index_of[r[0]], col] *= -1.0
        return matrix
    with patched(hamiltonian, "build_hamiltonian_block", wrapper):
        yield


@contextmanager
def mutant_m2():
    """M2：删除横档键 (2,5)。"""
    bonds_mutated = tuple(bd for bd in lattice.BONDS if bd != (2, 5))

    def wrapper(bas, params, bonds=hamiltonian.BONDS):
        return ORIG_BUILD(bas, params, bonds_mutated)
    with patched(hamiltonian, "build_hamiltonian_block", wrapper):
        yield


@contextmanager
def mutant_m3():
    """M3：U → −U。"""
    def wrapper(bas, params, bonds=hamiltonian.BONDS):
        return ORIG_BUILD(bas, hamiltonian.ModelParameters(
            params.hopping, -params.onsite_U, params.nearest_V,
            params.chemical_potential), bonds)
    with patched(hamiltonian, "build_hamiltonian_block", wrapper):
        yield


@contextmanager
def mutant_m4():
    """M4：V = 0（声称 V=1）。"""
    def wrapper(bas, params, bonds=hamiltonian.BONDS):
        return ORIG_BUILD(bas, hamiltonian.ModelParameters(
            params.hopping, params.onsite_U, 0.0,
            params.chemical_potential), bonds)
    with patched(hamiltonian, "build_hamiltonian_block", wrapper):
        yield


@contextmanager
def mutant_m5():
    """M5：μ → −μ。"""
    def wrapper(bas, params, bonds=hamiltonian.BONDS):
        return ORIG_BUILD(bas, hamiltonian.ModelParameters(
            params.hopping, params.onsite_U, params.nearest_V,
            -params.chemical_potential), bonds)
    with patched(hamiltonian, "build_hamiltonian_block", wrapper):
        yield


@contextmanager
def mutant_m6():
    """M6：spin_dot 丢 ½ 系数（O' = 2O − Sz_iSz_j = SzSz + (S⁺S⁻+S⁻S⁺)）。"""
    def wrapper(bas, site_i, site_j):
        operator = ORIG_SPIN_DOT(bas, site_i, site_j)
        diag = np.diag([(((s >> basis.up_mode(site_i)) & 1)
                         - ((s >> basis.down_mode(site_i)) & 1))
                        * (((s >> basis.up_mode(site_j)) & 1)
                           - ((s >> basis.down_mode(site_j)) & 1)) / 4.0
                        for s in bas.state_at])
        return 2.0 * operator - diag
    with patched(observables, "spin_dot", wrapper):
        yield


@contextmanager
def mutant_m7():
    """M7：hop 的 between 掩码错一位（额外把 lo 端计入弦 → 符号随态随机翻）。"""
    def wrapper(state, target_mode, source_mode):
        result = ORIG_HOP(state, target_mode, source_mode)
        if result is None or target_mode == source_mode:
            return result
        lo = min(target_mode, source_mode)
        if (state >> lo) & 1:               # 错位掩码多含 lo 位
            return (result[0], -result[1])
        return result
    with patched(hamiltonian, "hop", wrapper):
        yield


@contextmanager
def mutant_m8():
    """M8：V 键求和重复计数（每键数两次 → 对角 V 项再加一遍）。"""
    def wrapper(state, params, bonds=hamiltonian.BONDS):
        energy = ORIG_DIAGONAL(state, params, bonds)
        s_up, s_dn = state >> 6, state & 63
        extra = 0
        for i, j in bonds:
            n_i = ((s_up >> i) & 1) + ((s_dn >> i) & 1)
            n_j = ((s_up >> j) & 1) + ((s_dn >> j) & 1)
            extra += n_i * n_j
        return energy + params.nearest_V * extra
    with patched(hamiltonian, "diagonal_energy", wrapper):
        yield


@contextmanager
def mutant_m9():
    """M9：t 项双计（H += 全部非对角跃迁部分）。"""
    def wrapper(bas, params, bonds=hamiltonian.BONDS):
        matrix = ORIG_BUILD(bas, params, bonds)
        return matrix + (matrix - np.diag(np.diag(matrix)))
    with patched(hamiltonian, "build_hamiltonian_block", wrapper):
        yield


MUTANTS = [
    ("M1", "键 (1,2) 的 t 翻号", mutant_m1,
     "C1, C2a, C6（镜像恒等式破缺）"),
    ("M2", "删除 rung 键 (2,5)", mutant_m2,
     "C1, C2a（单粒子谱变）, C6"),
    ("M3", "U → −U", mutant_m3, "C1, C9（块迹变号）"),
    ("M4", "V 项删掉（V=0 但声称 V=1）", mutant_m4, "C1, C9"),
    ("M5", "μ 符号翻转", mutant_m5, "C1（全谱锚定；src 内部互比型 C5 对对称翻号盲）"),
    ("M6", "spin_dot 的 ½ 系数删去", mutant_m6,
     "C7a（⟨S²⟩≠S(S+1)）, C8（⟨S·S⟩ 越界 1/4）, C10"),
    ("M7", "hop 的 between 掩码错一位（JW 符号错）", mutant_m7,
     "C1, C2a, C2b（多体组合和错）"),
    ("M8", "V 键求和重复计数", mutant_m8, "C1, C9（迹加倍）"),
    ("M9", "t 项双计（(i,j) 与 (j,i) 都建矩阵元）", mutant_m9, "C1, C2a"),
]


def _c8_light() -> CheckResult:
    """轻量 C8：不经 compute_all，直接在 (3,3) 基态检查 7 键 ⟨S·S⟩ 界。"""
    def _run() -> str:
        bas = basis.SectorBasis(3, 3)
        matrix = hamiltonian.build_hamiltonian_block(bas, DEFAULT)
        evals, evecs = spectrum.diagonalize_block(matrix)
        worst = None
        for bond in tc.MY_BONDS:
            op = observables.spin_dot(bas, *bond)
            value, _ = observables.projected_ground_average(op, evals, evecs)
            assert -0.75 - 1e-9 <= value <= 0.25 + 1e-9, (
                f"⟨S·S⟩[{bond}] = {value} 越界 [−3/4, 1/4]")
            worst = value if worst is None else worst
        return f"7 键 ⟨S·S⟩ 全部在界（最负 {worst:.6f}）"
    return guard("C8-lite 键自旋界 [−3/4, 1/4]", "全部在界", _run,
                 "½ 系数缺失（⟨S·S⟩ 越界 +1/2 级）；错法：越界即失败")


def _run_check_set(brute_evals: np.ndarray) -> list[tuple[str, CheckResult]]:
    """跑一遍校检子集（变异 patch 已生效），返回 [(校检名, 结果)]。"""
    out: list[tuple[str, CheckResult]] = []
    spectra = tc.block_spectra(DEFAULT)
    out.append(("C1", tc.c1_brute_spectrum(spectra, brute_evals)))
    for r in tc.c2_free_fermion():
        out.append((r.name.split()[0], r))          # C2a / C2b / C2c
    out.append(("C3", tc.c3_spin_flip(spectra)))
    out.append(("C4", tc.c4_hermiticity()))
    for r in tc.c5_mu_shift():
        out.append(("C5", r))
    out.append(("C6", tc.c6_symmetry_matrix()))
    for r in tc.c7_su2(spectra):
        out.append((r.name.split()[0], r))          # C7a / C7b / C7c
    out.append(("C8", _c8_light()))
    out.append(("C9", tc.c9_block_trace()))
    out.append(("C10", tc.c10_two_body_anchor()))
    return out


def run_mutation_suite(brute_evals: np.ndarray) -> tuple[list[dict], bool, float]:
    """执行 M1–M9 变异协议。

    Returns:
        (矩阵行列表, 全部变异均被捕获, 总耗时秒)。
        矩阵行：{id, 描述, 报警校检列表, 预期, 通过(≥1 报警)}。
    """
    t0 = time.perf_counter()
    rows: list[dict] = []
    for mid, desc, ctx, expected in MUTANTS:
        with ctx():
            checks = _run_check_set(brute_evals)
        alarms = sorted({name for name, r in checks if not r.passed})
        rows.append({"id": mid, "desc": desc, "alarms": alarms,
                     "expected": expected, "caught": bool(alarms)})
    # 恢复干净性验证：重跑 C1 必须 Exactly 通过
    clean = tc.c1_brute_spectrum(tc.block_spectra(DEFAULT), brute_evals)
    assert clean.passed, "变异恢复失败：C1 在干净状态未通过"
    return rows, all(r["caught"] for r in rows), time.perf_counter() - t0


def format_matrix(rows: list[dict]) -> str:
    """变异 × 校检覆盖矩阵（✓=报警，·=未报警）。"""
    check_names = ["C1", "C2a", "C2b", "C2c", "C3", "C4", "C5", "C6",
                   "C7a", "C7b", "C7c", "C8", "C9", "C10"]
    header = f"{'变异':<6}{'描述':<28}" + "".join(f"{c:>5}" for c in check_names)
    lines = [header, "-" * len(header)]
    for r in rows:
        marks = "".join(f"{'✓':>5}" if c in r["alarms"] else f"{'·':>5}"
                        for c in check_names)
        lines.append(f"{r['id']:<6}{r['desc']:<26}{marks}   ← {','.join(r['alarms']) or '无!'}")
    return "\n".join(lines)


if __name__ == "__main__":
    import brute_reference as br
    print("预计算蛮力全谱（变异协议的固定正确锚）……")
    res = br.run_reference()
    rows, all_caught, seconds = run_mutation_suite(res.evals)
    print(format_matrix(rows))
    print(f"\n全部变异被捕获: {all_caught}；协议耗时 {seconds:.1f} s")
    raise SystemExit(0 if all_caught else 1)
