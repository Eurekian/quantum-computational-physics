# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""主分析脚本：三站点自旋-1/2 开链的谱分析。

执行流程：
 1. 构建 OpenSpinChain(num_sites=3, exchange_coupling=1.0)；
 2. diagonalize() 对角化（np.linalg.eigh，惰性触发 H 构建）；
 3. 自检：厄米性偏差、Tr H、max|[H, S_tot^2]|、本征值与解析集合比对；
 4. analyze() 得到 SpectrumReport，经 format_spectrum_report 打印中文报告，
    核心输出：
      (a) 全部本征值及简并度：+1/2（4 重）、0（2 重）、-1（2 重）
      (b) 基态能量 E0 = -1，简并度 2
      (c) 基态 <S_tot^2> = 3/4（简并子空间平均），推断总自旋 S = 1/2
     （以上为解析基准值，运行结果须与之吻合）
 5. 附带两格点极限 OpenSpinChain(2) 的单重态-三重态谱（模型通用性检查）。

任一自检项（含两格点极限比对）FAIL 时以非零退出码结束（便于脚本化
流水线使用）。

运行：python run_analysis.py
"""

import sys
from pathlib import Path

import numpy as np

# 以 `python run_analysis.py` 从任意目录运行时，保证能找到 src 包。
REPOSITORY_ROOT = Path(__file__).resolve().parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.spin_chain import (  # noqa: E402  (import 在 sys.path 调整之后)
    OpenSpinChain,
    commutator_norm,
    format_spectrum_report,
    group_degenerate_eigenvalues,
    max_abs_element,
)

# 容差约定：代数恒等式 1e-12，本征值比对 1e-10。
ATOL_ALGEBRAIC = 1e-12
ATOL_EIGENVALUE = 1e-10

# 三站点谱的解析基准值 (本征值, 简并度)，升序。
ANALYTIC_SPECTRUM_THREE_SITE = [(-1.0, 2), (0.0, 2), (0.5, 4)]
# 两格点极限的解析基准值：单重态 -3/4、三重态 +1/4。
ANALYTIC_SPECTRUM_TWO_SITE = [(-0.75, 1), (0.25, 3)]


def run_self_checks(chain: OpenSpinChain) -> bool:
    """对三站点链执行四项自检，打印结果，返回是否全部通过。

    自检项：厄米性、迹为零、[H, S_tot^2]=0、本征值与解析集合逐组比对。
    """
    hamiltonian = chain.hamiltonian()
    total_spin_squared = chain.total_spin_squared_operator()
    eigenvalues, _ = chain.diagonalize()

    all_passed = True

    def report_check(label: str, value_text: str, passed: bool) -> None:
        nonlocal all_passed
        status = "PASS" if passed else "FAIL"
        print(f"  {label:<28s} {value_text}   [{status}]")
        all_passed = all_passed and passed

    print("自检（Self-checks，三站点链）")
    print("-" * 62)

    # 自检 1：厄米性 max|H - H^dagger| 应为 0（矩阵构造对称，应为精确 0）。
    hermiticity_defect = max_abs_element(hamiltonian - hamiltonian.conj().T)
    report_check(
        "厄米性 max|H-H^dag|",
        f"= {hermiticity_defect:.3e}",
        hermiticity_defect < ATOL_ALGEBRAIC,
    )

    # 自检 2：Tr H 应为 0（解析：4*(1/2) + 2*0 + 2*(-1) = 0）。
    trace_value = float(np.real(np.trace(hamiltonian)))
    report_check(
        "迹 Tr H（解析值 0）",
        f"= {trace_value:+.3e}",
        abs(trace_value) < ATOL_ALGEBRAIC,
    )

    # 自检 3：守恒量 max|[H, S_tot^2]| 应 ~0（各向同性海森堡模型）。
    commutator_defect = commutator_norm(hamiltonian, total_spin_squared)
    report_check(
        "守恒量 max|[H,S_tot^2]|",
        f"= {commutator_defect:.3e}",
        commutator_defect < ATOL_ALGEBRAIC,
    )

    # 自检 4：数值谱与解析集合逐组比对（值差与简并度都要一致）。
    groups = group_degenerate_eigenvalues(eigenvalues)
    spectrum_matches = len(groups) == len(ANALYTIC_SPECTRUM_THREE_SITE)
    if spectrum_matches:
        for group, (analytic_value, analytic_degeneracy) in zip(
            groups, ANALYTIC_SPECTRUM_THREE_SITE
        ):
            value_ok = abs(group.eigenvalue - analytic_value) < ATOL_EIGENVALUE
            degeneracy_ok = group.degeneracy == analytic_degeneracy
            spectrum_matches = spectrum_matches and value_ok and degeneracy_ok
    report_check(
        "谱 vs 解析 {(-1,2),(0,2),(1/2,4)}",
        f"得到 {len(groups)} 组",
        spectrum_matches,
    )
    return all_passed


def print_two_site_limit() -> bool:
    """两格点极限检查：H = S1.S2 的单重态-三重态谱（模型通用性）。

    返回数值谱是否与解析集合 {(-3/4, 1), (+1/4, 3)} 一致；
    该结果并入 main() 的退出码（两格点极限比对 FAIL 时
    脚本同样以非零退出码结束，与模块 docstring 的承诺一致）。
    """
    chain = OpenSpinChain(num_sites=2, exchange_coupling=1.0)
    eigenvalues, _ = chain.diagonalize()
    groups = group_degenerate_eigenvalues(eigenvalues)

    print("")
    print("两格点极限 OpenSpinChain(2)（模型通用性检查）")
    print("-" * 62)
    matches = len(groups) == len(ANALYTIC_SPECTRUM_TWO_SITE)
    for group, (analytic_value, analytic_degeneracy) in zip(
        groups, ANALYTIC_SPECTRUM_TWO_SITE
    ):
        value_ok = abs(group.eigenvalue - analytic_value) < ATOL_EIGENVALUE
        degeneracy_ok = group.degeneracy == analytic_degeneracy
        matches = matches and value_ok and degeneracy_ok
        print(
            f"  E = {group.eigenvalue:+.12f}（解析 {analytic_value:+g}），"
            f"简并度 {group.degeneracy}（解析 {analytic_degeneracy}）"
        )
    status = "PASS" if matches else "FAIL"
    print(f"  与解析单重态-三重态谱比对：[{status}]"
          f"（-3/4 x1 单重态 + 1/4 x3 三重态）")
    return matches


def main() -> int:
    """主流程：构建 -> 对角化 -> 自检 -> 报告 -> 两格点极限。"""
    # 1. 构建三站点链（J=1 反铁磁）。
    chain = OpenSpinChain(num_sites=3, exchange_coupling=1.0)

    # 2. 对角化（触发 H 惰性构建；结果被缓存，analyze 复用零成本）。
    chain.diagonalize()

    # 3. 自检块（厄米性 / 迹 / 守恒量 / 解析谱比对）。
    all_checks_passed = run_self_checks(chain)
    print("  自检小结：", "全部通过" if all_checks_passed else "存在 FAIL 项！")

    # 4. 谱分析报告。
    report = chain.analyze()
    print("")
    print(format_spectrum_report(report))

    # 5. 两格点极限（通用性检查；比对结果计入退出码）。
    two_site_limit_passed = print_two_site_limit()

    # 任一自检失败（含两格点极限比对）-> 非零退出码。
    return 0 if all_checks_passed and two_site_limit_passed else 1


if __name__ == "__main__":
    sys.exit(main())
