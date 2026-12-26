# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""tests/run_all.py — 完整测试运行器。

执行顺序：
  1. 蛮力参照内部自检（B1–B8，含 3 次 4096 对角化）；
  2. 参照值计算并刷新 tests/reference_values.md（Q2–Q8，零依赖 src）；
  3. 计分校检套件（T08：C1–C13 + REF 参照比对 + 平凡组，src 仅比对用）；
  4. 变异协议（T15：M1–M9 内存 monkey-patch，产出覆盖矩阵）；
  5. 效率基准（T19：主程序 <30 s、测试全流程 <5 min）。

运行：python3 tests/run_all.py（工作目录任意）。退出码 0=全过，1=有失败。
"""

from __future__ import annotations

import os
import sys
import time

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS_DIR)

import harness  # noqa: E402
import brute_reference as br  # noqa: E402


def fmt12(x: float) -> str:
    return f"{x:.12g}"


def main() -> int:
    t_start = time.perf_counter()
    total_fail = 0

    # ---------- 1. 蛮力参照自检 ----------
    print("========== [1/5] 蛮力参照内部自检 ==========")
    results, res_brute, extras = br.self_checks()
    total_fail += harness.summarize(results, title="蛮力参照自检（T06）")

    # ---------- 2. 参照值（Q2–Q8）计算与写盘 ----------
    print("\n========== [2/5] 独立参照值计算（Q2–Q8，零依赖 src）==========")
    ref = br.compute_reference_values()
    with open(os.path.join(TESTS_DIR, "reference_values.md"), "w") as f:
        f.write(br.format_reference_md(ref))
    print(f"参照值已刷新写入 tests/reference_values.md（{ref['seconds']:.2f} s）")
    print(f"  Q2 最低簇: {[(fmt12(v), m) for v, m, _ in ref['Q2']['entries'][:3]]} …")
    print(f"  Q7 ⟨S²⟩ = {fmt12(ref['Q7']['S2'])}（S={ref['Q7']['S']:g}，"
          f"双路线 B = {fmt12(ref['Q7']['S2_route_B'])}）")
    print(f"  Q8 Δs = {fmt12(ref['Q8']['delta_s'])}，Δc = {fmt12(ref['Q8']['delta_c'])}")

    # ---------- 3. 计分校检套件 ----------
    print("\n========== [3/5] 计分校检套件（src 仅比对用）==========")
    import test_correctness as tc
    scoring, trivial, shared = tc.run_correctness(
        ref=ref, brute_spectra=res_brute.sector_spectra, brute_evals=res_brute.evals)
    total_fail += harness.summarize(scoring, title="计分校检（C1–C13 + REF，计分）")
    total_fail += harness.summarize(trivial, title="平凡检查（不计分）")

    # ---------- 4. 变异协议 ----------
    print("\n========== [4/5] 变异协议（M1–M9，内存 patch）==========")
    import test_mutation as tm
    rows, all_caught, mut_seconds = tm.run_mutation_suite(res_brute.evals)
    print(tm.format_matrix(rows))
    print(f"\n9 条变异全部被 ≥1 条计分校检捕获: {all_caught}"
          f"（协议耗时 {mut_seconds:.1f} s）")
    if not all_caught:
        total_fail += 1

    # ---------- 5. 效率基准 ----------
    print("\n========== [5/5] 效率基准 ==========")
    import test_efficiency as te
    eff_results, eff_data = te.run_efficiency(
        tests_total_seconds=time.perf_counter() - t_start)
    total_fail += harness.summarize(eff_results, title="效率基准")

    # ---------- 总汇 ----------
    elapsed = time.perf_counter() - t_start
    print(f"\n=== 总汇：全流程 {elapsed:.1f} s；失败条目 {total_fail} ===")
    if total_fail:
        print("存在失败，退出码 1")
        return 1
    print("蛮力自检 + 计分校检 + 变异协议 + 效率基准 全部通过，退出码 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
