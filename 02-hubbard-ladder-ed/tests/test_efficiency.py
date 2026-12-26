# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""tests/test_efficiency.py — 效率基准（T19）。

预算判据（规划 §4.4）：
- 主程序（compute_all 全流程，干净解释器）< 30 s；
- 测试全流程（run_all 总时长）< 5 min。

注意：不直接运行 `python3 src/run_physics.py`（其 main() 会写 results/，
而 tester 不改 results/）——改为干净子进程执行 `compute_all()`（不落盘）计时；
write_results 的写盘功能单独计时并指向 tests/ 下临时目录，用后即删。
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from harness import CheckResult, guard  # noqa: E402

MAIN_BUDGET_S = 30.0     # 主程序预算（规划 §4.4）
TESTS_BUDGET_S = 300.0   # 测试全流程预算

_FRESH_RUNNER = (
    "import sys, time; sys.path.insert(0, r'{src}');"
    "import run_physics;"
    "t0 = time.perf_counter(); run_physics.compute_all();"
    "print(time.perf_counter() - t0)"
)


def run_efficiency(tests_total_seconds: float | None = None
                   ) -> tuple[list[CheckResult], dict]:
    """执行效率基准。

    Args:
        tests_total_seconds: run_all 传入的测试全流程已耗时（None 则只测主程序）。
    """
    data: dict = {}

    def _main_program() -> str:
        proc = subprocess.run(
            [sys.executable, "-c", _FRESH_RUNNER.format(src=SRC_DIR)],
            capture_output=True, text=True, check=True, timeout=120)
        seconds = float(proc.stdout.strip().splitlines()[-1])
        data["main_seconds"] = seconds
        assert seconds < MAIN_BUDGET_S, (
            f"主程序（干净解释器 compute_all）{seconds:.1f} s 超预算 {MAIN_BUDGET_S} s")
        return f"干净解释器 compute_all 全流程 {seconds:.2f} s（预算 {MAIN_BUDGET_S:.0f} s）"
    r_main = guard("E1 主程序全流程（干净解释器 compute_all）", f"< {MAIN_BUDGET_S:.0f} s",
                   _main_program, "实现低效（O(dim²) 双循环/无查找表）；错法：超时")

    def _blocks() -> str:
        import hamiltonian
        import spectrum
        t0 = time.perf_counter()
        blocks = hamiltonian.build_all_blocks(hamiltonian.ModelParameters())
        t1 = time.perf_counter()
        for mat in blocks.values():
            spectrum.diagonalize_block(mat)
        t2 = time.perf_counter()
        data["build_49_s"] = t1 - t0
        data["eigh_49_s"] = t2 - t1
        return f"49 块构造 {t1 - t0:.2f} s + 49 块 eigh {t2 - t1:.2f} s"
    r_blocks = guard("E2 49 块构造/对角化分项", "构造 <2 s，eigh <2 s（量级）",
                     _blocks, "分项回归监控（量级判据，不硬卡）")

    def _write() -> str:
        import run_physics
        results = run_physics.compute_all()
        with tempfile.TemporaryDirectory(dir=TESTS_DIR) as tmp:
            t0 = time.perf_counter()
            written = run_physics.write_results(results, out_dir=Path(tmp))
            seconds = time.perf_counter() - t0
        data["write_s"] = seconds
        data["n_files"] = len(written)
        # write_results 负责 Q2–Q8 的 7 个文件；Q1 文件由 src/run_q1.py、
        # README 由另一入口生成（results/ 实际 9 个文件的来源划分）。
        assert len(written) == 7, f"write_results 文件数 {len(written)} ≠ 7"
        return f"write_results 生成 {len(written)} 个文件 {seconds:.2f} s（tests 临时目录，已删）"
    r_write = guard("E3 结果写盘（7 个 Q2–Q8 md，写入 tests 临时目录）",
                    "恰好 7 个文件、<5 s", _write,
                    "输出功能回归（写盘耗时；不触碰 results/ 真实文件）")

    results = [r_main, r_blocks, r_write]
    if tests_total_seconds is not None:
        data["tests_total_s"] = tests_total_seconds

        def _total() -> str:
            assert tests_total_seconds < TESTS_BUDGET_S, (
                f"测试全流程 {tests_total_seconds:.1f} s 超预算 {TESTS_BUDGET_S:.0f} s")
            return f"测试全流程（含蛮力 3 次 4096 对角化与 9 条变异）{tests_total_seconds:.1f} s"
        results.append(guard("E4 测试全流程", f"< {TESTS_BUDGET_S:.0f} s", _total,
                             "测试基础设施低效；错法：超时"))
    return results, data
